# finishing step for cameras that are nearly right: polish.py [ids] (none: all in poses/ and poses/weak that failed the check)
# moves the camera so that the pieces of the render (the ones verify.py measures) fall onto the same pieces of the original.
# Dozens of pieces against 7 unknowns; one picture's fire, blur or moved objects are outliers.
import sys, os, json, glob
from pose import *
from verify import grad
SW = 960
def pieces(im, rgb, S, T, step=24, vmin=0.3, clear=0.05):
    h = round(im.shape[0]*SW/im.shape[1]); a, b = [grad(cv2.cvtColor(cv2.resize(x, (SW, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)) for x in (im, rgb.astype('u1'))]
    a = cv2.copyMakeBorder(a, S, S, S, S, cv2.BORDER_CONSTANT, value=0); P = []; Q = []
    for y in range(0, h-T+1, step):
        for x in range(0, SW-T+1, step):
            t = b[y:y+T, x:x+T]
            if t.std() < 0.35: continue
            r = cv2.matchTemplate(a[y:y+T+2*S, x:x+T+2*S], t, cv2.TM_CCOEFF_NORMED); _, v, _, (mx, my) = cv2.minMaxLoc(r); q = r.copy(); cv2.circle(q, (mx, my), 10, -1, -1)
            if v < vmin or v-q.max() < clear or not (0 < mx < 2*S and 0 < my < 2*S): continue
            sx = r[my,mx-1]-r[my,mx+1]; sx /= 2*(r[my,mx-1]-2*v+r[my,mx+1]) or 1; sy = r[my-1,mx]-r[my+1,mx]; sy /= 2*(r[my-1,mx]-2*v+r[my+1,mx]) or 1
            g = t*np.outer(np.hanning(T), np.hanning(T)); k = np.argsort(-g.ravel())[::7][:9]                  # a few strong points of the piece carry its offset
            for j in k: py, px = divmod(int(j), T); P.append((x+px+0.5, y+py+0.5)); Q.append((x+px+0.5+mx-S+sx, y+py+0.5+my-S+sy))
    k = im.shape[1]/SW; return np.array(P, float).reshape(-1,2)*k, np.array(Q, float).reshape(-1,2)*k
def measure(im, tr, cam, f): h, w = im.shape[:2]; return check(im, tr.render(cam, f, w, h, False))
def value(v): return v['within1']*min(v['clear'], 120)/max(v['pieces'], 1) if v['median'] is None else v['within1']*min(v['clear']/max(v['pieces'],1)+0.3, 1) - 0.15*v['median']
def polish(im, tr, cam, f, log=False):
    h, w = im.shape[:2]; c = np.array([w/2, h/2]); best = (value(v := measure(im, tr, cam, f)), cam, f, v); c0, f0 = cam, f
    for S, T, rounds in ((60, 96, 4), (36, 72, 5), (18, 56, 5)):
        cam, f = best[1], best[2]
        for r in range(rounds):
            rgb, z = tr.render(cam, f, w, h); b, a = pieces(im, rgb, S, T)
            if len(b) < 40: break
            X, ok = lift(z, cam, f, b); X, a = X[ok], a[ok]
            if len(X) < 40: break
            rv, t = from_cam(cam); q = lambda v: (project(X, v[:3], v[3:6], np.exp(v[6]), c)-a).ravel()
            s = least_squares(q, np.r_[rv, t, np.log(f)], loss='cauchy', f_scale=0.004*w*S/36, x_scale=np.r_[[0.01]*3,[1.0]*3,0.02], max_nfev=80)
            cam, f = to_cam(s.x[:3], s.x[3:6]), float(np.exp(s.x[6]))
            if not 0.6 < f/f0 < 1.6 or np.linalg.norm(cam[3,:3]-c0[3,:3]) > 25: break
            v = measure(im, tr, cam, f)
            if log: print('  ', S, r, len(X), v, flush=True)
            if v['median'] is not None and value(v) > best[0]: best = (value(v), cam, f, v)
    return best[1], best[2], best[3]
if __name__ == '__main__':
    ids = [a for a in sys.argv[1:] if a[0] != '-']; shots = json.load(open(R0/'refs/shots.json')); gpu.start()
    for d in (PO, PO/'weak'):
        for p in sorted(d.glob('?_*.json')):
            i = p.stem; j = json.load(open(p))
            if (ids and i not in ids) or (not ids and j.get('good')) or (d != PO and (PO/p.name).exists()): continue
            gpu.tidy(drop); im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
            if w > 1280: im = cv2.resize(im, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA)
            tr = track(j['layout']); was = j.get('check') or {}; cam, f, v = polish(im, tr, np.array(j['cam']), j['f'], '-v' in sys.argv)
            b = dict(cam=cam, f=f, n=j['n'], matches=j['matches'], med=j['med'], check=v); better = value(v) > value(measure(im, tr, np.array(j['cam']), j['f'])) + 1e-6
            if better: save(i, im, (j['layout'], b))
            print(f"{i:14s} {j['layout']:18s} {was.get('within1')} / {was.get('median')} % -> {v['within1']} / {v['median']} % ({v['clear']} pieces) {'ok' if good(b) else 'WEAK'} moved {np.linalg.norm(cam[3,:3]-np.array(j['cam'])[3,:3]):.2f} m", flush=True)
