# last step for every camera: where the picture was cut out (centre) and whether it is stretched (height), then all together.
# polish2.py [ids] -> poses2/<id>.json + .jpg. Many originals are pieces of a wider shot or were taken at 1280x1024 with a 4:3 view (height x 16/15).
import sys, os, json
from polish import *
P2 = R0/'poses2'; P2.mkdir(exist_ok=True); BIG = 1.4
def draw(tr, cam, f, w, h, v, objects=True):
    """the camera's picture with its centre moved by v[0], v[1] pixels and its height stretched by v[2]"""
    W2, H2 = round(w*BIG), round(h*BIG); r = tr.render(cam, f, W2, H2) if objects else (tr.render(cam, f, W2, H2, False), None)
    M = np.array([[1, 0, W2/2-w/2-v[0]], [0, 1/v[2], H2/2-(h/2+v[1])/v[2]]], float)
    rgb = cv2.warpAffine(r[0], M, (w, h), flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return rgb, None if r[1] is None else cv2.warpAffine(r[1].astype('f4'), M, (w, h), flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
def lift2(z, cam, f, p, w, h, v): q = np.stack([p[:,0]-v[0], (p[:,1]-h/2-v[1])/v[2]+h/2], 1); X, ok = lift2_(z, cam, f, p, q, w, h); return X, ok
def lift2_(z, cam, f, p, q, w, h):
    xi, yi = np.clip(p[:,0].astype(int),0,w-1), np.clip(p[:,1].astype(int),0,h-1); d = z[yi,xi]; ok = d > 0.31
    nb = np.stack([z[np.clip(yi-1,0,h-1),xi], z[np.clip(yi+1,0,h-1),xi], z[yi,np.clip(xi-1,0,w-1)], z[yi,np.clip(xi+1,0,w-1)]]); ok &= (np.abs(nb-d) < 0.04*d+0.05).all(0)
    return np.stack([(q[:,0]-w/2)/f*d, -(q[:,1]-h/2)/f*d, d], 1) @ cam[:3,:3] + cam[3,:3], ok
def go(im, tr, cam, f, v, free, plan):
    """free: which of centre x, centre y, height may move"""
    h, w = im.shape[:2]; c = np.array([w/2, h/2]); free = np.array(free); f0, c0 = f, cam
    def m(cam, f, v): return check(im, draw(tr, cam, f, w, h, v, False)[0])
    k = m(cam, f, v); best = (value(k), cam, f, v, k)
    for S, T, rounds in plan:
        _, cam, f, v, _ = best
        for r in range(rounds):
            rgb, z = draw(tr, cam, f, w, h, v); b, a = pieces(im, rgb, S, T)
            if len(b) < 40: break
            X, ok = lift2(z, cam, f, b, w, h, v); X, a = X[ok], a[ok]
            if len(X) < 40: break
            rv, t = from_cam(cam); n = 7+free.sum()
            def full(q): u = np.array(v, float); u[free] = q[7:]; return u
            def P(q): u = full(q); return (project(X, q[:3], q[3:6], np.exp(q[6]), c)-c)*[1, u[2]]+c+u[:2]
            s = least_squares(lambda q: (P(q)-a).ravel(), np.r_[rv, t, np.log(f), np.array(v, float)[free]], loss='cauchy', f_scale=0.003*w*S/36, x_scale=np.r_[[0.01]*3, [1.0]*3, 0.02, np.array([5, 5, 0.01])[free]], max_nfev=150)
            cam, f, v = to_cam(s.x[:3], s.x[3:6]), float(np.exp(s.x[6])), full(s.x)
            if not 0.5 < f/f0 < 2 or np.linalg.norm(cam[3,:3]-c0[3,:3]) > 40 or abs(v[0]) > 0.19*w or abs(v[1]) > 0.19*h or not 0.85 < v[2] < 1.18: break
            k = m(cam, f, v)
            if k['median'] is not None and value(k) > best[0]: best = (value(k), cam, f, v, k)
    return best
WIDE, NEAR = ((60, 96, 3), (36, 72, 5), (18, 56, 4)), ((36, 72, 3), (18, 56, 5))
def fit(im, tr, cam, f):
    h, w = im.shape[:2]; one = np.array([0, 0, 1.0]); a = go(im, tr, cam, f, one, [False]*3, WIDE); b = go(im, tr, a[1], a[2], one, [True]*3, WIDE); b2 = go(im, tr, cam, f, one, [True]*3, WIDE); b = max(a, b, b2, key=lambda x: x[0])
    v = b[3].copy(); free = [True]*3                                        # what is as good as nothing is nothing; 16/15 and 15/16 are what the two screen modes give
    for s in (1.0, 16/15, 15/16):
        if abs(v[2]-s) < 0.013: v[2] = s; free[2] = False
    for k, n in ((0, w), (1, w)):
        if abs(v[k])/n < 0.01: v[k] = 0; free[k] = False
    e = go(im, tr, b[1], b[2], v, free, NEAR); return a, (e if e[0] > b[0]-0.03 else b)
if __name__ == '__main__':
    ids = [a for a in sys.argv[1:] if a[0] != '-']; gpu.start(); have = {}
    for d in (PO, PO/'weak'):
        for p in sorted(d.glob('?_*.json')): j = json.load(open(p)); have.setdefault(p.stem, []).append(j)
    todo = sorted((i for i in have if (not ids or i in ids) and ('-f' in sys.argv or not (P2/f'{i}.json').exists())), key=lambda i: have[i][0]['layout'])
    for i in todo:
        gpu.tidy(drop); t0 = time.time(); im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
        if w > 1280: im = cv2.resize(im, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
        r = []
        for j in have[i]: tr = track(j['layout']); r += [(j['layout'], x) for x in fit(im, tr, np.array(j['cam']), j['f'])]
        a = max(r[0::2], key=lambda x: x[1][0]); b = max(r[1::2], key=lambda x: x[1][0])
        if b[1][0] < a[1][0]+0.04: b = a                                    # a moved centre has to earn its place
        l, (_, cam, f, v, k) = b; rgb = draw(track(l), cam, f, w, h, v, False)[0]; e = im.copy(); e[cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 200) > 0] = (255, 0, 255)
        Image.fromarray(np.concatenate([im, rgb, e], 1).astype('u1')).save(P2/f'{i}.jpg', quality=88); g = good(dict(check=k))
        json.dump(dict(id=i, layout=l, cam=cam.tolist(), f=f, w=w, h=h, centre=[v[0]/w, v[1]/h], height=float(v[2]), check=k, good=g, hfov=float(np.degrees(2*np.arctan(w/2/f))), vfov=float(np.degrees(2*np.arctan(h/2/f))), roll=float(np.degrees(np.arcsin(np.clip(cam[0,1],-1,1)))), pitch=float(np.degrees(np.arcsin(cam[2,1])))), open(P2/f'{i}.json','w'), indent=1)
        c = a[1][4]; print(f"{i:15s} {l:18s} {'ok  ' if g else 'WEAK'} centred {c['within1']} / {c['median']} % -> {k['within1']} / {k['median']} % ({k['clear']}) centre {v[0]/w*100:+.1f} {v[1]/h*100:+.1f} % height x {v[2]:.3f} hfov {np.degrees(2*np.arctan(w/2/f)):.1f} {time.time()-t0:.0f} s", flush=True)
