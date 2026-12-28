# finds the camera of an original picture in a track: pose.py <id> ... -> poses/<id>.json + poses/<id>.jpg (original | render | overlay)
import sys, json, time, glob
from track import *
import gpu, torch, cv2, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from bank import embed, BW, BH, BF
from verify import check
from transformers import AutoImageProcessor, AutoModelForKeypointMatching
R0 = W/'menupart'; PO = R0/'poses'; PO.mkdir(exist_ok=True)
MID = 'zju-community/matchanything_eloftr'
_m = None
def matcher():
    global _m
    if _m is None: _m = AutoModelForKeypointMatching.from_pretrained(MID).to(gpu.DEV).eval()
    return _m
def fit32(im, long):
    h, w = im.shape[:2]; s = long/max(w,h); nw, nh = int(round(w*s/32))*32, int(round(h*s/32))*32
    return cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA), w/nw, h/nh
@torch.no_grad()
def match(a, bs, long=832, thr=0.2, batch=3):
    """a: one picture, bs: pictures of one size; [(pts in a, pts in b, score)]"""
    A, ax, ay = fit32(a, long); out = []; g = lambda x: torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)).float()/255
    B = [cv2.resize(b, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA) for b in bs]; ga = g(A)
    for i in range(0, len(B), batch):
        x = torch.stack([torch.stack([ga, g(b)]) for b in B[i:i+batch]])[:, :, None].expand(-1,-1,3,-1,-1).to(gpu.DEV)
        r = matcher()(x)
        for k in range(x.shape[0]):
            s = r.matching_scores[k,0]; m = r.matches[k,0]; ok = (m > -1) & (s > thr); p0 = r.keypoints[k,0][ok]; p1 = r.keypoints[k,1][m[ok].long()]
            sz = torch.tensor([A.shape[1], A.shape[0]]).to(gpu.DEV)
            if p0.numel() and p0.max() <= 1.001: p0 = p0*sz; p1 = p1*sz
            b = bs[i+k]; out.append((p0.cpu().numpy()*[ax,ay], p1.cpu().numpy()*[b.shape[1]/A.shape[1], b.shape[0]/A.shape[0]], s[ok].cpu().numpy()))
    return out
F = np.diag([1.0,-1.0,1.0])
def lift(z, cam, f, p):
    """points of a render -> world"""
    h, w = z.shape; x, y = p[:,0], p[:,1]; xi, yi = np.clip(x.astype(int),0,w-1), np.clip(y.astype(int),0,h-1); d = z[yi,xi]; ok = d > 0.31
    y0, y1, x0, x1 = np.clip(yi-1,0,h-1), np.clip(yi+1,0,h-1), np.clip(xi-1,0,w-1), np.clip(xi+1,0,w-1)
    nb = np.stack([z[y0,xi], z[y1,xi], z[yi,x0], z[yi,x1]]); ok &= (np.abs(nb-d) < 0.04*d + 0.05).all(0)            # not on an edge
    c = np.stack([(x-w/2)/f*d, -(y-h/2)/f*d, d], 1); return c @ cam[:3,:3] + cam[3,:3], ok
def to_cam(rv, t):
    R = Rotation.from_rotvec(rv).as_matrix(); Rw = R @ F        # x_cv = R F Xw + t
    cam = np.eye(4); B = (F @ Rw); cam[:3,:3] = B; cam[3,:3] = -(Rw.T @ t); return cam
def from_cam(cam): Rw = F @ cam[:3,:3]; R = Rw @ F; return Rotation.from_matrix(R).as_rotvec(), -Rw @ cam[3,:3]
def project(X, rv, t, f, c): p = X @ (Rotation.from_rotvec(rv).as_matrix() @ F).T + t; return p[:,:2]/np.maximum(p[:,2:],1e-3)*f + c
def solve(X, x, w, h, fs, err=4.0):
    """best camera over focal lengths; then all parameters together"""
    c = np.array([w/2, h/2]); best = None
    for f in fs:
        K = np.array([[f,0,c[0]],[0,f,c[1]],[0,0,1.0]])
        ok, rv, t, inl = cv2.solvePnPRansac((X@F).astype(np.float64), x.astype(np.float64), K, None, iterationsCount=1500, reprojectionError=err, confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
        if ok and inl is not None and (best is None or len(inl) > best[0]): best = (len(inl), rv.ravel(), t.ravel(), f, inl.ravel())
    if best is None: return None
    n, rv, t, f, inl = best
    for r in range(6):
        q = lambda v: ((project(X[inl], v[:3], v[3:6], np.exp(v[6]), c) - x[inl])).ravel()
        s = least_squares(q, np.r_[rv, t, np.log(f)], loss='soft_l1', f_scale=1.0, x_scale=np.r_[[0.01]*3,[1.0]*3,0.02], max_nfev=60); rv, t, f = s.x[:3], s.x[3:6], float(np.exp(s.x[6]))
        e = np.linalg.norm(project(X, rv, t, f, c) - x, axis=1); inl = np.where(e < err)[0]
        if len(inl) < 8: return None
    return dict(cam=to_cam(rv, t), f=f, n=len(inl), med=float(np.median(e[inl])), inl=inl, all=len(X))
_T = {}
def track(l):
    if l not in _T:
        if len(_T) > 1:
            t = _T.pop(next(iter(_T))); t.release(all(t.area != a for a in [l.split('/')[0]] + [o.area for o in _T.values()]))
        _T[l] = Track(l)
    return _T[l]
def drop():
    while _T: _T.popitem()[1].release()
_B = {}
def bank(l):
    if l not in _B:
        if len(_B) > 1: _B.pop(next(iter(_B)))
        d = np.load(R0/'bank'/(l.replace('/','_')+'.npz')); c, e = d['cams'], d['emb']; h = R0/'bank'/(l.replace('/','_')+'_high.npz')
        if h.exists(): d = np.load(h); c, e = np.concatenate([c, d['cams']]), np.concatenate([e, d['emb']])
        _B[l] = (c, torch.from_numpy(e))
    return _B[l]
def refine(im, tr, cam, f, rounds=6, long=1024, err=None):
    h, w = im.shape[:2]; best = None; err = err or 0.006*w
    for i in range(rounds):
        rgb, z = tr.render(cam, f, w, h); (a, b, s), = match(im, [rgb], long); X, ok = lift(z, cam, f, b)
        if ok.sum() < 10: break
        r = solve(X[ok], a[ok], w, h, [f*k for k in ((0.9,1.0,1.1) if i == 0 else (1.0,))], err)
        if r is None: break
        r['matches'] = int(ok.sum()); r['moved'] = float(np.linalg.norm(r['cam'][3,:3]-cam[3,:3])); cam, f = r['cam'], r['f']
        if best is None or r['n']/max(r['med'],0.3) >= best['n']/max(best['med'],0.3): best = r
        if r['moved'] < 0.01 and i > 1: break
    return best
def good(b): v = b['check']; return v['within1'] >= 0.75 and v['median'] <= 0.5 and v['clear'] >= 40
def run(i, shots, top=36):
    s = shots[i]; im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    if w > 1280: im = cv2.resize(im, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
    cw = min(w, round(h*4/3)); x0 = (w-cw)//2; crop = im[:, x0:x0+cw]; e = torch.from_numpy(embed([cv2.resize(crop, (BW,BH), interpolation=cv2.INTER_AREA)]))[0].float()
    res = []
    for l in s['layouts']:
        cams, emb = bank(l); sim = (emb.to(gpu.DEV).float() @ e.to(gpu.DEV)).cpu().numpy(); o = np.argsort(-sim)[:top]; res += [(float(sim[k]), l, int(k)) for k in o]
    res.sort(reverse=True); res = res[:top+12*(len(s['layouts'])-1)]; k = 640/BW; views = []; Q = []
    for l in sorted({r[1] for r in res}):
        tr = track(l); ks = [r[2] for r in res if r[1] == l]; vs = [tr.render(bank(l)[0][q], BF*k, 640, 480) for q in ks]
        for q, v, (a, b, sc) in zip(ks, vs, match(crop, [v[0] for v in vs], 640)):
            X, ok = lift(v[1], bank(l)[0][q], BF*k, b); Q.append((int(ok.sum()), l, q, X[ok], a[ok]+[x0,0]))
    Q.sort(key=lambda q: -q[0]); cand = []
    for n, l, q, X, x in Q[:10]:
        if n < 12: continue
        r = solve(X, x, w, h, [w*t for t in (0.45,0.55,0.67,0.8,0.95,1.15)] if w/h < 1.5 else [w*t for t in (0.35,0.42,0.5,0.6,0.72,0.88)], 0.008*w)
        if r: cand.append((r['n'], l, r))
    cand.sort(key=lambda c: -c[0]); best = None
    for n, l, r in cand[:8]:          # the matcher's own numbers cannot tell a wrong camera (they only count what agrees): verify.check decides
        b = refine(im, track(l), r['cam'], r['f'])
        if not b: continue
        v = b['check'] = check(im, track(l).render(b['cam'], b['f'], w, h, False)); b['score'] = v['within1']*v['clear']/max(v['pieces'], 1)
        if best is None or b['score'] > best[1]['score']: best = (l, b)
        if good(best[1]): break
    return im, best, Q[0][:3] if Q else None
def save(i, im, best):
    h, w = im.shape[:2]; l, b = best; rgb = track(l).render(b['cam'], b['f'], w, h, False); mix = (im.astype(int)+rgb)//2; e = im.copy(); g = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 200) > 0; e[g] = (255,0,255)
    Image.fromarray(np.concatenate([im, rgb, e], 1).astype('u1')).save(PO/f'{i}.jpg', quality=88)
    c = b['cam']; json.dump(dict(id=i, layout=l, cam=c.tolist(), f=b['f'], w=w, h=h, hfov=float(np.degrees(2*np.arctan(w/2/b['f']))), vfov=float(np.degrees(2*np.arctan(h/2/b['f']))), n=b['n'], matches=b['matches'], med=b['med'], check=b['check'], good=good(b), roll=float(np.degrees(np.arcsin(np.clip(c[0,1],-1,1)))), pitch=float(np.degrees(np.arcsin(c[2,1])))), open(PO/f'{i}.json','w'), indent=1)
if __name__ == '__main__':
    shots = json.load(open(R0/'refs/shots.json')); ids = [i for a in sys.argv[1:] for i in shots if i == a or (a.endswith('*') and i.startswith(a[:-1]))]
    ids.sort(key=lambda i: shots[i]['layouts']); gpu.start()
    for i in ids:
        if ((PO/f'{i}.json').exists() or (PO/f'{i}.none').exists()) and '-f' not in sys.argv: continue
        gpu.tidy(drop); t = time.time()
        try: im, best, q = run(i, shots)
        except FileNotFoundError as x: print(i, 'no bank yet', x.filename); continue
        if best: save(i, im, best); b = best[1]; d = json.load(open(PO/f'{i}.json')); print(f"{i:14s} {best[0]:18s} {'ok  ' if d['good'] else 'WEAK'} {b['check']['within1']:.2f} within 1 %, median {b['check']['median']} % ({b['check']['clear']} pieces) hfov {d['hfov']:.1f} vfov {d['vfov']:.1f} roll {d['roll']:.1f} pitch {d['pitch']:.1f} {time.time()-t:.0f} s", flush=True)
        else: (PO/f'{i}.none').touch(); print(f'{i:14s} NOT FOUND, best bank match {q}', flush=True)
