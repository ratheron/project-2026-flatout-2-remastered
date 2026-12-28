# the far things fit, the near ones do not: tries every place around the camera found, turned so that the far things stay put.
# around.py <id> [radius m] [step m] -> poses/weak/<id>.json gets the best start; then polish2.py -f <id>. Weighs near pieces, not the horizon.
import sys, json
from polish2 import *
from bank import Heights
from concurrent.futures import ThreadPoolExecutor
i = sys.argv[1]; Rm = float(sys.argv[2]) if len(sys.argv) > 2 else 30; st = float(sys.argv[3]) if len(sys.argv) > 3 else 3
j = json.load(open(P2/f'{i}.json')); im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
tr = track(j['layout']); cam, f = np.array(j['cam']), j['f']; v = np.array([j['centre'][0]*w, j['centre'][1]*h, j['height']]); c = np.array([w/2, h/2])
rgb, z = draw(tr, cam, f, w, h, v); b, a = pieces(im, rgb, 18, 56); X, ok = lift2(z, cam, f, b, w, h, v); X, a, b = X[ok], a[ok], b[ok]
d = np.linalg.norm(X-cam[3,:3], axis=1); near = np.linalg.norm(a-b, axis=1) < 0.01*w; far = near & (d > np.percentile(d[near], 60)); X, a = X[far], a[far]; print('far points', len(X), 'from', round(float(d[far].min())), 'm', flush=True)
hgt = Heights(tr.ground) if 'Heights' in globals() else None
def P(q, t, X): R = Rotation.from_rotvec(q[:3]).as_matrix() @ F; p = (X-t) @ R.T; return p[:,:2]/np.maximum(p[:,2:], 1e-3)*np.exp(q[3])*[1, v[2]]+c+v[:2]
rv, _ = from_cam(cam)
def score(cam, f, S=40, T=96):
    """how well the lower part of the picture finds itself, any small shift allowed"""
    rgb = draw(tr, cam, f, w, h, v, False)[0]; H = round(h*SW/w); A, B = [grad(cv2.cvtColor(cv2.resize(x, (SW, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)) for x in (im, rgb.astype('u1'))]; s = []
    for y in range(int(H*0.42), H-T-8, 48):
        for x in range(S, SW-T-S, 48): s.append(float(cv2.matchTemplate(A[max(0,y-S):min(H,y+T+S), x-S:x+T+S], B[y:y+T, x:x+T], cv2.TM_CCOEFF_NORMED).max()) if B[y:y+T, x:x+T].std() > 0.3 else 0.0)
    return float(np.mean(s))

H = Heights(tr.ground); p0 = cam[3,:3]; g = H.at(p0[0], p0[2]); up = p0[1]-(max([q for q in g if q <= p0[1]+0.5], default=p0[1]-2)); print('height over the ground', round(up, 2)); res = []
for dx in np.arange(-Rm, Rm+0.1, st):
    for dz in np.arange(-Rm, Rm+0.1, st):
        g = H.at(p0[0]+dx, p0[2]+dz)
        for y in sorted({round(float(q)+k, 1) for q in g for k in (1.2, 2.5, 5.0) if abs(q-p0[1]) < 25}):
            t = np.array([p0[0]+dx, y, p0[2]+dz]); s = least_squares(lambda q: (P(q, t, X)-a).ravel(), np.r_[rv, np.log(f)], loss='soft_l1', f_scale=2.0, x_scale=[0.01]*3+[0.02], max_nfev=15)
            C = to_cam(s.x[:3], np.zeros(3)); C[3,:3] = t; res.append((score(C, float(np.exp(s.x[3]))), C, float(np.exp(s.x[3]))))
res.sort(key=lambda r: -r[0]); print(len(res), 'places; best', [round(r[0], 3) for r in res[:8]], 'now', round(score(cam, f), 3), flush=True); best = None
for s, C, ff in res[:10]:
    b = go(im, tr, C, ff, v, [False]*3, WIDE); q = score(b[1], b[2], 12, 72); print(round(s, 3), np.round(C[3,:3]-p0, 1), '->', np.round(b[1][3,:3]-p0, 1), b[4], round(q, 3), flush=True)
    if best is None or q > best[0]: best = (q, b)
b = best[1]; k = dict(id=i, layout=j['layout'], cam=b[1].tolist(), f=b[2], n=0, matches=1, med=0, check=b[4], good=False); json.dump(k, open(PO/'weak'/f'{i}.json', 'w')); p = PO/f'{i}.json'; p.exists() and p.unlink()
rgb = draw(tr, b[1], b[2], w, h, v, False)[0]; e = im.copy(); e[cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 200) > 0] = (255, 0, 255); Image.fromarray(np.concatenate([im, rgb, e], 1).astype('u1')).save(R0/f'around_{i}.jpg', quality=88)
