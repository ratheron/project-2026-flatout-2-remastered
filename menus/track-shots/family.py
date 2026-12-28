# like wide.py, for the last few, with what the other cameras taught: focal length, cut-out and stretch come in few exact kinds, so only the place is
# open and a handful of matches is enough. family.py <ids> [--more: 3 x as many places] [--layout=x/y/z] [--at=...] -> poses2/<id>.json if it beats what is there.
# Do not run polish2.py on these afterwards: it starts from poses/ and would put the old camera back
import sys, json
from polish2 import *
shots = json.load(open(R0/'refs/shots.json')); gpu.start(); TOP = next((int(a[6:]) for a in sys.argv if a.startswith("--top=")), 72); MORE = 3 if '--more' in sys.argv else 1; ONLY = [a[9:] for a in sys.argv if a.startswith('--layout=')]
D = lambda a: 0.5/np.tan(np.radians(a)/2)                                      # focal length in parts of the width
KIND = dict(e=[(0, 0, 16/15, D(99.7)), (-.106, .026, .982, D(88.3)), (0, 0, 1, D(99.0))], o=[(0, 0, 1, D(99.0)), (0, .033, 16/15, D(99.7))], z=[(0, 0, 1, D(106.2))],
            r=[(-.057, -.042, .985, D(87.9)), (0, 0, 1, D(83)), (-.04, -.02, .985, D(83))]); KIND['t'] = [KIND['e'][1], KIND['e'][0], KIND['e'][2]]
for i in [a for a in sys.argv[1:] if a[0] != '-']:
    s = shots[i]; im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    if w > 1280: im = cv2.resize(im, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
    lift_ = np.clip((im/255.0)**0.55*255, 0, 255).astype('u1'); cw = min(w, round(h*4/3)); x0 = (w-cw)//2; k = 640/BW; Q = []
    for l in ONLY or s['layouts']:
        cams, emb = bank(l); tr = track(l); top = MORE*(400//len(ONLY or s['layouts'])+60); pick = set()
        for v in (im, lift_, im[:, ::1][round(h*.2):]):
            e = torch.from_numpy(embed([cv2.resize(v[:, x0:x0+cw], (BW,BH), interpolation=cv2.INTER_AREA)]))[0].float(); sim = (emb.float() @ e).numpy(); pick |= set(np.argsort(-sim)[:top].tolist())
        torch.cuda.empty_cache() if gpu.DEV == 'cuda' else None; ks = sorted(pick)
        for o in [o for o in sys.argv if o.startswith('--at=')]:                        # only views within r metres of x,z (--at=x,z,r) or of a view of the bank (--at=index,r)
            n = [float(x) for x in o[5:].split(',')]; P3 = np.array([c[3,[0,2]] for c in cams]); q0 = P3[int(n[0])] if len(n) == 2 else np.array(n[:2]); near = np.where(np.linalg.norm(P3-q0, axis=1) < n[-1])[0]; sims = (emb[near].float() @ e).numpy(); ks = sorted(near[np.argsort(-sims)[:TOP]].tolist()); print('   places nearby', len(near), 'taken', len(ks), flush=True)
        for a in range(0, len(ks), 24):
            if a % 240 == 0: gpu.tidy(drop); tr = track(l)
            vs = [tr.render(cams[q], BF*k, 640, 480) for q in ks[a:a+24]]
            for q, v, (p, b, sc) in zip(ks[a:a+24], vs, match(lift_[:, x0:x0+cw], [v[0] for v in vs], 640, 0.1, 1)): X, ok = lift(v[1], cams[q], BF*k, b); Q.append((int(ok.sum()), l, q, X[ok], p[ok]+[x0,0]))
    Q.sort(key=lambda q: -q[0]); print(i, 'best places', [(q[0], q[1], q[2]) for q in Q[:5]], flush=True); cand = []
    for n, l, q, X, x in Q[:80]:
        if n < 6: continue
        for cx, cy, sq, ff in KIND[i[0]]:
            f = ff*w; K = np.array([[f, 0, w/2+cx*w], [0, f*sq, h/2+cy*h], [0, 0, 1.0]])
            ok, rv, t, inl = cv2.solvePnPRansac((X@F).astype(float), x.astype(float), K, None, iterationsCount=3000, reprojectionError=0.012*w, confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
            if ok and inl is not None and len(inl) >= 6: cand.append((len(inl), len(inl)/n, l, to_cam(rv.ravel(), t.ravel()), f, np.array([cx*w, cy*h, sq])))
    cand.sort(key=lambda c: -c[0]); print('   candidates', [(c[0], round(c[1], 2), c[2]) for c in cand[:8]], flush=True); best = None; seen = []
    for n, sh, l, cam, f, v in cand[:40]:
        if any(np.linalg.norm(cam[3,:3]-o) < 1.5 for o in seen): continue
        seen.append(cam[3,:3]); b = go(im, track(l), cam, f, v, [False]*3, ((60, 96, 4), (36, 72, 3)))
        if best is None or b[0] > best[1][0]: best = (l, b); print('  ', n, l, b[4], np.round(b[1][3,:3], 1), flush=True)
        if b[4]['within1'] > 0.85 and b[4]['clear'] > 80: break
    if not best: continue
    l, b = best; e = go(im, track(l), b[1], b[2], b[3], [True]*3, NEAR); b = e if e[0] > b[0]+0.02 else b; _, cam, f, v, q = b; old = P2/f'{i}.json'; was = value(json.load(open(old))['check']) if old.exists() else -1; print('   =>', q, np.round(v/[w, h, 1], 3), 'before', round(was, 2), flush=True)
    if b[0] > was:
        rgb = draw(track(l), cam, f, w, h, v, False)[0]; e = im.copy(); e[cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 200) > 0] = (255, 0, 255); Image.fromarray(np.concatenate([im, rgb, e], 1).astype('u1')).save(P2/f'{i}.jpg', quality=88)
        json.dump(dict(id=i, layout=l, cam=cam.tolist(), f=f, w=w, h=h, centre=[v[0]/w, v[1]/h], height=float(v[2]), check=q, good=good(dict(check=q)), hfov=float(np.degrees(2*np.arctan(w/2/f))), vfov=float(np.degrees(2*np.arctan(h/2/f))), roll=float(np.degrees(np.arcsin(np.clip(cam[0,1],-1,1)))), pitch=float(np.degrees(np.arcsin(cam[2,1])))), open(old, 'w'), indent=1)
