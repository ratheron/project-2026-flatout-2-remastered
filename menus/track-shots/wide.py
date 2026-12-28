# much wider search for the last few: wide.py ids -> poses/weak/<id>.json (then polish2.py). 400 instead of 36 places per layout, also brighter
import sys
from pose import *
shots = json.load(open(R0/'refs/shots.json')); gpu.start(); (PO/'weak').mkdir(exist_ok=True)
for i in [a for a in sys.argv[1:] if a[0] != '-']:
    s = shots[i]; im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    if w > 1280: im = cv2.resize(im, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
    lift_ = np.clip((im/255.0)**0.55*255, 0, 255).astype('u1'); cw = min(w, round(h*4/3)); x0 = (w-cw)//2; k = 640/BW; best = None; Q = []
    for l in s['layouts']:
        cams, emb = bank(l); tr = track(l); E = emb.to(gpu.DEV).float(); top = 400//len(s['layouts'])+60; pick = {}
        for v in (im, lift_):
            e = torch.from_numpy(embed([cv2.resize(v[:, x0:x0+cw], (BW,BH), interpolation=cv2.INTER_AREA)]))[0].float().to(gpu.DEV); sim = (E @ e).cpu().numpy()
            for q in np.argsort(-sim)[:top]: pick[int(q)] = max(pick.get(int(q), -1), float(sim[q]))
        del E; torch.cuda.empty_cache() if gpu.DEV == 'cuda' else None; ks = list(pick)
        for a in range(0, len(ks), 24):
            gpu.tidy(drop) if a % 240 == 0 else None; vs = [tr.render(cams[q], BF*k, 640, 480) for q in ks[a:a+24]]
            for q, v, (p, b, sc) in zip(ks[a:a+24], vs, match(lift_[:, x0:x0+cw], [v[0] for v in vs], 640, batch=1)): X, ok = lift(v[1], cams[q], BF*k, b); Q.append((int(ok.sum()), l, q, X[ok], p[ok]+[x0,0]))
        tr = track(l)
    Q.sort(key=lambda q: -q[0]); print(i, 'best places', [(q[0], q[1], q[2]) for q in Q[:6]], flush=True); cand = []
    for n, l, q, X, x in Q[:30]:
        if n < 12: continue
        r = solve(X, x, w, h, [w*t for t in (0.45,0.52,0.6,0.7,0.85,1.05,1.3)], 0.012*w)
        if r: cand.append((r['n'], l, r))
    cand.sort(key=lambda c: -c[0])
    for n, l, r in cand[:12]:
        b = refine(im, track(l), r['cam'], r['f'])
        if not b: continue
        v = b['check'] = check(im, track(l).render(b['cam'], b['f'], w, h, False)); b['score'] = v['within1']*v['clear']/max(v['pieces'], 1)
        if best is None or b['score'] > best[1]['score']: best = (l, b)
    if best: 
        import pose; keep = pose.PO; pose.PO = keep/'weak'; save(i, im, best); pose.PO = keep; print(i, best[0], best[1]['check'], flush=True)
