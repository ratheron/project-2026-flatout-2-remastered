"""Do the near things fit too? A wrong place can have the right mountains, so list.py asks this as well as verify.check.
near.py <poses folder with <id>.jpg: original | render | lines> -> near.json there: share of the lower half's pieces that lie within 1 % of the width"""
import sys, os, glob, json
import numpy as np, cv2
from verify import grad
out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.jpg'))):
    im = cv2.imread(f); w = im.shape[1]//3; W = 960; h = round(im.shape[0]*W/w); T, S = 72, 40; near = []
    a, b = [grad(cv2.cvtColor(cv2.resize(im[:, k*w:(k+1)*w], (W, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)) for k in (0, 1)]
    for y in range(h//2, h-T, 36):
        for x in range(S, W-T-S, 36):
            t = b[y:y+T, x:x+T]
            if t.std() < .35 or a[y:y+T, x:x+T].std() < .35: continue
            y0 = max(0, y-S); _, v, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(a[y0:min(h, y+T+S), x-S:x+T+S], t, cv2.TM_CCOEFF_NORMED)); near.append(v > .25 and np.hypot(mx-S, my-(y-y0)) < 0.01*W)
    out[os.path.basename(f)[:-4]] = round(float(np.mean(near)), 2) if near else None
json.dump(out, open(os.path.join(sys.argv[1], 'near.json'), 'w'), indent=1); r = sorted((v, k) for k, v in out.items() if v is not None); print(*[f'{k} {v}' for v, k in r[:30]], sep=', ')
