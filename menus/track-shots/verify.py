# independent check of the cameras (CPU only): how far is each piece of the original from the same piece of the render?
# verify.py [ids] -> poses/verify.json; uses poses/<id>.jpg (original | render | overlay). Offsets in % of the picture's width.
import sys, json, glob, os, numpy as np, cv2
P = os.path.expanduser('~/fo2work/menupart/poses/')
def grad(g):
    g = cv2.GaussianBlur(g.astype('f4'), (0,0), 1.2); m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); return m/(cv2.GaussianBlur(m, (0,0), 12)+6)     # contrast evened out
def check(a, b, W=960):
    h = round(a.shape[0]*W/a.shape[1]); a, b = [grad(cv2.cvtColor(cv2.resize(x, (W, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)) for x in (a, b)]; T, S = 72, 60; off = []; n = 0
    for y in range(S, h-T-S+1, 36):
        for x in range(S, W-T-S+1, 36):
            t = b[y:y+T, x:x+T]
            if t.std() < 0.35: continue                 # sky and plain ground
            n += 1; r = cv2.matchTemplate(a[y-S:y+T+S, x-S:x+T+S], t, cv2.TM_CCOEFF_NORMED); _, v, _, (mx, my) = cv2.minMaxLoc(r)
            q = r.copy(); cv2.circle(q, (mx, my), 12, -1, -1)
            if v > 0.3 and v - q.max() > 0.06: off.append((mx-S, my-S))      # one clear place only
    if len(off) < 6: return dict(pieces=n, clear=len(off), median=None, within1=0.0)
    d = np.hypot(*np.array(off, float).T)/W*100; return dict(pieces=n, clear=len(off), median=round(float(np.median(d)), 2), p80=round(float(np.percentile(d, 80)), 2), within1=round(float((d < 1).mean()), 2))
if __name__ == '__main__':
    ids = sys.argv[1:] or sorted(os.path.basename(f)[:-5] for f in glob.glob(P+'?_*.json')); out = {}
    for i in ids:
        im = cv2.imread(P+i+'.jpg'); w = im.shape[1]//3; a, b = im[:, :w], im[:, w:2*w]; r = check(a, b); s = check(a, np.roll(b, round(w*0.02), 1)); r['shifted2'] = s['median']; out[i] = r
        j = json.load(open(P+i+'.json')); r['share'] = round(j['n']/j['matches'], 2); print(f"{i:12s} pieces {r['pieces']:4d} clear {r['clear']:4d} median {r['median']} % p80 {r.get('p80')} within 1 %: {r['within1']:.2f} | shifted by 2 %: {r['shifted2']} | share of matches {r['share']}", flush=True)
    json.dump(out, open(P+'verify.json', 'w'), indent=1)
