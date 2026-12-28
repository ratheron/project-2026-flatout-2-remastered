"""Camera places for before/after pictures of a layout, and its flight path. Per route position: a = on the track at driver's height, b = beside the road looking along it, c = higher up looking across the road into the land.
usage: spots.py area/layout work-folder out-folder count [cover.npz: prefer places where much grows]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *
lay, W, out, n = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]); g = np.load(W / "ground.npz"); lo, h, oh = g["lo"], g["h"], g["oh"]; D = np.load(W / "bare_dist.npy"); out.mkdir(parents=True, exist_ok=True); C = .25
P = read_plants(W / "plants"); X = P.xyz()[P.kind() >= 2]; dens = np.histogram2d(X[:, 0], X[:, 2], bins=[np.arange(lo[k], lo[k] + h.shape[k] * C + 4, 4.0) for k in (0, 1)])[0]
i_ = lambda x, z: (int(np.clip((x - lo[0]) / C, 0, h.shape[0] - 1)), int(np.clip((z - lo[1]) / C, 0, h.shape[1] - 1)))
def gy(x, z): v = h[i_(x, z)]; return v if v > -1e8 else None
def free(e, t):                                          # nothing solid in the first 10 m of the view
    for s in np.linspace(0, 10, 28):
        p = e + (t - e) * s / np.linalg.norm(t - e); i, j = i_(p[0], p[2]); q = oh[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]; k = h[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]
        if ((q > p[1] - .4) & (q < 1e8)).any() or (k > p[1] - .15).any(): return False
    return True
c = max(ai_routes(lay_ := Path("src/data/data/tracks") / lay), key=lambda r: len(r[2]))[2].astype(float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(c[:, [0, 2]], axis=0).T))]; t = np.arange(0, s[-1], 2.0); L = np.stack([np.interp(t, s, c[:, k]) for k in range(3)], 1); y = np.array([gy(*p[[0, 2]]) or p[1] for p in L]); y = np.maximum(np.convolve(np.pad(y, 4, mode="wrap"), np.ones(9) / 9, "valid"), y); np.savetxt(out / "look_path.txt", np.c_[L[:, 0], y + 1.5, L[:, 2]], "%.3f")
R = []; N = len(L)
for q in range(0, N, 5):
    p, f = L[q], L[(q + 10) % N]; v = (f - p)[[0, 2]]; v /= max(np.hypot(*v), 1e-6); sd = np.array([-v[1], v[0]])
    for kind in "abc":
        for side in (1, -1):
            r = sd * side
            if kind == "a": e2, h_, t2, th = p[[0, 2]] + r * 1.5, 1.35, p[[0, 2]] + v * 14 + r * 4.5, .35
            else:
                w_ = next((d for d in np.arange(2, 16, .5) if D[i_(*(p[[0, 2]] + r * d))] > (1.3 if kind == "b" else .8)), None)
                if w_ is None: continue
                e2, h_, t2, th = (p[[0, 2]] + r * w_, .95, p[[0, 2]] + v * 11 + r * (w_ + 1.5), .15) if kind == "b" else (p[[0, 2]] - r * 3.5, 3.6, p[[0, 2]] + v * 13 + r * 16, .2)
            a, b = gy(*e2), gy(*t2)
            if a is None or b is None or abs(a - b) > 3.5: continue
            e, T = np.array([e2[0], a + h_, e2[1]]), np.array([t2[0], b + th, t2[1]])
            if not free(e, T): continue
            m = (T - e)[[0, 2]]; m /= np.hypot(*m); d_ = np.mean([min(dens[int((e[0] + m[0] * z - lo[0]) / 4), int((e[2] + m[1] * z - lo[1]) / 4)], 150) if 0 <= int((e[0] + m[0] * z - lo[0]) / 4) < dens.shape[0] and 0 <= int((e[2] + m[1] * z - lo[1]) / 4) < dens.shape[1] else 0 for z in (4, 8, 12, 18, 25)]); R.append((kind, q, d_, e, T))
with open(out / "spots.txt", "w", newline="\n") as f:
    for kind in "abc":
        have = sorted([r for r in R if r[0] == kind], key=lambda r: -r[2]); pick = []
        for r in have:
            if all(min(abs(r[1] - o[1]), N - abs(r[1] - o[1])) > N / n / 1.6 for o in pick): pick.append(r)
            if len(pick) == n: break
        for k, r in enumerate(sorted(pick, key=lambda r: r[1])): f.write(f"{kind}{k} " + " ".join("%.3f" % v for v in (*r[3], *r[4])) + "\n")
print(lay, "route m", int(s[-1]), "candidates", len(R), "written", sum(1 for _ in open(out / "spots.txt")))
