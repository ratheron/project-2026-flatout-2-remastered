"""Camera places for trees or bushes beside the track: n0.. close, r0.. from the road. usage: treespots.py layout-folder ground.npz out/spots.txt kind(0 tree, 1 bush) [count]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader
lay, g, kind, cnt = Path(sys.argv[1]), np.load(sys.argv[2]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 6; w = w32edit.read(lay / "geometry/track_geom.w32"); r = _Reader(bytes(w.tail)); r.skip(4 + 36 * len(w.batches)); r.skip(4 * r.u32()); r.skip(28 * r.u32()); n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); I = T.view("<i4")
c = ai_routes(lay)[0][2]; way = np.concatenate([c[:-1] + (c[1:] - c[:-1]) * t for t in np.linspace(0, 1, 8, endpoint=False)]); way = way[np.argsort(np.repeat(np.arange(len(c) - 1)[None], 8, 0).T.ravel().argsort(kind="stable"))] if 0 else np.concatenate([(c[i] + (c[(i + 1) % len(c)] - c[i]) * np.linspace(0, 1, 8, endpoint=False)[:, None]) for i in range(len(c) - 1)])
import os; FARM = float(os.environ.get("FARM", "17")); lo, h, oh = g["lo"], g["h"], g["oh"]; at = lambda q: (int((q[0] - lo[0]) / .25), int((q[2] - lo[1]) / .25))
def clear(a, b):
    for t in np.linspace(.04, .85, 40):
        p = a + (b - a) * t; i = at(p)
        if not (0 <= i[0] < h.shape[0] and 0 <= i[1] < h.shape[1]) or h[i] > p[1] - .1 or (oh[i] > p[1] - .2 and h[i] < p[1]): return False
    return True
P = T[(I[:, 0] == kind)][:, 16:19].astype(float); D = np.array([np.hypot(way[:, 0] - p[0], way[:, 2] - p[2]).min() for p in P]); near = np.array([np.sort(np.hypot(P[:, 0] - p[0], P[:, 2] - p[2]))[1:6].mean() for p in P]); J = [np.hypot(way[:, 0] - p[0], way[:, 2] - p[2]).argmin() for p in P]; rng = np.random.default_rng(3); H = 7.0 if kind == 0 else 1.0; out, used = [], []
for k in rng.permutation(len(P)):
    if not (6 if kind == 0 else 5) < D[k] < (FARM if kind == 0 else 12) or any(np.hypot(*(P[k] - u)[[0, 2]]) < 60 for u in used): continue
    j = J[k]; best = None
    for back in range(1, 30):
        q = way[(j - back) % len(way)]; e = np.hypot(q[0] - P[k][0], q[2] - P[k][2])
        if (24 if kind == 0 else 11) < e < (FARM + 19 if kind == 0 else 20): best = q; break
    if best is None: continue
    i = at(best); a = np.array([best[0], h[i] + 1.5, best[2]]); q = P[k] + unit3(best - P[k]) * (11 if kind == 0 else 3.6) if 0 else P[k] + (best - P[k]) / np.linalg.norm((best - P[k])[[0, 2]]) * (11 if kind == 0 else 3.6); i = at(q); b = np.array([q[0], h[i] + 1.5, q[2]]); t = P[k] + [0, H, 0]
    if h[at(best)] < -1e8 or h[i] < -1e8 or not clear(a, t) or not clear(b, t): continue
    m = len(used); out += [f"n{m} " + " ".join("%.3f" % v for v in (*b, *t)), f"r{m} " + " ".join("%.3f" % v for v in (*a, *(P[k] + [0, H * .55, 0])))]; used.append(P[k])
    if len(used) == cnt: break
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[3]).write_text("\n".join(out) + "\n", newline="\n"); print(lay, "places", len(used))
