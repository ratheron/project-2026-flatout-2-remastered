"""Two camera places on the road per layout, at driver's height and looking along the driving line: to see that nothing stands on the road or in front of it. usage: roadviews.py area/layout ground.npz out/spots.txt [parts of the lap ...]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *
lay, g, out, at = sys.argv[1], np.load(sys.argv[2]), Path(sys.argv[3]), [float(v) for v in sys.argv[4:]] or [.22, .58]; lo, h = g["lo"], g["h"]; oh = g["oh"]
c = max(ai_routes(Path("src/data/data/tracks") / lay), key=lambda r: len(r[2]))[2].astype(float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(c[:, [0, 2]], axis=0).T))]; p = lambda d: np.array([np.interp(d % s[-1], s, c[:, k]) for k in range(3)])
cell = lambda q: (int(np.clip((q[0] - lo[0]) / .25, 0, h.shape[0] - 1)), int(np.clip((q[2] - lo[1]) / .25, 0, h.shape[1] - 1)))
def ground(q): v = h[cell(q)]; return v if abs(v - q[1]) < 6 else q[1]
def score(d):                                                          # straight on, free overhead
    a, b, e = p(d), p(d + 12), p(d + 40); u, v = b - a, e - b; turn = abs(np.arctan2(u[0] * v[2] - u[2] * v[0], u[0] * v[0] + u[2] * v[2])); roof = sum(ground(a) + .8 < oh[cell(p(d + k))] < ground(a) + 9 for k in range(0, 12, 3)); return turn + roof * 2
out.parent.mkdir(parents=True, exist_ok=True); L = []
for n, f in enumerate(at):
    d = min((f * s[-1] + k for k in range(-60, 61, 6)), key=score); a, b = p(d), p(d + 26); ya, yb = ground(a), ground(b); L.append(f"v{n} {a[0]:.3f} {ya + 1.9:.3f} {a[2]:.3f} {b[0]:.3f} {yb + 1.3:.3f} {b[2]:.3f}")
out.write_text("\n".join(L) + "\n"); print(lay, *L, sep="\n  ")
