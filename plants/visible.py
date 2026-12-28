"""How many cells and plants the game has to draw along the road, looking ahead and in 8 directions (looking back, reset camera). Without the visibility set of the zones, so the real number is lower or equal.
usage: visible.py path.txt layout-folder...      (path: x y z per line; camera of the game: 109 degrees wide, plants end at 107 m; the engine crashes above 1024 cells)"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *
Q = np.array([[float(v) for v in l.split()[:3]] for l in open(sys.argv[1]) if len(l.split()) >= 3]); k = range(0, len(Q) - 6, max(1, len(Q) // 80)); L = [(Q[i], Q[i + 5] - Q[i]) for i in k]
for f in sys.argv[2:]:
    p = read_plants(f); X = p.xyz(); _, bx = read_cells(f); r = np.zeros((len(L), 8), int); c = r.copy()
    for a, (e, d0) in enumerate(L):
        for w in range(8):
            t = np.arctan2(d0[2], d0[0]) + w * np.pi / 4; d = np.array([np.cos(t), 0, np.sin(t)]); s = np.array([-d[2], 0, d[0]]); b = bx[:, :3] - e; z, x, rz, rx = b @ d, np.abs(b @ s), np.abs(bx[:, 3:]) @ np.abs(d), np.abs(bx[:, 3:]) @ np.abs(s); c[a, w] = ((z + rz > 0) & (z - rz < 107) & (x - rx < (z + rz) * 1.4 + 1)).sum()
            if w == 0 or c[a, w] == c[a].max(): v = X - e; z = v @ d; r[a, w] = ((z > 0) & (z < 107) & (np.abs(v @ s) < z * 1.4 + 1.2)).sum()
    print(Path(f).name, len(X), "plants in", len(bx), "cells | looking ahead: plants median", int(np.median(r[:, 0])), "most", r[:, 0].max(), "| cells median", int(np.median(c[:, 0])), "most", c[:, 0].max(), "| all directions: plants most", r.max(), "cells median", int(np.median(c)), "most", c.max())
