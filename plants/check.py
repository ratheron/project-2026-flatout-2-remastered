"""Every rule for one finished layout, in one short report: surfaces, leaves and grass against road, water, walls and buildings, range, cells. usage: check.py area/layout work-folder(tmp/lay/..) [layout folder with the new files]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader
lay, W = sys.argv[1], Path(sys.argv[2]); N = Path(sys.argv[3]) if len(sys.argv) > 3 else None; O = Path("src/data/data/tracks") / lay; gp = lambda f, d: (N or W / d) / f; bad = []
def say(ok, *t): print(" ok " if ok else "BAD ", *t); ok or bad.append(t[0])
g = np.load(W / "ground.npz"); lo, h, oh, om, mat, names = g["lo"], g["h"], g["oh"], g["omat"], g["mat"], [str(x) for x in g["names"]]; C = .25; P = read_plants(N or W / "plants"); P0 = read_plants(O); n = len(P.rec) - len(P0.rec); X, K, Z = P.xyz(), P.kind(), P.size(); m = K >= 2; cell = lambda x, z: (np.clip(((x - lo[0]) / C).astype(int), 0, h.shape[0] - 1), np.clip(((z - lo[1]) / C).astype(int), 0, h.shape[1] - 1)); i, j = cell(X[:, 0], X[:, 2])
key = lambda p: np.sort(np.round(p.xyz()[:, 0], 2) * 7919 + np.round(p.xyz()[:, 2], 2)); o_ = np.isin(np.round(key(P0), 1), np.round(key(P), 1)).mean(); say(o_ > .999 and int((~m).sum()) == len(P0.rec), "plants of the original all there", len(P0.rec), "| new", n)
road = [k for k, q in enumerate(names) if any(w in q for w in ("road_medium", "road_tarmac", "road_x", "road_center", "road_edge", "concrete", "walkway", "bridge_wood", "bridge_rock"))]; q = np.isin(mat[i, j], road) & m; share = q.sum() / m.sum(); say(share < .004, "new plants with their middle on road material", int(q.sum()), "of", int(m.sum()))
base, top = X[:, 1], X[:, 1] + Z[:, 1]; gap = base - h[i, j]; q = m & (h[i, j] > -1e8); say(np.percentile(gap[q], 99) < .09, "lower edge above the ground, cm, 1 50 99 %", (np.percentile(gap[q], [1, 50, 99]) * 100).round(1), "over 10 cm", int((gap[q] > .10).sum()))
wat = [k for k, q in enumerate(names) if "water" == q or q.startswith("water_") or q == "alpha_water"]; q = m & np.isin(om[i, j], wat) & (oh[i, j] > base + .05); say(not q.any(), "new plants under water", int(q.sum()), "water in this layout:", [names[k] for k in wat], int(np.isin(om, wat).sum() / 16), "m2")
q = m & (oh[i, j] > h[i, j] + .25) & (oh[i, j] < h[i, j] + 40) & ~np.isin(om[i, j], wat); c = np.bincount(om[i, j][q], minlength=len(names)); say(q.sum() / m.sum() < .004, "new plants with their middle under or in an object", int(q.sum()), [(names[k], int(c[k])) for k in np.argsort(-c)[:5] if c[k]])
cor, lines = driven(O, lo, h.shape); near = lines.copy()
for _ in range(4): near[1:] |= near[:-1].copy(); near[:-1] |= near[1:].copy(); near[:, 1:] |= near[:, :-1].copy(); near[:, :-1] |= near[:, 1:].copy()
q = m & near[i, j]; say((q & (Z[:, 1] > .36)).sum() <= .001 * max(q.sum(), 1), "within 1 m of the driving line", int(q.sum()), "taller than 36 cm", int((q & (Z[:, 1] > .36)).sum()))
D = np.load(W / "bare_dist.npy") if (W / "bare_dist.npy").exists() else None
if D is not None: d = D[i, j]; print("      height by distance from the track, median (90 %):", ", ".join(f"{a}-{b} m {np.median(Z[q, 1]):.2f} ({np.percentile(Z[q, 1], 90):.2f}) n {int(q.sum())}" for a, b in ((0, .5), (.5, 1), (1, 2), (2, 4), (4, 8), (8, 20), (20, 95)) for q in [m & (d >= a) & (d < b)] if q.any()))
R = np.concatenate([c for _, _, c in ai_routes(O)])[:, [0, 2]]; _, bx = read_cells(N or W / "plants"); most, pl = 0, 0
for _, _, c in ai_routes(O):
    a = c[::2].astype(float)
    for e, f in zip(a[:-1], a[1:]):
        for t in np.linspace(0, 2 * np.pi, 9)[:8] + np.arctan2(f[2] - e[2], f[0] - e[0]): v = np.array([np.cos(t), np.sin(t)]); s = np.array([-v[1], v[0]]); b = bx[:, [0, 2]] - e[[0, 2]]; r = bx[:, [3, 5]]; z, x, rz, rx = b @ v, np.abs(b @ s), r @ np.abs(v), r @ np.abs(s); most = max(most, int(((z + rz > 0) & (z - rz < 107) & (x - rx < (z + rz) * 1.4 + 1)).sum()))
cnt = P.groups[:, 0].max(); say(most <= 1024 and cnt <= 2048, "cells in one view at most", most, "of 1024 | plants in one cell", int(cnt), "of 2048 | cells", len(bx), "| memory of the plants MB", round(len(P.rec) * 12 / 1e6, 1))
if N or (W / "trees").exists():
    f = gp("geometry/track_geom.w32", "trees"); w = w32edit.read(f); w0 = w32edit.read(O / "geometry/track_geom.w32"); er = mx = 0
    for k, s in enumerate(w.surfaces):
        if s.is_vegetation: S = w.streams[s.streams[0][0]]; er += S.kind != 3 or s.streams[0][1] // 28 + s.poly_count > S.count or s.vertex_count != 4 * s.poly_count or s.poly_count > 64; continue
        if not s.poly_count: continue
        (v, o), (b, bo) = s.streams[:2]; V, B = w.streams[v], w.streams[b]; x = B.indices()[bo // 2:bo // 2 + s.indices_used]; mx = max(mx, V.count, s.poly_count); er += V.kind != 1 or B.kind != 2 or len(x) != s.indices_used or (len(x) and x.max() >= V.count) or s.vertex_count > 65535
    def trees(w): r = _Reader(bytes(w.tail)); r.skip(4 + 36 * len(w.batches)); na = r.u32(); r.skip(4 * na); r.skip(28 * r.u32()); n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); return T, T.view("<i4"), na
    T, I, na = trees(w); T0, I0, _ = trees(w0); q = I[I[:, 25] >= 0]; e = max(k[26] + w.surfaces[k[25]].poly_count for k in q); say(er == 0 and mx <= 65535 and len(w.batches) == len(w0.batches) and e <= na and len(T) == len(T0), "track geometry MB", round(f.stat().st_size / 1e6, 1), "wrong surfaces", int(er), "largest count", mx, "leaf colours used", int(e), "of", na)
    G = []
    for flag, reach in ((0, 180), (1, 100)): t = I[(I[:, 0] == flag) & (I[:, 25] >= 0)]; Pt = t.view("<f4")[:, [16, 18]]; pc = np.array([w.surfaces[k].poly_count for k in t[:, 25]]); G.append(int(max((np.sort(pc[np.hypot(*(Pt - p).T) < reach])[::-1][:64].sum() for p in R[::3]), default=0)) if len(t) else 0)
    say(max(G) <= 4096, "leaf sprites in one draw group: trees", G[0], "bushes", G[1], "of 4096")
    if D is not None:
        def leaves(w, T, I):
            o = {}
            for k in range(len(T)):
                if I[k, 0] == 1 and I[k, 25] >= 0: s = w.surfaces[I[k, 25]]; a = s.streams[0][1] // 28; L = w.streams[s.streams[0][0]].floats()[a:a + s.poly_count]; o[k] = L[:, :3] * T[k, 20:23] @ T[k, 4:16].reshape(3, 4)[:, :3] + T[k, 16:19]
            return o
        a, b = leaves(w0, T0, I0), leaves(w, T, I); new = np.concatenate([b[k][len(a[k]):] for k in b]) if b else np.zeros((0, 3)); d = D[cell(new[:, 0], new[:, 2])] if len(new) else np.zeros(0); say(not (d < 1.5).any(), "leaves of new bushes", len(new), "nearer than 1.5 m to the road", int((d < 1.5).sum()), "nearest m", float(d.min().round(2)) if len(d) else "-")
print(lay, "ALL GOOD" if not bad else f"{len(bad)} rules broken")
