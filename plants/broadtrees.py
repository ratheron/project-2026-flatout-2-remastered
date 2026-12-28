"""Fuller broadleaf trees and bushes for fields, racing and desert, only with the pictures that are there. Trees: small boughs (stem at the trunk, each as two crossed
cards) all around the crown, and up to 60 leaf sprites instead of 22-44 (three shared variants per model). Bushes: turned copies of their own cards and twice the sprites. Everything old stays, so nothing gets thinner.
New boughs are the bough pictures of the tree itself, a third to half as large, so every one keeps its natural outline. Branch cards change to shader 30 (leaf.hlsl), which fades out a card that is seen
edge on; the pictures of these layouts carry a mark for it, everything else about their look stays that of the game.
usage: broadtrees.py in-layout-folder ground.npz out-layout-folder "road names" boughs|bare [amount]      env BUSH = "sprites,copies,inside": how many times the leaf sprites of a bush, how many turned copies at most, how bright its inside is"""
import os, sys; from pathlib import Path; from PIL import Image; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader
lay, g, out, MUCH = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[6]) if len(sys.argv) > 6 else 1.0; BSP, BCO, BIN = [float(v) for v in os.environ.get("BUSH", "2.4,3,1").split(",")]; rng = np.random.default_rng(11); C = .25; LIM = 60
w = w32edit.read(lay / "geometry/track_geom.w32"); vc = np.fromfile(lay / "lighting/vertexcolors_w2.w32", "<u4"); tail = bytes(w.tail); r = _Reader(tail); r.skip(4 + 36 * len(w.batches)); p_list = r.p; na = r.u32(); leafcol = np.frombuffer(r.bytes(4 * na), "<u4").copy(); p_lod = r.p; r.skip(28 * r.u32()); p_tree = r.p; n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29).copy(); I = T.view("<i4"); p_end = r.p
lo, h, mat, names = g["lo"], g["h"], g["mat"], [str(x) for x in g["names"]]; cor, _ = driven(lay, lo, h.shape); wide = cor | np.isin(mat, [names.index(x) for x in sys.argv[4].split(",") if x in names])
for s in (1, 2, 1): wide[s:] |= wide[:-s].copy(); wide[:-s] |= wide[s:].copy(); wide[:, s:] |= wide[:, :-s].copy(); wide[:, :-s] |= wide[:, s:].copy()
cell = lambda x, z: (np.clip(((np.asarray(x) - lo[0]) / C).astype(int), 0, h.shape[0] - 1), np.clip(((np.asarray(z) - lo[1]) / C).astype(int), 0, h.shape[1] - 1))
way = np.concatenate([np.concatenate([c[:-1] + (c[1:] - c[:-1]) * t for t in np.linspace(0, 1, 4, endpoint=False)]) for _, _, c in ai_routes(lay)])[:, [0, 2]]; dist = np.array([np.hypot(way[:, 0] - t[16], way[:, 1] - t[18]).min() for t in T])
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def free(W):                                                           # nothing low above driven ground, nothing in the ground
    i = cell(W[:, :, 0], W[:, :, 2]); gy = h[i].max(1); return ~(wide[i].any(1) & (W[:, :, 1].min(1) < gy + 5)) & (W[:, :, 1].max(1) > gy + .1)
BARE = sys.argv[5] == "bare"                                          # the desert: palms and bare trees keep their crowns as they are
# ---- shared sprite models: the old ones, more between them
VAR, add_s, fat = 3, [], {}; veg = len(w.streams); at = 0
for m in np.unique(I[I[:, 25] >= 0, 25]):
    s = w.surfaces[m]; o = s.streams[0][1] // 28; L = w.streams[s.streams[0][0]].floats()[o:o + s.poly_count].copy(); tree = I[I[:, 25] == m, 0][0] == 0; k = min(LIM, int(round(len(L) * ((1 if BARE else 2.2) if tree else BSP) * MUCH))) - len(L)
    for v in range(VAR):
        j = np.concatenate([rng.permutation(len(L)) for _ in range(k // len(L) + 1)])[:k]; q = L[j].copy(); c = L[:, :3].mean(0); a = rng.uniform(.35, .95, k) * rng.choice([-1, 1], k); d = L[j, :3] - [c[0], 0, c[2]]; f = rng.uniform(.70, 1.04, k); q[:, 0] = c[0] + (d[:, 0] * np.cos(a) - d[:, 2] * np.sin(a)) * f; q[:, 2] = c[2] + (d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)) * f
        q[:, 1] = np.clip(d[:, 1] + rng.normal(0, .10 * np.ptp(L[:, 1]) + .05, k), L[:, 1].min(), L[:, 1].max() + .02 * np.ptp(L[:, 1])); q[:, 3:5] *= (rng.uniform(.92, 1.08, k) if tree else rng.uniform(.78, 1.02, k))[:, None]; near_ = ((q[:, None, :3] - L[None, :, :3]) ** 2).sum(2).argmin(1); q = np.concatenate([L, q]); w.surfaces.append(type(s)(s.is_vegetation, s.material, 4 * len(q), s.flags, len(q), s.poly_mode, s.indices_used, streams=[(veg, at)])); at += len(q) * 28; add_s.append(q); fat[int(m), v] = (len(w.surfaces) - 1, np.r_[np.arange(len(L)), near_ if tree else j])
w.streams.append(w32edit.Stream(3, 0, sum(map(len, add_s)), 28, 0, np.concatenate(add_s).astype("<f4").tobytes()))
def lit(W, uv, f, V):                                                  # cards that are free, with the light of the old cards around them
    e = free(W); W, uv = W[e], uv[e]; m = W.shape[1]; q = np.zeros((len(W) * m, 6), "<f4"); q[:, :3] = W.reshape(-1, 3); q[:, 4:6] = uv.reshape(-1, 2)
    own = f[:, 3].copy().view("<u4"); own = np.where(own >> 24 == 255, own, vc[np.minimum(own & 0xffffff, len(vc) - 1)]); dd = ((q[:, None, :3] - V[None]) ** 2).sum(2); i = np.argsort(dd, 1)[:, :3]; wt = 1 / (np.take_along_axis(dd, i, 1) + .3); wt /= wt.sum(1, keepdims=True); rgb = np.stack([own >> 16 & 255, own >> 8 & 255, own & 255], 1).astype(float); c_ = (rgb[i] * wt[..., None]).sum(1).clip(1, 254).astype("<u4"); q[:, 3] = (0xff000000 | c_[:, 0] << 16 | c_[:, 1] << 8 | c_[:, 2]).astype("<u4").view("<f4"); return q, len(W)
def parts(t):                                                          # pieces of the mesh that hang together
    p = list(range(t.max() + 1))
    def root(a):
        while p[a] != a: a = p[a]
        return a
    for a, b, c in t.tolist(): p[root(b)] = root(a); p[root(c)] = root(a)
    q = np.array([root(a) for a in t[:, 0]]); return [t[q == u] for u in np.unique(q)]
pk = w32edit.StreamPacker(w); extra, stat = {}, dict(trees=0, bushes=0, boughs=0, copies=0)
for k in range(n):
    si, m = I[k, 24], I[k, 25]
    if m >= 0: extra[k] = (int(m), int(rng.integers(VAR)))
    if si < 0: continue
    vb, t = w32edit.surface_triangles(w, si); st = w.streams[vb]; u, inv = np.unique(t, return_inverse=True); f = st.floats()[u].copy(); t = inv.reshape(-1, 3); V = f[:, :3].astype(float); P0 = T[k, 16:19].astype(float); nv, nt = [f], [t]; d = dist[k]
    if I[k, 0] == 1 or m < 0:                                          # bush: its own cards again, turned and a little smaller
        for a, sz in ((1.05, .93), (2.10, .86), (.52, .78))[:min(int(BCO), 3 if d < 45 else 2 if d < 90 else 1)]:
            a += rng.normal(0, .15); q = f.copy(); D = (V - P0) * [sz, sz * rng.uniform(.95, 1.12), sz]; q[:, 0] = P0[0] + D[:, 0] * np.cos(a) - D[:, 2] * np.sin(a); q[:, 1] = P0[1] + D[:, 1]; q[:, 2] = P0[2] + D[:, 0] * np.sin(a) + D[:, 2] * np.cos(a)
            i = cell(q[:, 0], q[:, 2])
            if (wide[i] & ~wide[cell(V[:, 0], V[:, 2])].all()).any() and not wide[cell(V[:, 0], V[:, 2])].any(): continue
            nt.append(t + sum(map(len, nv))); nv.append(q); stat["copies"] += 1
        if BIN < 1:                                                    # darker inside: every triangle becomes four, the corners near the middle of the bush lose light
            v_, t_ = np.concatenate(nv), np.concatenate(nt); own = v_[:, 3].copy().view("<u4"); own = np.where(own >> 24 == 255, own, vc[np.minimum(own & 0xffffff, len(vc) - 1)]); ch = np.stack([own >> 16 & 255, own >> 8 & 255, own & 255], 1).astype(float); tri = v_[t_]; cc = ch[t_]; mid_ = lambda x: np.stack([(x[:, 0] + x[:, 1]) / 2, (x[:, 1] + x[:, 2]) / 2, (x[:, 2] + x[:, 0]) / 2], 1)
            q = np.concatenate([tri, mid_(tri)], 1).reshape(-1, v_.shape[1]); cc = np.concatenate([cc, mid_(cc)], 1).reshape(-1, 3); e = q[:, :3] - P0; R_ = max(np.hypot(e[:, 0], e[:, 2]).max(), .1); H_ = max(e[:, 1].max(), .1); f_ = np.clip(np.hypot(np.hypot(e[:, 0], e[:, 2]) / R_, np.maximum(e[:, 1], 0) / H_ * .7) / .7, 0, 1); f_ = BIN + (1 - BIN) * f_ * f_ * (3 - 2 * f_); c_ = (cc * f_[:, None]).clip(1, 254).astype("<u4"); q[:, 3] = (0xff000000 | c_[:, 0] << 16 | c_[:, 1] << 8 | c_[:, 2]).astype("<u4").view("<f4")
            nv = [q.astype("<f4")]; nt = [(np.arange(len(t_))[:, None, None] * 6 + np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])).reshape(-1, 3)]
        stat["bushes"] += 1
    else:
        s = w.surfaces[m]; o = s.streams[0][1] // 28; L = w.streams[s.streams[0][0]].floats()[o:o + s.poly_count]; B = L[:, :3] * T[k, 20:23] @ T[k, 4:16].reshape(3, 4)[:, :3] + P0; hw = L[:, 3] * T[k, 20]
        tv, tt = w32edit.surface_triangles(w, I[k, 23]); tr = w.streams[tv].floats()[np.unique(tt), :3].astype(float); tr = tr[tr[:, 1] < B[:, 1].max()]; b = np.round(tr[:, 1] / 1.0); Y = np.unique(b); mid = np.stack([tr[b == q].mean(0) for q in Y]); axis = lambda y: (np.interp(y, mid[:, 1], mid[:, 0]) * .5 + B[:, 0].mean() * .5, np.interp(y, mid[:, 1], mid[:, 2]) * .5 + B[:, 2].mean() * .5)
        pic = []
        for p in parts(t):                                             # bough pictures: upright pieces with some area, stem at the lower edge
            q = f[np.unique(p)]; a, b = q[:, 4:6].min(0), q[:, 4:6].max(0); e = b - a
            if e[0] > .08 and e[1] > .16 and e[1] > .7 * e[0]: pic.append((*a, *b))
        if pic and not BARE:                                              # the bough pictures of the tree as a whole, small: whole crowns have a natural outline of their own
            pic = np.array(pic); nb = int((46 if d < 45 else 26 if d < 100 else 12) * MUCH); lo_, hi_ = B[:, 1].min() - .3 * hw.mean(), B[:, 1].max() + .3 * hw.mean(); X, Z = axis(B[:, 1]); rad = np.hypot(B[:, 0] - X, B[:, 2] - Z) + .45 * hw; y = lo_ + (hi_ - lo_) * (np.arange(nb) + rng.random(nb)) / nb; rel = (y - lo_) / (hi_ - lo_)
            R = np.array([np.percentile(rad[np.argsort(np.abs(B[:, 1] - v))[:10]], 80) for v in y]) * rng.uniform(.82, 1.08, nb); th = np.arange(nb) * 2.39996 + rng.uniform(0, 6.3) + rng.normal(0, .3, nb); ln = np.clip(R * .80, 1.6, 6.0) * rng.uniform(.85, 1.15, nb); pit = np.clip(-.10 + 1.15 * rel ** 1.5 + rng.normal(0, .16, nb), -.35, 1.35); ax = np.stack([np.cos(th) * np.cos(pit), np.sin(pit), np.sin(th) * np.cos(pit)], 1)
            X, Z = axis(y); stem = np.stack([X, y, Z], 1) + ax * np.clip(R - ln * np.cos(pit), .1, 9)[:, None]; stem[:, 1] = np.minimum(stem[:, 1], hi_ + .15 * ln - ax[:, 1] * ln); side = unit(np.stack([-ax[:, 2], 0 * y, ax[:, 0]], 1)); up = np.cross(side, ax); up = np.where(up[:, 1:2] < 0, -up, up); c = pic[rng.integers(0, len(pic), nb)]; hf = (ln * np.clip((c[:, 2] - c[:, 0]) / (c[:, 3] - c[:, 1]), .45, 1.1) * .5)[:, None]; W, uv = [], []
            for o_ in ((.25, 1.40) if d < 100 else (.8,)):
                ro = o_ + rng.normal(0, .18, nb); bb = (side * np.cos(ro)[:, None] + up * np.sin(ro)[:, None]) * hf * rng.choice([-1, 1], nb)[:, None]; e = ax * ln[:, None]; W.append(np.stack([stem - bb, stem + bb, stem + e - bb, stem + e + bb], 1)); uv.append(np.stack([c[:, [0, 3]], c[:, [2, 3]], c[:, [0, 1]], c[:, [2, 1]]], 1))
            q, i = lit(np.concatenate(W), np.concatenate(uv), f, V); nt.append((np.arange(i)[:, None, None] * 4 + np.array([[0, 1, 2], [2, 1, 3]])).reshape(-1, 3) + len(f)); nv.append(q); stat["boughs"] += i
        else: stat["no picture"] = stat.get("no picture", 0) + 1
        stat["trees"] += 1
    nv, nt = np.concatenate(nv), np.concatenate(nt); assert len(nv) < 31000
    pk.add(si, st.flags, st.stride, nv, nt)
pk.close(); cols, at_ = [leafcol], na
for k, (m, v) in extra.items(): a, sel = fat[m, v]; cols.append(leafcol[I[k, 26] + sel]); I[k, 25] = a; I[k, 26] = at_; at_ += len(sel)
used = {}                                                             # old crowns that no surface uses any more go out of the file
for i, s in enumerate(w.surfaces):
    if len(s.streams) == 2 and not s.is_vegetation and s.poly_count: used.setdefault(s.streams[0][0], []).append(i)
p2 = w32edit.StreamPacker(w)
for vb, L_ in used.items():
    st = w.streams[vb]; T_ = [w32edit.surface_triangles(w, i)[1] for i in L_]
    if len(np.unique(np.concatenate(T_))) < .85 * st.count:
        f = np.frombuffer(st.data, np.uint8).reshape(st.count, st.stride)
        for i, t in zip(L_, T_): u, inv = np.unique(t, return_inverse=True); p2.add(i, st.flags, st.stride, np.frombuffer(f[u].tobytes(), "<f4").reshape(len(u), -1), inv.reshape(-1, 3))
p2.close(); kept = sorted({q[0] for s in w.surfaces for q in s.streams}); new = {a: b for b, a in enumerate(kept)}; w.streams = [w.streams[q] for q in kept]
for s in w.surfaces: s.streams = [(new[q[0]], q[1]) for q in s.streams]
w.tail = bytearray(tail[:p_list] + np.uint32(at_).tobytes() + np.concatenate(cols).astype("<u4").tobytes() + tail[p_lod:p_tree + 4] + T.tobytes() + tail[p_end:])
(out / "geometry").mkdir(parents=True, exist_ok=True); w32edit.write(w, out / "geometry/track_geom.w32"); d_ = bytearray((out / "geometry/track_geom.w32").read_bytes())
for m in materials(bytes(d_)):
    if m.ints[3] == 20: p_ = m.offset + 4 + len(m.name.encode("latin1")) + 1 + 12; assert d_[p_] == 20; d_[p_] = 30
(out / "geometry/track_geom.w32").write_bytes(d_); print(stat, "leaf sprites", na, "->", at_, "file MB", round((lay / "geometry/track_geom.w32").stat().st_size / 1e6, 1), "->", round((out / "geometry/track_geom.w32").stat().st_size / 1e6, 1))
