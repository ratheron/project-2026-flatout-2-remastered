"""Visibility boxes for changed trees: the game draws a tree only if its box in track_bvh.gen is in view, so the box of every tree (with the young ones that belong to it) grows to what is really there, and the boxes above it with it.
File: magic, 1, number of records, records (centre[3], half size[3], id for the visibility table, running number), number of nodes, nodes (box, byte offset, count): count 0 = two nodes at the offset and 32 further, else that many records there.
Field 3 of a tree record is its box (read in FlatOut2.exe, 0x598faf). Boxes only ever grow. usage: boxes.py original-layout new-layout [out-layout]; without the third only a report"""
import struct, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader
b = bytearray((Path(sys.argv[1]) / "geometry/track_bvh.gen").read_bytes()); n, = struct.unpack_from("<I", b, 8); m, = struct.unpack_from("<I", b, 12 + 32 * n); L = np.frombuffer(b, "<f4", 8 * n, 12).reshape(n, 8); N = np.frombuffer(b, "<f4", 8 * m, 16 + 32 * n).reshape(m, 8); NI = N.view("<i4"); assert len(b) == 16 + 32 * (n + m)
w = w32edit.read(Path(sys.argv[2]) / "geometry/track_geom.w32"); r = _Reader(bytes(w.tail)); r.skip(4 + 36 * len(w.batches)); r.skip(4 * r.u32()); r.skip(28 * r.u32()); k_ = r.u32(); T = np.frombuffer(r.bytes(116 * k_), "<f4").reshape(k_, 29); I = T.view("<i4"); grown, extra = 0, []; before = L.copy(), N.copy()
def grow(a, lo, hi): l, h = np.minimum(a[:3] - a[3:6], lo), np.maximum(a[:3] + a[3:6], hi); a[:3], a[3:6] = (l + h) / 2, (h - l) / 2 * 1.00001
for k in range(k_):
    P = []
    for f in (23, 24):
        if I[k, f] >= 0: vb, t = w32edit.surface_triangles(w, I[k, f]); P.append(w.streams[vb].floats()[np.unique(t), :3])
    if I[k, 25] >= 0:
        s = w.surfaces[I[k, 25]]; o = s.streams[0][1] // 28; S = w.streams[s.streams[0][0]].floats()[o:o + s.poly_count]; X = S[:, :3] * T[k, 20:23] @ T[k, 4:16].reshape(3, 4)[:, :3] + T[k, 16:19]; h = np.stack([S[:, 3] * T[k, 20], S[:, 4] * T[k, 21], S[:, 3] * T[k, 20]], 1); P += [X - h, X + h]
    P = np.concatenate(P); a = L[I[k, 3]]; lo, hi = P.min(0), P.max(0); d = max((a[:3] - a[3:6] - lo).max(), (hi - a[:3] - a[3:6]).max()); extra.append(d)
    if d > .02: grow(a, lo, hi); grown += 1
def up(i):                                              # from the leaves to the root
    o, c = NI[i, 6] // 32, NI[i, 7]
    if c == 0: up(o); up(o + 1)
    q = L[o:o + c] if c else N[o:o + 2]; l, h = (q[:, :3] - q[:, 3:6]).min(0), (q[:, :3] + q[:, 3:6]).max(0); a = N[i]
    if (l < a[:3] - a[3:6] - .02).any() or (h > a[:3] + a[3:6] + .02).any(): grow(a, l, h)
up(0); e = np.array(extra); print("trees", k_, "boxes grown", grown, "by metres: median", round(float(np.median(e)), 2), "90 %", round(float(np.percentile(e, 90)), 2), "most", round(float(e.max()), 2), "| boxes above grown", int((np.abs(before[1] - N)[:, :6].max(1) > 1e-3).sum()), "of", m)
if len(sys.argv) > 3: p = Path(sys.argv[3]) / "geometry/track_bvh.gen"; p.write_bytes(bytes(b)); print(p, len(b))
