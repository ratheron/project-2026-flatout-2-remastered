"""One layout as a plain scene file for view.cpp (draws the track outside the game as the game does). usage: scene.py layout-folder out.bin"""
import sys, struct; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader; from fo2.w32 import _vertex_layout
lay, out = Path(sys.argv[1]), sys.argv[2]; w = w32edit.read(lay / "geometry/track_geom.w32"); ms = materials(w.head); vc = np.fromfile(lay / "lighting/vertexcolors_w2.w32", "<u4")
r = _Reader(bytes(w.tail)); r.skip(4 + 36 * len(w.batches)); r.skip(4 * r.u32()); r.skip(28 * r.u32()); n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); I = T.view("<i4")
use = {b.surface for b in w.batches} | {int(I[k, f]) for k in range(n) for f in (23, 24) if I[k, f] >= 0}; g = {}; dec = {}
def verts(vb):
    if vb not in dec:
        s = w.streams[vb]; f = s.floats(); L = _vertex_layout(s.flags); o = np.zeros((s.count, 11), "<f4"); o[:, :3] = f[:, :3]
        if "normal" in L: o[:, 3:6] = f[:, L["normal"]:L["normal"] + 3]
        d = np.full(s.count, 0xff808080, "<u4")
        if "color" in L: d = np.ascontiguousarray(f[:, L["color"]]).view("<u4"); d = np.where(d >> 24 == 255, d, vc[np.minimum(d & 0xffffff, len(vc) - 1)] | 0xff000000).astype("<u4")
        o[:, 6] = d.view("<f4")
        if "uv0" in L: o[:, 7:9] = f[:, L["uv0"]:L["uv0"] + 2]
        if "uv1" in L: o[:, 9:11] = f[:, L["uv1"]:L["uv1"] + 2]
        dec[vb] = o
    return dec[vb]
for si in sorted(use):
    s = w.surfaces[si]
    if s.is_vegetation or not s.poly_count or len(s.streams) != 2: continue
    vb, t = w32edit.surface_triangles(w, si)
    if len(t): g.setdefault(s.material, []).append((vb, t))
f = open(out, "wb"); f.write(struct.pack("<I", len(g))); tot = 0
for m, parts in sorted(g.items()):
    V, X, at = [], [], 0
    for vb in sorted({p[0] for p in parts}):
        t = np.concatenate([p[1] for p in parts if p[0] == vb]); u, inv = np.unique(t, return_inverse=True); V.append(verts(vb)[u]); X.append(inv.reshape(-1, 3) + at); at += len(u)
    V, X = np.concatenate(V), np.concatenate(X).astype("<u4"); a = ms[m]; tx = [x.encode()[:63] for x in (a.textures + ["", ""])[:2]]; f.write(struct.pack("<64s64s64siiii", a.name.encode()[:63], tx[0], tx[1], a.ints[3], a.ints[0], len(V), len(X))); f.write(V.tobytes()); f.write(X.tobytes()); tot += len(X)
print(len(g), "materials", tot, "triangles", Path(out).stat().st_size, "bytes")
