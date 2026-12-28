"""Writes the triangles of a car for the viewer. usage: car_mesh.py body.bgm shared-folder tire-number out.bin
groups: kind, picture name, vertices (position, normal, colour, uv: 36 bytes, the same as the game's body vertices)"""
import re, struct, sys; from pathlib import Path; import numpy as np
from fo2.bgm import layout, read_bgm, surface_mesh
KIND = {5: 0, 8: 1, 11: 1, 12: 1, 7: 1, 6: 2, 10: 3}
def rd(d, o): e = d.index(b"\0", o); return d[o:e].decode("latin1"), e + 1
def geo(b, si):
    v, tr = surface_mesh(b, si); l = layout(b, si); return v[:, :3], v[:, l["normal"]:l["normal"] + 3], v[:, l["uv0"]:l["uv0"] + 2], tr
b = read_bgm(sys.argv[1]); t = b.tail; M = []; J = {}; o = 4
for _ in range(struct.unpack_from("<I", t, 0)[0]): o += 8; _, o = rd(t, o); o += 28; k = struct.unpack_from("<I", t, o)[0]; o += 4 + 4 * k
k = struct.unpack_from("<I", t, o)[0]; o += 4
for _ in range(k):
    o += 4; n, o = rd(t, o); _, o = rd(t, o); fl, g = struct.unpack_from("<Ii", t, o); o += 8; m = np.frombuffer(t, "<f4", 16, o).reshape(4, 4); o += 64; c = struct.unpack_from("<I", t, o)[0]; o += 4; ids = struct.unpack_from(f"<{c}i", t, o); o += 4 * c; M.append((n, m, ids))
k = struct.unpack_from("<I", t, o)[0]; o += 4
for _ in range(k): o += 4; n, o = rd(t, o); _, o = rd(t, o); o += 4; J[n] = np.frombuffer(t, "<f4", 16, o).reshape(4, 4); o += 64
out = []; seen = {}
def add(kind, tex, p, n, uv, tr, name):
    v = np.zeros((tr.size, 9), "<f4"); q = tr.ravel(); v[:, :3] = p[q]; v[:, 3:6] = n[q]; v[:, 7:9] = uv[q]; out.append((kind, tex, v)); seen.setdefault((kind, tex), []).append((name, len(tr)))
for name, m, ids in M:
    for si in b.model_surfaces[ids[0]]:
        mt = b.materials[b.surfaces[si].material]
        if mt.shader not in KIND: print("left out", name, mt.shader, mt.textures); continue
        p, n, uv, tr = geo(b, si); add(KIND[mt.shader], Path(mt.textures[0]).stem.lower(), p @ m[:3, :3] + m[3, :3], n @ m[:3, :3], uv, tr, name)
q = read_bgm(Path(sys.argv[2]) / f"tire_{sys.argv[3]}.bgm")
for i, nm in enumerate(q.model_names):
    if "shadow" in nm: continue
    j = J["placeholder_" + nm]
    for si in q.model_surfaces[i]:
        p, n, uv, tr = geo(q, si); add(4, Path(q.materials[q.surfaces[si].material].textures[0]).stem.lower(), p + j[3, :3], n, uv, tr, nm)
with open(sys.argv[4], "wb") as f:
    f.write(struct.pack("<I", len(out)))
    for kind, tex, v in out: f.write(struct.pack("<i64sI", kind, tex.encode(), len(v))); f.write(v.tobytes())
for k, v in seen.items(): print(k, len(v), "parts", sum(x[1] for x in v), "triangles")
B = np.concatenate([v for k, _, v in out if k == 0]); print("size", B[:, :3].min(0), B[:, :3].max(0), "uv", B[:, 7:].min(0), B[:, 7:].max(0), "normal length", np.linalg.norm(B[:, 3:6], axis=1).min())
