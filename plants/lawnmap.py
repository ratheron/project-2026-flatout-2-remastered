"""Map of a lawn from above for lawn.py, on a 25 cm grid: height and material of the ground, what stands or lies on it, place of the light map.
usage: lawnmap.py layout-folder(original) out.npz [preview.png picture-folder]"""
import io, sys; from pathlib import Path; from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader; from fo2.w32 import _vertex_layout
src, out = Path(sys.argv[1]), Path(sys.argv[2]); w = w32edit.read(src / "geometry/track_geom.w32"); ms = materials(w.head); G = [i for i, m in enumerate(ms) if m.ints[3] in (1, 2)]; C = .25
P, M, *_ = triangles(w, G); tm = TopMap(P, C); names = [m.name for m in ms]
placed = {b.surface for b in w.batches}                                                       # loose things have their corners around zero: they are not in the batches
P2, M2 = [], []
for si in sorted(placed):
    s = w.surfaces[si]
    if s.is_vegetation or s.material in G or not s.poly_count: continue
    vb, t = w32edit.surface_triangles(w, si)
    if len(t): q = w.streams[vb].floats()[t][:, :, :3]; P2.append(q); M2.append(np.full(len(t), s.material))
P2, M2 = np.concatenate(P2).astype(np.float64), np.concatenate(M2); lo, hi = tm.lo, tm.lo + np.array([tm.nx, tm.nz]) * C
ok = (np.abs(P2).max((1, 2)) < 1500); P2, M2 = P2[ok], M2[ok]; to = TopMap(P2, C, box=[*lo, *hi]); low = P2.copy(); low[:, :, 1] = -low[:, :, 1]; tl = TopMap(low, C, box=[*lo, *hi])      # highest and lowest thing over each place
U0, U1 = [], []                                                                              # place in the light map and in the ground picture, corner by corner in the order of P: some lawns have several pieces of the light map
for si, s in enumerate(w.surfaces):
    if s.is_vegetation or s.material not in G or not s.poly_count: continue
    vb, t = w32edit.surface_triangles(w, si)
    if not len(t): continue
    f = w.streams[vb].floats(); L = _vertex_layout(w.streams[vb].flags); U0.append(f[t][:, :, L["uv0"]:L["uv0"] + 2]); U1.append(f[t][:, :, L["uv1"]:L["uv1"] + 2])
U0, U1 = np.concatenate(U0).astype(np.float64), np.concatenate(U1).astype(np.float64); assert len(U0) == len(P); i, j = np.nonzero(tm.tri >= 0); t = tm.tri[i, j]; x = lo[0] + (i + .5) * C; z = lo[1] + (j + .5) * C
q, r, k = P[t, 0][:, [0, 2]], P[t, 1][:, [0, 2]], P[t, 2][:, [0, 2]]; den = (r[:, 1] - k[:, 1]) * (q[:, 0] - k[:, 0]) + (k[:, 0] - r[:, 0]) * (q[:, 1] - k[:, 1]); a = ((r[:, 1] - k[:, 1]) * (x - k[:, 0]) + (k[:, 0] - r[:, 0]) * (z - k[:, 1])) / den; b = ((k[:, 1] - q[:, 1]) * (x - k[:, 0]) + (q[:, 0] - k[:, 0]) * (z - k[:, 1])) / den; c = 1 - a - b
def grid(V): o = np.zeros(tm.tri.shape + (2,), np.float32); o[i, j] = V[t, 0] * a[:, None] + V[t, 1] * b[:, None] + V[t, 2] * c[:, None]; return o
luv, tuv = grid(U0), grid(U1); del i, j, t, x, z, q, r, k, den, a, b, c
mat = np.where(tm.tri >= 0, M[tm.tri], -1).astype(np.int16); omat = np.where(to.tri >= 0, M2[to.tri], -1).astype(np.int16)
np.savez(out, lo=lo, h=tm.h.astype(np.float32), mat=mat, oh=to.h.astype(np.float32), ol=np.where(tl.tri >= 0, -tl.h, 1e9).astype(np.float32), omat=omat, lmat=np.where(tl.tri >= 0, M2[tl.tri], -1).astype(np.int16), names=np.array(names), luv=luv, tuv=tuv)
print(src.parts[-3:], "grid", tm.h.shape, "ground m2", {names[i]: int((mat == i).sum() / 16) for i in G if (mat == i).any()}); near = (tl.tri >= 0) & (-tl.h < tm.h + .4) & (-tl.h > tm.h - .3) & np.isin(mat, [i for i in G if "grass" in names[i]])
print("  low things on the lawn, m2:", {names[i]: round(float((M2[tl.tri[near]] == i).sum() / 16), 1) for i in np.unique(M2[tl.tri[near]])})
if len(sys.argv) > 3:
    lm = sorted((src / "lighting").glob("lightmap1_w*.dds"))[0 if not (src / "lighting/lightmap1_w2.dds").exists() else sorted((src / "lighting").glob("lightmap1_w*.dds")).index(src / "lighting/lightmap1_w2.dds")]; b = bytearray(lm.read_bytes()); b[76] = 32; L = np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB")).astype(np.float32)
    n = 2; x = lo[0] + (np.arange(0, tm.nx, n) + .5) * C; z = lo[1] + (np.arange(0, tm.nz, n) + .5) * C; X, Z = np.meshgrid(x, z, indexing="ij"); u, v = [np.clip((luv[::n, ::n, q] * L.shape[1 - q]).astype(int), 0, L.shape[1 - q] - 1) for q in (0, 1)]; c = L[v, u]; c[mat[::n, ::n] < 0] = 30
    o = (to.h > tm.h + .02)[::n, ::n]; c = np.where(o[..., None], c * .4 + np.array([150, 40, 40]) * .6, c); g = np.isin(mat[::n, ::n], [i for i in G if "grass" in names[i]]); c = np.where((~g & (mat[::n, ::n] >= 0) & ~o)[..., None], c * .7 + np.array([40, 60, 160]) * .3, c)
    im = Image.fromarray(c.clip(0, 255).astype(np.uint8).transpose(1, 0, 2)[::-1]); from PIL import ImageDraw; d = ImageDraw.Draw(im); H = im.size[1]
    for R_, L_, C_ in ai_routes(src): d.line([(float((q[0] - lo[0]) / C / n), float(H - (q[2] - lo[1]) / C / n)) for q in C_], fill=(255, 255, 0), width=1)
    sp = src / "data/startpoints.bed"; im.save(sys.argv[3])
