"""Where the ground is painted as grass, on the 0.25 m grid of the ground map: the ground pictures are looked up with the ground's own texture coordinates.
Grass = strokes with a common direction; gravel and earth have none. Env KINDS = material:kind,... (1 open ground, 2 road side with gravel on its right half, 3 overgrown road). usage: grassmap.py layout-folder(geometry) ground.npz texture-folder out.npz [preview.png]"""
import io, os, sys; from pathlib import Path; from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from fo2.w32 import _vertex_layout
lay, gnd, tex, out = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]; names = [str(x) for x in gnd["names"]]; lo, mat = gnd["lo"], gnd["mat"]; C = .25
def pic(n): p = tex / f"{n}.dds"; q = Path(tex.as_posix().replace("src/world/", "src/data/")) / f"{n}.dds"; return p if p.exists() else q      # a picture the World package leaves as it is comes from the game
def wrap(a, s): f = np.exp(-2 * (np.pi * s) ** 2 * np.add.outer(np.fft.fftfreq(a.shape[0]) ** 2, np.fft.rfftfreq(a.shape[1]) ** 2)); return np.fft.irfft2(np.fft.rfft2(a) * f, a.shape).astype(np.float32)
def strokes(name):
    g = np.asarray(Image.open(pic(name)).convert("L").resize((1024, 1024), Image.BOX)).astype(np.float32); g = g - wrap(g, 6); gx = (np.roll(g, -1, 1) - np.roll(g, 1, 1)) / 2; gy = (np.roll(g, -1, 0) - np.roll(g, 1, 0)) / 2
    a, b, c = wrap(gx * gx, 9), wrap(gy * gy, 9), wrap(gx * gy, 9); return np.hypot(a - b, 2 * c) / (a + b + 1e-3)       # 0 no direction .. 1 one direction
KIND = {n: int(k) for n, k in (q.split(":") for q in os.environ.get("KINDS", "dm_terrain_forest:1,sdm_side_forest:2,dm_overgrown_road:3").split(",")) if n in names}; FILE = {m.name: m.textures[1].rsplit(".", 1)[0].lower() for m in materials(w32edit.read(lay / "geometry/track_geom.w32").head) if m.name in KIND}
W = {n: strokes(FILE[n]) for n in KIND}
PIC = {}
for n in W: q = np.asarray(Image.open(pic(FILE[n])).convert("RGB").resize((1024, 1024), Image.BOX)).astype(np.float32); PIC[n] = np.dstack([wrap(q[..., c], 5) for c in range(3)]).clip(0, 255).astype(np.uint8)      # colour of the ground picture, a hand wide
if len(sys.argv) > 5: Image.fromarray((np.concatenate([W[n] for n in W], 1).clip(0, 1) * 255).astype(np.uint8)).resize((1800, 900)).save(sys.argv[5])
w = w32edit.read(lay / "geometry/track_geom.w32"); ms = materials(w.head); G = {i: m.name for i, m in enumerate(ms) if m.name in W}; P, U, M = [], [], []
for si, s in enumerate(w.surfaces):
    if s.is_vegetation or s.material not in G or not s.poly_count: continue
    vb, t = w32edit.surface_triangles(w, si)
    if not len(t): continue
    f = w.streams[vb].floats(); L = _vertex_layout(w.streams[vb].flags); P.append(f[t][:, :, :3]); U.append(f[t][:, :, L["uv1"]:L["uv1"] + 2]); M.append(np.full(len(t), s.material))
P, U, M = np.concatenate(P).astype(np.float64), np.concatenate(U).astype(np.float64), np.concatenate(M); print(len(P), "ground triangles")
hi = lo + np.array(mat.shape) * C; tm = TopMap(P, C, box=[*lo, *hi]); T = tm.tri; ok = (T >= 0) & np.isin(mat, [names.index(n) for n in W]); i, j = np.nonzero(ok); t = T[i, j]; x = lo[0] + (i + .5) * C; z = lo[1] + (j + .5) * C
A, B, K = P[t, 0][:, [0, 2]], P[t, 1][:, [0, 2]], P[t, 2][:, [0, 2]]; den = (B[:, 1] - K[:, 1]) * (A[:, 0] - K[:, 0]) + (K[:, 0] - B[:, 0]) * (A[:, 1] - K[:, 1]); a = ((B[:, 1] - K[:, 1]) * (x - K[:, 0]) + (K[:, 0] - B[:, 0]) * (z - K[:, 1])) / den; b = ((K[:, 1] - A[:, 1]) * (x - K[:, 0]) + (A[:, 0] - K[:, 0]) * (z - K[:, 1])) / den
uv = U[t, 0] * a[:, None] + U[t, 1] * b[:, None] + U[t, 2] * (1 - a - b)[:, None]; g = np.zeros(mat.shape, np.float32); su = np.zeros(mat.shape, np.float32); rgb = np.zeros(mat.shape + (3,), np.uint8); name = np.array([list(W).index(G[m]) for m in M[t]])
for k, n in enumerate(W): q = name == k; u = (uv[q] % 1 * 1024).astype(int) % 1024; g[i[q], j[q]] = W[n][u[:, 1], u[:, 0]]; rgb[i[q], j[q]] = PIC[n][u[:, 1], u[:, 0]]; su[i[q], j[q]] = uv[q][:, 0] % 1
E = np.linalg.norm(P[:, 1] - P[:, 0], axis=1); print("metres per picture:", {G[m]: float(np.median((E / np.linalg.norm(U[:, 1] - U[:, 0], axis=1))[M == m]).round(1)) for m in G})
np.savez(out, strokes=g, u=su, rgb=rgb, kind=np.select([mat == names.index(n) for n in KIND], list(KIND.values()), 0).astype(np.int8)); print("saved", out, "u of the side picture: 5,50,95 %", *[(n, np.percentile(su[mat == names.index(n)], [5, 50, 95]).round(2)) for n in KIND if KIND[n] == 2])
