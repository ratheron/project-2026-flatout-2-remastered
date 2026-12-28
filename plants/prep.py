"""Inputs of one layout for lawn_w.py and bigtrees.py: ground map from above, tree places, base folder with our shader numbers, camera path, place of the light map.
usage: prep.py area/layout (e.g. forest/forest1/b) work-folder height-maps(comma list)"""
import shutil, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader; import bump_materials
lay, W, have = sys.argv[1], Path(sys.argv[2]), set(sys.argv[3].split(",")); R = Path("src"); O, D = R / "data/data/tracks" / lay, R / "world/data/tracks" / lay; W.mkdir(parents=True, exist_ok=True)
for q in ("geometry", "lighting", "data"): (W / "base" / q).mkdir(parents=True, exist_ok=True)
for f in (O / "data").iterdir(): shutil.copy(f, W / "base/data")
d, done = bump_materials.patch((D / "geometry/track_geom.w32").read_bytes(), have); (W / "base/geometry/track_geom.w32").write_bytes(d); shutil.copy(D / "lighting/vertexcolors_w2.w32", W / "base/lighting"); print("materials switched", len(done), [f"{n} {a}>{b}" for n, a, b in done if a not in (19, 20, 21)])
w = w32edit.read(O / "geometry/track_geom.w32"); ms = materials(w.head); G = [i for i, m in enumerate(ms) if m.ints[3] in (1, 2)]
P, M, *_ = triangles(w, G); tm = TopMap(P); H = [i for i, m in enumerate(ms) if m.ints[3] not in (1, 2, 19, 20, 21) and m.name not in ("alpha_forestwall", "alpha_traffic_line", "powerline_wire")]
P2, M2, *_ = triangles(w, H); keep = np.abs(P2).max((1, 2)) < 1500; P2, M2 = P2[keep], M2[keep]; to = TopMap(P2, tm.cell, box=[*tm.lo, *(tm.lo + np.array([tm.nx, tm.nz]) * tm.cell)])
np.savez(W / "ground.npz", lo=tm.lo, h=tm.h.astype(np.float32), mat=np.where(tm.tri >= 0, M[tm.tri], -1).astype(np.int16), oh=to.h.astype(np.float32), omat=np.where(to.tri >= 0, M2[to.tri], -1).astype(np.int16), names=np.array([m.name for m in ms]))
mat = np.where(tm.tri >= 0, M[tm.tri], -1); print("ground", tm.h.shape, {ms[i].name: int((mat == i).sum() / 16) for i in G if (mat == i).any()}, "m2")
r = _Reader(bytes(w32edit.read(W / "base/geometry/track_geom.w32").tail)); r.skip(4 + 36 * len(w.batches)); r.skip(4 * r.u32()); r.skip(28 * r.u32()); n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); I = T.view("<i4"); np.save(W / "trees.npy", T[I[:, 0] == 0][:, [16, 18]])
print("trees", int((I[:, 0] == 0).sum()), "of them with leaf sprites", int(((I[:, 0] == 0) & (I[:, 25] >= 0)).sum()), "bushes", int((I[:, 0] == 1).sum()), "sprite models", sorted(set(I[I[:, 25] >= 0, 25].tolist()))[:12], "others", sorted(set(I[:, 0].tolist())))
a_, b_ = [], []                                                       # light map: u, v from x, z, fitted from the ground corners
for s in w.surfaces:
    if s.is_vegetation or s.material not in G: continue
    q = w.streams[s.streams[0][0]]; a = s.streams[0][1] // q.stride; f = q.floats()[a:a + s.vertex_count]; o = 6 if q.stride == 40 else 3; a_.append(f[:, [0, 2]]); b_.append(f[:, o:o + 2])
a_, b_ = np.concatenate(a_).astype(float), np.concatenate(b_).astype(float); A = np.c_[a_, np.ones(len(a_))]; K, *_ = np.linalg.lstsq(A, b_, rcond=None); e = np.abs(A @ K - b_).max(1); k = e < np.percentile(e, 90) + 1e-9; K, *_ = np.linalg.lstsq(A[k], b_[k], rcond=None); np.save(W / "lightfit.npy", K); print("light map u = %.6f x %+.6f z %+.6f, v = %.6f x %+.6f z %+.6f" % (*K[:, 0], *K[:, 1]), "worst of 90 %", float(np.abs(A[k] @ K - b_[k]).max().round(5)))
p = read_plants(O); print("plants", len(p.rec), "routes", [len(c) for _, _, c in ai_routes(O)], "corridor", *(np.percentile(np.hypot(*(ai_path(O)[0] - ai_path(O)[1])[:, [0, 2]].T), [0, 50, 100]).round(1)))
