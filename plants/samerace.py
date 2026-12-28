"""Do two versions of a World folder give the same race? Compares everything in track_geom.w32 that is not only drawing: object and model tables, tree positions, and the shape of all surfaces that are not trees or plants. usage: samerace.py old/data/tracks new/data/tracks layout ..."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader
def parts(f):
    w = w32edit.read(f); t = bytes(w.tail); r = _Reader(t); r.skip(4 + 36 * len(w.batches)); a = r.p; r.skip(4 * r.u32()); b = r.p; r.skip(28 * r.u32()); c = r.p; n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); return w, t[:a], t[b:c], T, t[r.p:]
bad = 0
for l in sys.argv[3:]:
    A, B = (parts(Path(q) / l / "geometry/track_geom.w32") for q in sys.argv[1:3]); wa, wb = A[0], B[0]; n = len(wa.surfaces); T, U = A[3], B[3]; skip = set(T.view("<i4")[:, 23:26].ravel().tolist()) | {i for i, s in enumerate(wa.surfaces) if s.is_vegetation}; diff = 0
    for i in range(n):
        if i in skip or not wa.surfaces[i].poly_count or len(wa.surfaces[i].streams) != 2: continue
        if wa.surfaces[i].material != wb.surfaces[i].material: diff += 1; continue
        (va, ta), (vb, tb) = (w32edit.surface_triangles(w, i) for w in (wa, wb)); diff += ta.shape != tb.shape or not np.array_equal(wa.streams[va].floats()[ta][:, :, :3], wb.streams[vb].floats()[tb][:, :, :3])
    res = {"batches": A[1] == B[1], "distance pictures": A[2] == B[2], "tree positions": np.array_equal(T.view("<u4")[:, :23], U.view("<u4")[:, :23]), "models and objects": A[4] == B[4], "other surfaces changed": int(diff)}; ok = all(v is True for k, v in res.items() if k != "other surfaces changed") and not diff; bad += not ok; print(l, "SAME" if ok else res, "surfaces", n, "->", len(wb.surfaces), "compared", n - len(skip))
print("ALL THE SAME" if not bad else f"{bad} differ")
