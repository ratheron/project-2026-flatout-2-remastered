"""Puts the leaf sprites of all trees and bushes of a layout into a place file of view.cpp, as the game draws them: upright, turned to the camera around the vertical axis, far ones first.
usage: view_sprites.py layout-folder place.dyn out.dyn [place.dyn out.dyn ...]"""
import sys, struct; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader
lay = Path(sys.argv[1]); w = w32edit.read(lay / "geometry/track_geom.w32"); vc = np.fromfile(lay / "lighting/vertexcolors_w2.w32", "<u4"); r = _Reader(bytes(w.tail)); r.skip(4 + 36 * len(w.batches)); col = np.frombuffer(r.bytes(4 * r.u32()), "<u4"); r.skip(28 * r.u32()); n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); I = T.view("<i4"); K = ([], [])
for k in range(n):
    if I[k, 25] < 0: continue
    s = w.surfaces[I[k, 25]]; o = s.streams[0][1] // 28; L = w.streams[s.streams[0][0]].floats()[o:o + s.poly_count]; q = L.view("<i4")[:, 5:7]; c = col[I[k, 26]:I[k, 26] + len(L)]; K[int(I[k, 0] == 1)].append(np.c_[L[:, :3] * T[k, 20:23] @ T[k, 4:16].reshape(3, 4)[:, :3] + T[k, 16:19], L[:, 3] * T[k, 20], L[:, 4] * T[k, 21], q, (vc[c & 0xffffff] | 0xff000000).astype("<u4").view("<f4").astype("<f4").view("<i4")])
S = [np.concatenate(v) for v in K]
for a, b in zip(sys.argv[2::2], sys.argv[3::2]):
    B = open(a, "rb").read(); cam = np.frombuffer(B, "<f4", 24); eye = cam[16:19]; m, = struct.unpack_from("<I", B, 96); o = 100; keep = []
    for _ in range(m): k, = struct.unpack_from("<i", B, o + 68); e = o + 136 + 24 * k; keep += [B[o:e]] if not B[o:].startswith(b"alpha_treesp") and not B[o:].startswith(b"alpha_bushsp") else []; o = e
    rt = cam[0:3] / np.linalg.norm(cam[0:3])
    for s, name, reach in zip(S, (b"alpha_treesprite", b"alpha_bushsprite"), (250, 165)):
        d = np.hypot(s[:, 0] - eye[0], s[:, 2] - eye[2]); v = s[:, :3] - eye; z = v @ cam[12:15]; q = np.nonzero((d < reach) & (z > -2) & (np.abs(v @ rt) < np.maximum(z, 0) * 1.42 + 4))[0]; q = q[np.argsort(-d[q])]
        if not len(q): continue
        X = s[q]; V = np.zeros((len(q), 4, 6), "<f4")
        for j, (sx, sy, u, t) in enumerate(((-1, 1, 0, 0), (1, 1, 1, 0), (1, -1, 1, 1), (-1, -1, 0, 1))): V[:, j] = np.c_[X[:, :3] + rt * (sx * X[:, 3])[:, None] + np.array([0, 1, 0]) * (sy * X[:, 4])[:, None], 0 * z[q], (X[:, 5 + 0].astype(np.int64) >> (16 * u) & 255) / 16, (X[:, 5].astype(np.int64) >> (8 + 16 * t) & 255) / 16]
        V.view("<u4")[:, :, 3] = X[:, 7].astype("<i4").view("<u4")[:, None]; keep.append(struct.pack("<64sii16f", name, 4, 4 * len(q), *cam[:16]) + V.tobytes())
    open(b, "wb").write(B[:96] + struct.pack("<I", len(keep)) + b"".join(keep)); print(b, len(keep))
