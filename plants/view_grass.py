"""Puts the grass of a plant_geom.w32 into a place file of view.cpp, as the game draws it: one upright card per plant, fading out from 50 to 107 m. usage: view_grass.py place.dyn layout-folder out.dyn"""
import sys, struct; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *
b = open(sys.argv[1], "rb").read(); cam = np.frombuffer(b, "<f4", 24); eye = cam[16:19]; m, = struct.unpack_from("<I", b, 96); o = 100; keep = []
for _ in range(m): k, = struct.unpack_from("<i", b, o + 68); e = o + 136 + 24 * k; keep += [b[o:e]] if not b[o:].startswith(b"plants") else []; o = e
P = read_plants(sys.argv[2])
if len(sys.argv) > 4: P.rec, P.colours = P.rec[:1], P.colours[:1]          # any fourth word: the place without its plants
X = P.xyz(); d = np.hypot(X[:, 0] - eye[0], X[:, 2] - eye[2]); h = np.c_[X, np.ones(len(X))]; w = h @ cam[12:16]; sx = h @ cam[0:4]; q = np.nonzero((d < 107) & (w > -2) & (np.abs(sx) < np.maximum(w, 0) + 3))[0]; q = q[np.argsort(-d[q])]
S = P.size()[q]; a = (P.turn()[q].astype(float) - 128) / 256 * 2 * np.pi; dx, dz = np.cos(a) * S[:, 0], np.sin(a) * S[:, 0]; u, v = P.variant()[q] / 4, P.kind()[q] / 4; c = P.colours[q].copy(); c[:, 3] = np.clip((107 - d[q]) / 57, 0, 1) * 255; V = np.zeros((len(q), 4, 6), "<f4"); X = X[q]
for i, (s, t, uu, vv) in enumerate(((-1, 0, 1, 1), (1, 0, 0, 1), (1, 1, 0, 0), (-1, 1, 1, 0))): V[:, i] = np.c_[X[:, 0] + s * dx, X[:, 1] + t * S[:, 1], X[:, 2] + s * dz, 0 * dx, u + uu / 4, v + vv / 4]
V.view('<u4')[:, :, 3] = np.ascontiguousarray(c).view('<u4')[:, 0][:, None]
f = open(sys.argv[3], "wb"); f.write(b[:96]); f.write(struct.pack("<I", len(keep) + 1)); f.write(b"".join(keep)); f.write(struct.pack("<64sii16f", b"plants", 4, 4 * len(q), *cam[:16])); f.write(V.tobytes()); print(sys.argv[3], len(q), "plants")
