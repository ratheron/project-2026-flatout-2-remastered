"""Place file for view.cpp from eye and target only (no leaf sprites; view_grass.py adds the grass). usage: view_cam.py like.dyn ex ey ez tx ty tz out.dyn"""
import os, sys, struct; import numpy as np
b = open(sys.argv[1], "rb").read(); s = np.frombuffer(b, "<f4", 24)[20:24]; e, t = np.array([float(x) for x in sys.argv[2:8]]).reshape(2, 3); f = (t - e) / np.linalg.norm(t - e); r = np.cross([0, 1, 0], f); r /= np.linalg.norm(r); u = np.cross(f, r); row = lambda v, k: np.r_[v * k, -v @ e * k]
c3 = row(f, 1); c2 = c3 * 1.00111; c2[3] -= .5006; cam = np.concatenate([row(r, .71512), row(u, 1.27133), c2, c3, np.r_[e, 0], s]).astype("<f4"); keep, o, m = [], 100, struct.unpack_from("<I", b, 96)[0]
for _ in range(m):
    k, = struct.unpack_from("<i", b, o + 68); z = bytearray(b[o:o + 136 + 24 * k]); o += len(z)
    if z.startswith(b"alpha_") and os.environ.get("SPRITES"): z[72:136] = cam[:16].tobytes(); keep.append(bytes(z))      # leaf sprites as logged, good for small moves of the camera
    if z.startswith(b"sky"):                                              # the sky box goes with the eye
        old = np.frombuffer(b, "<f4", 20)[16:19]; M = cam[:16].copy(); a = np.frombuffer(bytes(z[72:136]), "<f4"); v = np.frombuffer(bytes(z[136:]), "<f4").reshape(-1, 6)[:, :3]; far = np.abs(v).max() < 60
        if far: M.reshape(4, 4)[:, 3] = 0; M[11] = -.5006
        z[72:136] = M.tobytes(); keep.append(bytes(z))
open(sys.argv[8], "wb").write(cam.tobytes() + struct.pack("<I", len(keep)) + b"".join(keep)); print(sys.argv[8], len(keep), "sky pictures")
