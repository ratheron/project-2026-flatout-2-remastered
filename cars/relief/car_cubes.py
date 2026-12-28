"""The three cube pictures the game makes for its cars (0x578910): reflection (track picture, alpha = highlight), light table (sun on the normal). usage: car_cubes.py faces-prefix sunx suny sunz out.bin"""
import sys, numpy as np; from PIL import Image
S = 128; L = np.array([float(v) for v in sys.argv[2:5]]); L /= np.linalg.norm(L); out = []
g = (2 * np.arange(S) + 1) / S - 1; s, t = np.meshgrid(g, g); o = np.ones_like(s)
D = [(o, -t, -s), (-o, -t, s), (s, o, t), (s, -o, -t), (s, -t, o), (-s, -t, -o)]
for d, f in zip(D, ("rt", "lf", "up", "dn", "ft", "bk")):
    n = np.stack(d, -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); k = np.clip(n @ L, 0, 1); im = np.asarray(Image.open(sys.argv[1] + "_" + f + ".tga").convert("RGB").resize((S, S), Image.BOX))[..., ::-1]
    a = np.rint(k * 255).astype("u1"); h = np.rint(k ** 32 * 255).astype("u1"); out.append(np.concatenate([im, h[..., None]], -1).tobytes()); out.append(np.repeat(a[..., None], 4, 2).tobytes())
open(sys.argv[5], "wb").write(b"".join(out[0::2]) + b"".join(out[1::2]))
