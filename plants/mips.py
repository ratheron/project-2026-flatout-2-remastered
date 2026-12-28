"""Leaf pictures as DXT5 with levels that keep their coverage. The game draws leaves twice: solid where alpha > .75, blended from .03 to .75. So a pixel
hides 1 or its alpha, and every smaller level gets its alpha scaled until that sum is the one of the full picture (plain averaging makes trees thinner or
thicker with distance). usage: mips.py in.png out.dds [size] [grow] [sharpen] [crisp]        grow: relative gain per level (default .015); colour is averaged weighted by alpha, so no dark or light rims."""
import os, sys, struct, subprocess, tempfile; import numpy as np; from PIL import Image; from pathlib import Path
TEXCONV = os.environ.get("TEXCONV_EXE", "texconv.exe")
src, dst, ref = sys.argv[1], sys.argv[2], .55; grow = float(sys.argv[4]) if len(sys.argv) > 4 else .015; sharp = float(sys.argv[5]) if len(sys.argv) > 5 else .35; crisp = float(sys.argv[6]) if len(sys.argv) > 6 else .5
im = np.asarray(Image.open(src).convert("RGBA")).astype(np.float64) / 255; size = int(sys.argv[3]) if len(sys.argv) > 3 else im.shape[0]
while im.shape[0] > size: h = im.shape[0] // 2; q = np.dstack([im[..., :3] ** 2.2 * (im[..., 3:] + 1e-4), im[..., 3]]).reshape(h, 2, h, 2, 4).mean((1, 3)); im = np.dstack([(q[..., :3] / (q[..., 3:] + 1e-4)) ** (1 / 2.2), q[..., 3]])
n = im.shape[0]; lin = im[..., :3] ** 2.2; cell = 8      # coverage is held per eighth of the sheet, as every part is another plant
hide = lambda a: np.where(a >= .75, 1, np.where(a > .03, a, 0))
def cov(a):
    q = max(1, a.shape[0] // cell); m = a.shape[0] // q; return hide(a).reshape(m, q, m, q).mean((1, 3))
c0 = cov(im[..., 3]); steep = lambda a, k: np.clip(a + (a - ref) * sharp * min(k, 3) / 3, 0, 1)      # smaller levels a little steeper, or they are one grey veil
body, k = [], 0; tmp = Path(tempfile.mkdtemp(dir=str(Path(dst).parent))); P, A = lin * (im[..., 3:] + 1e-4), im[..., 3].copy(); W = A + 1e-4
while True:
    a = A
    if k:                                              # find the factor for every part of the sheet, then blend between the parts
        m = c0.shape[0] if a.shape[0] >= c0.shape[0] else a.shape[0]; want = np.clip(c0.reshape(m, c0.shape[0] // m, m, c0.shape[0] // m).mean((1, 3)) * (1 + grow * k), 0, 1); q = a.shape[0] // m; f = np.ones((m, m))
        for i in range(m):
            for j in range(m):
                v = a[i * q:(i + 1) * q, j * q:(j + 1) * q]; l_, h_ = .4, 4.0
                if want[i, j] < 1e-3 or v.max() < .02: continue
                for _ in range(18): t = (l_ * h_) ** .5; l_, h_ = (t, h_) if hide(steep(v * t, k)).mean() < want[i, j] else (l_, t)
                f[i, j] = t
        F = np.asarray(Image.fromarray(f.astype(np.float32), "F").resize((a.shape[1], a.shape[0]), Image.BILINEAR if q > 1 else Image.NEAREST)); a = steep(a * F, k)
    rgb = (P / W[..., None]) ** (1 / 2.2)
    if k and a.shape[0] > 2:                           # averaging also eats the contrast between needles: put half of what is lost per level back
        h = a.shape[0] // 2; dn = lambda v: v.reshape(h, 2, h, 2, *v.shape[2:]).mean((1, 3)); m2 = (dn(P) / dn(W)[..., None]) ** (1 / 2.2); up = np.dstack([np.asarray(Image.fromarray(m2[..., c].astype(np.float32), "F").resize((2 * h, 2 * h), Image.BILINEAR)) for c in range(3)]); rgb = rgb + crisp * (rgb - up)
    t = tmp / f"{k}.png"; Image.fromarray((np.dstack([rgb, a]).clip(0, 1) * 255).round().astype(np.uint8), "RGBA").save(t, compress_level=1)
    subprocess.run([TEXCONV, "-nologo", "-y", "-dx9", "-srgb", "-sepalpha", "-f", "BC3_UNORM", "-m", "1", "-o", str(tmp), str(t)], check=True, stdout=subprocess.DEVNULL); d = (tmp / f"{k}.dds").read_bytes(); body.append(d[128:128 + max(1, a.shape[0] // 4) ** 2 * 16])
    if k == 0: head = bytearray(d[:128])
    if k < 7: print(k, a.shape[0], "coverage %.3f" % hide(a).mean(), end="; ")
    if a.shape[0] == 1: break
    h = a.shape[0] // 2; dn = lambda v: v.reshape(h, 2, h, 2, *v.shape[2:]).mean((1, 3)); P, A, W = dn(P), dn(A), dn(W); k += 1
struct.pack_into("<I", head, 8, struct.unpack_from("<I", head, 8)[0] | 0x20000); struct.pack_into("<I", head, 28, k + 1); struct.pack_into("<I", head, 108, 0x401008); open(dst, "wb").write(bytes(head) + b"".join(body))
for f in tmp.iterdir(): f.unlink()
tmp.rmdir(); print("\n" + Path(dst).name, len(head) + sum(map(len, body)), "bytes,", k + 1, "levels")
