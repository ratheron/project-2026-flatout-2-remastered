"""Puts a height map into the alpha of a car's damaged picture. The colour blocks stay bit for bit (DXT3 -> DXT5, same size), only the alpha blocks are new;
the smallest mip level becomes magenta, the mark the shader looks for. The levels from 128 x 128 down hold in their alpha what the real gloss of the damaged
state has more or less than the shader's estimate (128 = nothing). usage: car_pack.py height.png clean.dds damaged.dds out.dds"""
import sys, numpy as np; from PIL import Image
Image.MAX_IMAGE_PIXELS = None
def missing(clean, damaged):                                                    # real gloss minus the estimate of shader/car.hlsl, on 128 x 128; settled in a few rounds, because the shader cuts the sum at 0 and 1
    box = lambda v, k: v.reshape(v.shape[0] // k, k, -1, k).mean((1, 3)); up = lambda v: np.asarray(Image.fromarray(v.astype(np.float32)).resize((1024, 1024), Image.BILINEAR)); L = np.array([.3, .59, .11])
    a, b = [np.asarray(Image.open(f).convert("RGBA").resize((1024, 1024), Image.BOX)) / 255. for f in (clean, damaged)]; la, lb = a[..., :3] @ L, b[..., :3] @ L; q = (lb + .04) / (la + .04)
    e = np.clip(up(box(a[..., 3], 8)) * (.67 * np.minimum(q, 1) - .06 * np.clip(q - 1, 0, 1) - .42) + .75 * a[..., 3] + .14 * (lb - la), 0, 1); c = np.zeros((128, 128)); err = lambda: box(b[..., 3] - np.clip(e + up(np.rint(c * 255) / 255), 0, 1), 8); first = np.abs(err()).mean()
    for _ in range(12): c = np.clip(c + err(), -.5, .49)
    return np.clip(128 + 255 * c, 0, 255), round(float(np.abs(err()).mean()), 4), round(float(first), 4)
def alpha_blocks(h):                                                             # DXT5 alpha: both ends of a block and 6 steps between
    H, W = h.shape; h = np.pad(h, ((0, -H % 4), (0, -W % 4)), mode="edge"); b = h.reshape(h.shape[0] // 4, 4, -1, 4).transpose(0, 2, 1, 3).reshape(-1, 16).astype(np.int32); hi, lo = b.max(1), b.min(1)
    pal = np.stack([hi, lo] + [((7 - i) * hi + i * lo) / 7 for i in range(1, 7)], 1); k = np.abs(b[:, :, None] - pal[:, None, :]).argmin(2).astype(np.uint64); k[hi == lo] = 0
    bits = np.zeros(len(b), np.uint64)
    for i in range(16): bits |= k[:, i] << np.uint64(3 * i)
    return (hi.astype(np.uint64) | lo.astype(np.uint64) << np.uint64(8) | bits << np.uint64(16)).astype("<u8")
h = np.asarray(Image.open(sys.argv[1]).convert("L")).astype(np.float64); d = bytearray(open(sys.argv[3], "rb").read()); hd = np.frombuffer(bytes(d[:128]), "<u4"); w, lv = int(hd[4]), int(hd[7]); assert d[84:88] in (b"DXT3", b"DXT5") and w == hd[3]
if w == 4096: del d[128:128 + w * w]; w //= 2; lv -= 1; d[:128] = np.array([*hd[:3], w, w, w * w, hd[6], lv, *hd[8:]], "<u4").tobytes()      # a damaged picture of 4096 loses its largest level, the relief is made for 2048
while h.shape[0] > w: h = h.reshape(h.shape[0] // 2, 2, -1, 2).mean((1, 3))
assert h.shape == (w, w), h.shape; d[84:88] = b"DXT5"; o = 128; assert w == 2048; rest, off_, was = missing(sys.argv[2], sys.argv[3])
half = lambda v: v.reshape(v.shape[0] // 2, 2, -1, 2).mean((1, 3))
for l in range(lv):
    s = max(1, w >> l); n = ((s + 3) // 4) ** 2; q = np.frombuffer(d, "<u8", 2 * n, o); v = h if s > 128 else rest; q[0::2] = alpha_blocks(np.rint(v))
    if s == 1: q[1] = 0xf81ff81f                                                 # both colours magenta (565), index 0
    if s > 256: h = half(h)
    elif 1 < s <= 128: rest = half(rest)
    o += 16 * n
assert o == len(d); open(sys.argv[4], "wb").write(d); print(sys.argv[4], w, lv, "levels", len(d), "gloss off by", off_, "before", was)
