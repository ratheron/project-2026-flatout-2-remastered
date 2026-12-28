"""Puts the heights of the pictures all cars share into their alpha. The colour blocks stay bit for bit; the smallest mip level becomes magenta, the mark shader/dynamic.hlsl looks for.
interior: DXT1 -> DXT5, height in all levels (the picture has no alpha today).
common:   DXT3 -> DXT5, same size, height in the level of 1024 only; the gloss of all other levels stays: DXT3 knows 16 steps, a DXT5 block 8 of them, so blocks that span more are fitted.
usage: car_shared_pack.py interior|common height.png in.dds out.dds"""
import sys, numpy as np; from PIL import Image; from pathlib import Path
kind, png, src, dst = sys.argv[1:5]; d = open(src, "rb").read(); H = np.frombuffer(d[:128], "<u4").copy(); w, lv = int(H[4]), int(H[7]); assert w == H[3] == 2048 and lv == 12 and d[84:88] == dict(interior=b"DXT1", common=b"DXT3")[kind]
def pack(b, hi, lo):                                                               # 16 values a block, given ends -> the nearest of the 8 (hi > lo) or 6 + 0 + 255 (hi <= lo) values
    e = hi[:, None].astype(np.float64); f = lo[:, None].astype(np.float64); k8 = np.concatenate([e, f] + [((7 - i) * e + i * f) / 7 for i in range(1, 7)], 1); k6 = np.concatenate([e, f] + [((5 - i) * e + i * f) / 5 for i in range(1, 5)] + [0 * e, 0 * e + 255], 1)
    pal = np.where((hi > lo)[:, None], k8, k6); q = np.abs(b[:, :, None] - pal[:, None, :]); k = q.argmin(2); err = np.take_along_axis(q, k[:, :, None], 2)[:, :, 0]; bits = np.zeros(len(b), np.uint64)
    for i in range(16): bits |= k[:, i].astype(np.uint64) << np.uint64(3 * i)
    return (hi.astype(np.uint64) | lo.astype(np.uint64) << np.uint64(8) | bits << np.uint64(16)).astype("<u8"), err
def blocks(h): n = max(4, h.shape[0]); h = np.pad(h, (0, n - h.shape[0]), mode="edge"); return h.reshape(n // 4, 4, -1, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
def height_blocks(h): b = np.rint(blocks(h)); return pack(b, b.max(1).astype(int), b.min(1).astype(int))
def gloss_blocks(q):                                                                # q: the 8 alpha bytes of the DXT3 blocks
    a = np.stack([q & 15, q >> 4], -1).reshape(-1, 16).astype(np.int64) * 17; lo = np.minimum(a.min(1), 136); same = a.max(1) == a.min(1); out, err = pack(a, np.where(same, a.max(1), lo + 119), np.where(same, a.max(1), lo)); wide = np.nonzero(a.max(1) - lo > 119)[0]
    if len(wide):
        A = a[wide]; best = np.full(len(A), 1e18); ends = np.zeros((len(A), 2), int); V = range(0, 256, 17)
        for hi, lo_ in [(x, y) for x in V for y in V if x != y]:
            e = pack(A, np.full(len(A), hi), np.full(len(A), lo_))[1]; s = (e ** 2).sum(1); m = s < best; best[m] = s[m]; ends[m] = hi, lo_
        out[wide], err[wide] = pack(A, ends[:, 0], ends[:, 1])
    return out, err
half = lambda v: v.reshape(v.shape[0] // 2, 2, -1, 2).mean((1, 3)); h = np.asarray(Image.open(png).convert("L")).astype(np.float64); assert h.shape in ((2048, 2048), (1024, 1024)); out = bytearray(); o = 128; bs = 8 if kind == "interior" else 16; note = []
while h.shape[0] > (2048 if kind == "interior" else 1024): h = half(h)
for l in range(lv):
    s = max(1, w >> l); n = ((s + 3) // 4) ** 2; q = np.frombuffer(d, np.uint8, n * bs, o).reshape(n, bs); o += n * bs; colour = q[:, -8:].copy()
    if kind == "interior": a, e = height_blocks(h); h = half(h) if s > 1 else h
    elif s == 1024: a, e = height_blocks(h)
    else: a, e = gloss_blocks(q[:, :8]); note.append(f"{s}: {100 * (e == 0).mean():.2f} % exact, worst {e.max():.0f}")
    if s == 1: colour[:] = np.frombuffer(np.array([0xf81ff81f, 0], "<u4").tobytes(), np.uint8)
    out += np.concatenate([a.view(np.uint8).reshape(n, 8), colour], 1).tobytes()
assert o == len(d); H[5] = w * w; H[21] = int.from_bytes(b"DXT5", "little"); Path(dst).parent.mkdir(parents=True, exist_ok=True); open(dst, "wb").write(H.tobytes() + out); print(dst, len(d), "->", len(out) + 128, "bytes", *(["| gloss by level:"] + note if note else []), sep=" ")
