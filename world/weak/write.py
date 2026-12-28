"""write.py name ... : png/<name>-new.png into a DDS like the public one: same header, size and mip levels. Only blocks that changed are coded again (all blocks for the four small surfaces); every other byte stays."""
import sys, os, struct; import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sky')); from plate import encode, un565
Image.MAX_IMAGE_PIXELS = None; WHOLE = ('bowling_pin', 'sdm_metal_edge', 'roof', 'metal_shiny')
def blocks(I): h, w = I.shape[:2]; return I.reshape(h // 4, 4, w // 4, 4, -1).transpose(0, 2, 1, 3, 4).reshape(-1, 16, I.shape[2])
def pad4(I): h, w = I.shape[:2]; return np.pad(I, ((0, -h % 4), (0, -w % 4), (0, 0)), 'edge')
def dec(b, dxt1):                                          # (N,8) -> (N,16,3)
    c = b[:, :4].copy().view('<u2').astype(int); i = b[:, 4:].copy().view('<u4')[:, 0]; a, z = un565(c[:, 0]), un565(c[:, 1]); P = np.stack([a, z, (2 * a + z) / 3, (a + 2 * z) / 3], 1)
    if dxt1: t = c[:, 0] <= c[:, 1]; P[t, 2] = (a[t] + z[t]) / 2; P[t, 3] = 0
    return P[np.arange(len(P))[:, None], (i[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3]
def half(I): h, w = I.shape[:2]; I = I[:, :w - w % 2] if w > 1 else I; I = I[:h - h % 2] if h > 1 else I; I = (I[:, ::2] + I[:, 1::2]) / 2 if w > 1 else I; return (I[::2] + I[1::2]) / 2 if h > 1 else I
for n in sys.argv[1:]:
    g, t = n.split('-', 1); src = f'pub/data/tracks/{g}/textures/{t}.dds'; raw = bytearray(open(src, 'rb').read()); H, W = struct.unpack_from('<II', raw, 12); mips = struct.unpack_from('<I', raw, 28)[0]; dxt1 = raw[84:88] == b'DXT1'; bs = 8 if dxt1 else 16; whole = any(w in t for w in WHOLE)
    im = Image.open(f'png/{n}-new.png'); new = np.asarray(im.convert('RGB')).astype(np.float32); A = np.asarray(im.getchannel('A')).astype(np.float32)[..., None] if whole and not dxt1 else None; pub = np.asarray(Image.open(src).convert('RGB')).astype(np.float32); D = new if whole else new - pub; del pub
    off, h, w, note = 128, H, W, []; rng = np.random.default_rng(1)
    for lv in range(mips):
        nb = ((w + 3) // 4) * ((h + 3) // 4); buf = np.frombuffer(raw, np.uint8, nb * bs, off).reshape(nb, bs).copy(); T = blocks(pad4(D)); ix = np.arange(nb) if whole else np.nonzero(np.abs(T).max((1, 2)) > 1.5)[0]
        for k in range(0, len(ix), 16384):
            j = ix[k:k + 16384]; V = T[j].astype(float) + (0 if whole else dec(buf[j, bs - 8:], dxt1)); buf[j, bs - 8:] = encode(V.clip(0, 255))
        if A is not None:
            q = (blocks(pad4(A))[..., 0] / 17 + rng.uniform(-.3, .3, (nb, 16))).round().clip(0, 15).astype(np.uint8); buf[:, :8] = q[:, ::2] | (q[:, 1::2] << 4); A = half(A)
        raw[off:off + nb * bs] = buf.tobytes(); note.append(f'{len(ix)}/{nb}'); off += nb * bs; D = half(D); h, w = max(1, h // 2), max(1, w // 2)
    assert off == len(raw); out = f'../proposal/data/tracks/{g}/textures/{t}.dds'; os.makedirs(os.path.dirname(out), exist_ok=True); assert 'sdm_terrain_grass' not in out; open(out, 'wb').write(raw)
    a, b = (np.asarray(Image.open(p).convert('RGBA')).astype(np.float32) for p in (src, out)); print(n, len(raw), 'bytes, coded', note[:3], '| mean', a[..., :3].mean((0, 1)).round(1), '->', b[..., :3].mean((0, 1)).round(1), '| alpha', a[..., 3].mean().round(2), '->', b[..., 3].mean().round(2), '| coding error', np.sqrt(((b[..., :3] - new) ** 2).mean()).round(2), flush=True)
