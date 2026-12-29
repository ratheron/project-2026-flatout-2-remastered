"""Particle pictures without dark edges. The game draws particles with ONE / INVSRCALPHA: the picture holds colour times alpha, and only glow (sparks, fire, glass) may be brighter
than its alpha. The first upscale enlarged colour and alpha one after the other, so the two outlines did not meet: black rims on light ground, light rims on dark ground.
Here the colour is divided by alpha, taken from inside each thing and carried out over its edge, then multiplied by the new alpha again. The average of every 2 x 2 new pixels is the
original's pixel. Smoke and dust get an alpha without the steps of DXT3 (16 values); the result is DXT5, the same size. Smaller levels are averaged like the original's (a power mean).
usage: edges.py original.dds upscaled.png out.dds [glow=x,y,w,h;...  in pixels of the original]     TEXCONV_EXE = texconv"""
import io, os, struct, subprocess, sys, tempfile; from pathlib import Path; import numpy as np; from PIL import Image

GAMMA = 2.4, 1.8                                        # power means that come closest to the smaller levels of the original: colour, alpha
def level0(p):
    b = bytearray(Path(p).read_bytes()); b[76] = 32; return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGBA")).astype(np.float64)
def size(a, n, how=Image.BICUBIC):
    a = a if a.ndim == 3 else a[..., None]; r = np.dstack([np.asarray(Image.fromarray(a[..., c].astype(np.float32), "F").resize((n, n), how)) for c in range(a.shape[2])]); return r
def half(a, g=1.0): n = a.shape[0] // 2; a = a if a.ndim == 3 else a[..., None]; return (np.maximum(a, 0) ** g).reshape(n, 2, n, 2, -1).mean((1, 3)) ** (1 / g)
def fill(c, w):                                        # carries colours outwards: push-pull with weights
    L = [(c * w[..., None], w)]
    while L[-1][0].shape[0] > 1: x, y = L[-1]; n = x.shape[0] // 2; L.append((x.reshape(n, 2, n, 2, -1).sum((1, 3)), y.reshape(n, 2, n, 2).sum((1, 3))))
    f = L[-1][0] / np.maximum(L[-1][1], 1e-9)[..., None]
    for x, y in L[-2::-1]: u = size(f, x.shape[0], Image.BILINEAR); t = np.clip(y / .5, 0, 1)[..., None]; f = np.where((y > 1e-9)[..., None], x / np.maximum(y, 1e-9)[..., None], u) * t + u * (1 - t)
    return f
def rim(a, n, f): p = np.pad(a, n, mode="edge"); return f(np.stack([p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(2 * n + 1) for j in range(2 * n + 1)]), axis=0)
def calm(a): p = np.pad(a, ((2, 2), (2, 2)) + ((0, 0),) * (a.ndim - 2), mode="edge"); return sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(5) for j in range(5)) / 25
def smooth_alpha(q, soft):                             # the 16 steps of DXT3 become a slope: smoothed, but never further from the stored value than half a step
    a = q.copy()
    for _ in range(60): p = np.pad(a, 1, mode="edge"); m = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4; a = np.where(soft, np.clip(m, q - 8.5, q + 8.5), q); a = np.where(q == 0, np.minimum(a, 8), a)
    return a.clip(0, 255)

def build(O, N, glow):
    n = O.shape[0]; q = O[..., 3]; big = 2 * n; steps = rim(q, 2, np.max) - rim(q, 2, np.min); soft = rim((rim((steps < 110).astype(float), 1, np.min) * (rim(q, 3, np.max) > 0)), 1, np.max) > 0
    near = np.maximum(np.maximum(abs(np.diff(q, axis=0, append=q[-1:])), abs(np.diff(q, axis=1, append=q[:, -1:]))), 0); soft &= rim(near, 1, np.max) < 52
    A = smooth_alpha(q, soft); S = size(size(soft.astype(float), n // 2, Image.BOX), big, Image.BILINEAR)[..., 0].clip(0, 1); S = np.clip((S - .5) * 4, 0, 1)
    fit = lambda x, t, k: [x := np.clip(x + size(t - half(x), big, Image.BILINEAR if i % 2 else Image.BICUBIC), 0, 255) for i in range(k)][-1]
    a = (fit(N[..., 3:].copy(), A[..., None], 6) * (1 - S[..., None]) + size(A, big).clip(0, 255) * S[..., None])[..., 0]; a[size(rim(A, 1, np.max), big, Image.NEAREST)[..., 0] == 0] = 0
    # colour without alpha: the new picture's inside, the original's colour where a thing is too thin to have one
    wo = np.where(q > 60, (q / 255) ** 2, 0); so = fill(np.clip(O[..., :3] / np.maximum(A, 1)[..., None], 0, 1), wo); ss = half(S); so = so * (1 - ss) + calm(so) * ss; inside = rim(N[..., 3], 3, np.min) > 215; wn = inside.astype(float)
    sn = fill(np.clip(N[..., :3] / np.maximum(N[..., 3:], 1), 0, 1), np.maximum(wn, 0)); t = np.clip(size(size(wn, n // 2, Image.BOX), big, Image.BILINEAR), 0, .35) / .35; c = sn * t + size(so, big).clip(0, 1) * (1 - t)
    for _ in range(5):
        have = half(c * a[..., None]); want = O[..., :3]; w = np.where(A > 40, A / 255, 0); r = fill(np.clip((want + 2) / (have + 2), .6, 1.6), w); r = r * (1 - ss) + calm(r) * ss; c = np.clip(c * size(r, big, Image.BILINEAR), 0, 1)
    out = c * a[..., None]
    if glow is not None:                               # glow: colour brighter than alpha belongs to it, only the average is put right
        g = fit(N[..., :3].copy(), O[..., :3], 6); m = size(glow, big, Image.NEAREST); ag = fit(N[..., 3:].copy(), q[..., None], 6); lo, hi = [size(f, big, Image.NEAREST) for f in (np.dstack([rim(O[..., k], 1, np.min) for k in range(3)]), np.dstack([rim(O[..., k], 1, np.max) for k in range(3)]))]; g = np.clip(g, lo * .8, hi * 1.1 + 8)
        white = lambda col, al: col + 255 - al; low = size(np.dstack([rim(white(O[..., k], q), 1, np.min) for k in range(3)]), big, Image.NEAREST); g = np.maximum(g, low - 255 + ag - 6)      # never darker on light ground than the darkest original pixel beside it
        out = out * (1 - m) + g.clip(0, 255) * m; a = a * (1 - m[..., 0]) + ag[..., 0] * m[..., 0]
    return np.dstack([out, a]).clip(0, 255)

def smaller(im, k): return half(im) if k == 0 else np.dstack([half(im[..., :3], GAMMA[0]), half(im[..., 3], GAMMA[1])])      # the first step has to give the original's pixels again, so it is a plain average

def encode(im, dst):
    tmp = Path(tempfile.mkdtemp(dir=str(Path(dst).parent))); body = []; k = 0; head = None
    while True:
        p = tmp / f"{k}.png"; Image.fromarray(im.round().astype(np.uint8), "RGBA").save(p, compress_level=1)
        subprocess.run([os.environ.get("TEXCONV_EXE", "texconv.exe"), "-nologo", "-y", "-dx9", "-srgb", "-sepalpha", "-f", "BC3_UNORM", "-bc", "d", "-m", "1", "-o", str(tmp), str(p)], check=True, stdout=subprocess.DEVNULL)
        d = (tmp / f"{k}.dds").read_bytes(); n = im.shape[0]; body.append(d[128:128 + max(1, n // 4) ** 2 * 16]); head = head or bytearray(d[:128])
        if n == 1: break
        im = smaller(im, k); k += 1
    struct.pack_into("<I", head, 8, struct.unpack_from("<I", head, 8)[0] | 0x20000); struct.pack_into("<I", head, 28, k + 1); struct.pack_into("<I", head, 108, 0x401008); Path(dst).write_bytes(bytes(head) + b"".join(body))
    for f in tmp.iterdir(): f.unlink()
    tmp.rmdir()

if __name__ == "__main__":
    O, N = level0(sys.argv[1]), np.asarray(Image.open(sys.argv[2]).convert("RGBA")).astype(np.float64); glow = None
    if len(sys.argv) > 4:
        glow = np.zeros(O.shape[:2]); 
        for b in sys.argv[4].split(";"): x, y, w, h = map(int, b.split(",")); glow[y:y + h, x:x + w] = 1
    im = build(O, N, glow); encode(im, sys.argv[3]); print(Path(sys.argv[3]).name, im.shape, Path(sys.argv[3]).stat().st_size, "bytes")
