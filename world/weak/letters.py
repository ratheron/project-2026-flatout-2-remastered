"""letters.py   sets small lettering again that the upscaler garbled. The text is drawn from a font (or from the same sign's larger version), and size, place, slant, spacing and curve are fitted until the drawing, made as small as the
original, matches the original's own texels best; its colour comes from the same fit. The garbled letters are taken out of the public picture before (gap filled from around)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
F = 'C:/Windows/Fonts/'; K = 4
def gauss(a, s):
    r = int(3 * s + 1); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax in (0, 1): a = np.moveaxis(a, ax, 0); p = np.pad(a, [(r, r)] + [(0, 0)] * (a.ndim - 1), 'edge'); a = np.moveaxis(sum(k[i] * p[i:i + a.shape[0]] for i in range(2 * r + 1)), 0, ax)
    return a
def mask(text, font, space=0., stack=False):            # text as an image, tight; space = extra gap in parts of the size; stack: letters below each other
    f = ImageFont.truetype(F + font, 120); 
    if stack:
        L = [f.getmask(c, 'L') for c in text]; L = [np.asarray(m, float).reshape(m.size[1], m.size[0]) for m in L]; w = max(l.shape[1] for l in L); g = int(120 * (.12 + space)); A = np.zeros((sum(l.shape[0] + g for l in L) - g, w)); y = 0
        for l in L: x = (w - l.shape[1]) // 2; A[y:y + l.shape[0], x:x + l.shape[1]] = l; y += l.shape[0] + g
        return A / 255
    im = Image.new('L', (int(120 * len(text) * (1.3 + space)) + 200, 260)); d = ImageDraw.Draw(im); x = 60.
    if space:
        for c in text: d.text((x, 60), c, font=f, fill=255); x += f.getlength(c) + 120 * space
    else: d.text((x, 60), text, font=f, fill=255)
    A = np.asarray(im, float) / 255; ys, xs = np.nonzero(A > .2); return A[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def shape(M):                                           # smaller copies for the fit
    P = np.pad(M, 6); return P
def cover(P, x, y, p):                                  # coverage at the points x, y (texels); p: cx cy width height angle slant radius
    cx, cy, w, h, an, sl, R = p; dx, dy = x - cx, y - cy; c, s = np.cos(an), np.sin(an); u, v = dx * c + dy * s, -dx * s + dy * c
    if R > 0: rho = np.hypot(u, v - R); u, v = R * np.arctan2(u, R - v), R - rho                # text on top of a circle
    if R < 0: q = -R; rho = np.hypot(u, v + q); u, v = q * np.arctan2(u, v + q), rho - q          # text under a circle
    u = u + sl * v; mh, mw = P.shape[0] - 12, P.shape[1] - 12; fx, fy = (u / w + .5) * mw + 5.5, (v / h + .5) * mh + 5.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int); a, b = fx - x0, fy - y0; g = lambda j, i: P[j.clip(0, P.shape[0] - 1), i.clip(0, P.shape[1] - 1)]
    return (g(y0, x0) * (1 - a) + g(y0, x0 + 1) * a) * (1 - b) + (g(y0 + 1, x0) * (1 - a) + g(y0 + 1, x0 + 1) * a) * b
def small(M, w, scale):                                 # the mask about as fine as the samples, else thin strokes get lost
    q = max(1, int(M.shape[1] / max(w * scale, 1))); 
    if q > 1: M = np.pad(M, ((0, -M.shape[0] % q), (0, -M.shape[1] % q))); M = M.reshape(M.shape[0] // q, q, -1, q).mean((1, 3))
    return np.pad(M, 6)
def grid(box, n): x0, y0, x1, y1 = box; return np.meshgrid(x0 + (np.arange((x1 - x0) * n) + .5) / n, y0 + (np.arange((y1 - y0) * n) + .5) / n)
def band(x, y, p, mu, mv):                              # 1 inside the text's band (widened by mu, mv texels)
    cx, cy, w, h, an, sl, R = p; dx, dy = x - cx, y - cy; c, s = np.cos(an), np.sin(an); u, v = dx * c + dy * s, -dx * s + dy * c
    if R > 0: rho = np.hypot(u, v - R); u, v = R * np.arctan2(u, R - v), R - rho
    if R < 0: q = -R; rho = np.hypot(u, v + q); u, v = q * np.arctan2(u, v + q), rho - q
    return (np.abs(u) < w / 2 + mu) & (np.abs(v) < h / 2 + mv)
def error(P, O, box, W, p, soft):
    x, y = grid(box, 4); A = cover(P, x, y, p); h, w = O.shape[:2]; a = A.reshape(h, 4, w, 4).mean((1, 3)); a = gauss(a, soft) if soft else a; yy, xx = np.mgrid[0:h, 0:w]; G = np.stack([np.ones((h, w)), xx / w, yy / h, a], -1).reshape(-1, 4) * W.reshape(-1, 1); T = O.reshape(-1, 3) * W.reshape(-1, 1)
    c = np.linalg.lstsq(G, T, rcond=None)[0]; return ((G @ c - T) ** 2).sum(), c
def fit(O, box, masks, p0, free, rounds=700, soft=.35, mu=1.5, mv=1.2, seed=1, log=''):
    """O: original texels of the box; masks: {name: mask}; free: how far each of the 7 numbers may move"""
    x, y = grid(box, 1); W = band(x, y, p0, mu + 1, mv + .6).astype(float); T = O.astype(float); tot = None; best = None; R = []
    base = ((T - (T * W[..., None]).sum((0, 1)) / W.sum()) ** 2 * W[..., None]).sum()
    for nm, M in masks.items():
        g = np.random.default_rng(seed); P = small(M, p0[2], 9); p = np.array(p0, float); e, c = error(P, T, box, W, p, soft); st = np.array(free, float)
        for i in range(rounds):
            f = .6 * (1 - i / rounds) ** 1.5 + .02; q = p + g.normal(size=7) * st * f * (g.random(7) < .5); q = np.clip(q, np.array(p0) - st, np.array(p0) + st); e2, c2 = error(P, T, box, W, q, soft)
            if e2 < e: p, e, c = q, e2, c2
        R.append((e / base, nm, p, c))
    R.sort(key=lambda r: r[0]); print(log, '| rest unexplained:', ', '.join(f'{r[1]} {r[0]:.2f}' for r in R[:5]), '|', R[0][2].round(2), '| ink', (R[0][3][0] + .5 * R[0][3][1] + .5 * R[0][3][2] + R[0][3][3]).round(0), flush=True); return R[0]
def paint(N, M, p, ink, box, bold=0.):                  # N: picture K times the original; ink colour, coverage with 4 x 4 samples per pixel
    x, y = grid(box, K * 4); P = small(M, p[2], 16); A = cover(P, x, y, p); h, w = A.shape; A = A.reshape(h // 4, 4, w // 4, 4).mean((1, 3)); A = np.clip(gauss(A, .55) * (1 + bold), 0, 1)[..., None]; s = np.s_[box[1] * K:box[3] * K, box[0] * K:box[2] * K]; N[s] = N[s] * (1 - A) + np.clip(ink, 0, 255) * A
def wipe(N, box, m, sig=5., grain=.8, seed=3):          # m (picture pixels of the box) is filled from around it
    s = np.s_[box[1] * K:box[3] * K, box[0] * K:box[2] * K]; I = N[s].copy(); k = (~m).astype(float)[..., None]; a, b = gauss(I * k, sig), gauss(k, sig); a2, b2 = gauss(I * k, 4 * sig), gauss(k, 4 * sig); f = np.where(b > .03, a / np.maximum(b, 1e-6), a2 / np.maximum(b2, 1e-6)); g = np.random.default_rng(seed).normal(size=I.shape[:2] + (1,)); f = f + gauss(g, .7) / .4 * grain
    q = gauss(m.astype(float), .9)[..., None]; q = np.maximum(q, m[..., None]); N[s] = I * (1 - q) + f * q
def grow(m, r):
    o = m.copy()
    for _ in range(r): o = o | np.roll(o, 1, 0) | np.roll(o, -1, 0) | np.roll(o, 1, 1) | np.roll(o, -1, 1)
    return o
class Pic:
    """one texture: O original texels, N the public picture being repaired"""
    def __init__(s, n): s.n = n; s.O = np.asarray(Image.open(f'png/{n}-orig.png').convert('RGB'), float); s.N = np.asarray(Image.open(f'png/{n}-pub.png').convert('RGB'), float).copy(); s.P = s.N.copy()
    def save(s): Image.fromarray(s.N.clip(0, 255).round().astype(np.uint8)).save(f'png/{s.n}-new.png')
    def text(s, name, masks, p0, free, pick, bg=None, tol=60, ink=None, mu=1.5, mv=1.2, soft=.35, sig=5., grain=.8, wear=0., rounds=700, wipe_mu=None, wipe_mv=None, keep=None, shade=None, crisp=.35):
        """pick(I) -> the public picture's letter pixels; bg: colour of the ground (else the median in the band); only pixels within tol of it fill the gap"""
        cx, cy, w, h, an = p0[:5]; rx, ry = abs(np.cos(an)) * w / 2 + abs(np.sin(an)) * h / 2 + 5, abs(np.sin(an)) * w / 2 + abs(np.cos(an)) * h / 2 + 5; 
        if p0[6]: ry += w * w / 8 / abs(p0[6])
        H, W = s.O.shape[:2]; box = (max(0, int(cx - rx)), max(0, int(cy - ry)), min(W, int(cx + rx) + 1), min(H, int(cy + ry) + 1)); e, nm, p, c = fit(s.O[box[1]:box[3], box[0]:box[2]], box, masks, p0, free, rounds, soft, mu, mv, log=name)
        x, y = grid(box, K); q = np.s_[box[1] * K:box[3] * K, box[0] * K:box[2] * K]; I = s.N[q]; b = band(x, y, p, mu if wipe_mu is None else wipe_mu, mv if wipe_mv is None else wipe_mv); m = b & pick(I)
        if keep is not None: m &= ~keep(x, y)
        g = np.median(I[b & ~m], 0) if bg is None else np.array(bg, float); m = grow(m, 3) & band(x, y, p, 9 if keep is None else mu + .5, (mv if wipe_mv is None else wipe_mv) + .5); ok = (np.abs(I - g).max(-1) < tol) & ~m
        if keep is not None: m &= ~keep(x, y)
        k = ok.astype(float)[..., None]; f = 0; left = np.ones(I.shape[:2] + (1,)); acc = np.zeros_like(I)
        for t in (sig * .5, sig, 3 * sig, 9 * sig): a, d = gauss(I * k, t), gauss(k, t); u = np.clip((d - .02) / .15, 0, 1) * left; acc += a / np.maximum(d, 1e-6) * u; left = left - u
        f = acc + left * g; r = np.random.default_rng(3); f = f + gauss(r.normal(size=I.shape[:2] + (1,)), .7) / .4 * grain; a = np.maximum(gauss(m.astype(float), .8), m)[..., None]; s.N[q] = I * (1 - a) + f * a
        A = cover(small(masks[nm], p[2], 16), *grid(box, K * 4), p); h_, w_ = A.shape; A = A.reshape(h_ // 4, 4, w_ // 4, 4).mean((1, 3)); A = gauss(A, crisp)
        if wear: z = gauss(r.normal(size=A.shape), 1.6); z /= z.std(); A = A * np.clip(1 - wear * np.clip(z - .6, 0, None), .15, 1) * (1 - wear * .25)
        col = c[0] + .5 * c[1] + .5 * c[2] + c[3] if ink is None else np.array(ink, float); s.N[q] = s.N[q] * (1 - A[..., None]) + np.clip(col, 0, 255) * A[..., None]; return p, e
    def patch(s, inside, src, grain=4., feather=1.2, seed=5):
        """inside(x, y) in original texels -> the enlarged original src takes the place of the public picture there"""
        H, W = s.N.shape[:2]; y, x = np.mgrid[0:H, 0:W]; m = inside((x + .5) / K, (y + .5) / K); ys, xs = np.nonzero(m); a, b, c, d = max(ys.min() - 24, 0), min(ys.max() + 25, H), max(xs.min() - 24, 0), min(xs.max() + 25, W); q = np.s_[a:b, c:d]; m = gauss(m[q].astype(float), feather * K / 2)[..., None]; r = np.random.default_rng(seed); g = gauss(r.normal(size=m.shape), .75) / .37 * grain; s.N[q] = s.N[q] * (1 - m) + (src[q] + g * np.clip(src[q].mean(-1, keepdims=True) / 90, 0, 1)) * m
def fonts(text, names, sp=(0,), stack=False): return {f'{f[:-4]}/{t}': mask(text, f, t, stack) for f in names for t in sp}
def big(n, mix=.6):                                     # the enlarged original: deterministic upscaler and plain enlargement mixed (the plain one softens the marks of the old compression)
    o = Image.open(f'png/{n}-orig.png').convert('RGB'); v = Image.open(f'out/{n}.V2t.png'); return np.asarray(v, float) * mix + np.asarray(o.resize(v.size, Image.BICUBIC), float) * (1 - mix)
def rect(*r): return lambda x, y: (x > r[0]) & (x < r[2]) & (y > r[1]) & (y < r[3])
