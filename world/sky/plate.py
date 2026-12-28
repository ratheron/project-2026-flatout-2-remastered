"""plate.py <original.dds> <today.dds> <out.dds>   the metal floor of the Gas Station Derby (sdm_arena_jump_table): the two embossed markings, garbled by the upscaler, set again.
The original shows the same plate four times (256 texels apart), two of them without the marking: the difference is the marking alone. The tread below comes from today's own unmarked twin, the characters are drawn as raised beads
along the original's strokes (turned by 90 degrees: P, G, a short dash, E) and lit like the original's (light and shade fitted to the difference). Only the touched 4 x 4 blocks are coded again, everything else stays byte for byte."""
import sys, struct, numpy as np
from io import BytesIO
from PIL import Image
Y = np.array([.299, .587, .114]); K = 4; X0, Y0, W, H = 98, 42, 50, 110          # the marking's frame in original texels; the second one lies 256 further right and down
STROKES = [  # original texels inside the frame
    [(17.0, 27.3), (35.4, 27.3)], [(17.4, 27.3), (17.4, 15.2)], [(25.8, 27.3), (25.8, 14.8)], [(34.6, 27.3), (34.6, 14.6)],                                                                                         # E
    [(26.5, 36.9), (26.5, 43.3)],                                                                                                                                                                                   # dash
    [(19.3, 55.6), (17.9, 58.4), (17.0, 61.8), (16.9, 65.2), (17.6, 68.0), (19.4, 70.2), (22.2, 71.0), (26.4, 71.1), (29.8, 70.4), (32.6, 68.8), (34.6, 66.0), (35.2, 62.8), (34.7, 59.3), (33.4, 56.6), (31.2, 55.2), (29.2, 55.8), (29.1, 60.6)],  # G
    [(17.0, 99.3), (35.8, 99.3)], [(17.3, 99.3), (17.3, 89.6), (18.0, 86.9), (20.0, 84.3), (22.8, 83.3), (25.0, 84.0), (26.4, 86.2), (26.6, 89.2), (26.5, 99.3)]]                                                    # P
def gauss(a, s):
    r = int(3 * s + 1); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax in (0, 1): a = np.moveaxis(a, ax, 0); b = np.concatenate([a[r:0:-1], a, a[-2:-r - 2:-1]]); a = np.moveaxis(sum(k[i] * b[i:i + a.shape[0]] for i in range(2 * r + 1)), 0, ax)
    return a
def smooth(P, n=8):                                     # Catmull-Rom through the points
    P = np.array(P, float)
    if len(P) == 2 or len(P) < 5: return P
    Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]); out = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
        for t in np.arange(n) / n: out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]])
def dist(k, dx=0., dy=0.):                              # distance to the strokes, in texels, k samples per texel
    x, y = np.meshgrid((np.arange(W * k) + .5) / k - .5, (np.arange(H * k) + .5) / k - .5); D = np.full(x.shape, 99.)
    for s in STROKES:
        s = smooth(s) if len(s) != 9 else np.concatenate([[s[0]], smooth(s[1:-1]), [s[-1]]])
        for a, b in zip(s, s[1:]): u = b - a; t = np.clip(((x - dx - a[0]) * u[0] + (y - dy - a[1]) * u[1]) / (u @ u), 0, 1); D = np.minimum(D, np.hypot(x - dx - a[0] - t * u[0], y - dy - a[1] - t * u[1]))
    return D
def basis(k, r=1.25, dx=0., dy=0., rough=0.):
    d = dist(k, dx, dy)
    if rough: g = np.random.default_rng(26); q = gauss(g.normal(size=d.shape), 1.3 * k); d = d + rough * q / q.std()                 # a bead is never quite even
    h = np.clip(1 - (d / r) ** 2, 0, None); h = gauss(h, .22 * k); gy, gx = np.gradient(h * k); foot = np.exp(-.5 * ((d - r - .35) / .55) ** 2); lee = np.clip(gy, None, 0); lit = np.clip(gy, 0, None)
    return np.stack([h, lit, lee, gx, foot, foot * (np.gradient(gauss(h, 1.2 * k), axis=0) < 0)]), h, d
def box(a, k): return a.reshape(a.shape[:-2] + (a.shape[-2] // k, k, a.shape[-1] // k, k)).mean((-3, -1))
def fit(D):
    best = None; w = np.exp(-np.clip(dist(1) - 1.2, 0, None) ** 2 / 2)
    for r in (.95, 1.1, 1.25, 1.4):
        for dx in np.arange(-1.1, .61, .2):
            for dy in np.arange(-1.1, .61, .2):
                B = box(basis(4, r, dx, dy)[0], 4); A = np.stack([b.ravel() * w.ravel() for b in B] + [w.ravel()], 1); c, *_ = np.linalg.lstsq(A, D.ravel() * w.ravel(), rcond=None); e = ((A @ c - D.ravel() * w.ravel()) ** 2).sum()
                if best is None or e < best[0]: best = (e, r, dx, dy, c)
    print(f'strokes explain {1 - best[0] / ((D * w) ** 2).sum():.2f} of the marking, bead {2 * best[1]:.1f} texels wide, moved by {best[2]:.2f} {best[3]:.2f}, light', best[4].round(0)); return best[1:]
# ---- DXT3 colour blocks
def un565(q): r, g, b = q >> 11, q >> 5 & 63, q & 31; return np.stack([r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2], -1).astype(float)
def q565(c): v = (c.clip(0, 255) / 255 * [31, 63, 31]).round().astype(int); return v[..., 0] << 11 | v[..., 1] << 5 | v[..., 2]
def decode(raw, n):
    b = np.frombuffer(raw, np.uint8).reshape(-1, 16); c = b[:, 8:12].copy().view('<u2').astype(int); i = b[:, 12:16].copy().view('<u4')[:, 0]; a, z = un565(c[:, 0]), un565(c[:, 1]); P = np.stack([a, z, (2 * a + z) / 3, (a + 2 * z) / 3], 1)
    ix = (i[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3; m = max(1, n // 4); return P[np.arange(len(P))[:, None], ix].reshape(m, m, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(4 * m, 4 * m, 3)[:n, :n]
def encode(T):                                          # T (N,16,3) -> 8 bytes each: main axis, then least squares, best of several starts
    N = len(T); mu = T.mean(1, keepdims=True); d = T - mu; C = np.einsum('nij,nik->njk', d, d); ax = np.linalg.eigh(C)[1][:, :, -1]; ax *= np.sign(ax.sum(1, keepdims=True) + 1e-9); p = np.einsum('nij,nj->ni', d, ax); best = np.full(N, 1e18); out = np.zeros((N, 8), np.uint8)
    for sh in (0, .06, .12):
        lo, hi = p.min(1), p.max(1); s = (hi - lo) * sh; a, z = mu[:, 0] + ax * (hi - s)[:, None], mu[:, 0] + ax * (lo + s)[:, None]
        for _ in range(5):
            q0, q1 = q565(a), q565(z); sw = q0 < q1; q0, q1 = np.where(sw, q1, q0), np.where(sw, q0, q1); e = q0 == q1; q0 = np.where(e & (q0 < 65535), q0 + 0, q0); A, Z = un565(q0), un565(q1); P = np.stack([A, Z, (2 * A + Z) / 3, (A + 2 * Z) / 3], 1)
            E = ((T[:, :, None] - P[:, None]) ** 2 @ np.array([.3, .59, .11])); ix = E.argmin(2); ix = np.where(e[:, None], 0, ix); err = np.take_along_axis(E, ix[..., None], 2)[..., 0].sum(1); g = err < best; best = np.where(g, err, best); bits = (ix.astype(np.uint64) << (2 * np.arange(16, dtype=np.uint64))).sum(1).astype('<u4')
            o = np.concatenate([np.stack([q0, q1], 1).astype('<u2').view(np.uint8), bits[:, None].view(np.uint8)], 1); out[g] = o[g]
            wt = np.array([1, 0, 2 / 3, 1 / 3])[ix]; aa, bb, ab = (wt ** 2).sum(1), ((1 - wt) ** 2).sum(1), (wt * (1 - wt)).sum(1); det = aa * bb - ab ** 2; x, y = np.einsum('ni,nij->nj', wt, T), np.einsum('ni,nij->nj', 1 - wt, T); ok = det > 1e-6; det = np.where(ok, det, 1)
            a = np.where(ok[:, None], (x * bb[:, None] - y * ab[:, None]) / det[:, None], a); z = np.where(ok[:, None], (y * aa[:, None] - x * ab[:, None]) / det[:, None], z)
    return out
def warp(I, fx, fy):                                    # I (H,W,3), positions in pixels
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int); u, v = (fx - x0)[..., None], (fy - y0)[..., None]; g = lambda y, x: I[y.clip(0, I.shape[0] - 1), x.clip(0, I.shape[1] - 1)]
    return (g(y0, x0) * (1 - u) + g(y0, x0 + 1) * u) * (1 - v) + (g(y0 + 1, x0) * (1 - u) + g(y0 + 1, x0 + 1) * u) * v
if __name__ == '__main__':
    o = np.asarray(Image.open(sys.argv[1]).convert('RGB'), float); raw = open(sys.argv[2], 'rb').read(); n = struct.unpack_from('<I', raw, 12)[0]; T = decode(raw[128:128 + n * n], n); New = T.copy(); ol = o @ Y; c = lambda I, x, y, k=1: I[y * k:(y + H) * k, x * k:(x + W) * k]
    D = (c(ol, X0, Y0) + c(ol, X0 + 256, Y0 + 256) - c(ol, X0 + 256, Y0) - c(ol, X0, Y0 + 256)) / 2; D -= np.median(D); r, dx, dy, co = fit(D); B, h, d = basis(K, r, dx, dy, .09); S = 1.2 * np.tensordot(co[:len(B)], B, 1); g = np.random.default_rng(5); q = gauss(g.normal(size=S.shape), 2.2); S *= 1 + .16 * q / q.std()
    yy, xx = np.mgrid[0:H * K, 0:W * K].astype(float)
    for (mx, my), (sx, sy) in (((X0, Y0), (X0 + 256, Y0)), ((X0 + 256, Y0 + 256), (X0, Y0 + 256))):
        dst, off = c(T, mx, my, K), (sx * K, sy * K); lum = T @ Y; R = []                     # the tread around the marking against the twin's: small shift, smooth over the frame
        near = dist(1) < 3.2
        for by in range(2, H - 12, 6):
            for bx in (0, 3, 6, 38, 40):
                if near[by:by + 12, bx:bx + 10].mean() > .08: continue
                A = lum[(my + by) * K:(my + by + 12) * K, (mx + bx) * K:(mx + bx + 10) * K]; A = A - A.mean(); q = []
                for j in range(-6, 7):
                    for i in range(-6, 7): Z = lum[(sy + by) * K + j:(sy + by + 12) * K + j, (sx + bx) * K + i:(sx + bx + 10) * K + i]; Z = Z - Z.mean(); q.append(((A * Z).sum() / np.sqrt((A * A).sum() * (Z * Z).sum()), i, j))
                q = max(q); R.append((bx + 5, by + 6) + q)
        R = np.array(R); w = np.clip(R[:, 2] - .5, 0, None); f = lambda x, y: np.stack([np.ones_like(x), x / W, y / H], -1); G = f(R[:, 0], R[:, 1]) * w[:, None]; ca, cb = (np.linalg.lstsq(G, R[:, q] * w, rcond=None)[0] for q in (3, 4)); F = f((xx + .5) / K, (yy + .5) / K)
        clean = warp(T, off[0] + xx + F @ ca, off[1] + yy + F @ cb); print(f'twin at {sx},{sy}: {len(R)} places, same {R[:, 2].mean():.2f}, shift {R[:, 3].mean():.1f} {R[:, 4].mean():.1f} pixels, rest {np.abs(F[(R[:, 1] * K).astype(int), (R[:, 0] * K).astype(int)] @ ca - R[:, 3]).mean():.1f} {np.abs(F[(R[:, 1] * K).astype(int), (R[:, 0] * K).astype(int)] @ cb - R[:, 4]).mean():.1f}')
        
        m = np.clip((np.minimum.reduce([xx / K - 12.2, 46.5 - xx / K, yy / K - 5.5, 104 - yy / K])) / 1.6, 0, 1); m = m * m * (3 - 2 * m)
        body = np.clip(h * 1.6, 0, 1)[..., None]; fine = clean - np.stack([gauss(clean[..., q], 2.2) for q in range(3)], -1); fine = np.clip(fine, -26, 26); base = clean * (1 - body * .8) + gauss(clean @ Y, 2.2 * K)[..., None] * body * .8 + fine * body * .85
        P = base + S[..., None]; New[my * K:(my + H) * K, mx * K:(mx + W) * K] = dst * (1 - m[..., None]) + P * m[..., None]
    New = New.clip(0, 255); shift = (New - T).mean((0, 1)); print('mean moves by', shift.round(3)); out = bytearray(raw); off = 128; E, s = New - T, n
    while True:
        m = max(1, (s + 3) // 4); size = m * m * 16; L = decode(raw[off:off + size], s) if s >= 4 else None
        if L is None or s < 32: break
        V = (L + E).clip(0, 255); t = np.abs(E).max(-1).reshape(m, 4, m, 4).max((1, 3)) > .75; J, I_ = np.nonzero(t); blk = np.stack([V[4 * j:4 * j + 4, 4 * i:4 * i + 4].reshape(16, 3) for j, i in zip(J, I_)]); code = encode(blk)
        for j, i, q in zip(J, I_, code): p = off + (j * m + i) * 16 + 8; out[p:p + 8] = q.tobytes()
        print(f'level {s}: {len(J)} of {m * m} blocks coded again'); off += size; E = box(E.transpose(2, 0, 1), 2).transpose(1, 2, 0); s //= 2
    open(sys.argv[3], 'wb').write(out)
