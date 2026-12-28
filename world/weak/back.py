"""derby: the top storey of the brown building (round sign, slanted glass) comes back from the enlarged original; oval: bright ridges that the original has not are taken down to it"""
import sys; import numpy as np
from PIL import Image, ImageDraw, ImageFilter
Image.MAX_IMAGE_PIXELS = None; rng = np.random.default_rng(3); Y = np.array([.299, .587, .114], np.float32)
def blur(a, s):
    r = int(3.5 * s + 1); k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * s * s)).astype(np.float32); k /= k.sum(); a = np.asarray(a, np.float32)
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(a.ndim)], 'edge'); a = sum(k[j] * (p[j:p.shape[0] - 2 * r + j] if ax == 0 else p[:, j:p.shape[1] - 2 * r + j]) for j in range(2 * r + 1))
    return a
def grain(h, w, s): n = blur(rng.normal(size=(h, w)), s); return (n / n.std())[..., None]
def save(n, im, N): Image.merge('RGBA', Image.fromarray(N.clip(0, 255).round().astype(np.uint8)).split() + (im.getchannel('A'),)).save(f'png/{n}-new.png', compress_level=3)
def derby(n):
    im = Image.open(f'png/{n}-pub.png'); N = np.asarray(im.convert('RGB')).copy(); V = np.asarray(Image.open(f'out/{n}.V2t.png').convert('RGB'))
    if 'sunset' in n: v = Image.open(f'png/{n}-orig.png').convert('RGB').crop((0, 0, 1024, 1024)).resize((4096, 4096), Image.BICUBIC); V = ((V.astype(np.uint16) + np.asarray(v)) // 2).astype(np.uint8); del v      # the enlarger drew a crack into the glass
    x0, y0, x1, y1 = 3560, 250, 3860, 360; h, w = y1 - y0, x1 - x0; S = 8; m = Image.new('L', (w * S, h * S)); d = ImageDraw.Draw(m)
    # the round sign: its four pieces drawn clean on the bare wall, places read off the original
    for q in ([(3603, 281), (3617, 280.5), (3626, 290), (3603, 291)], [(3628, 296), (3628, 311.5), (3619.5, 320), (3618, 320), (3618, 295.5)], [(3613, 326), (3598.5, 326), (3590, 317), (3613, 315.5)], [(3589, 311), (3589, 292.5), (3597, 284), (3599.5, 283.5), (3599.5, 311)]): d.polygon([((x - x0) * S, (y - y0) * S) for x, y in q], fill=255)
    m = blur(np.asarray(m.resize((w, h), Image.BOX), np.float32) / 255, .6)[..., None]; g = np.zeros((h, w), bool); g[276 - y0:331 - y0, 3585 - x0:3634 - x0] = True; gm = blur(g, 2)[..., None]
    W = np.zeros((h, w), np.float32); W[268 - y0:338 - y0, 3581 - x0:3840 - x0] = 1; W[:274 - y0, 3640 - x0:3805 - x0] = 0; W = blur(W, .8)[..., None]; W[:268 - y0 - 1] = 0
    # the building stands in strip 1 and, cut in two, at the end of strip 3 and the start of strip 4
    for T, t, put in ((V[y0:y1, x0:x1], N[285:330, 3630:3655], [(slice(y0, y1), slice(x0, x1), slice(0, w))]), (np.hstack([V[y0 + 2048:y1 + 2048, 3976:4096], V[y0 + 3072:y1 + 3072, :180]]), N[2333:2378, 4056:4076], [(slice(y0 + 2048, y1 + 2048), slice(3976, 4096), slice(0, 120)), (slice(y0 + 3072, y1 + 3072), slice(0, 180), slice(120, 300))])):
        T = T.astype(np.float32); t = t.astype(np.float32).mean((0, 1)); s = T[285 - y0:330 - y0, 3642 - x0:3658 - x0].mean((0, 1)); br = np.clip((T[..., 0] - T[..., 2]) / 30, 0, 1)[..., None] * .75      # brown walls take the tone the public picture gives this building
        L = T @ Y; white = np.median(T[g & (L > np.percentile(L[g], 88))], 0); wall = np.median(T[g & (L < np.percentile(L[g], 60))], 0)
        U = T * (1 - gm) + gm * (wall + (T - blur(T, 6)).clip(-6, 6) * .5); U = U * (1 - br) + br * U * (t / s); U = U * (1 - m) + white * m; k = min(1., L.mean() / 85); U = U + (U - blur(U, 1.2)) * .5 + (grain(h, w, .7) * 3.2 + grain(h, w, 1.6) * 1.8) * k
        for a, b, c in put: N[a, b] = (N[a, b] * (1 - W[:, c]) + U[:, c] * W[:, c]).clip(0, 255).round()
    # the pink building's sign (mirrored in the original too): its relief from the enlarged original on the public wall's own tone
    for a, b, c, d in ((2100, 301, 2241, 348), (2378, 303, 2484, 352), (2317, 1326, 2470, 1375), (2608, 1327, 2703, 1377)):
        q = np.s_[b - 40:d + 40, a - 40:c + 40]; v, p = V[q].astype(np.float32), N[q].astype(np.float32); m = np.zeros(v.shape[:2], np.float32); m[40:-40, 40:-40] = 1; m = blur(m, 2.5)[..., None]; x = blur(p, 9) + (v - blur(v, 14)) * 1.05 + (p - blur(p, 1.5)) * .7; N[q] = (p * (1 - m) + x * m).clip(0, 255).round()
    save(n, im, N)
def oval(n):
    im = Image.open(f'png/{n}-pub.png'); N = np.asarray(im.convert('RGB'), np.float32).copy(); o = Image.open(f'png/{n}-orig.png'); night = 'night' in n; cap = 1. if night else 3.
    O = np.asarray(o.convert('RGB').resize((4096, 4096), Image.BICUBIC), np.float32); a = (np.asarray(o.getchannel('A').resize((4096, 4096), Image.BILINEAR)) > 230).astype(np.float32); vis = np.asarray(im.getchannel('A')) > 8
    v = Image.open(f'out/{n}.V2t.png').convert('RGB'); v = np.asarray(v.resize((v.width // 2, v.height // 2), Image.BOX), np.float32); O[:v.shape[0], 1280:1280 + v.shape[1]] = v; del v
    for (x0, y0, x1, y1) in ((0, 60, 4096, 440), (0, 1090, 4096, 1470)):                                    # the far hills of the first two strips
        r = (slice(y0, y1), slice(x0, x1)); P, Q, A = N[r], O[r], a[r][..., None]; k = blur(A[..., 0], 2.5)[..., None]; E = blur((P - Q) * A, 2.5) / np.maximum(k, .02); D = P - (E - cap).clip(0) * (k > .02)
        ramp = np.clip((y1 - np.arange(y0, y1)) / 60, 0, 1)[:, None, None]; D = P + (D - P) * ramp
        h, w = D.shape[:2]; M = Image.new('L', (w, h)); d = ImageDraw.Draw(M)
        for q in ([(2540, 350), (2700, 300), (2880, 280), (3000, 285), (3130, 330), (3090, 395), (2900, 400), (2640, 415)], [(1560, 1325), (1600, 1270), (1740, 1225), (1880, 1215), (1960, 1250), (2030, 1330), (2010, 1385), (1880, 1375), (1760, 1360), (1770, 1440), (1690, 1450), (1540, 1400)]):
            d.polygon([(x - x0, y - y0) for x, y in q], fill=255)
        M = blur(np.asarray(M, np.float32) / 255, 11)[..., None] * (k > .5); H = P - blur(P, 2.2); H = H.clip(-9, 9) * .8; Q = blur(Q * A, 4) / np.maximum(blur(A[..., 0], 4)[..., None], .02) if night else Q; D = D * (1 - M) + (Q + H + grain(h, w, .7) * (.6 if night else 1.6)) * M
        N[r] = np.where(vis[r][..., None], D, P)
    save(n, im, N)
for n in sys.argv[1:]: (derby if 'derby' in n else oval)(n); print(n, flush=True)
