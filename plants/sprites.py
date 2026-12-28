"""Redraws the small leaf pictures of trees and bushes with real needles and leaves, at the places, in the outline and in the colours of the original.
usage: sprites.py pine|bush orig.dds out.png [size] [needle size]      (pine: alpha_treesprite, alpha_treelod; bush: alpha_bushsprite, alpha_bushlod)
Nothing is invented about the layout: every needle or leaf starts inside the old outline and ends where the old outline ends (tips may stand out by about one old pixel)."""
import sys, io; import numpy as np; from PIL import Image, ImageDraw
kind, src, dst = sys.argv[1:4]; SIZE = int(sys.argv[4]) if len(sys.argv) > 4 else 2048; rng = np.random.default_rng(5)
b = bytearray(open(src, "rb").read()); b[76] = 32; o = np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGBA")).astype(np.float64); N = o.shape[0]; K = SIZE * 2 / N      # drawn at twice the size
def blur(a, s):
    r = int(3 * s + 1); k = np.exp(-(np.arange(-r, r + 1) / s) ** 2 / 2); k /= k.sum()
    for ax in (0, 1): a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, "valid"), ax, a)
    return a
A = o[..., 3] / 255; sol = np.clip((A - .15) / .5, 0, 1); w = sol + 1e-4; fill = np.stack([blur(o[..., c] * w, 1.2) / np.maximum(blur(w, 1.2), 1e-6) for c in range(3)], -1); C = o[..., :3] * sol[..., None] + fill * (1 - sol[..., None])      # colours carried over the outline
def at(a, x, y):                                       # bilinear, x and y in old pixels (centre of pixel 0 at .5)
    x = np.clip(np.asarray(x) - .5, 0, N - 1.001); y = np.clip(np.asarray(y) - .5, 0, N - 1.001); i, j = y.astype(int), x.astype(int); f, g = y - i, x - j
    if a.ndim == 3: f, g = f[..., None], g[..., None]
    return (a[i, j] * (1 - g) + a[i, j + 1] * g) * (1 - f) + (a[i + 1, j] * (1 - g) + a[i + 1, j + 1] * g) * f
im = Image.new("RGBA", (SIZE * 2, SIZE * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im); col = lambda c, k: tuple(int(v) for v in np.clip(np.asarray(c) * k, 0, 255)) + (255,)
def covered(): return np.asarray(im.getchannel("A").resize((N, N), Image.BOX)).astype(float) / 255
# ---- twigs: the ridge lines of thin places in the old picture are followed and drawn as tapered strips
U = N / (256 if kind == "pine" else 512) * (float(sys.argv[5]) if len(sys.argv) > 5 else 1); gs = blur(sol, .55); gx = np.gradient(gs, axis=1); gy = np.gradient(gs, axis=0); tens = lambda s: [blur(v, s) for v in (gx * gx, gy * gy, gx * gy)]; angle = lambda t: .5 * np.arctan2(2 * t[2], t[0] - t[1]) + np.pi / 2
jxx, jyy, jxy = tens(1.5 * U); ori = angle((jxx, jyy, jxy)); t1 = tens(.95); o1 = angle(t1); vec = np.dstack([np.cos(2 * o1), np.sin(2 * o1)]); coh = np.sqrt((t1[0] - t1[1]) ** 2 + 4 * t1[2] ** 2) / (t1[0] + t1[1] + 1e-4)
thick = blur(sol, 1.9); green = blur(C[..., 1] - np.maximum(C[..., 0], C[..., 2]) * (1.0 if kind == "pine" else .98), .8); thin = np.clip((.60 - thick) / .15, 0, 1) * sol * (np.clip((8.0 - green) / 4, 0, 1) if kind == "pine" else 1); seen = np.zeros((N, N), bool); twig = np.zeros((N, N))
def twigs(k, minlen):
    lines = []
    for f in np.argsort(-(thin * coh), axis=None):
        i, j = divmod(int(f), N)
        if thin[i, j] * coh[i, j] < .22: break
        if seen[i, j]: continue
        half = []
        for sg in (1, -1):
            x, y = j + .5, i + .5; v = at(vec, x, y); a = np.arctan2(v[1], v[0]) / 2 + (np.pi if sg < 0 else 0); h = []
            for _ in range(200):
                q = np.array([-.5, -.25, 0, .25, .5]); g = at(gs, x - np.sin(a) * q, y + np.cos(a) * q) - .06 * abs(q); m = q[np.argmax(g)] * .6; x -= np.sin(a) * m; y += np.cos(a) * m      # back onto the ridge
                if at(gs, x, y) < .27 or not (1 < x < N - 1 and 1 < y < N - 1) or (len(h) > 3 and seen[int(y), int(x)]): break
                h.append((x, y)); v = at(vec, x, y); b_ = np.arctan2(v[1], v[0]) / 2; b_ += np.pi * round((a - b_) / np.pi)
                if abs(b_ - a) > 1.0: break
                a += (b_ - a) * .6; x += np.cos(a) * .5; y += np.sin(a) * .5
            half.append(h)
        L = half[1][::-1] + half[0][1:]
        for x, y in L: seen[max(0, int(y - .3)):int(y + .3) + 1, max(0, int(x - .3)):int(x + .3) + 1] = True
        if len(L) * .5 >= minlen * U: lines.append(np.array(L))
    for l in lines:
        for _ in range(4): l[1:-1] = l[1:-1] * .5 + (l[:-2] + l[2:]) * .25      # no stairs
        g = np.gradient(l, axis=0); g /= np.maximum(np.hypot(*g.T), 1e-6)[:, None]; n = np.c_[-g[:, 1], g[:, 0]]; wd = np.clip(at(thick, l[:, 0], l[:, 1]) * 1.9, .45, 1.15) * U ** .5 * .5; e = np.minimum(np.arange(len(l)), np.arange(len(l))[::-1]) / 4; wd = wd * np.clip(.35 + e, 0, 1); kk = rng.uniform(.85, 1.15)
        for q0 in range(len(l) - 1):
            c = at(C, l[q0, 0], l[q0, 1]); A0, A1 = l[q0], l[q0 + 1] + g[q0] * .1; up = -1 if n[q0, 1] > 0 else 1
            for s0, s1, kc in ((-1, 1, .72), (.05, .9, 1.35)): d.polygon([tuple(float(v * K) for v in P) for P in (A0 + n[q0] * wd[q0] * s0 * up, A1 + n[q0 + 1] * wd[q0 + 1] * s0 * up, A1 + n[q0 + 1] * wd[q0 + 1] * s1 * up, A0 + n[q0] * wd[q0] * s1 * up)], fill=col(c, k * kc * kk))
        for x, y in l: twig[int(y), int(x)] = 1
    return lines
def march(x, y, a, L, lim=.50):                        # how far one gets from (x, y) in direction a inside the old outline
    s = np.arange(0, L, .35); v = at(A, x + np.cos(a) * s, y + np.sin(a) * s) < lim; return s[np.argmax(v)] if v.any() else L
if kind == "pine":
    def needle(x, y, a, L, wid, c, k):
        bend = rng.normal(0, .10); n = 5; t = np.linspace(0, 1, n); ang = a + bend * t; px = x + np.cumsum(np.cos(ang)) * L / n; py = y + np.cumsum(np.sin(ang)) * L / n; h = wid * np.array([.8, 1, .95, .7, .12]) / 2; nx, ny = -np.sin(ang), np.cos(ang)
        d.polygon([(float(u * K), float(v * K)) for u, v in zip(np.r_[px + nx * h, (px - nx * h)[::-1]], np.r_[py + ny * h, (py - ny * h)[::-1]])], fill=col(c, k)); e = .33                  # lit edge
        d.line([(float((u + q * h[i] * e) * K), float((v + r * h[i] * e) * K)) for i, (u, v, q, r) in enumerate(zip(px, py, nx, ny))][:4], fill=col(c, k * 1.35), width=max(1, int(wid * K * .3)))
    def tuft(x, y, n, k, Lmax):
        k *= rng.uniform(.88, 1.12); a0 = rng.uniform(0, 6.28); c0 = at(C, x, y)
        for q in range(n):
            a = a0 + q * 2.39996 + rng.normal(0, .2); L = min(march(x, y, a, Lmax), Lmax * rng.uniform(.6, 1.0)); L += rng.uniform(.0, .5) * U if rng.random() < .7 else rng.uniform(.6, 1.7) * U
            if L < 1.5 * U: continue
            m = at(C, x + np.cos(a) * L * .6, y + np.sin(a) * L * .6); up = 1 - .30 * np.sin(a); needle(x + np.cos(a) * .3, y + np.sin(a) * .3, a, L, rng.uniform(.15, .23) * U, c0 * .4 + m * .6, k * up * rng.uniform(.78, 1.22))
    tl = twigs(1.0, 3.5); fol = np.clip(sol - twig * (thick < .5), 0, 1); lum = C @ [.3, .59, .11]; score = blur(fol * (.6 + lum / 120), 1.5 * U); T = []
    order = np.argsort(-score, axis=None); used = np.zeros((N, N), bool); R = max(1, int(round(2.4 * U)))
    for f in order:                                    # tuft centres: bright thick places, at least 2.4 old pixels apart
        i, j = divmod(int(f), N)
        if score[i, j] < .10: break
        if used[i, j] or A[i, j] < .35 or (twig[i, j] > 0 and thick[i, j] < .42) : continue
        used[max(0, i - R):i + R + 1, max(0, j - R):j + R + 1] = True; T.append((j + .5 + rng.uniform(-.4, .4), i + .5 + rng.uniform(-.4, .4), score[i, j]))
    for layer, (k, n, L) in enumerate(((.55, 18, 6.4), (.95, 17, 6.0), (1.28, 11, 5.2))):      # dark needles behind, light ones in front
        for x, y, s in [T[q] for q in rng.permutation(len(T))]: tuft(x + rng.normal(0, .5), y + rng.normal(0, .5), n, k, L * U)
        if layer == 1:
            for _ in range(5):                         # places of the old picture still open
                miss = np.argwhere((fol - covered() > .62) & (gs > .55))
                if len(miss) < 40: break
                for i, j in miss[rng.permutation(len(miss))[:len(miss) // 6 + 1]]: tuft(j + .5, i + .5, 8, .85, 4 * U)
else:
    def leaf(x, y, a, L, wd, c, k):
        t = np.linspace(0, 1, 7); prof = np.sin(np.pi * t ** .72) ** 1.25 * wd / 2; prof[-1] = 0; bend = rng.normal(0, .18); ang = a + bend * (t - .3); px = x - np.cos(a) * L / 2 + np.cumsum(np.cos(ang)) * L / 7; py = y - np.sin(a) * L / 2 + np.cumsum(np.sin(ang)) * L / 7; nx, ny = -np.sin(ang), np.cos(ang)
        for s, q in ((1, 1.16), (-1, .84)): d.polygon([(float(u * K), float(v * K)) for u, v in zip(np.r_[px + s * nx * prof, px[::-1]], np.r_[py + s * ny * prof, py[::-1]])], fill=col(c, k * (q if ny[3] * s < 0 else 2 - q)))
        d.line([(float(u * K), float(v * K)) for u, v in zip(px, py)], fill=col(c, k * .72), width=max(1, int(.10 * U * K)))
    def put(x, y, k, s=1.0):
        a = float(at(ori, x, y)) if at(jxx + jyy, x, y) > 1e-4 else rng.uniform(0, 3.14)
        l1, l2 = march(x, y, a, 7 * U), march(x, y, a + np.pi, 7 * U); w1, w2 = march(x, y, a + np.pi / 2, 4 * U), march(x, y, a - np.pi / 2, 4 * U); x += np.cos(a) * (l1 - l2) / 2; y += np.sin(a) * (l1 - l2) / 2; L = np.clip(l1 + l2 + .9 * U, 2.4 * U, 6.0 * U) * s; wd = np.clip((w1 + w2) * .95, .8 * U, L * .46); a += rng.normal(0, .16)
        if np.sin(a) > 0 and rng.random() < .75: a += np.pi              # tips mostly up
        leaf(x, y, a, L, wd, at(C, x, y), k * rng.uniform(.82, 1.18))
    twigs(1.0, 7); score = blur(sol, .9 * U); used = np.zeros((N, N), bool); R = max(1, int(round(1.3 * U))); P = []
    for f in np.argsort(-score, axis=None):
        i, j = divmod(int(f), N)
        if score[i, j] < .2: break
        if used[i, j] or A[i, j] < .45: continue
        used[max(0, i - R):i + R + 1, max(0, j - R):j + R + 1] = True; P.append((j + .5, i + .5))
    for k, share in ((.80, 1.0), (1.12, .55)):
        for q in rng.permutation(len(P))[:int(len(P) * share)]: put(P[q][0] + rng.normal(0, .2), P[q][1] + rng.normal(0, .2), k, 1.0 if k < 1 else .85)
        if k < 1:
            for _ in range(4):
                miss = np.argwhere((sol - covered() > .68) & (gs > .5))
                if len(miss) < 60: break
                for i, j in miss[rng.permutation(len(miss))[:len(miss) // 5 + 1]]: put(j + .5, i + .5, .9, .7)
new = np.asarray(im.resize((SIZE, SIZE), Image.BOX)).astype(np.float64); al = new[..., 3] / 255; q = SIZE // N
# ---- same colour as the old picture when seen from afar: the mean of every neighbourhood of about 4 old pixels is carried over
small = lambda a: a.reshape(N, q, N, q).mean((1, 3)); s = 3.0 * N / 256; wa = blur(small(al), s); wo = blur(sol, s); f = np.ones((N, N, 3))
for c in range(3): f[..., c] = np.clip((blur(C[..., c] * sol, s) / np.maximum(wo, 1e-3)) / np.maximum(blur(small(new[..., c] * al), s) / np.maximum(wa, 1e-3), 1), .5, 1.8)
rgb = new[..., :3] * np.stack([np.asarray(Image.fromarray(f[..., c].astype(np.float32), "F").resize((SIZE, SIZE), Image.BICUBIC)) for c in range(3)], -1)
# colour of the open pixels: from the neighbours, so no dark rims
p = np.dstack([rgb * al[..., None], al]); lev = [p]
while lev[-1].shape[0] > 4: v = lev[-1]; lev.append((v[::2, ::2] + v[1::2, ::2] + v[::2, 1::2] + v[1::2, 1::2]) / 4)
for v, u in zip(lev[-2::-1], lev[:0:-1]): e = np.repeat(np.repeat(u, 2, 0), 2, 1); v += e * (np.clip(1 - v[..., 3:] * 1.0, 0, 1)) * 1e-3 * 0; z = v[..., 3] < 1e-3; v[z] = e[z] * 1e-3
rgb = p[..., :3] / np.maximum(p[..., 3:], 1e-9)
out = np.dstack([np.clip(rgb, 0, 255), al * 255]).round().astype(np.uint8); Image.fromarray(out, "RGBA").save(dst)
print(kind, N, "->", SIZE, "coverage old %.3f new %.3f" % ((A > 96 / 255).mean(), (al > 96 / 255).mean()), "outside the old outline %.3f" % ((al > .4) & (np.asarray(Image.fromarray(blur(sol, 1.0).astype(np.float32), "F").resize((SIZE, SIZE), Image.BICUBIC)) < .12)).mean())
