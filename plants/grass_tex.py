"""Grass pictures for the sheet of plants: single slim blades, bent and pointed, dark at the root and light at the tip, with gaps and an uneven top. Drawn four times as large, then made smaller.
Goes into the cells short 16 (512 x 128, page 1), long 16 (512 x 384, page 1, rows 3 and 4 with seed heads and dry ones) and medium 12 (512 x 256, page 2, rows 1 to 3); the rest of the sheet stays.
usage: grass_tex.py old-sheet.png new-sheet.png [look.jpg]"""
import os, sys, numpy as np; from PIL import Image, ImageDraw
Q = 4; rng = np.random.default_rng(77)
GREENS = np.array([[92, 128, 46], [104, 136, 50], [118, 146, 58], [84, 120, 50], [128, 148, 62], [110, 140, 44]], float); DRY = np.array([[178, 160, 92], [160, 140, 78], [150, 148, 84]], float)
def box(v, r):                                         # mean over 2 r + 1 pixels both ways
    for ax in (0, 1):
        c = np.cumsum(np.pad(v, [(r + 1, r) if a == ax else (0, 0) for a in (0, 1)], mode='edge'), ax, dtype=np.float64); n = v.shape[ax]; v = (np.take(c, range(2 * r + 1, 2 * r + 1 + n), ax) - np.take(c, range(n), ax)) / (2 * r + 1)
    return v.astype(np.float32)
def blade(d, m, x0, H, h, lean, bend, w, col, dark, base):
    """one blade: root at x0 on the lower edge, h high, leaning, bent over towards the tip; the half away from the light is darker"""
    n = 14; t = np.linspace(0, 1, n + 1); x = x0 + lean * h * t + bend * h * t ** 2.4; y = base - h * (t - .16 * abs(bend) * t ** 3); wd = w * np.where(t < .35, .80 + .57 * t, 1 - (np.maximum(t - .35, 0) / .65) ** 1.7) * .5; wd = np.maximum(wd, .16 * Q * (t < .97))
    dx, dy = np.gradient(x), np.gradient(y); ln = np.maximum(np.hypot(dx, dy), 1e-6); nx, ny = -dy / ln, dx / ln
    for k in range(n):
        tm = (t[k] + t[k + 1]) / 2; f = (.42 + .74 * tm ** .75) * dark; c0 = tuple(int(v) for v in np.clip(col * f * 1.10, 0, 255)); c1 = tuple(int(v) for v in np.clip(col * f * .80, 0, 255)); a, b = k, k + 1
        L = [(x[a] - nx[a] * wd[a], y[a] - ny[a] * wd[a]), (x[b] - nx[b] * wd[b], y[b] - ny[b] * wd[b])]; M = [(x[b], y[b]), (x[a], y[a])]; R = [(x[a] + nx[a] * wd[a], y[a] + ny[a] * wd[a]), (x[b] + nx[b] * wd[b], y[b] + ny[b] * wd[b])]
        d.polygon(L + M, fill=c0); d.polygon(R + M, fill=c1); m.polygon(L + R[::-1], fill=255)
    return x, y
def seeds(d, m, x, y, col, kind, w):
    """seed head on the upper part of a stalk: 0 dense spike, 1 loose panicle"""
    n = len(x) - 1; T = np.linspace(.66 if kind else .78, 1, 46 if kind else 34)
    for q, t in enumerate(T):
        a = t * n; i = min(int(a), n - 1); f = a - i; px, py = x[i] * (1 - f) + x[i + 1] * f, y[i] * (1 - f) + y[i + 1] * f; s = -1 if q % 2 else 1; r = (1 - abs((t - T[0]) / (1 - T[0]) - .4) * 1.1) * w * (2.6 * rng.uniform(.25, 1) if kind else .55); a_ = rng.uniform(.9, 1.7); ex, ey = px + s * r, py - r * a_; c = tuple(int(v) for v in np.clip(col * rng.uniform(.85, 1.2), 0, 255)); e = w * rng.uniform(.30, .46)
        if kind: d.line([(px, py), (ex, ey)], fill=c, width=2); m.line([(px, py), (ex, ey)], fill=255, width=2)
        for o in (d, m): o.ellipse([ex - e * .7, ey - e * 1.3, ex + e * .7, ey + e * 1.3], fill=c if o is d else 255)
def cell(W, Hh, n, wide, fan, tall, dry, heads, spread):
    """W x Hh picture of n blades. wide: blade width in final pixels, fan: how far the tuft opens, tall: lowest and highest blade against the height, spread: how far the roots reach over the width"""
    im = Image.new("RGB", (W * Q, Hh * Q), (70, 90, 38)); al = Image.new("L", im.size, 0); d, m = ImageDraw.Draw(im), ImageDraw.Draw(al); H = Hh * Q; order = np.linspace(0, 1, n)
    roots = (rng.permutation(n) + rng.random(n)) / n * 2 - 1; roots = np.sign(roots) * np.abs(roots) ** 1.1
    for q in range(n):
        u = roots[q]; x0 = (W * .5 + u * W * .5 * spread) * Q; top = rng.uniform(*tall) * (1 - .30 * abs(u) ** 2.2); h = H * top; lean = u * fan * rng.uniform(.5, 1.3) + rng.normal(0, .07); bend = np.clip(np.sign(lean + rng.normal(0, .12)) * rng.uniform(.02, .42), -.45, .45)
        reach = x0 + (lean + bend) * h; lim = W * Q * .985
        if reach > lim or reach < W * Q * .015: k_ = (np.clip(reach, W * Q * .03, W * Q * .97) - x0) / h / (lean + bend); lean, bend = lean * max(k_, 0), bend * max(k_, 0)
        col = (DRY[rng.integers(len(DRY))] if rng.random() < dry else GREENS[rng.integers(len(GREENS))] * rng.uniform(.88, 1.12)) * rng.uniform(.95, 1.05, 3); head = heads and rng.random() < heads; w = wide * Q * rng.uniform(.75, 1.25) * (.6 if head else 1)
        x, y = blade(d, m, x0, H, min(h * (1.15 if head else 1), H * .965), lean * (.6 if head else 1), bend * (.5 if head else 1), w, col if not head else DRY[rng.integers(len(DRY))] * .9, .66 + .40 * order[q], H + 3 * Q)
        if head: seeds(d, m, x, y, DRY[rng.integers(len(DRY))] * [.84, .78, .62], rng.integers(2), wide * Q * .95)
    return done(im, al, W, Hh)
def done(im, al, W, Hh):
    a = np.asarray(al, np.float32)[..., None] / 255; c = np.asarray(im, np.float32) * a; f = lambda v: np.stack([np.asarray(Image.fromarray(v[..., k]).resize((W, Hh), Image.BOX)) for k in range(v.shape[2])], 2); A, C = f(a), f(c); rgb = C / np.maximum(A, 1e-3); full = A[..., 0] > .15
    for r in (1, 2, 4, 8, 16, 32):                                       # colour of the blades runs on into the gaps, so that no dark rim shows and the small mips keep their colour
        k = [box(rgb[..., q] * full if q < 3 else full.astype(np.float32), r) for q in range(4)]; w_ = np.maximum(k[3], 1e-6); new = np.stack([k[q] / w_ for q in range(3)], 2); g = ~full & (k[3] > 1e-4); rgb[g] = new[g]; full = full | g
    return np.dstack([rgb, np.clip(A[..., 0] * 1.35, 0, 1) * 255])
def leaf(d, m, x, y, l, w, an, col):
    ux, uy = np.cos(an), np.sin(an); t = np.array([0, .25, .55, .8, 1]); r = np.array([.15, .8, 1, .6, 0]) * w / 2; mid = [(x + ux * l * a, y + uy * l * a) for a in t]
    for s_, f in ((-1, 1.10), (1, .82)): e = [(px - uy * q * s_, py + ux * q * s_) for (px, py), q in zip(mid, r)]; d.polygon(e + mid[::-1], fill=tuple(int(v) for v in np.clip(col * f, 0, 255))); m.polygon(e + mid[::-1], fill=255)
def own_plant(c, row):
    """one of the game's own plants drawn anew: same outline, same cover and at every height the same colour as in the old picture, but of single blades, stalks and leaves"""
    W, Hh = c.shape[1], c.shape[0]; al0 = c[..., 3].astype(np.float32) / 255; mask = al0 > .4; rows = np.nonzero(mask.sum(1) > 6)[0]; base = min(int(np.percentile(np.nonzero(mask)[0], 99.3)) + 2, Hh - 6); near, w0 = np.zeros((Hh, W, 3), np.float32), np.zeros((Hh, W), np.float32); al1 = al0 * ~((c[..., 0] > .95 * c[..., 1].astype(float)) & (c[..., 1] > 95)) if row == 1 else al0      # blades take no colour from the yellow flowers
    for r in (9, 24, 60, 150): b_ = box(al1, r); g_ = (w0 < .02) & (b_ >= .02); near[g_] = np.stack([box(c[..., k].astype(np.float32) * al1, r) / np.maximum(b_, 1e-4) for k in range(3)], 2)[g_]; w0 = np.where(g_, b_, w0)      # where the old picture is empty the colour of what is nearest
    near[w0 < .02] = (c[..., :3] * al0[..., None]).sum((0, 1)) / al0.sum()
    at = lambda x, y: near[int(np.clip(y, 0, Hh - 1)), int(np.clip(x, 0, W - 1))]; cx = (np.nonzero(mask)[1]).mean(); ys, xs = np.nonzero(mask); top = np.array([np.nonzero(mask[:, x])[0][0] if mask[:, x].any() else base for x in range(W)]); cols = np.nonzero(top < base - 40)[0]; hot = mask & (c[..., 0] > 1.18 * c[..., 1].astype(float)) & (np.arange(Hh)[:, None] < base - .35 * (base - rows[0])); hy, hx = np.nonzero(hot)
    im = Image.new("RGB", (W * Q, Hh * Q), tuple(int(v) for v in near[mask].mean(0))); al = Image.new("L", im.size, 0); d, m = ImageDraw.Draw(im), ImageDraw.Draw(al); B = base * Q; want = mask.mean()
    def stalk(tx, ty, w, col, dark, bent=.5):                            # from the root to the wished tip
        B1 = B - int(rng.uniform(0, 16) * Q); h = max(B1 - ty * Q, 30 * Q); x0 = (cx + (tx - cx) * rng.uniform(.45, .92) + rng.normal(0, W * .03)) * Q; go = np.clip((tx * Q - x0) / h, -1.6, 1.6); f = rng.uniform(.1, bent); return blade(d, m, x0, Hh * Q, h, go * (1 - f), go * f, w * Q, col, dark, B1)
    def twig(x, y, xs_, ys_, n, l, w):                                   # leaves left and right along a line
        for q, t in enumerate(np.linspace(.25, 1, n)):
            i = min(int(t * (len(xs_) - 1)), len(xs_) - 2); f = t * (len(xs_) - 1) - i; px, py = xs_[i] * (1 - f) + xs_[i + 1] * f, ys_[i] * (1 - f) + ys_[i + 1] * f; a = np.arctan2(ys_[i + 1] - ys_[i], xs_[i + 1] - xs_[i]) + (-1 if q % 2 else 1) * rng.uniform(.5, 1.1) * (1 - .5 * t); leaf(d, m, px, py, l * Q * rng.uniform(.75, 1.2) * (1.15 - .4 * t), w * Q * rng.uniform(.8, 1.2) * (1.15 - .4 * t), a, at(px / Q, py / Q) * rng.uniform(.85, 1.15))
    cover = lambda: (np.asarray(al.resize((W // 2, Hh // 2), Image.BOX)) > 96).mean(); q = 0
    while q < 420 and (q < 14 or q % 6 or cover() < want * (.35 if row == 2 else .62 if row != 1 else .92)):            # blades; the later ones lie in front, lighter and lower
        tx = int(rng.choice(cols)); ty = base - (base - top[tx]) * (rng.uniform(.18, .42) if row == 2 else rng.uniform(.45, 1) if row == 1 else rng.uniform(.30, .72)); k_ = at(tx, (ty + base) / 2); g_ = k_ * [.92, 1.04, .9] if row != 2 else k_; stalk(tx, ty, rng.uniform(3.2, 5.0) * (.72 if row == 1 else .85), g_ * rng.uniform(.9, 1.35), .75 + .3 * min(q / 60, 1)); q += 1
    if row in (0, 3) and len(hy):                                        # stalks with flower spikes where the old picture had them
        n = 0
        while n < 40 and (n < 9 or cover() < want):
            k = rng.integers(len(hy)); tx = hx[k]; ty = top[tx] + abs(rng.normal(0, 14)); k_ = rng.integers(len(hy)); hue = c[hy[k_], hx[k_], :3].astype(float); hue = hue * (at(tx, ty + 12) @ [.3, .59, .11] / max(hue @ [.3, .59, .11], 1)) ** .8; x, y = stalk(tx, ty, 3.4, at(tx, (ty + base) / 2) * 1.05, .95, .3)
            twig(None, None, x[:9], y[:9], 12, 24, 4.5); lo_ = rng.uniform(.52, .66) if row == 0 else rng.uniform(.58, .74); i_ = np.arange(len(x)) / (len(x) - 1)
            for t in np.sort(rng.uniform(lo_, 1, 75 if row == 0 else 50)): px, py = np.interp(t, i_, x), np.interp(t, i_, y); r = (1.25 - (t - lo_) / (1 - lo_)) * (5.5 if row == 0 else 4.0) * Q; e = rng.uniform(1.6, 2.7) * Q; ox, oy = px + rng.uniform(-1, 1) * r, py + rng.uniform(-.6, .6) * r; f = rng.uniform(.75, 1.3); d.ellipse([ox - e * .8, oy - e, ox + e * .8, oy + e], fill=tuple(int(v) for v in np.clip(hue * f, 0, 255))); m.ellipse([ox - e * .8, oy - e, ox + e * .8, oy + e], fill=255)
            n += 1
    if row == 2:                                                         # a shrub: thin branches with small leaves all over the old outline
        n, stems = 0, []
        while n < 320 and (n < 20 or cover() < want):
            k = rng.integers(len(ys)); tx, ty = xs[k], ys[k]
            if ty > base - 60: continue
            if n < 13:                                                   # the stems out of the ground
                h = B - rng.uniform(0, 12) * Q - ty * Q; x0 = (cx + (tx - cx) * rng.uniform(.25, .6) + rng.normal(0, 14)) * Q; go = np.clip((tx * Q - x0) / h, -2, 2); f = rng.uniform(.1, .5); x, y = blade(d, m, x0, Hh * Q, h, go * (1 - f), go * f, 3.2 * Q, np.array([92., 66, 46]), .9, ty * Q + h); stems.append((x, y)); i = 8
            else:                                                        # side branches from the stem that is nearest below
                best = min(((np.hypot(tx * Q - x[j], (ty * Q - y[j]) * .8) + (1e6 if y[j] < ty * Q + 14 * Q else 0), j, x, y) for x, y in stems for j in range(3, 13)), key=lambda v: v[0])
                if best[0] > 1e5: n += 1; continue
                x0, y0 = best[2][best[1]], best[3][best[1]]; h = y0 - ty * Q; go = np.clip((tx * Q - x0) / h, -3, 3); f = rng.uniform(-.5, -.1); x, y = blade(d, m, x0, Hh * Q, h, go * (1 - f), go * f, 1.9 * Q, np.array([92., 66, 46]), .95, y0); i = 3
            L_ = np.hypot(x[-1] - x[i], y[-1] - y[i]) / Q; twig(None, None, x[i:], y[i:], int(np.clip(L_ / 4.5, 7, 40)), 10, 4.8); n += 1
    if row == 1:                                                         # yellow flowers on thin stalks
        for _ in range(int(rng.integers(3, 7))):
            tx = int(rng.choice(cols)); x, y = stalk(tx, base - (base - top[tx]) * rng.uniform(.65, .95), 2.2, at(tx, base - 90) * 1.1, .95); r = rng.uniform(4.5, 6) * Q; a0 = rng.uniform(0, 6.3)
            for a in a0 + np.arange(5) * 2 * np.pi / 5: px, py = x[-1] + np.cos(a) * r * .8, y[-1] + np.sin(a) * r * .55; d.ellipse([px - r * .62, py - r * .5, px + r * .62, py + r * .5], fill=(int(158 * rng.uniform(.9, 1.08)), int(124 * rng.uniform(.9, 1.08)), 14)); m.ellipse([px - r * .62, py - r * .5, px + r * .62, py + r * .5], fill=255)
            d.ellipse([x[-1] - r * .35, y[-1] - r * .3, x[-1] + r * .35, y[-1] + r * .3], fill=(128, 84, 12))
    o = done(im, al, W, Hh); a1 = o[..., 3] / 255; ed = np.linspace(rows[0], base, 7); mids = (ed[:-1] + ed[1:]) / 2; ks = []
    for a_, b_ in zip(ed[:-1].astype(int), ed[1:].astype(int)): g0 = (c[a_:b_, :, :3] * al0[a_:b_, :, None]).sum((0, 1)) / max(al0[a_:b_].sum(), 1); g1 = (o[a_:b_, :, :3] * a1[a_:b_, :, None]).sum((0, 1)) / max(a1[a_:b_].sum(), 1); ks.append(np.clip(g0 / np.maximum(g1, 1), .5, 1.9) if a1[a_:b_].sum() > 200 else np.ones(3))
    o[..., :3] = np.clip(o[..., :3] * np.stack([np.interp(np.arange(Hh), mids, np.array(ks)[:, k]) for k in range(3)], 1)[:, None], 0, 255); m0 = (c[..., :3] * al0[..., None]).sum((0, 1)) / al0.sum(); m1 = (o[..., :3] * a1[..., None]).sum((0, 1)) / a1.sum(); o[..., :3] = np.clip(o[..., :3] * (m0 / m1), 0, 255); m1 = (o[..., :3] * a1[..., None]).sum((0, 1)) / a1.sum(); print(f"own plant row {row}: cover old {want:.3f} new {(a1 > .4).mean():.3f} | mean colour old {m0.round()} new {m1.round()}"); return o.round().astype(np.uint8)
info = []
def even(c, foot, tip, want=(92., 112., 46.)):                          # all grass pictures get the same mean colour as the shader shows it, so the three cards of a tuft fit together
    a = c[..., 3:] / 255; g = np.linspace(tip, foot, c.shape[0])[:, None, None]; mean = (c[..., :3] * a * g).sum((0, 1)) / a.sum(); k = (np.array(want) @ [.3, .59, .11]) / (mean @ [.3, .59, .11]); c[..., :3] = np.clip(c[..., :3] * k, 0, 255); info.append((c[..., 3] > 102).mean()); return c.round().astype(np.uint8)
if __name__ == "__main__":                                              # lawn_tex.py uses the functions above
    old, out = Image.open(sys.argv[1]).convert("RGBA"), sys.argv[2]; S = np.asarray(old).copy()
    for q in range(16 if os.environ.get("OWNPICS", "1") == "1" else 0): y0, x0 = q // 4 * 512, q % 4 * 512; S[y0:y0 + 512, x0:x0 + 512] = own_plant(S[y0:y0 + 512, x0:x0 + 512].copy(), q // 4)
    rng = np.random.default_rng(77)                                          # the grass itself stays as it was
    for q in range(16):                                                      # short lawn
        S[q // 4 * 128:q // 4 * 128 + 128, 2048 + q % 4 * 512:2560 + q % 4 * 512] = even(cell(512, 128, int(rng.integers(37, 41)), 6.4, .35, (.50, .97), .05 if q % 4 else .14, 0, .93), .70, 1.58)
    for q in range(12):                                                      # medium
        S[2048 + q // 4 * 256:2304 + q // 4 * 256, 2048 + q % 4 * 512:2560 + q % 4 * 512] = even(cell(512, 256, int(rng.integers(35, 41)), 6.0, .42, (.42, .97), .06 if q % 4 else .14, 0 if q < 9 else .05, .80), .70, 1.25)
    for q in range(16):                                                      # long, the last two rows with seed heads, one of them with more dry blades
        S[512 + q // 4 * 384:896 + q // 4 * 384, 2048 + q % 4 * 512:2560 + q % 4 * 512] = even(cell(512, 384, int(rng.integers(34, 41)), 6.0, .34, (.40, .97), (.06, .08, .08, .30)[q // 4], (0, 0, .10, .20)[q // 4], .62), .55, 1.20)
    Image.fromarray(S).save(out); print("cells", len(info), "covered share short %.2f medium %.2f long %.2f" % (np.mean(info[:16]), np.mean(info[16:28]), np.mean(info[28:])))
    if len(sys.argv) > 3:
        b = np.full((1500, 2048, 3), (74, 66, 40), np.float32); y = 0
        for y0, h in ((0, 256), (512, 384), (896 + 384, 384), (2048, 256)): c = S[y0:y0 + h, 2048:4096].astype(np.float32); a = c[..., 3:] / 255; b[y:y + h] = b[y:y + h] * (1 - a) + c[..., :3] * a; y += h + 4
        Image.fromarray(np.clip(b[:y], 0, 255).astype(np.uint8)).save(sys.argv[3], quality=92)
