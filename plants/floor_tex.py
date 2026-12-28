"""Second page of the plant sheet: what grows and lies on a forest floor, drawn here or cut from the game's own shrub and branch pictures (own redrawn versions).
Left half 4 x 4 pictures of 512 x 512: 0-3 ferns | 4 5 blueberry, 6 broad leaves, 7 young spruce | 8 9 leafy shrubs, 10 bare shrub, 11 flowers | 12-15 seen from above: leaves, needles and cones, twigs, moss.
Right half 4 x 4 of 512 x 256: 0-3 stones | 4 5 mushrooms, 6 7 moss cushions | 8 9 clover and sprouts, 10 11 small ferns | 12-15 flowers.   usage: floor_tex.py first-page.png bushbranch.dds treebranch.dds out.png photo-folder"""
import sys, numpy as np; from PIL import Image, ImageDraw, ImageEnhance
page = Image.open(sys.argv[1]).convert("RGBA"); BUSH, TREE = [Image.open(p).convert("RGBA") for p in sys.argv[2:4]]; S = 3; rng = np.random.default_rng(12)
def canvas(w, h): i = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); return i, ImageDraw.Draw(i)
def done(i, w, h):                                                     # colour runs on under the edges, so that no dark rim shows
    a = i.resize((w, h), Image.BOX if i.width % w == 0 else Image.LANCZOS); q = np.asarray(a).astype(np.float32); al = q[..., 3:] / 255; c = q[..., :3] * al; m = al.copy()
    for r in (2, 6, 20, 60): b = np.stack([np.asarray(Image.fromarray(v).resize((max(1, w // r), max(1, h // r)), Image.BOX).resize((w, h), Image.BILINEAR)) for v in np.moveaxis(np.concatenate([c, m], 2), 2, 0)], 2); f = m[..., 0] < .02; c[f] = b[f][:, :3]; m[f] = b[f][:, 3:]
    return Image.fromarray(np.concatenate([np.clip(c / np.maximum(m, 1e-3), 0, 255), q[..., 3:]], 2).astype(np.uint8))
col = lambda c, k: tuple(int(np.clip(v * k, 0, 255)) for v in c) + (255,)
def leaf(d, p, ang, l, w, c, k=1.0, vein=True):                        # pointed leaf from p along ang, two halves of different light
    a = np.array([np.cos(ang), -np.sin(ang)]); b = np.array([-a[1], a[0]]); t = np.linspace(0, 1, 9); o = np.sin(np.pi * t ** .8) * w / 2; P = p + a * l * t[:, None]; U, V = P + b * o[:, None], P - b * o[:, None]
    d.polygon([tuple(v * S) for v in np.r_[U, V[::-1]]], fill=col(c, k)); d.polygon([tuple(v * S) for v in np.r_[U, P[::-1]]], fill=col(c, k * 1.18))
    if vein and w > 5: d.line([tuple(p * S), tuple((p + a * l * .95) * S)], fill=col(c, k * 1.4), width=max(1, S // 2))
def fern(w, h, n, rs, scale=1.0):
    r = np.random.default_rng(rs); i, d = canvas(w, h); base = np.array([w / 2, h - 4.0]); F = sorted([(r.uniform(-1.25, 1.25), r.uniform(.72, 1.0)) for _ in range(n)], key=lambda f: -abs(f[0]) + r.uniform(0, .5))
    for q, (lean, ln) in enumerate(F):
        L = h * .98 * ln * scale; a = np.pi / 2 - lean * .55; p = base + [r.uniform(-12, 12) * w / 512, 0]; pts = [p.copy()]; k = .62 + .5 * q / n; g = np.array([98, 128, 48]) * r.uniform(.9, 1.1) * [r.uniform(.85, 1.25), 1, .9]; N = 46
        for s in range(N): a -= lean * .85 / N * (1 + s / N * 1.4); p = p + np.array([np.cos(a), -np.sin(a)]) * L / N; pts.append(p.copy())
        pts = np.array(pts); d.line([tuple(v * S) for v in pts], fill=col((112, 104, 52), k), width=int(2.4 * S))
        for s in range(5, N):
            t = s / N; e = pts[s + 1] - pts[s]; an = np.arctan2(-e[1], e[0]); pl = L * .23 * np.sin(np.pi * (t * .86 + .10)) ** .8
            for side in (-1, 1): leaf(d, pts[s], an + side * r.uniform(1.0, 1.25), pl * r.uniform(.9, 1.08), max(L / N * 1.05, 3), g, k * r.uniform(.86, 1.12) * (1.08 if side > 0 else .9), False)
    return done(i, w, h)
def twiggy(w, h, stems, leaves, ls, c, rs, berries=None, spread=.9):   # low shrub: branching stems with many small leaves
    r = np.random.default_rng(rs); i, d = canvas(w, h); tips = []
    def grow(p, a, l, th, dep):
        for s in range(6): q = p + np.array([np.cos(a), -np.sin(a)]) * l / 6; d.line([tuple(p * S), tuple(q * S)], fill=col((92, 74, 48), r.uniform(.7, 1.1)), width=max(1, int(th * S))); p = q; a += r.normal(0, .12); tips.append((p.copy(), a)) if dep < 3 else None
        if dep:
            for _ in range(r.integers(2, 4)): grow(p, a + r.normal(0, .55), l * r.uniform(.55, .85), th * .65, dep - 1)
    for s in range(stems): x = w * (.5 + r.uniform(-.30, .30)); grow(np.array([x, h - 2.0]), np.pi / 2 - (x / w - .5) * 2 * spread + r.normal(0, .2), h * r.uniform(.26, .36), 3.2 * w / 512, 3)
    for q in r.permutation(len(tips))[:leaves]: p, a = tips[q]; leaf(d, p, a + r.normal(0, 1.1), ls * r.uniform(.7, 1.2), ls * .55, np.array(c) * r.uniform(.8, 1.2) * [r.uniform(.85, 1.2), 1, 1], .60 + .55 * (1 - p[1] / h))
    for q in r.permutation(len(tips))[:0 if berries is None else 26]: p, _ = tips[q]; d.ellipse([*((p - 4) * S), *((p + 4) * S)], fill=col(berries, r.uniform(.8, 1.2)))
    return done(i, w, h)
def blades(d, w, h, n, hh, r, k=1.0):
    for _ in range(n): x = w * r.uniform(.12, .88); a = np.pi / 2 + r.normal(0, .3); leaf(d, np.array([x, h - 2.0]), a, h * hh * r.uniform(.5, 1), 7 * w / 512, (112, 132, 56), k * r.uniform(.6, 1.05), False)
def flowers(w, h, n, c, form, rs):
    r = np.random.default_rng(rs); i, d = canvas(w, h); blades(d, w, h, 60, .55, r)
    for _ in range(n):
        p = np.array([w * r.uniform(.15, .85), h - 2.0]); a = np.pi / 2 + r.normal(0, .10); l = h * r.uniform(.55, .92); z = w / 512
        for s in range(12): q = p + np.array([np.cos(a), -np.sin(a)]) * l / 12; d.line([tuple(p * S), tuple(q * S)], fill=col((96, 118, 52), .9), width=int(2.4 * S * z)); p = q; a += r.normal(0, .05); (s in (3, 5, 7)) and leaf(d, p, a + r.choice([-1, 1]) * .9, 36 * z, 10 * z, (104, 128, 50), .9)
        if form == "umbel":
            for _ in range(46): e = p + r.normal(0, 1, 2) * [21 * z, 7 * z]; u = r.uniform(2.6, 4.6) * z; d.ellipse([*((e - u) * S), *((e + u) * S)], fill=col(c, r.uniform(.75, 1.05)))
        elif form == "daisy":
            for q in range(13): an = q * 2 * np.pi / 13; e = p + np.array([np.cos(an), np.sin(an) * .6]) * 10 * z; u = np.array([5, 3.4]) * z; d.ellipse([*((e - u) * S), *((e + u) * S)], fill=col(c, r.uniform(.85, 1.05)))
            u = 4.5 * z; d.ellipse([*((p - u) * S), *((p + u) * S)], fill=col((214, 168, 44), 1))
        else:
            for q in range(20): e = p + np.array([np.cos(a), -np.sin(a)]) * -q * 5.4 * z + [r.uniform(-9, 9) * z * (.4 + q / 20), 0]; u = np.array([4.5, 6]) * z; d.ellipse([*((e - u) * S), *((e + u) * S)], fill=col(c, r.uniform(.7, 1.1)))
    return done(i, w, h)
def spruce(w, h, rs):
    r = np.random.default_rng(rs); i = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0)); T = TREE.width; arms = [TREE.crop([int(v * T) for v in b]) for b in ((.505, .01, .745, .25), (.755, .01, .99, .25), (.755, .255, .99, .49), (.255, .06, .39, .245))]; out = (135, 45, -45, 45)
    for q in range(64):
        t = q / 64; y = h * 2 * (.95 - .86 * t); l = w * (.98 * (1 - t) ** .85 + .07) * r.uniform(.8, 1.1); a = r.integers(0, 4); b = arms[a].resize((int(l * .72) + 4,) * 2, Image.LANCZOS); an = (0 if q % 2 else 180) + r.uniform(-10, 24) * (1 if q % 2 else -1); b = b.rotate(an - out[a], expand=True, resample=Image.BICUBIC); off = np.array([np.cos(np.radians(an)), -np.sin(np.radians(an))]) * l * .5; b = ImageEnhance.Brightness(b).enhance(.75 + .5 * t); i.alpha_composite(b, (max(0, int(w + off[0] - b.width / 2)), max(0, min(h * 2 - b.height, int(y + off[1] - b.height / 2)))))
    b = arms[0].resize((int(w * .30),) * 2, Image.LANCZOS).rotate(-45, expand=True); i.alpha_composite(b, (w - b.width // 2, 0)); return done(i, w, h)
def cut(im, box, w, h, k=1.0): a = im.crop([int(v * im.width) for v in box]); return done(ImageEnhance.Brightness(a).enhance(k), w, h)
def above(w, kind, rs):                                                # patch on the ground, denser in the middle
    r = np.random.default_rng(rs); i, d = canvas(w, w); at = lambda: np.clip(w / 2 + r.normal(0, w * .19, 2), 8, w - 8)
    if kind == "leaves":
        for _ in range(230): c = [(150, 96, 40), (172, 124, 48), (120, 78, 42), (178, 140, 62), (112, 104, 50), (142, 72, 34)][r.integers(6)]; leaf(d, at(), r.uniform(0, 6.3), r.uniform(26, 44), r.uniform(15, 25), c, r.uniform(.6, 1.12))
    if kind == "needles":
        for _ in range(5200): p, a, l = at(), r.uniform(0, 3.2), r.uniform(9, 20); e = np.array([np.cos(a), np.sin(a)]) * l; d.line([tuple(p * S), tuple((p + e) * S)], fill=col([(128, 84, 46), (150, 108, 60), (98, 66, 40), (112, 104, 56)][r.integers(4)], r.uniform(.65, 1.1)), width=int(1.7 * S))
        for _ in range(7):
            p, a = at(), r.uniform(0, 3.2)
            for q in range(15): e = p + np.array([np.cos(a), np.sin(a)]) * (q - 7) * 3.4; u = 9 * np.sin(np.pi * (q + 1) / 16.5) + 2; d.ellipse([*((e - u) * S), *((e + u) * S)], fill=col((126, 86, 52), .65 + .5 * (q % 2)))
    if kind == "twigs":
        for _ in range(9):
            b = [(.0, .5, .25, 1.0), (.25, .5, .49, 1.0), (.03, .22, .22, .5)][r.integers(3)]; a = BUSH.crop([int(v * BUSH.width) for v in b]); z = r.uniform(.45, .8) * w * S / a.height; a = a.resize((max(4, int(a.width * z)), int(a.height * z)), Image.LANCZOS).rotate(r.uniform(0, 360), expand=True, resample=Image.BICUBIC); p = (w / 2 + r.normal(0, w * .11, 2)) * S; i.alpha_composite(a, tuple(int(np.clip(p[k] - a.size[k] / 2, 0, max(0, w * S - a.size[k]))) for k in (0, 1))) if max(a.size) <= w * S else None
        for _ in range(700): p, a = at(), r.uniform(0, 3.2); e = np.array([np.cos(a), np.sin(a)]) * 13; d.line([tuple(p * S), tuple((p + e) * S)], fill=col((124, 88, 54), r.uniform(.6, 1.1)), width=int(1.6 * S))
    if kind == "moss":
        C = [at() for _ in range(16)]
        for _ in range(4200): c = C[r.integers(16)]; p = c + r.normal(0, 26, 2); t = np.hypot(*(p - c)) / 60; u = r.uniform(2.2, 4.8); d.ellipse([*((p - u) * S), *((p + u) * S)], fill=col((104, 122, 44), np.clip(1.15 - .4 * t, .5, 1.2) * r.uniform(.7, 1.15)))
    q = np.asarray(done(i, w, w)).copy(); y, x = np.mgrid[0:w, 0:w]; e = np.hypot(x - w / 2, y - w / 2) / (w / 2); q[..., 3] = (q[..., 3] * np.clip((1 - e) / .12, 0, 1)).astype(np.uint8); return Image.fromarray(q)
def stone(w, h, rs, n):
    r = np.random.default_rng(rs); im = np.zeros((h * 2, w * 2, 4), np.float32); y, x = np.mgrid[0:h * 2, 0:w * 2].astype(np.float32)
    no = lambda s, k: np.asarray(Image.fromarray(np.random.default_rng(k).random((int(h * 2 / s) + 2, int(w * 2 / s) + 2)).astype(np.float32)).resize((w * 2, h * 2), Image.BICUBIC)); rough = no(60, rs) * .5 + no(18, rs + 1) * .3 + no(5, rs + 2) * .2
    for q in range(n):
        cx, rx = w * 2 * r.uniform(.22, .78) if n > 1 else w, w * (r.uniform(.24, .5) if n > 1 else r.uniform(.62, .85)); ry = min(rx * r.uniform(.62, .95), h * 1.75); cy = h * 2 - ry * .30; u, v = (x - cx) / rx, (y - cy) / ry; e = np.abs(u) ** 2.3 + np.abs(v) ** 2.3 + (rough - .5) * .55; a = np.clip((1 - e) * 14, 0, 1); z = np.sqrt(np.clip(1 - e, 0, 1)); gx = np.gradient(rough, axis=1) * 9; k = np.clip(.42 + .5 * (-v * .7 - u * .35 * 0 + .25 * z) + gx + (rough - .5) * .5, .16, 1.15); m = np.clip((no(34, rs + 5) - .52) * 5, 0, 1) * np.clip(-v + .3, 0, 1); c = np.array([134, 130, 118])[None, None] * (1 - m[..., None] * .75) + np.array([92, 112, 40])[None, None] * m[..., None] * .75; im[..., :3] = im[..., :3] * (1 - a[..., None]) + c * k[..., None] * a[..., None]; im[..., 3] = np.maximum(im[..., 3], a * 255)
    return done(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), w, h)
def mushrooms(w, h, c, rs):
    r = np.random.default_rng(rs); i, d = canvas(w, h); blades(d, w, h, 30, .35, r, .8)
    for x in np.sort(r.uniform(.2, .8, 5)): p = np.array([w * x, h - 2.0]); l = h * r.uniform(.4, .8); u = l * r.uniform(.42, .6); d.polygon([tuple(v * S) for v in (p + [-u * .2, 0], p + [u * .2, 0], p + [u * .15, -l], p + [-u * .15, -l])], fill=col((196, 180, 146), r.uniform(.75, 1))); d.pieslice([*((p - [u, l + u * .7]) * S), *((p + [u, -l + u * .7]) * S)], 180, 360, fill=col(c, r.uniform(.8, 1.1))); d.pieslice([*((p - [u * .8, l + u * .62]) * S), *((p + [u * .2, -l + u * .5]) * S)], 180, 360, fill=col(c, 1.3))
    return done(i, w, h)
def cushion(w, h, rs):
    r = np.random.default_rng(rs); i, d = canvas(w, h)
    for _ in range(5200): x = r.normal(0, .19); t = np.clip(1 - (x / .47) ** 2, 0, 1); y = r.random() ** .7 * t * .82; u = r.uniform(1.6, 3.6); p = np.array([w * (.5 + x), h * (1 - y) - 2]); d.ellipse([*((p - u) * S), *((p + u) * S)], fill=col((102, 122, 42), (.5 + .8 * y) * r.uniform(.75, 1.2)))
    return done(i, w, h)
def sprouts(w, h, n, rs, clover):
    r = np.random.default_rng(rs); i, d = canvas(w, h)
    for _ in range(n):
        p = np.array([w * r.uniform(.08, .92), h - 2.0]); a = np.pi / 2 + r.normal(0, .4); l = h * r.uniform(.3, .8); q = p + np.array([np.cos(a), -np.sin(a)]) * l; d.line([tuple(p * S), tuple(q * S)], fill=col((98, 116, 54), .8), width=int(1.8 * S)); k = .6 + .5 * l / h
        for e in ((-1.9, 0, 1.9) if clover else (-1.1, 1.1, -.3, .4)): leaf(d, q, a + e, 21 if clover else 32, 18 if clover else 12, (92, 126, 48), k * r.uniform(.85, 1.15))
    return done(i, w, h)
# ---- plants from photographs on plain ground (RealVisXL on the lab, plants_gen.py), cut out and put together
G = sys.argv[5]
def photo(name, dark=False, cut_=1.0, solid=False, sat=.80):          # cut out of white or black ground, its colour without the ground's; cut_ = keep that much from the top (soil below goes)
    c = np.asarray(Image.open(f"{G}/{name}.png").convert("RGB")).astype(np.float32) / 255
    if dark: a = np.clip((c.max(2) - .10) / .16, 0, 1); f = c / np.maximum(a, .25)[..., None]
    else: bg = np.median(np.r_[c[:30].reshape(-1, 3), c[:500, :20].reshape(-1, 3), c[:500, -20:].reshape(-1, 3)], 0); q = c.min(2) + .35 * np.clip(c.min(2) - c.max(2) + .12, 0, .12) * 0; sat_ = c.max(2) - c.min(2); a = np.clip((bg.min() * .90 - q + .6 * np.maximum(sat_ - .06, 0)) / .26, 0, 1); f = np.clip((c - (1 - a)[..., None] * bg) / np.maximum(a, .2)[..., None], 0, 1)
    m = a > .5; keep = m.sum(1) > 3; y = np.nonzero(keep)[0]; m[y[0] + int((y[-1] - y[0]) * cut_):] = False; a = np.where(np.arange(1024)[:, None] < y[0] + int((y[-1] - y[0]) * cut_), a, 0)
    if solid:
        for r_ in np.nonzero(m.sum(1) > 20)[0]: x = np.nonzero(m[r_])[0]; k_ = slice(x[0], x[-1] + 1); in_ = np.minimum(np.clip((bg.min() * .84 - c[r_, k_].min(1)) / .08, 0, 1), np.clip((np.arange(x[-1] + 1 - x[0]) - 5) / 4, 0, 1) * np.clip((x[-1] - x[0] - np.arange(x[-1] + 1 - x[0]) - 5) / 4, 0, 1)); a[r_, k_] = in_; f[r_, k_] = c[r_, k_]
    y, x = np.nonzero(m.any(1))[0], np.nonzero(m.sum(0) > 2)[0]; g = f @ np.array([.3, .59, .11], "f4"); f = g[..., None] + (f - g[..., None]) * sat; return Image.fromarray((np.dstack([f, a]).clip(0, 1) * 255).astype(np.uint8)).crop((int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1))
def bend(im, c):                                                       # the tip moves sideways by c times the height
    q = np.asarray(im); h, w = q.shape[:2]; pad = int(abs(c) * h) + 2; o = np.zeros((h, w + 2 * pad, 4), np.uint8); 
    for y in range(h): t = 1 - y / h; x = pad + int(c * h * t * t); o[y, x:x + w] = q[y]
    return Image.fromarray(o)
def onto(i, im, ht, x, foot, ang=0.0, k=1.0, wide=1.0, c=0.0):         # stem foot at (x, foot), ht pixels tall, leaning by ang degrees
    z = ht / im.height; b = im.resize((max(2, int(im.width * z * wide)), max(2, int(ht))), Image.LANCZOS); b = bend(b, c) if c else b; s = 2 * int(np.hypot(*b.size)) + 4; q = Image.new("RGBA", (s, s), (0, 0, 0, 0)); q.paste(b, (s // 2 - b.width // 2, s // 2 - b.height)); q = q.rotate(-ang, resample=Image.BICUBIC); X, Y = int(x - s // 2), int(foot - s // 2); q = q.crop((max(0, -X), max(0, -Y), min(s, i.width - X), min(s, i.height - Y))); i.alpha_composite(ImageEnhance.Brightness(q).enhance(k), (max(0, X), max(0, Y)))
FERN = [photo(n) for n in ("fern_1", "fern_4", "fern_0", "bracken_1", "fern_3")]
def ferns(w, h, n, rs, spread=62, tall=.95):
    r = np.random.default_rng(rs); i = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0)); A = np.linspace(-1, 1, n) + r.normal(0, .08, n); order = np.argsort(-np.abs(A) + r.uniform(0, .6, n))
    for z, q in enumerate(order): l = 2 * h * tall * (1 - .30 * abs(A[q])) * r.uniform(.82, 1.0); l = min(l, (w * .97) / max(np.sin(np.radians(min(89, abs(A[q]) * spread + 16))), .3)); onto(i, FERN[r.integers(len(FERN))], l, w + A[q] * w * .05, 2 * h - 4, A[q] * spread, .55 + .50 * z / n, r.uniform(.50, .80), A[q] * .10)
    return done(i, w, h)
def patch_of(w, h, parts, n, rs, lo_, hi_, lean=14):                   # several copies side by side, the ones at the back darker and higher
    r = np.random.default_rng(rs); i = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0)); H_ = np.sort(r.uniform(lo_, hi_, n))[::-1]
    for z in range(n): b = parts[r.integers(len(parts))]; b = b.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < .5 else b; l = 2 * h * H_[z]; half = l * b.width / b.height / 2 + l * .12; x = r.uniform(min(half, w * .95), max(2 * w - half, w * 1.05)); onto(i, b, l, x, 2 * h - 3, r.normal(0, lean) * .6, .62 + .42 * z / n)
    return done(i, w, h)
def heads(name, at, dark_key, R=100):                                  # single flower heads out of a meadow photograph
    c = np.asarray(Image.open(f"{G}/{name}.png").convert("RGB")).astype(np.float32); out = []
    for x, y in at: x, y = int(x * 1024 / 296), int(y * 1024 / 296); q = c[max(0, y - R):y + R, max(0, x - R):x + R]; yy, xx = np.mgrid[0:q.shape[0], 0:q.shape[1]]; m = dark_key(q) * (np.hypot(yy - q.shape[0] / 2, xx - q.shape[1] / 2) < R * .97); out.append(Image.fromarray(np.dstack([q * .93, m * 255]).astype(np.uint8)))
    return out
def meadow(w, h, H_, n, size, rs):
    r = np.random.default_rng(rs); i, d = canvas(w, h); blades(d, w, h, 90, .62, r); z = w / 512
    for _ in range(n):
        p = np.array([w * r.uniform(.12, .88), h - 2.0]); a = np.pi / 2 + r.normal(0, .10); l = h * r.uniform(.50, .86)
        for s in range(12): q = p + np.array([np.cos(a), -np.sin(a)]) * l / 12; d.line([tuple(p * S), tuple(q * S)], fill=col((92, 112, 50), .8), width=int(2.2 * S * z)); p = q; a += r.normal(0, .05)
        b = H_[r.integers(len(H_))]; u = int(size * S * r.uniform(.8, 1.15)); b = b.resize((u, max(2, int(u * r.uniform(.55, 1.0)))), Image.LANCZOS); i.alpha_composite(b, (int(np.clip(p[0] * S - u / 2, 0, w * S - u)), int(np.clip(p[1] * S - b.height / 2, 0, h * S - b.height))))
    return done(i, w, h)
WH = heads("daisy_2", [(120, 40), (210, 30), (128, 90), (232, 88), (177, 140), (62, 165), (233, 222)], lambda q: np.clip((q.min(2) - 95) / 50, 0, 1) + np.clip((q[..., 0] - q[..., 2] - 90) / 40, 0, 1) * np.clip((q[..., 0] - 150) / 40, 0, 1) > .4, 92); YE = heads("buttercup_2", [(138, 93), (128, 142), (170, 140), (24, 66), (272, 53), (260, 140), (87, 243)], lambda q: np.clip((q[..., 0] - 140) / 50, 0, 1) * np.clip((q[..., 0] - q[..., 2] - 60) / 50, 0, 1) > .4, 72)
BIL = [photo("bilberry_5"), photo("bilberry_1", cut_=.80), photo("bilberry_2"), photo("bilberry_3")]; NET = [photo("nettle_5"), photo("nettle_1", cut_=.93), photo("raspberry_1", cut_=.80), photo("nettle_5")]; RASP = [photo("raspberry_1", cut_=.80), photo("raspberry_5", cut_=.62), photo("raspberry_0", cut_=.86)]; HEA = [photo("heather_1", cut_=.94)]; PAR = [photo(f"parsley_{q}", True) for q in (2, 4, 1)]; SPR = [photo("spruce_1", cut_=.86), photo("spruce_3", cut_=.86), photo("spruce_4", cut_=.84)]; ST = [photo(n, solid=True, sat=.7, cut_=c) for n, c in (("stone_3", .96), ("stone_5", .96), ("stone_1", .97), ("stones_3", .97))]; MU = [photo("mushroom_1", solid=False, cut_=.80)]
def one(w, h, im, tall=.97, x=.5): i = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0)); ht = min(2 * h * tall, 2 * w * .94 * im.height / im.width); onto(i, im, ht, 2 * w * x, 2 * h - 2); return done(i, w, h)
def row_(w, h, L_): i = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0)); [onto(i, im, 2 * h * t, 2 * w * x, 2 * h - 2 + int(t * 14), k=k) for im, t, x, k in L_]; return done(i, w, h)
P2 = Image.new("RGBA", (4096, 2048), (0, 0, 0, 0)); big = [ferns(512, 512, 9, 1), ferns(512, 512, 11, 2, 70), ferns(512, 512, 7, 3, 50), ferns(512, 512, 10, 4, 78, .85), patch_of(512, 512, BIL, 13, 5, .45, .92), patch_of(512, 512, BIL, 16, 6, .38, .80), patch_of(512, 512, NET, 9, 7, .45, .92, 10), row_(512, 512, [(SPR[0], .97, .5, 1.0), (SPR[2], .55, .22, .85), (SPR[1], .42, .78, .9)]), cut(BUSH, (.505, .005, .985, .495), 512, 512, 1.15), cut(BUSH, (.51, .505, .97, .998), 512, 512, 1.15), cut(BUSH, (.0, .505, .24, .998), 512, 512), patch_of(512, 512, PAR, 4, 9, .80, .97, 6), above(512, "leaves", 1), above(512, "needles", 2), above(512, "twigs", 3), above(512, "moss", 4)]
small = [one(512, 256, ST[0], .95), row_(512, 256, [(ST[1], .80, .34, 1.0), (ST[2], .55, .70, .95)]), one(512, 256, ST[3], .97), row_(512, 256, [(ST[2], .62, .30, .95), (ST[0], .50, .62, 1.0), (ST[1], .32, .84, .9)]), row_(512, 256, [(MU[0], .80, .38, .9), (MU[0].transpose(Image.FLIP_LEFT_RIGHT), .48, .74, .85)]), row_(512, 256, [(MU[0], .50, .25, .85), (MU[0], .66, .62, .9)]), patch_of(512, 256, HEA, 9, 1, .55, .95), patch_of(512, 256, BIL, 15, 2, .50, .95), sprouts(512, 256, 46, 1, True), patch_of(512, 256, RASP, 11, 3, .45, .92), ferns(512, 256, 11, 5, 80, .95), ferns(512, 256, 13, 6, 84, .95), meadow(512, 256, WH, 9, 34, 1), meadow(512, 256, YE, 11, 24, 2), patch_of(512, 256, HEA + RASP[:1], 7, 4, .60, .97), patch_of(512, 256, PAR, 7, 5, .60, .97, 6)]
for q, a in enumerate(big): P2.paste(a, (q % 4 * 512, q // 4 * 512))
for q, a in enumerate(small): P2.paste(a, (2048 + q % 4 * 512, q // 4 * 256))
o = Image.new("RGBA", (4096, 4096), (0, 0, 0, 0)); o.paste(page, (0, 0)); o.paste(P2, (0, 2048)); o.save(sys.argv[4], compress_level=1); b = Image.new("RGB", P2.size, (90, 110, 150)); b.paste(P2, (0, 0), P2); b.resize((2048, 1024), Image.LANCZOS).save(sys.argv[4][:-4] + "_look.jpg", quality=90)
