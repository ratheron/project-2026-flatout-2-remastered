"""Whole spruce branches for the crowns of bigtrees.py: the third star of the branch picture (own sharpened version), which no spruce of this track uses, makes way for two dense branches put together from the arms of the second star,
one seen from above (side twigs left and right) and one seen from the side (twigs hanging from it). The second star, the fans and the pine twig stay. Colour and brightness stay those of the star.
usage: frond_tex.py alpha_treebranch.dds out.png alpha_treesprite.dds"""
import sys, numpy as np; from PIL import Image, ImageDraw, ImageFilter
im = Image.open(sys.argv[1]).convert("RGBA"); T = im.width; rng = np.random.default_rng(3); W, H = int(.48 * T), int(.235 * T); K = 2
STAR = {"green": (.75, .25)}; BOX = {("green", 0): (.005, .505), ("green", 1): (.005, .755)}; SIDE = ((1, -1, 45), (1, 1, -45), (-1, 1, -135), (-1, -1, 135)); o = im.copy()
def arms(c):                                            # the four arms of a star, turned so that they point to the right, stem at the left edge in the middle
    out = []
    for sx, sy, deg in SIDE:
        x, y, h = c[0] * T, c[1] * T, .249 * T; a = im.crop([int(v) for v in (min(x, x + sx * h), min(y, y + sy * h), max(x, x + sx * h), max(y, y + sy * h))]); q = Image.new("RGBA", (int(h * 2),) * 2, (0, 0, 0, 0)); q.paste(a, (int(h + min(0, sx * h)), int(h + min(0, sy * h)))); q = q.rotate(-deg, resample=Image.BICUBIC); r = int(h); out.append(q.crop((r - 8, r // 5, 2 * r, r * 9 // 5)))
    return out
def fit(a):                                             # cut to what is there, the stem stays in the middle of the left edge
    m = np.asarray(a)[..., 3] > 40; x = np.nonzero(m.any(0))[0]; y = np.nonzero(m.any(1))[0]; c = a.height // 2; r = max(c - y[0], y[-1] - c) + 1; return a.crop((0, max(0, c - r), x[-1] + 2, min(a.height, c + r)))
for name, c in STAR.items():
    A = [fit(a) for a in arms(c)]; ref = np.concatenate([np.asarray(a).reshape(-1, 4) for a in A]).astype(float); ref = ref[ref[:, 3] > 128][:, :3].mean(0)
    for kind in (0, 1):
        i = Image.new("RGBA", (W * K, H * K), (0, 0, 0, 0)); y0 = H * K * (.5 if kind == 0 else .16)
        def put(a, ln, deg, x, y, k, slim=1.0):
            z = ln / a.width; b = a.resize((max(2, int(a.width * z)), max(2, int(a.height * z * slim * (1.25 if ln < W * K * .5 else 1)))), Image.LANCZOS); s = max(b.size) * 2 + 4; q = Image.new("RGBA", (s, s), (0, 0, 0, 0)); q.paste(b, (s // 2, s // 2 - b.height // 2)); q = q.rotate(deg, resample=Image.BICUBIC); p = np.asarray(q).astype(np.float32); p[..., :3] *= k; q = Image.fromarray(np.clip(p, 0, 255).astype(np.uint8)); X, Y = int(x - s // 2), int(y - s // 2); cx, cy = max(0, -X), max(0, -Y); q = q.crop((cx, cy, min(s, W * K - X), min(s, H * K - Y))); i.alpha_composite(q, (max(0, X), max(0, Y)))
        n = 24 if kind == 0 else 25; R = [a.height / 2 / a.width for a in A]
        for t in np.linspace(0, .8, 40): i.alpha_composite(Image.new("RGBA", (int(W * K * .022), max(2, int((7 - 6 * t) * K))), tuple(int(v * .8) for v in (46, 36, 24)) + (255,)), (int(W * K * (.005 + t)), int(y0 - 3 * K + 3 * K * t)))
        for layer in (0, 1):                            # darker twigs below, lighter ones above; every twig ends inside the outline of the branch, which runs to a point
            for q in range(n):
                t = (q + rng.uniform(.1, .9)) / n; x = W * K * (.01 + .84 * t); sg = 1 if q % 2 else -1; shape = min(1, .55 + t / .35) * (1 - .95 * max(0, t - .25) / .75) * rng.uniform(.74, 1.04); j = rng.integers(4)
                deg = sg * rng.uniform(40, 64) * (1 - .35 * t) if kind == 0 else -rng.uniform(48, 86) * (1 - .45 * t); sn, cs = np.sin(np.radians(abs(deg))), np.cos(np.radians(abs(deg)))
                put(A[j], min(H * K * (.48 if kind == 0 else .82) * shape / (sn + R[j] * cs), (W * K * .985 - x) / (cs + R[j] * sn)), deg, x, y0, (.68 if layer == 0 else 1.05) * rng.uniform(.88, 1.12))
        for a, r_, ln, d in ((A[0], R[0], .40, 1.5), (A[1], R[1], .33, -2)): put(a, W * K * ln, d, W * K * (.985 - ln), y0 + (0 if kind == 0 else H * K * .03), 1.05, .50)
        p = np.asarray(i.resize((W, H), Image.LANCZOS)).astype(np.float32); m = p[..., 3] > 128; p[..., :3] *= ref / p[m][:, :3].mean(0); y, x = np.mgrid[0:H, 0:W]; e = np.minimum.reduce([W - 1 - x, y, H - 1 - y]); p[..., 3] *= np.clip(e / 6, 0, 1); al = p[..., 3:] / 255; col, w = p[..., :3] * al, al.copy()
        for r in (3, 9, 30, 90): b = np.stack([np.asarray(Image.fromarray(v).resize((max(1, W // r), max(1, H // r)), Image.BOX).resize((W, H), Image.BILINEAR)) for v in np.moveaxis(np.concatenate([col, w], 2), 2, 0)], 2); f = w[..., 0] < .02; col[f] = b[f][:, :3]; w[f] = b[f][:, 3:]
        p[..., :3] = np.clip(col / np.maximum(w, 1e-3), 0, 255); bx = BOX[name, kind]; at = (int(bx[0] * T), int(bx[1] * T)); 
        if kind == 0: o.paste(Image.new("RGBA", (int(.492 * T), int(.493 * T)), tuple(int(v) for v in ref) + (0,)), (int(.002 * T), int(.502 * T)))
        o.paste(Image.fromarray(np.clip(p, 0, 255).astype(np.uint8)), at); print(name, kind, "covered", round(float(m.mean()), 2), "colour", ref.round())
# the first star (one single tree uses it, bigtrees.py moves that one to the second) makes way for three needle bunches of the pines, from the picture of the leaf sprites
SP = Image.open(sys.argv[3]).convert("RGBA"); q = SP.width; o.paste(Image.new("RGBA", (int(.497 * T), int(.4985 * T)), (58, 64, 30, 0)), (0, 0)); C = [SP.crop([int(v * q) for v in b]) for b in ((.53, .285, .995, .505), (.625, .48, 1.0, .715), (.58, .69, .965, .88), (.53, 0, .965, .32), (.255, .545, .50, .74), (.25, .725, .497, .845))]
for k, (a, b, c) in enumerate(((0, 2, 4), (3, 0, 5), (1, 2, 5))):
    W, H = int(.48 * T), int(.155 * T); i = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for j, (part, x, wd, z) in enumerate(((c, .02, .50, .72), (b, .42, .56, .78), (a, .06, .88, 1.0))): p = np.asarray(C[part].resize((int(W * wd), int(H * (.98 if j == 2 else .86))), Image.LANCZOS)).astype(np.float32); p[..., :3] *= z; i.alpha_composite(Image.fromarray(np.clip(p, 0, 255).astype(np.uint8)), (int(W * x), int(H * (.01 if j == 2 else (.10, .03)[j]))))
    p = np.asarray(i).astype(np.float32); y, x = np.mgrid[0:H, 0:W]; e = np.minimum.reduce([x, W - 1 - x, y, H - 1 - y]); p[..., 3] *= np.clip(e / 6, 0, 1); al = p[..., 3:] / 255; col, w = p[..., :3] * al, al.copy()
    for r in (3, 9, 30, 90): b_ = np.stack([np.asarray(Image.fromarray(v).resize((max(1, W // r), max(1, H // r)), Image.BOX).resize((W, H), Image.BILINEAR)) for v in np.moveaxis(np.concatenate([col, w], 2), 2, 0)], 2); f = w[..., 0] < .02; col[f] = b_[f][:, :3]; w[f] = b_[f][:, 3:]
    # only the piece that hangs together, and round ends instead of the straight borders of the cut-outs
    n1, n2 = (np.asarray(Image.fromarray(rng.random((max(2, H // s_), W // s_)).astype(np.float32)).resize((W, H), Image.BICUBIC)) for s_ in (T // 28, T // 90)); u, v = 2 * x / W - 1, 2 * y / H - 1; rr = (np.abs(u) ** 3 + np.abs(v) ** 3) ** (1 / 3); g_ = p[..., :3].mean(2) * (p[..., 3] > 60); fine = lambda s_: np.asarray(Image.fromarray(g_).resize((W // s_, H // s_), Image.BOX).resize((W, H), Image.BILINEAR)); g_ = np.clip((g_ - fine(T // 60)) / 22, -1.5, 1.5); p[..., 3] *= np.clip((1.12 - .42 * n1 - .16 * n2 + .13 * g_ - rr) * 14, 0, 1)      # bright needles reach out over the rim, dark gaps cut in
    s4 = Image.fromarray(((p[..., 3] > 90) * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BOX).point(lambda t: 255 if t > 60 else 0); best = None
    for sx, sy in zip(rng.integers(0, W // 4, 60), rng.integers(H // 16, H // 4 - H // 16, 60)):
        if s4.getpixel((int(sx), int(sy))) == 255: t4 = s4.copy(); ImageDraw.floodfill(t4, (int(sx), int(sy)), 128); m4 = np.asarray(t4) == 128; best = m4 if best is None or m4.sum() > best.sum() else best
    p[..., 3] *= np.clip(np.asarray(Image.fromarray((best * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).resize((W, H), Image.BILINEAR)) / 128., 0, 1)
    p[..., :3] = np.clip(col / np.maximum(w, 1e-3), 0, 255); o.paste(Image.fromarray(np.clip(p, 0, 255).astype(np.uint8)), (int(.005 * T), int((.006 + .163 * k) * T))); print("needles", k, "covered", round(float((p[..., 3] > 128).mean()), 2))
o.save(sys.argv[2], compress_level=1); b = Image.new("RGB", o.size, (120, 130, 150)); b.paste(o, (0, 0), o); b.resize((1400, 1400), Image.LANCZOS).save(sys.argv[2][:-4] + "_look.jpg", quality=88)
