"""Draws a new plants.dds (4 x 4 sprites, 512 px each) by hand-written rules: grass blades, dock, small shrubs, a fern.
Every sprite keeps the average colour of the original one it replaces, so the baked plant colours still fit.
usage: plants_tex.py original-plants.dds out.png [cell]"""
import io, math, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
src, out = sys.argv[1], sys.argv[2]; CELL = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 512
SS = 3; W, H = int(CELL * 1.7) * SS // 2 * 2, CELL * SS; rng = np.random.default_rng(7)      # drawn in the proportions of the sprite in the world (1.7 : 1), then squeezed
U = H / 100.0                                                                                # one unit = 1 % of the height
def shade(c, k): return tuple(int(max(0, min(255, v * k))) for v in c) + (255,)
def mix(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))
class Sprite:
    def __init__(s): s.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def strip(s, pts, wid, col0, col1, k=1.0, fold=.22):
        """a tapering ribbon along pts with a lit and a shaded half; colours run from foot to tip"""
        n = len(pts); P = np.array(pts, float); T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-6)[:, None]; N = np.stack([-T[:, 1], T[:, 0]], 1)
        for i in range(n - 1):
            t = (i + .5) / (n - 1); c = mix(col0, col1, t); a, b = P[i], P[i + 1]; wa, wb = wid[i], wid[i + 1]
            for sgn, f in ((1, 1 + fold), (-1, 1 - fold)):
                s.d.polygon([tuple(a), tuple(a + N[i] * wa * sgn), tuple(b + N[i + 1] * wb * sgn), tuple(b)], fill=shade(c, k * f))
    def blade(s, x, L, lean, bend, w, c0, c1, k, foot=0.0, broken=False):
        n = 15; pts = []; a = lean; px, py = x, H - foot * U; st = L * U / (n - 1)
        for i in range(n):
            pts.append((px, py)); t = i / (n - 1); a2 = a + bend * t ** 1.5; a2 = a2 + 1.6 * np.sign(bend) if broken and t > .62 else a2; px += math.sin(a2) * st; py -= math.cos(a2) * st
        t = np.linspace(0, 1, n); s.strip(pts, w * U * (.55 + .45 * np.minimum(t * 5, 1)) * (1 - t ** 2.2) + .05 * U, c0, c1, k); return pts
    def leaf(s, x, y, L, a, w, c, k):
        n = 9; t = np.linspace(0, 1, n); dx, dy = math.sin(a), -math.cos(a); cur = rng.normal(0, .25); pts = [(x + (dx * q - dy * cur * q * q) * L * U, y + (dy * q + dx * cur * q * q) * L * U) for q in t]
        s.strip(pts, w * U * np.sin(np.pi * np.clip(t * .97 + .03, 0, 1)) ** .8 + .03 * U, mix(c, (0, 0, 0), .15), mix(c, (255, 255, 210), .08), k, .16)
    def stem(s, pts, w0, w1, c0, c1, k): s.strip(pts, np.linspace(w0, w1, len(pts)) * U, c0, c1, k, .3)
G0, G1, DRY, DARK = (46, 62, 22), (150, 160, 78), (186, 164, 100), (26, 34, 14)
def tuft(s, cx, spread, n, lo, hi, w=.62, dry=.2, back=.0, warm=0.0):
    order = np.sort(rng.random(n))
    for z in order:
        x = cx + rng.normal(0, 1) * spread * U * .42; o = (x - cx) / (spread * U + 1e-6); L = rng.uniform(lo, hi) * (1 - .25 * abs(o)); lean = o * .55 + rng.normal(0, .13); bend = np.sign(lean + rng.normal(0, .1)) * abs(rng.gamma(2.2, .33)); tip = mix(G1, DRY, rng.random() * (.4 + dry)) if rng.random() > dry else DRY; k = (.50 + .62 * z) * rng.uniform(.86, 1.14)
        s.blade(x, L, lean, bend, w * rng.uniform(.6, 1.25), mix(G0, DRY, .25 * dry + warm), tip, k, foot=-rng.random() * 1.0, broken=rng.random() < .05)
def seeds(s, cx, spread, n, lo, hi, col):
    for z in np.sort(rng.random(n)):
        x = cx + rng.normal(0, 1) * spread * U * .4; pts = s.blade(x, rng.uniform(lo, hi), rng.normal(0, .12), rng.normal(0, .35), .26, mix(G0, DRY, .5), DRY, .6 + .5 * z); m = 26
        for q in range(m):
            t = .72 + .28 * q / m; i = min(int(t * (len(pts) - 1)), len(pts) - 2); f = t * (len(pts) - 1) - i; px = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f; py = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f; r = 1.9 * (1 - abs(q / m - .35)); s.leaf(px, py, r * rng.uniform(.8, 1.3), rng.normal(0, .55) + (-.5 if q % 2 else .5), .33, col, .7 + .5 * rng.random())
def fern(s, cx, n, lo, hi):
    fr = [(rng.random(), (i + .5) / n) for i in range(n)]; fr.sort()
    for z, u in fr:
        a = (u - .5) * 2.35 + rng.normal(0, .1); L = rng.uniform(lo, hi) * (1 - .18 * abs(a)); m = 30; px, py = cx + a * 2.2 * U, H + .5 * U; ang = a * .75; pts = [(px, py)]; angs = [ang]; bend = np.sign(a if abs(a) > .05 else rng.normal()) * rng.uniform(.75, 1.25)
        for i in range(1, m): t = i / (m - 1); ang = a * .75 + bend * t ** 1.7; px += math.sin(ang) * L * U / (m - 1); py -= math.cos(ang) * L * U / (m - 1); pts.append((px, py)); angs.append(ang)
        base = mix((44, 74, 26), (92, 122, 48), rng.random()); base = mix(base, (160, 134, 66), .55) if rng.random() < .07 else base; k = .42 + .7 * z
        s.stem(pts, .45, .12, (70, 58, 30), (110, 120, 60), k)
        for i in range(4, m):
            t = i / (m - 1); ln = L * .235 * math.sin(math.pi * min(1, (t - .06) * 1.02) ** .72) + .4
            for sd in (-1, 1):
                pa = angs[i] + sd * (1.22 - .35 * t) + rng.normal(0, .04); kk = k * (1.08 if sd * math.cos(angs[i]) < 0 else .86) * rng.uniform(.9, 1.1); q = 14; x0, y0 = pts[i]; dr = .16 * sd
                for j in range(1, q):        # a pinna is a row of small lobes
                    tt = j / (q - 1); aa = pa + dr * tt * tt; xx, yy = x0 + math.sin(aa) * ln * U * tt, y0 - math.cos(aa) * ln * U * tt; lob = (1.45 * (1 - tt ** 1.6) + .30) * min(1, ln / 9 + .35)
                    for e in (-1, 1): s.leaf(xx, yy, lob * 1.2, aa + e * .95, lob * .36, base, kk * (1.07 if e < 0 else .93))
                s.stem([(x0, y0), (x0 + math.sin(pa) * ln * U * .95, y0 - math.cos(pa) * ln * U * .95)], .10, .04, mix(base, (0, 0, 0), .25), base, kk)
def shrub(s, cx, spread, n, hi, leafc, berry=None, lw=.36, ll=2.6):
    todo = []
    def grow(x, y, a, L, w, dep, z):
        m = 7; pts = [(x, y)]
        for i in range(m): a += rng.normal(0, .10) - a * .02; x += math.sin(a) * L * U / m; y -= math.cos(a) * L * U / m; pts.append((x, y))
        todo.append((z, "s", pts, w))
        for i in range(1, m + 1):
            for _ in range(2 if dep else 1):
                if dep and rng.random() < .85: todo.append((z + rng.normal(0, .08), "l", pts[i], a + rng.choice([-1, 1]) * rng.uniform(.4, 1.3), rng.uniform(.75, 1.25)))
        if dep < 3:
            for _ in range(int(rng.integers(2, 4))): i = int(rng.integers(3, m + 1)); grow(*pts[i], a + rng.choice([-1, 1]) * rng.uniform(.25, .75), L * rng.uniform(.5, .72), w * .6, dep + 1, z + rng.normal(0, .1))
    for i in range(n): u = (i + .5) / n * 2 - 1; grow(cx + u * spread * U * .45, H + .5 * U, u * .75 + rng.normal(0, .12), hi * rng.uniform(.34, .5), .42, 0, rng.random())
    todo.sort(key=lambda q: q[0])
    for e in todo:
        k = float(np.clip(.55 + .55 * e[0], .4, 1.2))
        if e[1] == "s": s.stem(e[2], e[3], e[3] * .6, (64, 44, 30), (104, 74, 48), k)
        else: c = mix(leafc[0], leafc[1], rng.random()); c = mix(c, leafc[2], .8) if rng.random() < .10 else c; s.leaf(*e[2], ll * e[4], e[3], ll * lw * e[4], c, k * rng.uniform(.8, 1.2))
    if berry:
        for e in todo:
            if e[1] == "l" and rng.random() < .05: x, y = e[2]; r = .55 * U; s.d.ellipse([x - r, y - r, x + r, y + r], fill=shade(berry, .9)); s.d.ellipse([x - r * .6, y - r * .7, x, y - r * .1], fill=shade(mix(berry, (255, 255, 255), .4), 1))
def fireweed(s, cx, spread, n, lo, hi, col, tip=(255, 220, 235)):
    for z in np.sort(rng.random(n)):
        x = cx + rng.uniform(-1, 1) * spread * U * .5; L = rng.uniform(lo, hi); m = 40; a = rng.normal(0, .08); b = rng.normal(0, .22); px, py = x, H + .5 * U; pts = [(px, py)]
        for i in range(1, m): a2 = a + b * (i / m) ** 1.5; px += math.sin(a2) * L * U / m; py -= math.cos(a2) * L * U / m; pts.append((px, py))
        k = .6 + .5 * z; s.stem(pts, .42, .14, (84, 56, 40), (140, 84, 66), k)
        for i in range(4, int(m * .66)):
            for sd in (-1, 1): s.leaf(*pts[i], rng.uniform(5, 8) * (1 - .4 * i / m), a + sd * rng.uniform(.75, 1.25), .62, mix((66, 86, 34), (138, 140, 66), rng.random()), k * rng.uniform(.8, 1.15))
        for i in range(int(m * .62), m):
            t = (i / m - .62) / .38; r = 1.35 * (1 - t) + .35
            for _ in range(3 if t < .7 else 2):
                q = rng.uniform(-1.5, 1.5); xx, yy = pts[i][0] + math.sin(q) * r * 1.3 * U, pts[i][1] - math.cos(q) * r * .5 * U
                for g in range(4): s.leaf(xx, yy, r * .8, q + g * 1.57 + rng.normal(0, .3), r * .30, mix(col, tip, rng.random() * .4), k * rng.uniform(.75, 1.2))
RUST = [(180, 108, 56), (168, 98, 50), (188, 118, 62), (164, 100, 54)]; BRICK = [(152, 92, 68), (156, 88, 62), (144, 88, 64), (150, 96, 72)]; LEAF = [(70, 88, 40), (118, 128, 66), (160, 112, 60)]
def draw(row, col):
    """row = kind of plant, col = its four variants; they stay close to the originals, because 51,903 plants of the game use them too"""
    s = Sprite(); c = W / 2; sp = 62
    if row == 0:                                       # golden grass with a lot of rust-red dock: together with the pale shrubs of row 2 this is the warm colour of the track
        tuft(s, c, sp * 1.0, 120, 30, 82, w=.5, dry=.75); fireweed(s, c + (col - 1.5) * 6 * U, sp * 1.05, 8 + col % 2, 58, 98, RUST[col], (246, 170, 84)); fireweed(s, c - (col - 1.5) * 16 * U, sp * 1.1, 5, 40, 66, RUST[(col + 1) % 4], (240, 178, 96)); tuft(s, c, sp, 60, 14, 42, w=.5, dry=.65)
    elif row == 1:                                     # green grass
        if col < 3: [tuft(s, c + o * U, sp * .55, 95, 34, 94 - 6 * col, dry=.10 + .08 * col) for o in ((-28, 25) if col != 1 else (-32, 2, 34))]; tuft(s, c, sp * 1.05, 90, 14, 40, dry=.2)
        else: tuft(s, c - 14 * U, sp * .7, 170, 32, 97, w=.7, dry=.12); tuft(s, c + 34 * U, sp * .4, 70, 20, 56, dry=.3)
        for _ in range(3 * (col > 0)): x_, y_ = c + rng.uniform(-60, 60) * U, H - rng.uniform(34, 70) * U; [s.leaf(x_, y_, 2.3, g_ * 1.05 + rng.normal(0, .2), 1.0, (206, 176, 40), rng.uniform(.8, 1.1)) for g_ in range(6)]      # a few yellow flowers, as in the original
    elif row == 2:                                     # small shrubs: one green, two pale olive, one golden (this kind is 31,000 of the 52,000 plants of the game)
        if col == 0: shrub(s, c, sp * .85, 10, 80, LEAF, None, .42, 2.0); tuft(s, c, sp, 40, 10, 26, w=.45, dry=.4)
        elif col == 1: shrub(s, c, sp * 1.0, 9, 92, [(122, 114, 56), (182, 156, 84), (190, 128, 62)], None, .45, 1.8); tuft(s, c, sp, 50, 10, 34, w=.5, dry=.8)
        elif col == 2: shrub(s, c, sp * .95, 8, 88, [(108, 108, 50), (172, 150, 82), (178, 122, 60)], None, .44, 1.8); tuft(s, c, sp, 60, 12, 40, w=.5, dry=.8)
        else: shrub(s, c, sp * .95, 13, 94, [(170, 126, 56), (226, 180, 92), (238, 204, 124)], None, .5, 1.75); tuft(s, c, sp, 50, 10, 32, w=.5, dry=.9)
    else:                                              # tall straw grass with seeds and red sorrel
        tuft(s, c, sp * .95, 130, 26, 74, w=.5, dry=.55); seeds(s, c, sp * .9, 22 + 4 * col, 66, 98, [(204, 162, 88), (190, 144, 84), (210, 170, 96), (182, 134, 84)][col]); fireweed(s, c + (18 if col % 2 else -14) * U, sp * .8, 6, 54, 92, BRICK[col], (226, 150, 112))
    im = np.asarray(s.im.resize((CELL, CELL), Image.BOX)).astype(float); n = rng.normal(size=CELL * 2); k = lambda g: np.convolve(n, np.exp(-(np.arange(-3 * g, 3 * g + 1) / g) ** 2 / 2) / (2.5 * g) ** .5, "same")[CELL // 2:CELL // 2 + CELL]
    # the stalks end at very different heights: the foot is sunk 8 cm into the ground, so the ground cuts through the lowest 10 to 20 %, and where that part is dense the cut shows as a straight line
    foot = (np.clip(3.2 + 1.6 * k(6) + 1.2 * k(2), .6, 8) if row == 2 else np.clip(9 + 5 * k(7) + 7 * np.abs(k(2)) + 8 * np.abs(k(1)), 2, 36)) * CELL / 100; y = CELL - 1 - np.arange(CELL)[:, None]; im[..., 3] *= np.clip((y - foot[None]) / ((.012 if row == 2 else .05) * CELL), 0, 1); return im
def cell(job):
    global rng
    r, c, o = job; rng = np.random.default_rng(100 + 4 * r + c); q = o.shape[0] // 4; a = draw(r, c); al = a[..., 3:] / 255; m = (a[..., :3] * al).sum((0, 1)) / al.sum(); oc = o[r * q:(r + 1) * q, c * q:(c + 1) * q]; oa = oc[..., 3:] / 255; om = (oc[..., :3] * oa).sum((0, 1)) / oa.sum()
    rgb = a[..., :3] * (.5 * om / m + .5 * om.mean() / m.mean())            # brightness of the original, hue half ours
    rgb *= np.array([(.95, .92, .84), (1.02, 1.02, 1.0), (.79, .77, .67), (.90, .87, .76)][r])                                                     # measured in the game on lit plants: as bright as the old ones
    pre = Image.fromarray(np.uint8(np.clip(np.dstack([rgb * al, al * 255]), 0, 255))); fill = np.zeros_like(rgb); wsum = np.zeros_like(al)      # colour under the clear parts: spread from the edge
    for sig in (2, 6, 20, 80):
        g = np.asarray(pre.filter(ImageFilter.GaussianBlur(sig))).astype(float); wt = 1e-3 ** (np.log2(sig)); fill += g[..., :3] * wt; wsum += g[..., 3:] / 255 * wt
    fill = np.where(wsum > 1e-12, fill / np.maximum(wsum, 1e-12), om); rgb = np.where(al > .02, rgb, fill); al2 = np.clip((al - .04) * 1.12, 0, 1); print(r, c, "cover original %.2f new %.2f" % (oa.mean(), al.mean()), om.round(), flush=True)
    return r, c, np.dstack([np.clip(rgb, 0, 255), al2 * 255]).astype(np.uint8)
def main():
    b = bytearray(open(src, "rb").read()); b[76] = 32; o = np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGBA")).astype(float); A = np.zeros((4 * CELL, 4 * CELL, 4), np.uint8)
    with Pool(int(os.environ.get("JOBS", 4))) as pool:
        for r, c, im in pool.imap_unordered(cell, [(r, c, o) for r in range(4) for c in range(4)]): A[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = im
    Image.fromarray(A).save(out); bg = Image.new("RGBA", (4 * CELL, 4 * CELL), (120, 118, 96, 255)); bg.alpha_composite(Image.fromarray(A)); bg.convert("RGB").save(out.replace(".png", "_view.jpg"), quality=92)
if __name__ == "__main__": main()
