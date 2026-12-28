"""The box with the song title, four times as large: music_bar.py <game's musicbar.dds> <out.png> [scale]
The game's picture is 512x64 with the box in its left half. Frame, bands, bars, speaker and waves are drawn anew
from their measured places; the blurred photo behind them is the game's own, without the lines, enlarged."""
import sys
import numpy as np
from PIL import Image, ImageDraw

src = Image.open(sys.argv[1]).convert("RGBA"); W, H = src.size; out = int(sys.argv[3]) if len(sys.argv) > 3 else 4; S = out * 4      # drawn at S, shrunk to out
P = np.asarray(src).astype(np.float32)
BOX = [(3, 3), (265, 3), (265, 30), (243, 52), (3, 52)]; INNER = [(5, 5), (263, 5), (263, 29.2), (242.2, 50), (5, 50)]; Y0, Y1 = 5, 50


def layer(draw_it, s=S):
    im = Image.new("L", (W * s, H * s)); draw_it(ImageDraw.Draw(im), s); return im
def poly(pts): return lambda d, s: d.polygon([(x * s, y * s) for x, y in pts], fill=255)
def slant(lo, hi, y0=Y0, y1=Y1): return [(lo - y0, y0), (hi - y0, y0), (hi - y1, y1), (lo - y1, y1)]      # between x + y = lo and hi
def line(a, b, w): return lambda d, s: d.line([(a[0] * s, a[1] * s), (b[0] * s, b[1] * s)], fill=255, width=max(1, round(w * s)))
def ring(r, w, c=(232, 26)): return lambda d, s: d.arc([(c[0] - r - w / 2) * s, (c[1] - r - w / 2) * s, (c[0] + r + w / 2) * s, (c[1] + r + w / 2) * s], -90, 90, fill=255, width=max(1, round(w * s)))


BANDS = [slant(-20, 26.5), slant(80, 131), slant(184.5, 235.5)]
EDGES = [slant(k - .55, k + .55) for k in (27.6, 83.2, 132.2, 187.6, 236.7)]
BARS = [slant(a, b, y, y + h) for a, b in ((-30, 24), (85.5, 129), (190, 233.5)) for y, h in ((14, 3), (25, 4), (37, 4))]
SPEAKER = [[(209, 19), (219, 19), (219, 33), (209, 33)], [(219, 20.8), (231, 10), (231, 42.2), (219, 31.4)]]
WAVES = [(4.9, 1.3), (10, 1.3), (16.2, 1.3), (22.2, 1.2), (30.4, 1.2)]
SCRATCH = [((26, 5), (97, 28.6), 1.0, .22), ((85, 25), (97, 28.6), .9, .35), ((97, 28.6), (136, 41), 1.4, .08), ((8, 31.6), (60, 48), .8, .15), ((114, 19.5), (172, 46), .8, .17), ((136, 9.6), (160, 22.5), .7, .09), ((162, 38), (170, 41), .9, .4)]

# the photo without what is drawn anew: masked places are filled from around them
m = layer(lambda d, s: [f(d, s) for f in [poly(p) for p in EDGES + BARS + SPEAKER] + [ring(r, w + 1.2) for r, w in WAVES] + [line(a, b, w + 1.5) for a, b, w, _ in SCRATCH]], 8).resize((W, H), Image.BOX)
ok = (np.asarray(m) < 30).astype(np.float32); yy, xx = np.mgrid[0:H, 0:W]; ok *= (xx >= 6) & (xx < 262) & (yy >= 7) & (yy < 48) & (xx + yy < 288)
def blur(a, r):
    n = int(3 * r) + 1; k = np.exp(-(np.arange(-n, n + 1) / r) ** 2 / 2); k /= k.sum()
    for ax in (0, 1): a = np.apply_along_axis(lambda v: np.convolve(v, k)[n:-n], ax, a)
    return a.astype(np.float32)
photo = np.zeros((H, W, 3), np.float32); left = np.ones((H, W, 1), np.float32)
for r in (1.2, 2.5, 5, 12, 40):
    c = blur(np.dstack([P[..., :3] * ok[..., None], ok]).astype(np.float32), r); w = np.clip(c[..., 3:] * 4, 0, 1); photo += left * w * c[..., :3] / np.maximum(c[..., 3:], 1e-4); left *= 1 - w
def big(a, size): return np.stack([np.asarray(Image.fromarray(a[..., k]).resize(size, Image.BICUBIC)) for k in range(a.shape[-1])], -1)
N = (W * out, H * out); rgb = big(photo, N); rgb += (np.random.default_rng(1).normal(0, 1.1, (N[1], N[0], 1))).astype(np.float32); alpha = np.full((N[1], N[0]), 204, np.float32)
def cover(*fs): return np.asarray(layer(lambda d, s: [f(d, s) for f in fs]).resize(N, Image.BOX)).astype(np.float32) / 255


def paint(c, light, a):
    global rgb, alpha
    rgb = rgb + c[..., None] * light * (200 - rgb); alpha = alpha + c * (a - alpha)


paint(cover(*map(poly, BANDS)), 0, 187)
for a, b, w, t in SCRATCH: paint(cover(line(a, b, w)), t, 204) if t > .3 else paint(cover(line(a, b, w)) * 1.0, t, 200)
paint(cover(*map(poly, BARS)), .28, 170); paint(cover(*map(poly, EDGES)), .30, 172); paint(cover(*map(poly, SPEAKER)), .38, 170)
paint(cover(*[ring(r, w) for r, w in WAVES], line((231.5, 26), (233, 26), 1.4)), .33, 175)
# the frame: orange, its inner half pale at the left, at the right and along part of the long sides
inner, box, core = cover(poly(INNER)), cover(poly(BOX)), cover(poly([(4, 4), (264, 4), (264, 29.6), (242.6, 51), (4, 51)]))
x = (np.arange(N[0]) + .5) / out; pale = np.clip(np.maximum((76 - x) / 22, (x - 180) / 22), 0, 1)[None, :, None] * np.ones((N[1], 1, 1)); yy, xx = np.mgrid[0:N[1], 0:N[0]] / out
pale = pale * np.clip((292.2 - xx - yy)[..., None], 0, 1) * core[..., None]; frame = np.array([241, 174, 22]) * (1 - pale) + np.array([255, 244, 205]) * pale
rgb = rgb * inner[..., None] + frame * (1 - inner[..., None]); alpha = (alpha * inner + 255 * (1 - inner)) * box
Image.fromarray(np.dstack([np.clip(rgb, 0, 255), np.clip(alpha, 0, 255)]).round().astype(np.uint8)).save(sys.argv[2])
