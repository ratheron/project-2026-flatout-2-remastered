"""Builds the menus' track pictures from captures of the game (menus/track-shots).

From one capture per shot (5120x2160, the original's camera and vertical angle of view, so its middle 4:3 part is
the original's picture) this writes
- loading screens, tournament and event pictures: menu-pictures/<name>.jpg for fo2_menu.asi, and for the last
  two also the small files under the game's names that it can read without the plugin;
- the atlases with the small pictures (track choice, cups, events): each tile is the same part of the picture as in
  the game's atlas (docs/track-tiles.json, measured), and the slanted edges, shadows and hazard bands are drawn anew.

The loading screens stay as the game draws them. The others were taken by Bugbear with other light: their brightness is moved
a little and their colour cast most of the way to the original's (match; --no-match: not at all).

Needs Pillow and numpy. Atlases come as PNG, scripts/track-pictures.ps1 packs them as DDS.
"""

import argparse
import json
import pathlib

import numpy as np
from PIL import Image, ImageFilter

from fo2.menu_backgrounds import cut, write_tga

UNIT = 4            # pixels per layout unit: 512 units -> 2048 pixels, twice the game's
LUMA = np.array([0.299, 0.587, 0.114])
AREA = 664, 438     # the pictures of the areas (r_) are only known in this size, their tiles are measured on it


def load(path: pathlib.Path) -> Image.Image:
    if path.suffix != ".bgr":
        return Image.open(path).convert("RGB")
    w, h = np.fromfile(path, "<i4", 2)      # shot.asi: 16 bit per channel, blue first
    a = np.memmap(path, "<u2", "r", 8, (h, w, 3)).astype(np.float32) / 257
    noise = np.random.default_rng(1).random((h, w, 1), np.float32)      # 16 -> 8 bit without steps in the sky
    return Image.fromarray(np.clip(a[..., ::-1] + noise, 0, 255).astype(np.uint8))


def middle(im: Image.Image, size: tuple = (1024, 768)) -> tuple:
    """left edge and scale of the original's 4:3 picture (1024x768) in a wider one with the same height"""
    return (im.width - im.height * size[0] / size[1]) / 2, im.height / size[1]


OTHER_SKY = {"t_forest", "t_field"}     # the original shows another sky: its colours say nothing about ours
TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE = TO_XYZ.sum(1)


def lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0..1 -> CIE L, a, b"""
    v = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ TO_XYZ.T / WHITE
    f = np.where(v > 216 / 24389, np.cbrt(v), (v * 24389 / 27 + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def rgb(c: np.ndarray) -> np.ndarray:
    y = (c[..., 0] + 16) / 116
    f = np.stack([y + c[..., 1] / 500, y, y - c[..., 2] / 200], -1)
    v = np.where(f > 6 / 29, f**3, (116 * f - 16) * 27 / 24389) * WHITE @ np.linalg.inv(TO_XYZ).T
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def step(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


def light(c: np.ndarray) -> np.ndarray:
    """how much a colour counts for the cast: lights and midtones, and not the blue of the sky"""
    return step(c[..., 0], 15, 45) * step(c[..., 2], -14, 8)


def small(im: Image.Image) -> np.ndarray:
    """the original's 4:3 part, small, 0..1"""
    x, k = middle(im)
    return np.asarray(im.convert("RGB").resize((256, 192), Image.BOX, (x, 0, x + 1024 * k, im.height))) / 255.0


def match(im: Image.Image, original: Image.Image, cast: float = 0.7, most: float = 1.2, far: float = 14) -> tuple:
    """im with its light moved towards the original's; also the gamma and the shift of a and b.
    Brightness: a gamma, no further than most. The whole way (up to 2.5) made the pictures hard, yellow and black in the shadows.
    Colour cast: the mean a and b (Lab) of lights and midtones go the part cast of the way, at most far; lightness and
    the spread of the colours stay, the shadows, the blue of the sky and what is grey already hardly move."""
    old, new = small(original), small(im)
    want = float((old * 255 @ LUMA).mean())
    lo, hi = 0.4, 2.5
    for _ in range(30):
        g = (lo * hi) ** 0.5
        lo, hi = (g, hi) if ((new**g * 255) @ LUMA).mean() > want else (lo, g)
    g = min(max(g, 1 / most), most)
    shift = np.zeros(2)
    if cast:
        o, n = lab(old), lab(new**g)
        mean = [np.average(c.reshape(-1, 3)[:, 1:], axis=0, weights=light(c).reshape(-1) + 1e-6) for c in (o, n)]
        shift = cast * (mean[0] - mean[1])
        shift *= min(1, far / max(np.hypot(*shift), 1e-6))
    n = 65                                  # one table for both, so every pixel is moved once
    v = np.linspace(0, 1, n)
    c = lab(np.stack(np.meshgrid(v, v, v, indexing="ij")[::-1], -1) ** g)      # red runs fastest
    c[..., 1:] += light(c)[..., None] * shift
    table = ImageFilter.Color3DLUT(n, rgb(c).astype(np.float32).reshape(-1), target_mode="RGB", _copy_table=False)
    return im.filter(table), round(g, 2), shift.round(1).tolist()


def part(im: Image.Image, t: dict, size: tuple) -> np.ndarray:
    """the part of the picture a tile shows; rows or columns beyond the picture repeat its edge"""
    x, k = middle(im, AREA if t["shot"][0] == "r" else (1024, 768))
    box = [x + t["left"] * k, t["top"] * k, x + (t["left"] + t["width"]) * k, (t["top"] + t["height"]) * k]
    pad = int(max(0, -box[0], -box[1], box[2] - im.width, box[3] - im.height)) + 1
    if pad > 1:
        im = Image.fromarray(np.pad(np.asarray(im), ((pad, pad), (pad, pad), (0, 0)), "edge"))
        box = [b + pad for b in box]
    return np.asarray(im.resize(size, Image.LANCZOS, box)).astype(np.float32)


def polygon(size: tuple, s: dict, dx=0.0, dy=0.0) -> np.ndarray:
    """0..1: how much of each pixel lies in the slanted shape s (layout units), moved by dx, dy"""
    w, h = size
    if "points" in s:                       # convex, clockwise from the top left
        x = ((np.arange(w * 8) + 0.5) / 8 / UNIT - dx)[None]
        y = ((np.arange(h * 8) + 0.5) / 8 / UNIT - dy)[:, None]
        inside = np.ones((h * 8, w * 8), bool)
        for (x0, y0), (x1, y1) in zip(s["points"], s["points"][1:] + s["points"][:1]):
            inside &= (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) >= 0
        return inside.reshape(h, 8, w, 8).mean((1, 3))
    y = ((np.arange(h * 8) + 0.5) / 8 / UNIT - dy)[:, None]
    x = np.arange(w)[None] / UNIT - dx
    left, right = (s[e][0] * y + s[e][1] for e in ("left", "right"))
    cover = np.clip((x + 1 / UNIT - left) * UNIT, 0, 1) * np.clip((right - x) * UNIT, 0, 1)
    cover = cover * ((y >= s["rows"][0]) & (y < s["rows"][1]))
    return cover.reshape(h, 8, w).mean(1)


def soften(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.05:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, "edge"), k, "valid"), axis, a)
    return a


_shapes = {}


def tile(rgb: np.ndarray, kind: str, s: dict) -> np.ndarray:
    """RGBA: the picture in its slanted shape, with bands and shadow"""
    h, w = rgb.shape[:2]
    if (kind, w, h) not in _shapes:
        face = polygon((w, h), s)
        sh = s.get("shadow")
        under = soften(polygon((w, h), s, *sh["offset"]), sh["soft"] * UNIT) * sh["alpha"] if sh else np.zeros_like(face)
        bands = []
        for b in s.get("bands", []):
            y = ((np.arange(h * 4) + 0.5) / 4 / UNIT)[:, None]
            x = (np.arange(w * 4) + 0.5)[None] / 4 / UNIT
            on = (y >= b["rows"][0]) & (y < b["rows"][1])
            phase = ((x - b["slope"] * y - b["start"]) % b["period"]) < b["wide"]
            light, dark = (np.where(on & q, 1.0, 0.0).reshape(h, 4, w, 4).mean((1, 3)) for q in (phase, ~phase))
            bands.append((light, dark, b))
        _shapes[kind, w, h] = face, under, bands
    face, under, bands = _shapes[kind, w, h]
    out = rgb.copy()
    for light, dark, b in bands:
        for m, (mul, add) in ((light, b["light"]), (dark, b["dark"])):
            out += m[..., None] * (rgb * (mul - 1) + add)
    alpha = face + under * (1 - face)
    colour = np.where(alpha[..., None] > 0, out * (face / np.maximum(alpha, 1e-6))[..., None], out)
    colour = np.where(alpha[..., None] > 1 / 255, colour, out)      # under nothing the picture goes on: no dark rims
    return np.dstack([np.clip(colour, 0, 255), alpha * 255]).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    repo = pathlib.Path(__file__).resolve().parents[2]
    ap.add_argument("captures", type=pathlib.Path, help="<id>.bgr, .png or .jpg per shot")
    ap.add_argument("--originals", type=pathlib.Path, required=True, help="refs/ of menus/track-shots")
    ap.add_argument("--atlases", type=pathlib.Path, required=True, help="the game's own atlases as PNG, for what is no track picture")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="gets data/menu, menu-pictures and atlas-png")
    ap.add_argument("--only", nargs="*", help="shots or atlases with these beginnings")
    ap.add_argument("--no-match", action="store_true")
    args = ap.parse_args()
    shots = json.loads((repo / "docs/track-shots.json").read_text(encoding="utf-8"))["shots"]
    spec = json.loads((repo / "docs/track-tiles.json").read_text(encoding="utf-8"))
    cfg = json.loads((repo / "docs/menu-backgrounds.json").read_text(encoding="utf-8"))
    as_taken = {s["id"] for s in shots if s.get("match") is False}      # the light of the capture is right already
    wanted = lambda n: not args.only or any(n.startswith(o) for o in args.only)
    pictures, big, png = args.out / "menu-pictures", args.out / "data/menu", args.out / "atlas-png"
    for d in (pictures, big, png):
        d.mkdir(parents=True, exist_ok=True)
    cache, report = {}, {}

    def capture(i):
        if i not in cache:
            f = next((args.captures / (i + e) for e in (".bgr", ".png", ".jpg") if (args.captures / (i + e)).exists()), None)
            im = load(f) if f else None
            if im and not args.no_match and i not in as_taken and i[0] != "z":        # Zoom's loading screens have the game's own light already
                im, *report[i] = match(im, Image.open(args.originals / f"{i}.png"), 0 if i in OTHER_SKY else 0.7)
            if len(cache) > 63:             # 33 MB each; the atlases want the same 62 again and again
                cache.pop(next(iter(cache)))
            cache[i] = im
        return cache[i]

    missing = set()
    for s in shots:
        kind = s["id"].split("_")[0]
        if kind not in "zet" or not wanted(s["id"]):
            continue
        im = capture(s["id"])
        if im is None:
            missing.add(s["id"])
            continue
        name = s["for"][0]
        im.save(pictures / f"{name}.jpg", quality=cfg["quality"], subsampling=0, optimize=True)
        for v in cfg["variants"]:
            if v["suffix"] or kind == "z":  # one file, as in the game. None for the loading screens: the game's own ones are as large as
                continue                    # it can read, so without the plugin they stay (ours would be 285 files and 770 MB of download)
            x, y, w, h = cut(im.size, v["aspect"][0] / v["aspect"][1])
            write_tga(im.resize(v["size"], Image.LANCZOS, (x, y, x + w, y + h)), big / f"{name}{v['suffix']}.tga")
    cache.clear()
    for atlas, a in spec["atlases"].items():
        if not wanted(atlas):
            continue
        size = tuple(round(n * UNIT) for n in a["size"])
        out = np.asarray(Image.open(args.atlases / f"{atlas}.png").convert("RGBA").resize(size, Image.LANCZOS)).copy()
        done = 0
        for n, t in a["tiles"].items():
            im = capture(t["shot"])
            if im is None:
                missing.add(t["shot"])
                continue
            x, y, w, h = (round(v * UNIT) for v in t["rect"])
            out[y : y + h, x : x + w] = tile(part(im, t, (w, h)), a["shape"], spec["shapes"][a["shape"]])
            done += 1
        if done:
            Image.fromarray(out).save(png / f"{atlas}.png")
        print(f"{atlas}: {done} of {len(a['tiles'])} tiles")
    if report:
        print("light moved (gamma, shift of a and b):", dict(sorted(report.items())))
    if missing:
        print("no capture yet:", *sorted(missing))


if __name__ == "__main__":
    main()
