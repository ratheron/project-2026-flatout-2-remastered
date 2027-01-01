"""Builds the redrawn menu backgrounds from docs/menu-backgrounds.json.

For each screen the overlay layers go over the clean background (same canvas, normal
blending, bottom to top). From that picture this writes
- the large picture for the plugin fo2_menu.asi: menu-pictures/<name>.jpg next to the archive of the
  part that shows it (the plugin cuts out the screen's shape and scales it). A screen with a layer that
  has to follow the game's own elements (ui_x) gets one picture per shape: <name>_43.jpg, _1610, _169, _219.
  Screens listed under `keep` come as PNG, pixel for pixel.
- the files under the game's names, data/menu/<name>*.tga, which the game can read without the plugin:
  every one fits its own buffer of 3.75 MiB.

Needs Pillow and numpy. Output: <assets>/mods/<part>/menu-pictures and <assets>/data/menu.
"""

import argparse
import json
import pathlib
import struct

import numpy as np
from PIL import Image

LIMIT = 0x3C0000 - 2048  # the game's buffer; it rounds reads up to 2048 bytes


def blend(base: np.ndarray, layer: Image.Image) -> np.ndarray:
    top = np.asarray(layer.convert("RGBA")).astype(np.uint32)
    a = top[..., 3:]
    return ((top[..., :3] * a + base * (255 - a) + 127) // 255).astype(np.uint8)


def stretched(layer: Image.Image, left: int, right: int, x0: int, size: tuple) -> Image.Image:
    """The layer's own box, stretched to the columns left..right of a cut that starts at x0."""
    x, y, x2, y2 = layer.getchannel("A").getbbox()
    bar = layer.crop((x, y, x2, y2)).convert("RGBa")
    out = Image.new("RGBA", size)
    out.paste(bar.resize((right - left, y2 - y), Image.BICUBIC).convert("RGBA"), (x0 + left, y))
    return out


def faded(layer: Image.Image, start: int, full: int) -> Image.Image:
    """The layer without its hard upper edge: invisible down to row start, as drawn from row full on."""
    a = np.asarray(layer.convert("RGBA")).copy()
    t = np.clip((np.arange(a.shape[0]) - start) / (full - start), 0, 1)
    a[..., 3] = np.round(a[..., 3] * (t * t * (3 - 2 * t))[:, None]).astype(np.uint8)
    return Image.fromarray(a)


def run_out(layer: Image.Image, start: int, end: int) -> Image.Image:
    """The layer without its hard lower edge: row start goes on downwards and is gone at row end."""
    a = np.asarray(layer.convert("RGBA")).copy()
    a[start:end], a[end:] = a[start], 0
    t = (np.arange(start, end) - start) / (end - start)
    a[start:end, :, 3] = np.round(a[start:end, :, 3] * (1 - t * t * (3 - 2 * t))[:, None]).astype(np.uint8)
    return Image.fromarray(a)


def cut(canvas: tuple, aspect: float) -> tuple:
    w, h = canvas
    cw, ch = (round(h * aspect), h) if w / h >= aspect else (w, round(w / aspect))
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def write_tga(im: Image.Image, path: pathlib.Path):
    a = np.asarray(im.convert("RGB"))[..., ::-1]
    head = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, im.width, im.height, 24, 0x20)
    path.write_bytes(head + a.tobytes())
    if path.stat().st_size > LIMIT:
        raise SystemExit(f"{path.name}: {path.stat().st_size} bytes, more than the game can read")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    repo = pathlib.Path(__file__).resolve().parents[2]
    ap.add_argument("screens", nargs="*", help="only these")
    ap.add_argument("--assets", type=pathlib.Path, default=repo / "assets", help="the pictures")
    ap.add_argument("--out", type=pathlib.Path, help="write here instead of --assets")
    ap.add_argument("--config", type=pathlib.Path, default=repo / "docs/menu-backgrounds.json")
    args = ap.parse_args()
    out = args.out or args.assets
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    canvas = tuple(cfg["canvas"])
    (out / "data/menu").mkdir(parents=True, exist_ok=True)

    def load(path: str) -> Image.Image:
        im = Image.open(args.assets / path)
        if im.size != canvas:
            raise SystemExit(f"{path} is {im.size}, expected {canvas}")
        return im

    for name, layers in cfg["screens"].items():
        if args.screens and name not in args.screens:
            continue
        part = next((p for p, names in cfg["parts"].items() if name in names), cfg["part"])
        folder = out / "mods" / part / cfg["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        source, new = (cfg[k].replace("{name}", cfg["sources"].get(name, name)) for k in ("background", "instead"))
        source = new if (args.assets / new).exists() else source
        base = np.asarray(load(source).convert("RGB")).astype(np.uint32)
        art = []
        for x in layers:
            x = {"layer": x} if isinstance(x, str) else x
            layer = load(cfg["layers"].replace("{layer}", x["layer"])).convert("RGBA")
            layer = faded(layer, *x["fade_top"]) if "fade_top" in x else layer
            art.append((run_out(layer, *x["fade_bottom"]) if "fade_bottom" in x else layer, x.get("ui_x")))
        fixed = all(span is None for _, span in art)

        def picture(aspect):  # the canvas cut to that shape
            x, y, w, h = cut(canvas, aspect)
            im = base
            for layer, span in art:
                if span:
                    left, right = (round(s * w / 640) for s in span)
                    layer = stretched(layer, left, right, x, canvas)
                im = blend(im, layer)
            return Image.fromarray(im.astype(np.uint8)).crop((x, y, x + w, y + h))

        def save(im, stem):
            if name in cfg["keep"]:
                im.save(folder / f"{stem}.png", optimize=True)
            else:
                im.save(folder / f"{stem}.jpg", quality=cfg["quality"], subsampling=0, optimize=True)

        for old in folder.glob(f"{name}*"):
            if old.stem in {name, *(name + v.get("picture", "") for v in cfg["variants"])}:
                old.unlink()
        if fixed:
            save(picture(canvas[0] / canvas[1]), name)
        for v in cfg["variants"]:
            im = picture(v["aspect"][0] / v["aspect"][1])
            if not fixed and "picture" in v:
                save(im, name + v["picture"])
            if not v["suffix"] or name in cfg["zoom"]:  # the others have no wide version: the game stretches the 4:3 one
                small = im.resize(v["size"], Image.LANCZOS)
                write_tga(small, out / "data/menu" / f"{name}{v['suffix']}.tga")
        print(name, "->", part, "" if fixed else "(one picture per shape)", "" if source != new else "new picture")


if __name__ == "__main__":
    main()
