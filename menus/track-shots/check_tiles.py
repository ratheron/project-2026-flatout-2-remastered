"""Does every tile of the finished atlases show the same part of its track as the game's own tile?
check_tiles.py <folder with the new DDS> <folder with the game's atlases as PNG>  -> correlation per tile, the worst first"""
import json, pathlib, sys
import numpy as np
from PIL import Image
new, old = map(pathlib.Path, sys.argv[1:3]); rows = []
spec = json.loads((pathlib.Path(__file__).resolve().parents[2] / "docs/track-tiles.json").read_text(encoding="utf-8"))["atlases"]
for n, a in spec.items():
    if not (new / f"{n}.dds").exists(): print("missing:", n); continue
    p, q = (Image.open(f).convert("RGBA") for f in (new / f"{n}.dds", old / f"{n}.png"))
    for k, t in a["tiles"].items():
        x, y, w, h = t["rect"]; v = []
        for im in (p, q):
            s = im.width / a["size"][0]; c = np.asarray(im.crop([round(z * s) for z in (x, y, x + w, y + h)]).resize((96, round(96 * h / w)), Image.BOX), float); v.append((c[..., :3].mean(2), c[..., 3]))
        m = (v[0][1] > 200) & (v[1][1] > 200); b, c = v[0][0][m], v[1][0][m]
        rows.append((float(np.corrcoef(b, c)[0, 1]) if b.std() > 1 and c.std() > 1 else 0.0, n, k, t["shot"]))
rows.sort(); print(len(rows), "tiles, middle value", round(float(np.median([r[0] for r in rows])), 2))
for r in rows[:28]: print(f"{r[0]:5.2f}  {r[1]:30s} {r[2]:30s} {r[3]}")
