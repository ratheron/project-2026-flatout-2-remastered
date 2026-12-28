"""Sheets for the check by eye: sheets.py <captures> <refs> <out folder>
Original left, new picture right, in the same framing, six pairs per sheet; the measured fit of the camera under each.
The new pictures are shown as they go into the mod (light moved towards the original's)."""
import json, pathlib, sys
repo = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "python"))
from PIL import Image, ImageDraw, ImageFont
from fo2.track_pictures import OTHER_SKY, load, match, middle
cap, refs, out = map(pathlib.Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
GROUPS = dict(z="loading-screens", o="track-choice", t="tournaments", e="events", r="areas"); W, GAP, FOOT = 940, 12, 34
font = ImageFont.truetype("arial.ttf", 22)
shots = json.loads((repo / "docs/track-shots.json").read_text(encoding="utf-8"))["shots"]
for k, name in GROUPS.items():
    pairs = []
    for s in (s for s in shots if s["id"][0] == k):
        f = next((cap / (s["id"] + e) for e in (".bgr", ".png", ".jpg") if (cap / (s["id"] + e)).exists()), None)
        if not f: continue
        old = Image.open(refs / f"{s['id']}.png").convert("RGB"); new = match(load(f), old, 0 if s["id"] in OTHER_SKY else 0.7)[0] if k != "z" else load(f)
        if k == "z": box = (0, 0, new.width, new.height)
        else: x, u = middle(new); a = old.width / old.height; h = new.height; w = h * a; c = new.width / 2; box = (c - w / 2, 0, c + w / 2, h)
        H = round(W * old.height / old.width); p = Image.new("RGB", (2 * W + GAP, H + FOOT), (20, 20, 20))
        p.paste(old.resize((W, H), Image.LANCZOS), (0, 0)); p.paste(new.resize((W, H), Image.LANCZOS, box), (W + GAP, 0)); c = s.get("check") or {}
        text = f"{s['id'][2:]}  -  {s.get('name', '')}: " + (f"landmarks {c.get('median')} % of the width off (middle value), {round(100 * c.get('within1', 0))} % of the pieces within 1 %" if c else "camera not measured") + ("" if s.get("fits") else "   NOT A GOOD MATCH")
        ImageDraw.Draw(p).text((6, H + 4), text, font=font, fill=(255, 255, 255) if s.get("fits") else (255, 90, 90)); pairs.append(p)
    for n in range(0, len(pairs), 6):
        six = pairs[n:n + 6]; h = max(p.height for p in six); rows = (len(six) + 1) // 2; sheet = Image.new("RGB", (2 * (2 * W + GAP) + 40, rows * (h + 16)), (60, 60, 60))
        for i, p in enumerate(six): sheet.paste(p, (i % 2 * (2 * W + GAP + 40), i // 2 * (h + 16)))
        f = out / f"{name}-{n // 6 + 1}.jpg"; sheet.save(f, quality=90, subsampling=0); print(f.name, sheet.size, len(six))
