"""Sheet from the game: today on the left, new on the right, same camera, every picture at its full size. usage: beforeafter.py out.jpg title old.bmp,new.bmp,label ..."""
import sys; from PIL import Image, ImageDraw, ImageFont
F = lambda s: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", s); out, title, R = sys.argv[1], sys.argv[2], [a.split(",", 2) for a in sys.argv[3:]]; w, h = Image.open(R[0][0]).size
S = Image.new("RGB", (2 * w + 16, 110 + len(R) * (h + 16)), (18, 18, 18)); d = ImageDraw.Draw(S); d.text((24, 20), title, font=F(56), fill="white")
for k, (a, b, t) in enumerate(R):
    y = 110 + k * (h + 16)
    for x, p, n in ((0, a, "today"), (w + 16, b, "new")): im = Image.open(p).convert("RGB"); assert im.size == (w, h); S.paste(im, (x, y)); s = f"{n}: {t}"; q = d.textlength(s, font=F(44)); d.rectangle([x + w / 2 - q / 2 - 20, y, x + w / 2 + q / 2 + 20, y + 66], fill=(0, 0, 0)); d.text((x + w / 2 - q / 2, y + 2), s, font=F(44), fill=(255, 220, 120) if n == "new" else "white")
S.save(out, quality=90, subsampling=0); print(out, S.size)
