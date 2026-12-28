"""One road view per layout with its name in the game. usage: overview.py out.jpg title columns width folder[,folder...] "level/place,name" ...      the picture comes from the first folder that has it"""
import sys; from pathlib import Path; from PIL import Image, ImageDraw, ImageFont
F = lambda s: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", s); out, title, n, w, D = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","); h = w * 9 // 16; P = [a.split(",", 1) for a in sys.argv[6:]]; rows = -(-len(P) // n); S = Image.new("RGB", (n * (w + 10) + 10, 80 + rows * (h + 10)), (18, 18, 18)); d = ImageDraw.Draw(S); d.text((14, 14), title, font=F(40), fill="white")
for k, (p, t) in enumerate(P):
    f = next(Path(q) / (p + ".bmp") for q in D if (Path(q) / (p + ".bmp")).exists()); x, y = 10 + k % n * (w + 10), 80 + k // n * (h + 10); S.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (x, y)); q = d.textlength(t, font=F(28)); d.rectangle([x, y, x + q + 24, y + 42], fill=(0, 0, 0)); d.text((x + 12, y + 2), t, font=F(28), fill="white")
S.save(out, quality=90, subsampling=0); print(out, S.size)
