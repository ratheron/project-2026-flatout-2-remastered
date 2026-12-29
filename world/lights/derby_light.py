"""Traffic light of the derby: the repainted one of the desert (same layout of the picture) in the derby's own colour. The ratio of both pictures is taken from soft versions, so nothing of the small original's pixels comes back.
usage: derby_light.py desert-repaint.png original-derby.dds out.png"""
import sys, numpy as np; from PIL import Image, ImageFilter
soft = lambda i: np.asarray(i.convert("RGB").resize((512, 512), Image.BICUBIC).filter(ImageFilter.GaussianBlur(40))).astype(np.float32)
new = Image.open(sys.argv[1]).convert("RGB"); want = soft(Image.open(sys.argv[2])); have = soft(new); a = np.asarray(new).astype(np.float32)
out = (a * (want / np.maximum(have, 8)).clip(.75, 1.33)).clip(0, 255); m = np.asarray(Image.open(sys.argv[2]).convert("RGB")).astype(np.float32).mean((0, 1)); out = (out * (m / out.mean((0, 1)))).clip(0, 255)
Image.fromarray(out.round().astype(np.uint8)).save(sys.argv[-1]); print("mean colour: original", m.round(1), "new", out.mean((0, 1)).round(1))
