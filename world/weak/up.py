"""up.py   the weak textures' originals, enlarged four times with Real-ESRGAN x4plus (BSD licence) and tied back to the original (mean of every original texel), nothing invented. Reads in/, writes out/ of the present folder"""
import sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from PIL import Image
from fo2.upscale import Upscaler, upscale_rgb, restore_grain
D = Path('.'); up = Upscaler(Path.home() / 'fo2work/models', Path.home() / 'fo2work/realesrgan', 512)
WRAP = {'stunt-bowling_pin', 'city-cityclassicbuildings_roof', 'stunt-sdm_metal_edge', 'fields-metal_shiny'}
CROP = {'derby-derby_background_day': (0, 0, 1024, 1024), 'derby-derby_background_sunset': (0, 0, 1024, 1024), 'nascar-nascar_background_day': (640, 0, 2048, 1024), 'nascar-nascar_background_night': (640, 0, 2048, 1024)}
def tie(o, b, n=3):                                                  # back projection: the enlarged picture made small again is the original
    b = b.astype(np.float32); h, w = o.shape[:2]
    for _ in range(n):
        d = o.astype(np.float32) - b.reshape(h, 4, w, 4, 3).mean((1, 3)); t = F.interpolate(F.pad(torch.from_numpy(d).permute(2, 0, 1)[None], (2, 2, 2, 2), mode='replicate'), scale_factor=4, mode='bicubic', align_corners=False)[0, :, 8:-8, 8:-8].permute(1, 2, 0).numpy(); b = np.clip(b + t, 0, 255)
    return b.round().astype(np.uint8)
for f in sorted((D / 'in').glob('*.png')):
    im = Image.open(f).convert('RGB'); im = im.crop(CROP[f.stem]) if f.stem in CROP else im; o = np.asarray(im)
    for m in ('ncnn:realesrgan-x4plus',):
        b = upscale_rgb(up, m, o, 'wrap' if f.stem in WRAP else 'reflect'); Image.fromarray(b).save(D / 'out' / f'{f.stem}.raw.png'); Image.fromarray(tie(o, b)).save(D / 'out' / f'{f.stem}.V2t.png')
    print(f.stem, o.shape)
