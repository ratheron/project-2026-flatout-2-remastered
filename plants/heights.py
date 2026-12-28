"""Puts a height map (from the brightness bands of our own upscaled texture) into the alpha channel of the texture itself, as DXT5.
alpha = 0.5 + height / RANGE, RANGE as in shaders/make_sha.py. Tiles seamlessly.
usage (in the work folder, see env.sh): heights.py out-folder name=slope:mode:metres-u:metres-v:range[:size] ...     mode: ground, rock, bark; slope = rms steepness wanted"""
import io, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
# our upscaled World textures first, then the originals
SRC = [Path("src/world/data/tracks/forest/textures"), Path("src/data/data/tracks/forest/textures")]; TEXCONV = os.environ.get("TEXCONV_EXE", "texconv.exe")
# bands in texels: (sigma, weight)
MODES = {"ground": [(1.0, .4), (2.5, .9), (6, 1.1), (14, 1.0)], "asphalt": [(1.0, .7), (2.5, 1.0), (6, .8), (14, .5)], "rock": [(1.0, .5), (3, .8), (8, 1.0), (22, 1.2)], "bark": [(1.0, .5), (3, 1.0), (8, 1.2), (18, .6)]}
def load(name):
    p = next(q for q in (d / f"{name}.dds" for d in SRC) if q.exists()); b = bytearray(p.read_bytes()); b[76] = 32; return Image.open(io.BytesIO(bytes(b))).convert("RGBA")      # the game's files have a wrong header size there
def height(im, w, h, mode, mu, mv):
    a = np.asarray(im.convert("RGB").resize((w, h), Image.LANCZOS)).astype(np.float32) / 255; g = np.log(.05 + a @ np.array([.3, .59, .11], np.float32)); su, sv = mu / w, mv / h; ref = min(su, sv)      # metres per texel
    F = np.fft.rfft2(g); fy = np.fft.fftfreq(h)[:, None] * ref / sv; fx = np.fft.rfftfreq(w)[None] * ref / su; H = np.zeros((h, w), np.float32); prev = g
    for s, k in MODES[mode]:
        b = np.fft.irfft2(F * np.exp(-2 * np.pi ** 2 * s * s * (fy * fy + fx * fx)), s=(h, w)).astype(np.float32); d = prev - b; prev = b; sd = d.std() + 1e-6; H += k * s * np.tanh(d / (2 * sd)) * 2
    return H, su, sv
def make(spec, out):
    name, r = spec.split("="); r = r.split(":"); slope, mode, mu, mv, rng = float(r[0]), r[1], float(r[2]), float(r[3]), float(r[4]); im = load(name); size = int(r[5]) if len(r) > 5 else im.width; ow, oh = size, size * im.height // im.width; w, h = min(ow, 2048), oh * min(ow, 2048) // ow
    H, su, sv = height(im, w, h, mode, mu, mv); g = np.sqrt((((np.roll(H, -1, 1) - H) / su) ** 2 + ((np.roll(H, -1, 0) - H) / sv) ** 2).mean()); H *= slope / g; H -= H.mean(); a = .5 + H / rng; clip = float(((a < 0) | (a > 1)).mean()); A = Image.fromarray(np.uint8(np.round(a.clip(0, 1) * 255))).resize((ow, oh), Image.BICUBIC); r3 = im.convert("RGB"); r3 = r3 if r3.size == (ow, oh) else r3.resize((ow, oh), Image.LANCZOS); r3.putalpha(A)
    out.mkdir(parents=True, exist_ok=True); t = out / f"{name}.png"; r3.save(t, compress_level=1); subprocess.run([TEXCONV, "-nologo", "-y", "-dx9", "-srgb", "-sepalpha", "-f", "BC3_UNORM", "-m", "0", "-o", str(out), str(t)], check=True, stdout=subprocess.DEVNULL); t.unlink(); (out / f"{name}.DDS").rename(out / f"{name}.dds")
    print(name, ow, oh, "height spread (std) %.1f mm" % (H.std() * 1000), "slope", slope, "clipped %.2f %%" % (clip * 100), (out / f"{name}.dds").stat().st_size, flush=True)
if __name__ == "__main__":
    for a in sys.argv[2:]: make(a, Path(sys.argv[1]))
