"""Batch 4x upscaling on the GPU for the texture pipeline.

Input: a manifest (JSON list) written by scripts/remote-build.ps1, with one entry
per source image:
  {"key": "...", "scale": 2, "model": "ncnn:realesrgan-x4plus", "pad": "wrap"|"reflect", "alpha": true,
   "grain": true (optional: put back fine grain the model removed, see restore_grain),
   "cutout": true (optional: alpha is coverage; bleed colour into transparent texels)}
Images are read from <in>/<key>.png (RGBA) and written to <out>/<key>.png at
scale x the input size. Finished outputs are skipped, so runs can be resumed.

Models:
  <name>          a .safetensors file in --models (loaded with spandrel)
  ncnn:<name>     Real-ESRGAN ncnn-vulkan model (e.g. ncnn:realesrgan-x4plus-anime)
Alpha (dirt masks, cut-outs) is upscaled as its own greyscale image with the
same model, since the models only handle colour. Tiling textures are padded
with their own opposite edge ("wrap") so upscaled copies still tile seamlessly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

PAD = 16  # input pixels of context added on each side


class Upscaler:
    def __init__(self, models_dir: Path, ncnn_dir: Path, tile: int):
        self.models_dir = models_dir
        self.ncnn_dir = ncnn_dir
        self.tile = tile
        self.cache: dict[str, object] = {}
        self.torch_lock = threading.Lock()  # torch models run one at a time; ncnn runs in parallel

    def _torch_model(self, name: str):
        if name not in self.cache:
            import spandrel

            desc = spandrel.ModelLoader().load_from_file(self.models_dir / f"{name}.safetensors")
            if desc.scale != 4:
                raise ValueError(f"{name}: scale {desc.scale}, expected 4")
            dtype = torch.float16 if desc.supports_half else torch.bfloat16 if desc.supports_bfloat16 else torch.float32
            desc.model.eval().cuda().to(dtype)
            self.cache[name] = (desc, dtype)
        return self.cache[name]

    def run(self, name: str, rgb: np.ndarray) -> np.ndarray:
        """uint8 HxWx3 -> uint8 (4H)x(4W)x3."""
        if name.startswith("ncnn:"):
            return self._ncnn(name[5:], rgb)
        with self.torch_lock:
            return self._run_torch(name, rgb)

    def _run_torch(self, name: str, rgb: np.ndarray) -> np.ndarray:
        desc, dtype = self._torch_model(name)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to("cuda", dtype) / 255.0
        y = self._tiled(desc.model, x)
        return (y[0].float().clamp(0, 1).permute(1, 2, 0) * 255.0 + 0.5).byte().cpu().numpy()

    @torch.inference_mode()
    def _tiled(self, model, x: torch.Tensor) -> torch.Tensor:
        _, c, h, w = x.shape
        t, ov = self.tile, 16
        if h <= t and w <= t:
            return model(x)
        out = torch.zeros((1, c, h * 4, w * 4), device=x.device, dtype=torch.float32)
        weight = torch.zeros_like(out[:, :1])
        for y0 in range(0, h, t - 2 * ov):
            for x0 in range(0, w, t - 2 * ov):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                ya, xa = max(0, y1 - t), max(0, x1 - t)
                patch = model(x[:, :, ya:y1, xa:x1]).float()
                # feathered blend so tile borders don't show
                ph, pw = patch.shape[2:]
                wy = torch.ones(ph, device=x.device)
                wx = torch.ones(pw, device=x.device)
                f = 4 * ov
                ramp = torch.linspace(0.05, 1, f, device=x.device)
                if ya > 0:
                    wy[:f] = ramp
                if y1 < h:
                    wy[-f:] = ramp.flip(0)
                if xa > 0:
                    wx[:f] = ramp
                if x1 < w:
                    wx[-f:] = ramp.flip(0)
                m = (wy[:, None] * wx[None, :])[None, None]
                out[:, :, ya * 4 : y1 * 4, xa * 4 : x1 * 4] += patch * m
                weight[:, :, ya * 4 : y1 * 4, xa * 4 : x1 * 4] += m
                if x1 == w:
                    break
            if y1 == h:
                break
        return out / weight

    def _ncnn(self, model: str, rgb: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.png", Path(d) / "out.png"
            Image.fromarray(rgb).save(src)
            exe = self.ncnn_dir / "realesrgan-ncnn-vulkan"
            subprocess.run([str(exe), "-i", str(src), "-o", str(dst), "-n", model, "-s", "4", "-m",
                            str(self.ncnn_dir / "models")], check=True, capture_output=True)
            return np.asarray(Image.open(dst).convert("RGB"))


def pad(img: np.ndarray, mode: str) -> np.ndarray:
    h, w = img.shape[:2]
    p = min(PAD, h - 1, w - 1)
    if p <= 0:
        return img
    return np.pad(img, ((p, p), (p, p), (0, 0)), mode="wrap" if mode == "wrap" else "reflect")


def upscale_rgb(up: Upscaler, model: str, rgb: np.ndarray, mode: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    p = min(PAD, h - 1, w - 1)
    big = up.run(model, pad(rgb, mode))
    if p > 0:
        big = big[4 * p : 4 * (p + h), 4 * p : 4 * (p + w)]
    return big


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(sigma))).astype(np.float32)


def _detail(img: np.ndarray, sigma: float) -> float:
    """Mean absolute high-pass luminance: how much fine texture an image has."""
    hp = img.astype(np.float32) - _blur(img, sigma)
    return float(np.abs(hp @ np.float32([0.3, 0.59, 0.11])).mean())


def restore_grain(rgb: np.ndarray, big: np.ndarray, mode: str, max_k: float = 0.7) -> tuple[np.ndarray, float]:
    """Real-ESRGAN treats fine grain (concrete, asphalt, grass) as noise and
    paints it out. Measure how much of the source's fine detail survives at
    source scale and add the missing share of the source's own high-pass back
    (Lanczos-upscaled, so it is soft grain, not blocks). Returns (image, k)."""
    h, w = rgb.shape[:2]
    f = big.shape[0] // h
    e_src = _detail(rgb, 1.0)
    if e_src < 1.0:
        return big, 0.0
    down = np.asarray(Image.fromarray(big).resize((w, h), Image.BOX))
    k = max_k * min(max(1.0 - _detail(down, 1.0) / e_src, 0.0), 1.0)
    if k < 0.05:
        return big, k
    p = min(8, h - 1, w - 1)
    padded = np.pad(rgb, ((p, p), (p, p), (0, 0)), mode="wrap" if mode == "wrap" else "reflect")
    lz = np.asarray(Image.fromarray(padded).resize((padded.shape[1] * f, padded.shape[0] * f), Image.LANCZOS))
    hp = (lz.astype(np.float32) - _blur(lz, 0.75 * f))[f * p : f * (p + h), f * p : f * (p + w)]
    # luminance only: grain is brightness; the source's colour noise is mostly
    # DXT block artefacts the model rightly removed
    hp = (hp @ np.float32([0.3, 0.59, 0.11]))[..., None]
    return np.clip(big.astype(np.float32) + k * hp, 0, 255).round().astype(np.uint8), k


def bleed(rgb: np.ndarray, a: np.ndarray, thresh: int = 1) -> np.ndarray:
    """Replace the colour under fully transparent texels (alpha < thresh) by
    that of the nearest visible ones (push-pull over a mip pyramid). Cut-out
    textures usually keep black there, which the upscaler rings against and
    -sepalpha mips blend into the edges. Only for alpha-blended or alpha-tested
    materials: additive sprites (fire, sparks) rely on black meaning no light."""
    known = a >= thresh
    if known.all() or not known.any():
        return rgb
    c = rgb.astype(np.float32) * known[..., None]
    w = known.astype(np.float32)
    levels = [(c, w)]
    while min(c.shape[:2]) > 1:
        ph, pw = c.shape[0] % 2, c.shape[1] % 2
        if ph or pw:
            c = np.pad(c, ((0, ph), (0, pw), (0, 0)), mode="edge")
            w = np.pad(w, ((0, ph), (0, pw)), mode="edge")
        c = c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2, 3).sum(axis=(1, 3))
        w = w.reshape(w.shape[0] // 2, 2, w.shape[1] // 2, 2).sum(axis=(1, 3))
        levels.append((c, w))
    fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for c, w in reversed(levels[:-1]):
        up = np.repeat(np.repeat(fill, 2, axis=0), 2, axis=1)[: c.shape[0], : c.shape[1]]
        fill = np.where((w > 0)[..., None], c / np.maximum(w, 1e-6)[..., None], up)
    fill = fill[: rgb.shape[0], : rgb.shape[1]]
    return np.where(known[..., None], rgb, fill.round().clip(0, 255).astype(np.uint8))


def process(up: Upscaler, item: dict, src: Path, dst: Path) -> None:
    img = np.asarray(Image.open(src).convert("RGBA"))
    rgb, a = img[..., :3], img[..., 3]
    if item.get("cutout"):
        rgb = bleed(rgb, a)
    big = upscale_rgb(up, item["model"], np.ascontiguousarray(rgb), item.get("pad", "reflect"))
    if item.get("grain"):
        big, _ = restore_grain(rgb, big, item.get("pad", "reflect"))
    if item.get("alpha") and a.min() < 255:
        ga = upscale_rgb(up, item["model"], np.repeat(a[..., None], 3, axis=2), item.get("pad", "reflect"))
        abig = ga.mean(axis=2).round().astype(np.uint8)
    else:
        abig = np.full(big.shape[:2], 255, np.uint8)
    scale = item["scale"]
    target = (rgb.shape[1] * scale, rgb.shape[0] * scale)
    # Resize colour and alpha separately: Pillow resamples RGBA premultiplied,
    # which wipes out colour where alpha is low (FO2 uses alpha as a specular
    # or dirt mask, so that is most of some textures).
    rgb_img, a_img = Image.fromarray(big, "RGB"), Image.fromarray(abig, "L")
    if rgb_img.size != target:
        rgb_img, a_img = rgb_img.resize(target, Image.LANCZOS), a_img.resize(target, Image.LANCZOS)
    out = Image.merge("RGBA", (*rgb_img.split(), a_img))
    tmp = dst.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp.png")
    out.save(tmp, compress_level=1)
    tmp.replace(dst)


def claim(dst: Path) -> bool:
    """Atomically claim an output for this process (several workers may share a
    manifest). A claim left by a process that no longer runs is taken over."""
    c = dst.with_suffix(".claim")
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(c.read_text() or 0)
                if pid == os.getpid():
                    return False
                os.kill(pid, 0)
                return False  # owner alive
            except (ProcessLookupError, ValueError):
                c.unlink(missing_ok=True)  # stale claim, retry
            except FileNotFoundError:
                pass
            except PermissionError:
                return False
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=Path.home() / "fo2work/models")
    ap.add_argument("--ncnn", type=Path, default=Path.home() / "fo2work/realesrgan")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--jobs", type=int, default=3, help="items in parallel (ncnn runs are separate processes)")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    items = json.loads(a.manifest.read_text())
    up = Upscaler(a.models, a.ncnn, a.tile)
    todo = [i for i in items if not (a.outdir / f"{i['key']}.png").exists()]
    print(f"{len(items)} items, {len(items) - len(todo)} already done", flush=True)
    t0 = time.time()
    done = 0
    lock = threading.Lock()

    def work(item: dict) -> None:
        nonlocal done
        dst = a.outdir / f"{item['key']}.png"
        if dst.exists() or not claim(dst):
            return
        try:
            t = time.time()
            if not dst.exists():
                process(up, item, a.indir / f"{item['key']}.png", dst)
            with lock:
                done += 1
                print(f"[{done}/{len(todo)}] {item['key']} x{item['scale']} {item['model']} {time.time() - t:.1f}s", flush=True)
        finally:
            dst.with_suffix(".claim").unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        for f in [pool.submit(work, i) for i in todo]:
            f.result()  # re-raise worker errors
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
