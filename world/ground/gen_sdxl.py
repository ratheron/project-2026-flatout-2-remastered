"""Generative 4x: SDXL + tile ControlNet. New fine detail, original layout and colours.
usage: gen_sdxl.py jobs.json outdir   jobs: [{"name","src","crop":[x,y,w,h]|null,"prompt","wrap":true,"strength":.6,"cn":.6,"cfg":6}]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLPipeline, DPMSolverMultistepScheduler

M = Path.home() / "fo2work/gen/models"
NEG = "blurry, smooth, out of focus, painting, cartoon, text, watermark, frame, border, plastic, cgi render, low quality, jpeg artifacts"

def load():
    vae = AutoencoderKL.from_pretrained(M / "vae-fix", torch_dtype=torch.float16)
    p = StableDiffusionXLPipeline.from_pretrained(M / "realvis", vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
    cn = ControlNetModel.from_pretrained(M / "cn-tile", torch_dtype=torch.float16, use_safetensors=True).to("cuda")
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
    return p, cn

def blur(x, s):  # circular gaussian on 1xCxHxW
    r = int(3 * s + .5); t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype); k = torch.exp(-t * t / (2 * s * s)); k /= k.sum(); c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="circular"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="circular"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

def wrap_add(dst, x, iy, ix):  # adds x at rows iy, columns ix; an index may occur twice (pictures smaller than a tile)
    row = torch.zeros(*x.shape[:3], dst.shape[-1], device=x.device, dtype=dst.dtype).index_add_(3, ix, x.to(dst.dtype)); dst.index_add_(2, iy, row)

@torch.inference_mode()
def vae_tiled(fn, x, k_in, k_out, t=1024, ov=128):
    """run fn on overlapping tiles of circularly padded x (sizes in pixels of the picture)"""
    H, W = x.shape[-2] * k_in, x.shape[-1] * k_in; out = None; wsum = None
    for y in range(0, H, t - ov):
        for xx in range(0, W, t - ov):
            iy = torch.arange(y // k_in, (y + t) // k_in, device=x.device) % x.shape[-2]; ix = torch.arange(xx // k_in, (xx + t) // k_in, device=x.device) % x.shape[-1]
            o = fn(x[:, :, iy][:, :, :, ix]).float(); n = o.shape[-1]; r = torch.linspace(0, 1, n, device=x.device); w1 = torch.minimum(r, 1 - r).clamp(max=ov / t / 2) + 1e-3; w = (w1[:, None] * w1[None])[None, None]
            if out is None: out = torch.zeros(1, o.shape[1], H // k_out, W // k_out, device=x.device); wsum = torch.zeros(1, 1, H // k_out, W // k_out, device=x.device)
            oy = (torch.arange(n, device=x.device) + y // k_out) % out.shape[-2]; ox = (torch.arange(n, device=x.device) + xx // k_out) % out.shape[-1]
            wrap_add(out, o * w, oy, ox); wrap_add(wsum, w, oy, ox)
    return out / wsum

@torch.inference_mode()
def generate(p, cn, rgb, prompt, strength=.6, cn_scale=.6, cfg=6., steps=30, seed=1, scale=4, wrap=True, lock=2.0, cond_blur=0.0):
    g = torch.Generator("cuda").manual_seed(seed); src = torch.from_numpy(rgb.copy()).cuda().float().permute(2, 0, 1)[None] / 255; h, w = src.shape[-2:]
    pad = 0 if wrap else 32
    if pad: src = F.pad(src, (pad,) * 4, mode="reflect")
    q = 16; sp = F.pad(src, (q,) * 4, mode="circular" if wrap else "reflect"); up = F.interpolate(sp, scale_factor=scale, mode="bicubic", align_corners=False, antialias=False)[..., q * scale:-q * scale, q * scale:-q * scale].clamp(0, 1)
    cond = blur(up, cond_blur * scale) if cond_blur else up
    enc = lambda x: p.vae.encode(x.half() * 2 - 1).latent_dist.mode() * p.vae.config.scaling_factor
    dec = lambda z: p.vae.decode(z.half() / p.vae.config.scaling_factor).sample / 2 + .5
    z0 = vae_tiled(enc, up, 1, 8); H, W = z0.shape[-2:]
    pe, ne, pp, npp = p.encode_prompt(prompt, negative_prompt=NEG, device="cuda", do_classifier_free_guidance=True)
    emb = torch.cat([ne, pe]); pool = torch.cat([npp, pp]); T = 128; ids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]] * 2, device="cuda", dtype=emb.dtype)
    s = p.scheduler; s.set_timesteps(steps, device="cuda"); k0 = int(steps * (1 - strength)); ts = s.timesteps[k0:]; s.set_begin_index(k0)
    z = s.add_noise(z0, torch.randn(z0.shape, generator=g, device="cuda"), ts[:1])
    rng = np.random.default_rng(seed); ny, nx = -(-H // T), -(-W // T)
    for t in ts:
        ry, rx = (int(rng.integers(H)), int(rng.integers(W))) if min(H, W) >= T else (0, 0)
        eps = torch.zeros_like(z); cnt = torch.zeros(1, 1, H, W, device="cuda")
        for iy in range(ny):
            for ix in range(nx):
                yy = (torch.arange(T, device="cuda") + iy * T + ry) % H; xx = (torch.arange(T, device="cuda") + ix * T + rx) % W
                zi = s.scale_model_input(z[:, :, yy][:, :, :, xx], t).repeat(2, 1, 1, 1).half()
                py = (torch.arange(T * 8, device="cuda") + (iy * T + ry) * 8) % (H * 8); px = (torch.arange(T * 8, device="cuda") + (ix * T + rx) * 8) % (W * 8)
                ci = cond[:, :, py][:, :, :, px].repeat(2, 1, 1, 1).half(); ad = {"text_embeds": pool, "time_ids": ids}
                d, m = cn(zi, t, encoder_hidden_states=emb, controlnet_cond=ci, conditioning_scale=cn_scale, added_cond_kwargs=ad, return_dict=False)
                e = p.unet(zi, t, encoder_hidden_states=emb, down_block_additional_residuals=d, mid_block_additional_residual=m, added_cond_kwargs=ad, return_dict=False)[0].float()
                e = e[:1] + cfg * (e[1:] - e[:1]); wrap_add(eps, e, yy, xx); wrap_add(cnt, torch.ones_like(e[:, :1]), yy, xx)
        z = s.step(eps / cnt, t, z, return_dict=False)[0]
    out = vae_tiled(dec, z, 8, 1).clamp(0, 1)
    if np.ptp(rgb.astype(int), axis=2).mean() < 3: out = (out * torch.tensor([.299, .587, .114], device="cuda").view(1, 3, 1, 1)).sum(1, keepdim=True).repeat(1, 3, 1, 1)
    if lock: out = out - blur(out, lock * scale) + blur(up, lock * scale)
    if pad: out = out[..., pad * scale:-pad * scale, pad * scale:-pad * scale]
    return (out[0].clamp(0, 1).permute(1, 2, 0) * 255 + .5).byte().cpu().numpy()

if __name__ == "__main__":
    jobs = json.loads(Path(sys.argv[1]).read_text()); od = Path(sys.argv[2]); od.mkdir(parents=True, exist_ok=True); p, cn = load()
    for j in jobs:
        im = Image.open(Path(j["src"]).expanduser()).convert("RGBA").convert("RGB") if False else Image.fromarray(np.asarray(Image.open(Path(j["src"]).expanduser()).convert("RGBA"))[..., :3])
        if j.get("crop"): x, y, w, h = j["crop"]; im = im.crop((x, y, x + w, y + h))
        t = time.time(); o = generate(p, cn, np.asarray(im), j["prompt"], j.get("strength", .6), j.get("cn", .6), j.get("cfg", 6.), wrap=j.get("wrap", True), cond_blur=j.get("cond_blur", 0), lock=j.get("lock", 2.0))
        Image.fromarray(o).save(od / f"{j['name']}.png"); print(j["name"], o.shape, f"{time.time()-t:.1f}s  {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
