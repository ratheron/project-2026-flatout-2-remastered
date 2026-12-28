"""The pictures cars reflect (data/tracks/shared/cubemaps/<set>_<rt|lf|up|dn|ft|bk>.tga), redone for fo2_reflections.asi.

cubemaps.py prep <originals> <work>        work/in: every face as 640x640 png, 512 in the middle, 64 of border from its neighbours; originals: the game's own cubemaps folder, unpacked
cubemaps.py up <work>                      work/out: twice as large with Real-ESRGAN x4plus (BSD); needs the GPU (see fo2/upscale.py)
cubemaps.py finish <originals> <work> <data folder>   seams evened out, written as the game reads them: 24 bit tga, 512 a side, the menu's 1024

Many of the originals have hard steps painted in: a plain enlargement keeps them. So a face is halved first (menu and stuntnight: quartered)
and the result is held to the original only by its means over cells of that size. The leaves of fields_day have no steps, they are only blurred a little."""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

FACES = ['rt', 'lf', 'up', 'dn', 'ft', 'bk']        # Direct3D's order: +X -X +Y -Y +Z -Z
SETS = ('arena_day arena_night canal_day city_day cityday citysunset desert_day fields_day forest_day forestday '
        'racing_day stunt_day stuntnight menu').split()          # those a track names; day, desert_sunset and forest_sunset are unused
WAY = {'fields_day': 'blur', 'stuntnight': 'quarter', 'menu': 'soft quarter'}          # all others: 'half'
N, PAD = 512, 64


def load(folder, s): return [np.asarray(Image.open(Path(folder) / f'{s}_{f}.tga').convert('RGB')).astype(np.float32) for f in FACES]
def u8(a): return np.clip(a + .5, 0, 255).astype(np.uint8)
def means(a, k): h, w = a.shape[:2]; return a.reshape(h // k, k, w // k, k, 3).mean((1, 3))


def dirs(f, n, pad=0):
    """directions of the texels of face f, with pad more on every side"""
    a = (np.arange(-pad, n + pad) + .5) * 2 / n - 1; u, v = np.meshgrid(a, a); o = np.ones_like(u)
    return np.stack([(o, -v, -u), (-o, -v, u), (u, o, v), (u, -o, -v), (u, -v, o), (-u, -v, -o)][f], -1)


def sample(cube, d):
    """bilinear, clamped inside the face like the graphics card does"""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]; ax, ay, az = abs(x), abs(y), abs(z); out = np.zeros(d.shape, np.float32)
    f = np.where((ax >= ay) & (ax >= az), np.where(x > 0, 0, 1), np.where(ay >= az, np.where(y > 0, 2, 3), np.where(z > 0, 4, 5)))
    for k, (m, uu, vv) in enumerate([(ax, -z, -y), (ax, z, -y), (ay, x, z), (ay, x, -z), (az, x, -y), (az, -x, -y)]):
        s = f == k
        if not s.any(): continue
        c = cube[k]; n = c.shape[0]; u = np.clip((uu[s] / m[s] + 1) * n / 2 - .5, 0, n - 1); v = np.clip((vv[s] / m[s] + 1) * n / 2 - .5, 0, n - 1)
        i = np.minimum(u.astype(int), n - 2); j = np.minimum(v.astype(int), n - 2); p = (u - i)[:, None]; q = (v - j)[:, None]
        out[s] = (c[j, i] * (1 - p) + c[j, i + 1] * p) * (1 - q) + (c[j + 1, i] * (1 - p) + c[j + 1, i + 1] * p) * q
    return out


def prep(game, work):
    to = Path(work) / 'in'; to.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        cube = load(game, s)
        for f in range(6):
            a = sample(cube, dirs(f, N, PAD))
            if cube[f].shape[0] == N: a[PAD:-PAD, PAD:-PAD] = cube[f]
            Image.fromarray(u8(a)).save(to / f'{s}_{FACES[f]}.png')


def up(work):
    import torch
    import torch.nn.functional as F
    from fo2.upscale import Upscaler, upscale_rgb
    work = Path(work); (work / 'out').mkdir(exist_ok=True); model = Upscaler(Path.home() / 'fo2work/models', Path.home() / 'fo2work/realesrgan', 512)
    def x4(a): return upscale_rgb(model, 'ncnn:realesrgan-x4plus', u8(a), 'reflect').astype(np.float32)
    def tie(o, b, k):                               # o: means of the original; k pixels of b lie in one of its cells
        for _ in range(2):
            t = torch.from_numpy((o - means(b, k)).astype(np.float32)).permute(2, 0, 1)[None]
            t = F.interpolate(F.pad(t, (2, 2, 2, 2), mode='replicate'), scale_factor=k, mode='bicubic', align_corners=False)
            b = np.clip(b + t[0, :, 2 * k:-2 * k, 2 * k:-2 * k].permute(1, 2, 0).numpy(), 0, 255)
        return b
    for p in sorted((work / 'in').glob('*.png')):
        im = Image.open(p).convert('RGB'); o = np.asarray(im).astype(np.float32); way = WAY.get(p.stem[:-3], 'half')
        if o.std() < .5: b = o.repeat(2, 0).repeat(2, 1)        # one colour: the ground of most sets
        elif way == 'half': b = tie(means(o, 2), x4(means(o, 2)), 4)
        elif way == 'blur': b = tie(means(o, 2), means(x4(np.asarray(im.filter(ImageFilter.GaussianBlur(.8)))), 2), 4)
        else:
            if way == 'soft quarter': o = np.asarray(im.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)
            b = tie(means(o, 4), means(x4(x4(means(o, 4))), 2), 8)
        Image.fromarray(u8(b)).save(work / 'out' / p.name)


def seams(cube, wide=96):
    """to every edge half of the difference to the neighbour, smoothed along the edge, fading out over wide texels"""
    n = cube[0].shape[0]; w = (np.cos(np.linspace(0, np.pi, wide)) + 1) / 2; k = 12; out = []
    def smooth(a): q = np.pad(a, ((k, k), (0, 0)), 'edge'); c = np.cumsum(np.vstack([np.zeros((1, 3)), q]), 0); return (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    for f, c in enumerate(cube):
        q = sample(cube, dirs(f, n, 1)); d = np.zeros_like(c); there, back = slice(0, wide), slice(None, -wide - 1, -1)
        d[there] += w[:, None, None] * smooth((q[0, 1:-1] - c[0]) / 2)[None]; d[back] += w[:, None, None] * smooth((q[-1, 1:-1] - c[-1]) / 2)[None]
        d[:, there] += w[None, :, None] * smooth((q[1:-1, 0] - c[:, 0]) / 2)[:, None]; d[:, back] += w[None, :, None] * smooth((q[1:-1, -1] - c[:, -1]) / 2)[:, None]
        out.append(np.clip(c + d, 0, 255))
    return out


def finish(game, work, data):
    to = Path(data) / 'tracks/shared/cubemaps'; to.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        cube = seams([np.asarray(Image.open(Path(work) / f'out/{s}_{f}.png')).astype(np.float32)[2 * PAD:-2 * PAD, 2 * PAD:-2 * PAD] for f in FACES])
        print(f'{s}: mean colour changed by at most {max(abs(a.mean((0, 1)) - b.mean((0, 1))).max() for a, b in zip(cube, load(game, s))):.1f}')
        for f, c in zip(FACES, cube):
            a = u8(c)
            if s != 'menu': a = u8(means(a.astype(np.float32), 2))
            (to / f'{s}_{f}.tga').write_bytes(struct.pack('<BBBHHBHHHHBB', 0, 0, 2, 0, 0, 0, 0, 0, a.shape[1], a.shape[0], 24, 0) + a[::-1, :, ::-1].tobytes())


if __name__ == '__main__':
    {'prep': prep, 'up': up, 'finish': finish}[sys.argv[1]](*sys.argv[2:])
