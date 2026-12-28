"""slant.py <track nascar|stunt|arena> <anisotropy> <variants,comma> [out.png]   the ground as the game shows it: real geometry, the camera places of the game turn (places-<track>.txt) in 2560 x 1440, all levels of the file as they are.
Prints contrast (std of brightness, wide light taken away) and flicker (camera moved by a quarter of a pixel's width at the ground, to and fro) of the crops, relative to the original."""
import sys, os, numpy as np, moderngl
sys.path.insert(0, os.path.expanduser('~/repos/project-2026-flatout-2-remastered/python')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from PIL import Image, ImageFilter
from fo2.coverage import load_mesh, read_log
from mips import levels
HM = Path.home() / 'fo2work'; T = {'nascar': ('nascar/nascar1', 'nascar1a', 'sdm_side_grass'), 'stunt': ('stunt/stunt2', 'stunt2a', 'sdm_terrain_grass'), 'arena': ('arena/arena2', 'arena2a', 'sdm_terrain_grass')}
CROPS = {'nascar': [('g1', .10, .55, .14, .18), ('g1', .25, .52, .15, .08), ('g4', .1, .60, .18, .10), ('g3', .25, .52, .14, .12), ('g0', .05, .60, .14, .12)],
         'stunt': [('s0', .2, .3, .3, .15), ('s2', .25, .38, .3, .1), ('s5', .3, .4, .4, .1), ('s3', .3, .41, .3, .08)], 'arena': [('g5', .45, .55, .25, .27), ('g4', .05, .2, .25, .2), ('g1', .2, .6, .3, .2)]}
W, HH = 2560, 1440
VS = '#version 330\nuniform mat4 u_vp; in vec3 in_pos; in vec2 in_uv; out vec2 uv; void main(){ vec4 c=u_vp*vec4(in_pos,1.); c.z=2.*c.z-c.w; gl_Position=c; uv=in_uv; }'
FS = '#version 330\nuniform sampler2D t; uniform int on; in vec2 uv; out vec4 o; void main(){ o=on==1?vec4(texture(t,uv).rgb,1.):vec4(0.); }'
def file(v, t, f):
    b = HM / 'world26'; return {'orig': b / 'orig', 'today': b / 'fdet/ground'}.get(v, b / 'fdet/plants' / v) / f'data/tracks/{t}/textures/{f}.dds'
class Scene:
    def __init__(s, t, an):
        g, log, s.f = T[t]; s.t = t; s.an = an; G = load_mesh(HM / f'tracks/{g}/a/track_geom.w32', 'a'); s.c = ctx = moderngl.create_standalone_context(backend='egl'); s.p = ctx.program(vertex_shader=VS, fragment_shader=FS)
        s.D = [(n == s.f, ctx.vertex_array(s.p, [(ctx.buffer(np.concatenate([p, u], 1).tobytes()), '3f 2f', 'in_pos', 'in_uv')])) for n, a, p, u in G if not a or n == s.f]
        s.fb = ctx.framebuffer([ctx.texture((W, HH), 4, dtype='f2')], ctx.depth_renderbuffer((W, HH))); s.fb.use(); ctx.enable(moderngl.DEPTH_TEST); _, s.cam, s.proj = next(read_log(HM / f'cov/{log}/log.csv'))
        s.pl = {l.split()[0]: np.array(l.split()[1:], float) for l in open(Path(__file__).parent / f'places-{t}.txt') if l.strip()}; s.sx = np.sign(np.linalg.det(s.cam[:3, :3]))
    def tex(s, L):
        n = len(L); h, w = L[0].shape[:2]; x = s.c.texture((w, h), 4); x.build_mipmaps(0, n - 1)
        for k, l in enumerate(L): x.write(np.ascontiguousarray(np.dstack([l[..., :3], np.full(l.shape[:2], 255.)]).clip(0, 255).round().astype(np.uint8)).tobytes(), level=k)
        x.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); x.anisotropy = s.an; return x
    def see(s, x, place, yaw=0.):
        e, t = s.pl[place][:3], s.pl[place][3:]; f = (t - e) / np.linalg.norm(t - e); r = np.cross([0, 1, 0], f); r /= np.linalg.norm(r); r *= s.sx; u = np.cross(f, r) * s.sx; f = f + r * yaw; f /= np.linalg.norm(f); C = np.eye(4); C[0, :3], C[1, :3], C[2, :3], C[3, :3] = r, u, f, e
        s.p['u_vp'].write((np.linalg.inv(C) @ s.proj).astype('f4').tobytes()); s.fb.clear(); x.use(0)
        for on, v in s.D: s.p['on'].value = int(on); v.render(moderngl.TRIANGLES)
        a = np.frombuffer(s.fb.color_attachments[0].read(), 'f2').reshape(HH, W, 4)[::-1].astype(np.float32) * 255; return a
def gf(a, s):
    r = int(3 * s + 1); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax in (0, 1): a = np.moveaxis(a, ax, 0); b = np.concatenate([a[r:0:-1], a, a[-2:-r - 2:-1]]); a = np.moveaxis(sum(k[i] * b[i:i + a.shape[0]] for i in range(2 * r + 1)), 0, ax)
    return a.astype(np.float32)
Y = np.array([.299, .587, .114], np.float32); STEP = .5 / 2560 * 1.6
def meas(s, x, crop, full=None):
    p, a, b, c, d = crop; sl = np.s_[int(b * HH):int((b + d) * HH), int(a * W):int((a + c) * W)]; I = s.see(x, p)[sl]; J = s.see(x, p, STEP)[sl]; m = (I[..., 3] > 200).astype(np.float32); y, z = I[..., :3] @ Y, J[..., :3] @ Y; w = gf(m, 16) + 1e-3; lo = gf(y * m, 16) / w; k = m > .5
    k[:12] = k[-12:] = False; k[:, :12] = k[:, -12:] = False; f = np.fft.rfftfreq(y.shape[1]); best = min((np.abs(np.fft.irfft(np.fft.rfft(z, axis=1) * np.exp(2j * np.pi * f * q), y.shape[1], axis=1) - y)[k].mean() for q in np.arange(-1.2, 1.21, .1)))
    y2 = gf(y * m, 2) / (gf(m, 2) + 1e-3); return np.array([(y - lo)[k].std(), (y2 - lo)[k].std(), best, y[k].mean()]), I
if __name__ == '__main__':
    t, an, vs = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(','); s = Scene(t, an); X = {v: s.tex(levels(file(v, t, s.f))[1]) for v in ['orig'] + vs}; rows = []
    for c in CROPS[t]:
        R = {v: meas(s, x, c) for v, x in X.items()}; o = R['orig'][0]; print(f'{t} {c[0]} std {o[0]:4.1f} fl {o[2]:4.1f} | ' + ' | '.join(f'{v} {q[0] / o[0]:.2f} coarse {q[1] / o[1]:.2f} fl {q[2] / o[2]:.2f} mean {q[3] - o[3]:+.1f}' for v, (q, _) in R.items() if v != 'orig'), flush=True)
        if len(sys.argv) > 4: rows.append(np.concatenate([np.pad(R[v][1][:260, :357, :3], ((0, max(0, 260 - R[v][1].shape[0])), (0, 3), (0, 0))) for v in X], 1))
    if rows: im = Image.fromarray(np.concatenate(rows).clip(0, 255).astype(np.uint8)); im.save(sys.argv[4])
