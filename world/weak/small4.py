"""the four small surfaces: the enlarged original with a light grain; colour, brightness and contrast as in the original"""
from letters import *
Y = np.array([.299, .587, .114])
def wgauss(a, s): r = int(4 * s + 2); m = 'wrap'; p = np.pad(a, [(r, r), (r, r)] + [(0, 0)] * (a.ndim - 2), m); return gauss(p, s)[r:-r, r:-r]
def noise(h, w, sx, sy, seed):                           # tileable noise, sx/sy: size of the grains in pixels
    g = np.random.default_rng(seed).normal(size=(h, w)); fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing='ij'); n = np.fft.ifft2(np.fft.fft2(g) * np.exp(-2 * np.pi ** 2 * ((fx * sx) ** 2 + (fy * sy) ** 2))).real; return n / n.std()
def load(n): o = Image.open(f'png/{n}-orig.png'); O = np.asarray(o.convert('RGB'), float); h, w = O.shape[:2]; P = np.pad(O, ((8, 8), (8, 8), (0, 0)), 'wrap').astype(np.uint8); C = np.asarray(Image.fromarray(P).resize((4 * w + 64, 4 * h + 64), Image.BICUBIC), float)[32:-32, 32:-32]; return O, C, np.asarray(Image.open(f'out/{n}.V2t.png'), float), None
def done(n, N, O, A=None):
    N = N + O.mean((0, 1)) - N.mean((0, 1)); im = Image.fromarray(N.clip(0, 255).round().astype(np.uint8)); im = im if A is None else Image.merge('RGBA', im.split() + (Image.fromarray(A.clip(0, 255).round().astype(np.uint8)),)); im.save(f'png/{n}-new.png'); p = np.asarray(Image.open(f'png/{n}-pub.png').convert('RGB'), float); print(n, 'mean', O.mean((0, 1)).round(1), N.mean((0, 1)).round(1), 'contrast original', O.std().round(1), 'public', p.std().round(1), 'new', N.std().round(1))
n = 'city-cityclassicbuildings_roof'; O, C, V2, V1 = load(n); s = (O @ Y).std(); g = noise(256, 256, .7, .7, 1) * .55 + noise(256, 256, 1.4, 1.4, 2) * .45; N = C; N = N.mean((0, 1)) + (N - N.mean((0, 1))) * 1.12; done(n, N + (g * s * .75)[..., None], O)          # felt with fine gravel
n = 'fields-metal_shiny'; O, C, V2, V1 = load(n); s = (O @ Y).std(); g = noise(256, 256, .65, .65, 3) * .7 + noise(256, 256, 1.5, .8, 4) * .3; N = C * .6 + V2 * .4; done(n, N + (g * s * .42)[..., None], O)
n = 'stunt-bowling_pin'; O, C, V2, V1 = load(n); g = noise(256, 1024, .7, .7, 5); done(n, C * .3 + V2 * .7 + (g * 2.2)[..., None], O)
n = 'stunt-sdm_metal_edge'; O, C, V2, V1 = load(n); g = noise(256, 1024, .7, .9, 6) * 3.4; a = np.asarray(Image.open(f'png/{n}-orig.png').getchannel('A')); h, w = a.shape; A = np.asarray(Image.fromarray(np.pad(a, 8, 'wrap')).resize((4 * w + 64, 4 * h + 64), Image.BICUBIC), float)[32:-32, 32:-32]; ap = np.asarray(Image.open(f'png/{n}-pub.png').getchannel('A'), float); print('alpha mean', a.mean().round(1), ap.mean().round(1), A.mean().round(1), 'std', a.std().round(1), ap.std().round(1), A.std().round(1))
N = C * .5 + V2 * .5 + g[..., None]; N[:] = (N @ Y)[..., None]; done(n, N, O, A)
