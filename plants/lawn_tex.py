"""Sheet of plants for the lawns of the stunts, the arenas and the canal, half as large as the one of the landscapes (2048 instead of 4096, a quarter of the memory).
The plants of the original keep their quarter exactly, level by level, enlarged once; beside them stand single blades: rows 1 and 2 of the short ones a mown lawn (cards five
times as wide as high), rows 3 and 4 a hand high, then the tall ones and, on the second page, the medium ones. With MOWN=1 (stunts) the tall ones are mown lawn too: the shader shows them further away, see lawn.py.
usage: lawn_tex.py original-plants.dds out.dds out.png [look.jpg]"""
import io, os, struct, subprocess, sys, tempfile; import numpy as np; from pathlib import Path; from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent)); import grass_tex as g; from grass_tex import cell, even
TEXCONV = os.environ.get("TEXCONV_EXE", "texconv.exe"); src, dst, png = sys.argv[1:4]; N = 2048; H = N // 2
def levels(path):                                      # all levels of a DDS file
    b = Path(path).read_bytes(); h, w = struct.unpack_from("<2I", b, 12); n = max(1, struct.unpack_from("<I", b, 28)[0]); s = 8 if b[84:88] == b"DXT1" else 16; o, out = 128, []
    for _ in range(n): z = bytearray(b[:128]); struct.pack_into("<2I", z, 12, h, w); struct.pack_into("<I", z, 28, 1); q = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * s; out.append(np.asarray(Image.open(io.BytesIO(bytes(z) + b[o:o + q])).convert("RGBA")).astype(np.float32) / 255); o += q; w, h = max(1, w // 2), max(1, h // 2)
    return out
def patch(W, Hh, long, clumps, deep, fan, wide=5.0, n=(6, 11)):
    """a piece of lawn as seen from above the road: clumps of blades whose roots lie at different depths, so that no card shows as a row. long: width of the card against its height, deep: how far up the hindmost roots lie, wide: width of a blade in pixels of the height"""
    Q, r = g.Q, g.rng; w = int(Hh * long); im = Image.new("RGB", (w * Q, Hh * Q), (70, 90, 38)); al = Image.new("L", im.size, 0); d, m = ImageDraw.Draw(im), ImageDraw.Draw(al); H = Hh * Q; at = (np.arange(clumps) + r.uniform(.1, .9, clumps)) / clumps; base = r.permutation((np.arange(clumps) + r.random(clumps)) / clumps) * deep
    for k in np.argsort(-base):                          # the hindmost first
        u = at[k]; hi = (1 - deep) * r.uniform(.72, 1.0) * (1 - .35 * abs(2 * u - 1) ** 3); c0 = r.uniform(.9, 1.1); far = .80 + .30 * (1 - base[k] / max(deep, 1e-6))
        for _ in range(int(r.integers(*n))):
            o = r.normal(0, 1); x0 = np.clip((u + o * .30 / clumps) * w, 4, w - 4) * Q; h = H * hi * r.uniform(.45, 1); lean = o * fan * r.uniform(.4, 1.2) + r.normal(0, .10); bend = float(np.clip(np.sign(lean) * r.uniform(.02, .45), -.45, .45)); x1 = x0 + (lean + bend) * h; q = (np.clip(x1, 6 * Q, (w - 6) * Q) - x0) / h / (lean + bend) if abs(lean + bend) > 1e-3 else 1
            col = (g.DRY[r.integers(len(g.DRY))] * .92 if r.random() < .04 else g.GREENS[r.integers(len(g.GREENS))] * r.uniform(.86, 1.14)) * c0 * r.uniform(.95, 1.05, 3); g.blade(d, m, x0, H, h, lean * max(q, 0), bend * max(q, 0), wide * Q * r.uniform(.75, 1.25), col, far * r.uniform(.85, 1.1), H * (1 - base[k] - r.uniform(0, .05)) + (2 * Q if base[k] < .06 else 0))
    c = g.done(im, al, w, Hh).astype(np.float32); a = c[..., 3] / 255; f = lambda v: np.asarray(Image.fromarray(v).resize((W, Hh), Image.BOX if w >= W else Image.BICUBIC)); A = f(a); rgb = np.stack([f(c[..., q] * a) / np.maximum(A, 1e-3) for q in range(3)], 2); low = np.stack([f(c[..., q]) for q in range(3)], 2); return np.dstack([np.where(A[..., None] > .04, rgb, low), np.clip(A * 1.15, 0, 1) * 255])
g.rng = np.random.default_rng(2026); S = np.zeros((2 * N, 2 * N, 4), np.uint8); WD = float(os.environ.get("WIDER", 1)); more = lambda k: round(k * WD)      # drawn at 4096, one level is dropped at the end; WIDER: mown lawn for cards that much wider, with so many more blades of the same thickness
def put(y, x, c): S[y:y + c.shape[0], x:x + c.shape[1]] = c
for q in range(16):
    r, c = q // 4, q % 4; k = int(g.rng.integers(0, 6))
    put(r * 128, N + c * 512, even(patch(512, 128, 5.4 * WD, more(9 + k % 3), .50, .55) if r < 2 else patch(512, 128, 4.0, 6 + k % 2, .24, .45, 5.6, (8, 13)), .70, 1.58))
    put(512 + r * 384, N + c * 512, even(patch(512, 384, 3.0 * WD, more(7 + k % 3), .26, .45, 5.2, (9, 14)) if os.environ.get("MOWN") else cell(512, 384, 36 + k, 6.4, .34, (.40, .97), (.06, .08, .08, .26)[r], (0, 0, .10, .20)[r], .66), .55, 1.20))
    if r < 3: put(N + r * 256, N + c * 512, even(cell(512, 256, 38 + k, 6.4, .42, (.42, .97), .06 if c else .14, 0 if q < 9 else .05, .84), .70, 1.25))
Image.fromarray(S).save(png)
if len(sys.argv) > 4: b = np.full((1024, 2048, 3), (74, 80, 44), np.float32); c = np.concatenate([S[:512, N:], S[N:N + 256, N:], S[512:768, N:]]).astype(np.float32); a = c[..., 3:] / 255; Image.fromarray((b * (1 - a) + c[..., :3] * a).clip(0, 255).astype(np.uint8)).save(sys.argv[4], quality=92)
# ---- levels: every smaller one keeps the share of the ground its blades hide (as mips.py), the quarter of the original comes from the original's own levels
im = S.astype(np.float64) / 255; hide = lambda a: np.where(a >= .75, 1, np.where(a > .03, a, 0)); dn = lambda v: v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, *v.shape[2:]).mean((1, 3)); P, A = im[..., :3] ** 2.2 * (im[..., 3:] + 1e-4), im[..., 3]; W = A + 1e-4; steep = lambda a, k: np.clip(a + (a - .55) * .35 * min(k, 3) / 3, 0, 1)
def cov(a, m): q = a.shape[0] // m; return hide(a).reshape(m, q, m, q).mean((1, 3))
c0 = cov(A, 32); O = levels(src); assert O[0].shape[0] == 512; body, k = [], 0; tmp = Path(tempfile.mkdtemp(dir=str(Path(dst).parent)))
def bigger(o):                                         # twice as large, colour weighted by alpha, so that no rim shows
    p = np.dstack([o[..., :3] * (o[..., 3:] + 1e-3), o[..., 3] + 1e-3]); q = np.stack([np.asarray(Image.fromarray(p[..., c]).resize((2 * o.shape[1], 2 * o.shape[0]), Image.BICUBIC)) for c in range(4)], 2); return np.dstack([q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3] - 1e-3]).clip(0, 1)
while A.shape[0] > 1:
    P, A, W = dn(P), dn(A), dn(W); n = A.shape[0]; m = min(32, n); want = c0.reshape(m, 32 // m, m, 32 // m).mean((1, 3)) * (1 + .015 * k); q = n // m; f = np.ones((m, m)); a = A
    for i in range(m):
        for j in range(m):
            v = A[i * q:(i + 1) * q, j * q:(j + 1) * q]; l_, h_ = .4, 4.0
            if want[i, j] < 1e-3 or v.max() < .02: continue
            for _ in range(18): t = (l_ * h_) ** .5; l_, h_ = (t, h_) if hide(steep(v * t, k)).mean() < min(want[i, j], 1) else (l_, t)
            f[i, j] = t
    a = steep(A * np.kron(f, np.ones((q, q))), k); rgb = (P / W[..., None]) ** (1 / 2.2)
    if n > 2: m2 = (dn(P) / dn(W)[..., None]) ** (1 / 2.2); up = np.dstack([np.asarray(Image.fromarray(m2[..., c].astype(np.float32)).resize((n, n), Image.BILINEAR)) for c in range(3)]); rgb = rgb + .5 * (rgb - up)
    o = np.dstack([rgb, a]).clip(0, 1); old = bigger(O[0]) if k == 0 else O[k - 1] if k - 1 < len(O) else None
    if old is not None and n >= 2 and old.shape[0] == n // 2: o[:n // 2, :n // 2] = old
    t = tmp / f"{k}.png"; Image.fromarray((o * 255).round().astype(np.uint8)).save(t, compress_level=1); subprocess.run([TEXCONV, "-nologo", "-y", "-dx9", "-srgb", "-sepalpha", "-f", "BC3_UNORM", "-m", "1", "-o", str(tmp), str(t)], check=True, stdout=subprocess.DEVNULL); d = (tmp / f"{k}.dds").read_bytes(); body.append(d[128:128 + max(1, n // 4) ** 2 * 16]); head = bytearray(d[:128]) if k == 0 else head; print(n, "covered %.3f of %.3f" % (hide(a)[:, n // 2:].mean() if n > 1 else hide(a).mean(), c0[:, 16:].mean()), end="; "); k += 1
struct.pack_into("<I", head, 8, struct.unpack_from("<I", head, 8)[0] | 0x20000); struct.pack_into("<I", head, 28, k); struct.pack_into("<I", head, 108, 0x401008); Path(dst).write_bytes(bytes(head) + b"".join(body))
for f in tmp.iterdir(): f.unlink()
tmp.rmdir(); print("\n" + Path(dst).name, Path(dst).stat().st_size, "bytes,", k, "levels")
