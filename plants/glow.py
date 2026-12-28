"""No plant of the original brighter than the grass around it. The pictures of the original are thin and full of gaps; ours are closed, so a colour that gave a few bright dots there gives a white patch here.
Every plant of the original gets light = 2 x its colour x mean of its picture, compared with the new grass within a few metres; what is above LIMIT times that loses the excess. Only plantcolors_w2.w32 is written.
usage: glow.py layout-folder plants.dds [out-layout-folder]      env LIMIT (1.10), FLOOR (.10): nothing gets darker than that; prints before and after"""
import os, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from PIL import Image
lay, W3 = Path(sys.argv[1]), np.array([.3, .59, .11]); LIMIT, FLOOR, PEAK = [float(os.environ.get(k, v)) for k, v in (("LIMIT", "1.10"), ("FLOOR", ".10"), ("PEAK", ".62"))]
def cellmeans(f):                                       # mean and bright end of the visible part, 16 pictures of the original and the new ones (upper: short 4 x 4, lower: tall 4 x 4)
    im = np.asarray(Image.open(f).convert("RGBA").resize((2048, 2048), Image.BOX), float) / 255; R = {}
    for key, y, x, h in [(("o", r, c), r * 256, c * 256, 256) for r in range(4) for c in range(4)] + [(("s", r, c), r * 64, 1024 + c * 256, 64) for r in range(4) for c in range(4)] + [(("t", r, c), 256 + r * 192 + 0, 1024 + c * 256, 192) for r in range(4) for c in range(4)]:
        q = im[y:y + h, x:x + 256]; a = q[..., 3] > .5; v = q[..., :3][a] if a.sum() > 40 else np.zeros((1, 3)); R[key] = (v.mean(0), np.percentile(v @ W3, 95) / max((v @ W3).mean(), 1e-3), a.mean())
    return R
def plants(lay, M): return plants_of(read_plants(lay), M)
def plants_of(p, M):
    c = p.colours[:, [2, 1, 0]].astype(int); k = p.kind().astype(int); v = p.variant().astype(int); old = k < 2; b2, b3 = c[:, 0] >> 2 & 1, c[:, 0] >> 3 & 1
    row = np.where(old, np.where(b2 == 1, 3 - k, k), b2 + 2 * b3); pic = np.zeros((len(k), 3)); hi = np.ones(len(k))
    for kind, name in ((0, "o"), (1, "o"), (2, "s"), (3, "t")):
        for r in range(4):
            for q in range(4): s = (k == kind) & (row == r) & (v == q); pic[s] = M[name, r, q][0]; hi[s] = M[name, r, q][1]
    col = np.where(old[:, None], c / 255, ((c // np.array([16, 8, 16]) + .5) / [16, 32, 16]) ** 2 * .8); S = 2 * col * pic; lying = (k == 3) & (row == 3); return p, c, k, row, v, old, S, hi, lying
if __name__ == "__main__":
    M = cellmeans(sys.argv[2]); p, c, k, row, v, old, S, hi, lying = plants(lay, M); X = p.xyz(); lum = S @ W3; lo = X.min(0); G = 2.0; ix, iz = [((X[:, a] - lo[a]) / G).astype(int) for a in (0, 2)]; sh = (ix.max() + 1, iz.max() + 1); g = ~old & ~lying
    box = lambda a: sum(np.roll(np.roll(np.pad(a, 3), i, 0), j, 1) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2))[3:-3, 3:-3]; at = ix * sh[1] + iz; N, T = [box(np.bincount(at[g], w, sh[0] * sh[1]).reshape(sh)) for w in (None, lum[g])]
    ref = np.where(N[ix, iz] > 8, T[ix, iz] / np.maximum(N[ix, iz], 1), np.median(lum[g]) if g.any() else .25); o = old; print(lay.name if len(lay.parts) < 2 else "/".join(lay.parts[-2:]), "original plants", int(o.sum()), "| light: new grass mean %.3f" % (lum[g].mean() if g.any() else 0), "| original plants mean %.3f, their bright end 1 %% above %.2f, over 1.0 (white): %.1f %%" % (lum[o].mean(), np.percentile((lum * hi)[o], 99), ((lum * hi)[o] > 1).mean() * 100))
    for r in range(4):
        s = o & (row == r)
        if s.any(): print("   row", r, "n", int(s.sum()), "mean light %.3f" % lum[s].mean(), "against grass beside it %.2f" % (lum[s] / ref[s]).mean(), "over 1.3x: %.0f %%" % ((lum[s] > 1.3 * ref[s]).mean() * 100), "bright end over .8: %.0f %%" % (((lum * hi)[s] > .8).mean() * 100))
    ripe = np.isin(row, [int(v) for v in filter(None, os.environ.get("RIPE", "").split(","))])      # RIPE: picture rows with ripe corn, which is brighter than grass by nature
    LIMIT, PEAK = np.where(ripe, 1.6, LIMIT), np.where(ripe, .74, PEAK); r_ = lum / np.maximum(LIMIT * ref, FLOOR); f = np.where(o & (r_ > 1), np.maximum(r_, 1e-6) ** -.85, 1.0); f = np.where(o, np.minimum(f, PEAK / np.maximum(lum * hi, 1e-6)), 1.0); f = np.minimum(f, 1); flag = c[:, 0] & 7
    n_ = c.copy(); n_[o, 0] = np.clip(np.round((c[o, 0] * f[o] - flag[o]) / 8), 0, 31) * 8 + flag[o]; n_[o, 1:] = np.round(c[o, 1:] * f[o, None]).clip(1, 255); q = p.colours.copy(); q[:, [2, 1, 0]] = n_.astype(np.uint8); p.colours = q
    _, _, _, row2, _, _, S2, _, _ = plants_of(p, M); assert (row2 == row).all(); l2 = S2 @ W3      # the picture row is stored in the red bits: it must be the same afterwards
    print("   after: original plants mean %.3f, against grass beside them %.2f (before %.2f), bright end 1 %% above %.2f, over .8: %.1f %% (before %.1f %%)" % (l2[o].mean(), (l2[o] / ref[o]).mean(), (lum[o] / ref[o]).mean(), np.percentile((l2 * hi)[o], 99), ((l2 * hi)[o] > .8).mean() * 100, ((lum * hi)[o] > .8).mean() * 100))
    if len(sys.argv) > 3: d = Path(sys.argv[3]) / "lighting"; d.mkdir(parents=True, exist_ok=True); t = d / "new.tmp"; t.write_bytes(q.tobytes()); os.replace(t, d / "plantcolors_w2.w32")
