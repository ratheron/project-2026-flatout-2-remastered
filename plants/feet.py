"""Plants of the original: soft feet and no gap below them.
picture: feet.py picture in.dds out.dds            where a picture ends in a hard line at the lower edge of its cell, the stalks end at different heights and fade, as in the original; only the alpha changes (DXT3), in all levels
place:   feet.py place layout-folder ground.npz out-layout-folder     on slopes the lower side of a card hangs in the air: it is let down until both ends touch the ground, at most 35 cm"""
import os, struct, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *
if sys.argv[1] == "picture":
    d = bytearray(Path(sys.argv[2]).read_bytes()); h, w = struct.unpack_from("<II", d, 12); n = struct.unpack_from("<I", d, 28)[0]; assert d[84:88] == b"DXT3" and h == w; p = 128; H = w // 8; M = np.ones((4 * H, 4 * H)); did = []
    alphas = lambda B: np.stack([B[..., :8] & 15, B[..., :8] >> 4], -1).reshape(*B.shape[:2], 16) * 17.0
    for l in range(n):
        s = max(1, w >> l); b = max(1, s + 3 >> 2)
        if s >= 64:
            B = np.frombuffer(d, np.uint8, b * b * 16, p).reshape(b, b, 16).copy(); L = B[:b // 2, :b // 2]; a = alphas(L); im = a.reshape(b // 2, b // 2, 4, 4).swapaxes(1, 2).reshape(s // 2, s // 2)
            if l == 0:
                for r in range(4):
                    for c in range(4):
                        v = (im[r * H:(r + 1) * H, c * H:(c + 1) * H] > 90).mean(1); last = H - 1 - np.argmax(v[::-1] > .02); hard = last > .945 * H and v[int(last - .02 * H)] > .2
                        if not hard: continue
                        rng = np.random.default_rng(10 * r + c); q = rng.normal(size=3 * H); k = lambda g: np.convolve(q, np.exp(-(np.arange(-3 * g, 3 * g + 1) / g) ** 2 / 2) / (2.5 * g) ** .5, "same")[H:2 * H]
                        foot = (H - 1 - last) + np.clip(3 + 3 * k(H // 9) + 5 * np.abs(k(H // 60)) + 7 * np.abs(k(H // 170)), 0, 19) * H / 100; y = H - 1 - np.arange(H)[:, None]; M[r * H:(r + 1) * H, c * H:(c + 1) * H] = np.clip((y - foot[None]) / (.055 * H), 0, 1); did.append((r, c))
            f = 1 << l; m = M.reshape(s // 2, f, s // 2, f).mean((1, 3)); new = (im * m).reshape(b // 2, 4, b // 2, 4).swapaxes(1, 2).reshape(b // 2, b // 2, 16); ch = m.reshape(b // 2, 4, b // 2, 4).min((1, 3)) < .999
            t = np.round(new / 17).clip(0, 15).astype(np.uint8); E = t[..., ::2] | t[..., 1::2] << 4; L[ch, :8] = E[ch]; B[:b // 2, :b // 2] = L; d[p:p + b * b * 16] = B.tobytes()
        p += b * b * 16
    o = Path(sys.argv[3]); o.parent.mkdir(parents=True, exist_ok=True); t = o.with_suffix(".tmp"); t.write_bytes(d); t.replace(o); print(o.name, "soft feet for row, picture:", did)
else:
    lay, g, out = Path(sys.argv[2]), np.load(sys.argv[3]), Path(sys.argv[4]); p = read_plants(lay); lo, h = g["lo"], g["h"]; C = .25; X = p.xyz(); Z = p.size(); an = p.turn() * 2 * np.pi / 256 - np.pi; old = p.kind() < 2
    at = lambda x, z: h[np.clip(((x - lo[0]) / C).astype(int), 0, h.shape[0] - 1), np.clip(((z - lo[1]) / C).astype(int), 0, h.shape[1] - 1)]
    E = np.stack([at(X[:, 0] + np.cos(an) * Z[:, 0] * f, X[:, 2] + np.sin(an) * Z[:, 0] * f) for f in (-.7, -.35, 0, .35, .7)]); mid = E[2]; ok = old & (E.min(0) > -1e8) & (np.abs(mid - X[:, 1]) < .6); gap = X[:, 1] - E.min(0); down = np.where(ok, np.clip(gap - .02, 0, .35), 0); b = p.box; step = (b[3] - b[2]) / 65535
    y = (p.rec[:, 1] & 0xffff).astype(int); ny = np.clip(y - np.round(down / step).astype(int), 0, 65535); p.rec = p.rec.copy(); p.rec[:, 1] = (p.rec[:, 1] & 0xffff0000) | ny.astype(np.uint32); g2 = p.xyz()[:, 1] - E.min(0)
    say = lambda v: "over 5 cm %.0f %%, over 15 cm %.1f %%" % ((v[ok] > .05).mean() * 100, (v[ok] > .15).mean() * 100); print("/".join(lay.parts[-2:]), "original plants on known ground", int(ok.sum()), "of", int(old.sum()), "| lower side above the ground:", say(gap), "-> ", say(g2), "| let down on average %.0f cm" % (down[ok].mean() * 100))
    write_plants(p, out)
