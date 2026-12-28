"""Gives every tree and bush a light side and a dark side. The baked colours of the leaves are nearly flat (measured on forest1/a: 115 on the sunny side
of a crown, 94 on the other), so the light is worked out again from the place of each leaf corner in its crown: outward direction against the sun,
depth inside the crown, shade of the ground around the foot, and a little variety from tree to tree. The mean brightness stays. Only the colour table changes,
same length, so no cost in the game at all. usage: treelight.py track_geom.w32 vertexcolors_w2.w32 lightmap1_w2.dds out.w32 [strength]"""
import sys, io; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *; from track import _Reader; from fo2.w32 import _vertex_layout; from PIL import Image
w = w32edit.read(sys.argv[1]); vc = np.fromfile(sys.argv[2], "<u4"); K = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; b = bytearray(open(sys.argv[3], "rb").read()); b[76] = 32; sunmap = np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGBA").resize((512, 512), Image.BOX))[..., 3] / 255.0
r = _Reader(bytes(w.tail)); r.skip(4 + 36 * len(w.batches)); na = r.u32(); leafidx = np.frombuffer(r.bytes(4 * na), "<u4") & 0xffffff; r.skip(28 * r.u32()); n = r.u32(); T = np.frombuffer(r.bytes(116 * n), "<f4").reshape(n, 29); I = T.view("<i4")
SUN = np.array([.5112, .8519, -.1136]); LM = (.00099, .500991, -.000992, .500372); rng = np.random.default_rng(3); by = vc.view(np.uint8).reshape(-1, 4)[:, :3].astype(float)      # b, g, r
F, W = np.zeros((len(vc), 3)), np.zeros(len(vc)); KIND = np.zeros(len(vc), int); SKY, WARM = np.array([1.08, 1.0, .95]), np.array([.88, 1.0, 1.05]); stat = []
for k in range(n):
    foot = T[k, 16:19].astype(float); bush = I[k, 0] == 1; parts = []
    for f in (23, 24):
        si = I[k, f]
        if si < 0: continue
        vb, t = w32edit.surface_triangles(w, si); s = w.streams[vb]; u = np.unique(t); v = s.floats()[u]; c = np.ascontiguousarray(v[:, _vertex_layout(s.flags)["color"]]).view("<u4"); m = c >> 24 != 255; parts.append((f, v[m, :3].astype(float), c[m] & 0xffffff))
    if I[k, 25] >= 0:
        s = w.surfaces[I[k, 25]]; o = s.streams[0][1] // 28; L = w.streams[s.streams[0][0]].floats()[o:o + s.poly_count, :3]; parts.append((25, L * T[k, 20:23] @ T[k, 4:16].reshape(3, 4)[:, :3] + foot, leafidx[I[k, 26]:I[k, 26] + s.poly_count]))
    leaves = [p for p in parts if p[0] != 23]
    if not leaves: continue
    P = np.concatenate([p[1] for p in leaves]); lo, hi = P[:, 1].min(), P[:, 1].max(); H = max(hi - lo, .3); rad = np.hypot(P[:, 0] - foot[0], P[:, 2] - foot[2]); e = np.linspace(0, 1, 11); env = np.array([max(rad[np.abs((P[:, 1] - lo) / H - q) < .12].max(initial=0), .25) for q in e])      # outline of the crown
    x, z = int(np.clip((LM[0] * foot[0] + LM[1]) * 512, 1, 510)), int(np.clip((LM[2] * foot[2] + LM[3]) * 512, 1, 510)); sun0 = sunmap[z - 1:z + 2, x - 1:x + 2].mean(); tone = np.clip(rng.normal(1, .07), .84, 1.16) * (1 + rng.normal(0, .035) * np.array([-1.0, .3, 1.0]))
    for f, p, idx in parts:
        d = p - foot; h = np.clip((p[:, 1] - lo) / H, 0, 1); R = np.hypot(d[:, 0], d[:, 2]); out = np.clip(R / np.interp(h, e, env), 0, 1.15); q = d[:, [0, 2]] / np.maximum(R, .05)[:, None]
        if f == 23: N = np.c_[q[:, 0], 0 * h, q[:, 1]]; depth = .75 + .25 * (1 - h)
        elif bush: N = np.c_[q[:, 0] * out, .35 + .9 * h, q[:, 1] * out]; depth = .55 + .45 * np.maximum(h, out * .8)
        elif f == 25: c = P.mean(0); s_ = np.maximum(np.abs(P - c).max(0), .5); N = (p - c) / s_; N[:, 1] = N[:, 1] * .8 + .15; depth = .62 + .38 * np.clip(np.linalg.norm((p - c) / s_, axis=1), 0, 1)
        else: N = np.c_[q[:, 0] * (.35 + .65 * out), .32 + .5 * h ** 3, q[:, 1] * (.35 + .65 * out)]; depth = .58 + .42 * out ** 1.3
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-6)[:, None]; lit = np.clip((N @ SUN + .12) / 1.12, 0, 1) ** 1.15; vis = sun0 + (1 - sun0) * (.25 if bush else np.clip(.35 + .9 * h, 0, 1)); amb = .66 + .18 * np.clip(N[:, 1], -1, 1)
        g = depth[:, None] * (amb[:, None] * SKY + (1.30 * lit * vis)[:, None] * WARM) * tone; kd = 0 if f == 23 else 3 if bush else 2 if f == 25 else 1; g = 1 + (g / 1.05 - 1) * K * (.6, .92, .72, .55)[kd]; KIND[idx] = kd; np.add.at(F, idx, g); np.add.at(W, idx, 1)
        if f != 23 and sun0 > .6: stat.append(g.mean())
m = W > 0; g = F[m] / W[m][:, None]; old = by[m]; new = old * g; kd = KIND[m]
for q in range(4): new[kd == q] *= old[kd == q].mean() / new[kd == q].mean() * (1, 1.05, 1, 1)[q]      # trunks, branches, pine sprites, bushes: each kind stays as bright as it was
out = vc.copy(); o8 = out.view(np.uint8).reshape(-1, 4); o8[m, :3] = np.clip(new, 8, 255).round(); out.tofile(sys.argv[4])
print("corners", int(m.sum()), "shared", int((W > 1).sum()), "mean", old.mean().round(1), "->", o8[m, :3].mean().round(1), "spread", np.percentile(old.mean(1), [5, 50, 95]).round(), "->", np.percentile(o8[m, :3].mean(1), [5, 50, 95]).round(), "at the limit", (new.max(1) > 255).mean().round(4), "factor of sunny trees", np.mean(stat).round(2))
