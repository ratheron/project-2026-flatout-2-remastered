"""Short grass on the lawns of the stunts, the arenas and the canal: upright tufts of single blades (lawn_tex.py), very short beside the road, longer the further away; on the stunts it stays very short.
The plants of the original all stay (place, size, turn, colour in every weather). Cells, search tree, visibility numbers and the coding of the cards are those of lawn_w.py, see there and in shaders/grass2.hlsl.
Grass is where picture times light map is green: the light map paints concrete, earth and sand on the same material. Markings and everything else lying on the lawn keep a free strip.
usage: lawn.py area layout-folder(original) map.npz(lawnmap.py) picture-folder[,second folder] sheet.png(lawn_tex.py) out-layout-folder [name=value ...]       a value replaces the one in AREAS"""
import io, re, sys; from pathlib import Path; from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); from track import *
# high: height of the blades in metres by metres from the road, most: never higher; many: cards per m2 likewise; green: from which green excess on it counts as grass, and from which on fully; verge: the same for the strips beside the road, whose material is a pavement
# short, tall: half width and height, smallest and largest, of the two kinds of cards. The shader takes the short ones away between 13 and 59 m from the camera (half of them within 25 m), the tall ones between 16 and 78 m: far = share of the tall kind by height, so that a lawn can also be seen from a car
# thin: how much the density changes from place to place, uneven: the same for the height, clump: also from tuft to tuft, where it is higher it is denser too; tone: light from tuft to tuft, over a metre and at random, dark: never darker than that; dry: share of dry tufts; wall: height along walls and fences; fringe: so many metres of single tufts beyond the edge of the lawn, on earth only
AREAS = dict(stunt=dict(high=[(0, .106)], most=.125, many=[(0, 44)], green=(.10, .20), short=((.12, .055), (.24, .130)), tall=((.135, .055), (.255, .130)), far=[(0, .45)], thin=(.25, .85, 1.15), uneven=.35, vary=.13, clump=0, tone=(.16, .15), dark=.86, dry=0, full=1900, mown=1, lift=.87, by={"2": 1.09, "3": 1.08, "4": 1.09, "5": 1.06}),
             arena=dict(high=[(0, .19), (3, .23), (8, .30), (16, .38), (30, .46)], most=.60, many=[(0, 135), (5, 110), (12, 62), (25, 28), (60, 8)], green=(.05, .15), short=((.10, .060), (.22, .200)), tall=((.13, .120), (.46, .620)), far=[(.11, .15), (.17, .85), (.20, 1)], thin=(1.2, .45, 1.5), uneven=.9, vary=.20, clump=1.1, tone=(.30, .14), dry=.09, wall=.40, fringe=1.1, cap=260000, full=1000, lift=.756),
             canal=dict(high=[(0, .175), (3, .21), (8, .28), (16, .36), (30, .44)], most=.55, many=[(0, 120), (5, 95), (12, 50), (25, 22), (60, 6)], green=(.08, .21), verge=(.11, .20), short=((.10, .060), (.22, .200)), tall=((.13, .120), (.46, .620)), far=[(.11, .15), (.17, .85), (.20, 1)], thin=(1.2, .45, 1.5), uneven=.9, vary=.20, clump=1.1, tone=(.30, .14), dry=.09, wall=.38, fringe=.7, cap=240000, full=1000, lift=.79))
LAYOUTS = dict(arena5=dict(lift=.80), arena6=dict(lift=.735))                                        # what differs from the area
area, src, z_, tex, out = sys.argv[1], Path(sys.argv[2]), np.load(sys.argv[3]), [Path(q) for q in sys.argv[4].split(",")], Path(sys.argv[6]); O = AREAS[area]; O.update(LAYOUTS.get(src.parent.name, {})); O.update({k: eval(v) for k, v in (q.split("=", 1) for q in sys.argv[7:])}); C = .25; rng = np.random.default_rng(1303); W3 = np.array([.3, .59, .11])
lo, h, mat, oh, ol, omat, lmat, luv, tuv = [z_[k] for k in ("lo", "h", "mat", "oh", "ol", "omat", "lmat", "luv", "tuv")]; names = [str(q) for q in z_["names"]]; shape = h.shape; ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1).astype(np.float32); along = lambda x, t: np.interp(x, [q[0] for q in t], [q[1] for q in t]).astype(np.float32)
def level(p, k=0):                                     # one level of a DDS file, red green blue
    b = bytearray(Path(p).read_bytes()); b[76] = 32; H, W = struct.unpack_from("<2I", b, 12); s = 8 if b[84:88] == b"DXT1" else 16; o = 128
    for _ in range(k): o += max(1, (W + 3) // 4) * max(1, (H + 3) // 4) * s; W, H = max(1, W // 2), max(1, H // 2)
    z = bytearray(b[:128]); struct.pack_into("<2I", z, 12, H, W); struct.pack_into("<I", z, 28, 1); return np.asarray(Image.open(io.BytesIO(bytes(z) + bytes(b[o:o + max(1, (W + 3) // 4) * max(1, (H + 3) // 4) * s]))).convert("RGB")).astype(np.float32)
def look(P, uv, wrap):                                 # bilinear
    H, W = P.shape[:2]; a, b = uv[:, 0] * W - .5, uv[:, 1] * H - .5
    if not wrap: a, b = np.clip(a, 0, W - 1), np.clip(b, 0, H - 1)
    i, j = np.floor(a).astype(int), np.floor(b).astype(int); fa, fb = (a - i)[:, None], (b - j)[:, None]; m = (lambda v, n: v % n) if wrap else (lambda v, n: np.minimum(v, n - 1)); i1, j1, i, j = m(i + 1, W), m(j + 1, H), m(i, W), m(j, H); return (P[j, i] * (1 - fa) + P[j, i1] * fa) * (1 - fb) + (P[j1, i] * (1 - fa) + P[j1, i1] * fa) * fb
def noise(cell, seed):
    r = np.random.default_rng(seed); g = r.random((int(shape[0] * C / cell) + 3, int(shape[1] * C / cell) + 3)).astype(np.float32); a, b = np.arange(shape[0]) * C / cell, np.arange(shape[1]) * C / cell; i, j = a.astype(int), b.astype(int); s = lambda t: t * t * (3 - 2 * t); fa, fb = s(a - i)[:, None].astype(np.float32), s(b - j)[None].astype(np.float32); return (g[i][:, j] * (1 - fa) + g[i + 1][:, j] * fa) * (1 - fb) + (g[i][:, j + 1] * (1 - fa) + g[i + 1][:, j + 1] * fa) * fb
cell_ = lambda x, z: (np.clip(((x - lo[0]) / C).astype(int), 0, shape[0] - 1), np.clip(((z - lo[1]) / C).astype(int), 0, shape[1] - 1))
def ground(x, z):                                      # height of the ground, -1e9 beside it
    a, b = np.clip((x - lo[0]) / C - .5, 0, shape[0] - 1.01), np.clip((z - lo[1]) / C - .5, 0, shape[1] - 1.01); i, j = a.astype(int), b.astype(int); fa, fb = a - i, b - j; q = np.stack([h[i, j], h[i + 1, j], h[i, j + 1], h[i + 1, j + 1]]); return np.where(q.min(0) > -1e8, (q[0] * (1 - fa) + q[1] * fa) * (1 - fb) + (q[2] * (1 - fa) + q[3] * fa) * fb, -1e9)
# ---- where grass grows
ms = materials(w32edit.read(src / "geometry/track_geom.w32").head); G = [i for i, m in enumerate(ms) if m.ints[3] in (1, 2) and m.name in ("sdm_terrain_grass", "dm_terrain_forest", "sdm_side_forest", *(("sdm_side_walkwaya", "sdm_side_walkwayb", "sdm_road_dirt_side") if "verge" in O else ())) and (mat == i).any()]; weather = sorted(q.stem.split("_")[1] for q in (src / "lighting").glob("plantcolors_w*.w32")); w0 = "w2" if weather == ["w2"] else "w1"
PICT = {i: level(next(q / ms[i].textures[1].lower().replace(".tga", ".dds") for q in tex if (q / ms[i].textures[1].lower().replace(".tga", ".dds")).exists()), 4) for i in G}; LIGHT = {w: level(src / f"lighting/lightmap1_{w}.dds") for w in weather}; lawn = np.isin(mat, G) & (h > -1e8)
def under(i, j, w, du=0):                              # colour of the ground as the game shows it, 0..1
    uv, tu, m = luv[i, j], tuv[i, j], mat[i, j]; g = np.zeros((len(i), 3), np.float32)
    for k in G: q = m == k; g[q] = look(PICT[k], tu[q], True)
    return look(LIGHT[w], uv, False) * g / 255 ** 2 * 1.07
i, j = np.nonzero(lawn); u0 = under(i, j, w0); U = np.zeros(shape + (3,), np.float32); U[i, j] = u0
def soft(v, m, r):                                     # mean over 2 r + 1 cells both ways, of the lawn only
    f = lambda a: (lambda c: c[2 * r + 1:] - c[:-2 * r - 1])(np.cumsum(np.pad(a, ((r + 1, r), (0, 0))), 0, dtype=np.float64)); g = lambda a: f(f(a).T).T; return (g(v * m) / np.maximum(g(m.astype(np.float32)), 1)).astype(np.float32)
B = np.stack([soft(U[..., c], lawn, 1) for c in range(3)], 2); green = (B[..., 1] - (B[..., 0] + B[..., 2]) / 2) / np.maximum(B.max(2), .02); lum = B @ W3; CL = noise(1.3, 5) * .6 + noise(4.5, 6) * .4; grow = ramp(green + (CL - .5) * .06, *O["green"]) * lawn
if "verge" in O: q = np.isin(mat, [k for k in G if "terrain" not in ms[k].name]); grow[q] = ramp(green + (CL - .5) * .06, *O["verge"])[q]      # strips between kerb and pavement, painted green in places
grow *= ~((oh > h + .4) & (lum < .055))                  # the floor of a building, painted black
line = np.isin(lmat, [k for k, n in enumerate(names) if "line" in n and ("traffic" in n or "mark" in n)]) & (np.abs(ol - h) < .4); low = (ol < h + .45) & (ol > h - .3) & ~line; free = np.minimum(far_from(line, 3.0) - .25, far_from(low, 3.0)) if (line | low).any() else np.full(shape, 9., np.float32); edge = far_from(~lawn, 3.0); steep = np.hypot(*np.gradient(np.where(h > -1e8, h, 0), C)); grow = grow * (free > .2) * (edge > .2) * (1 - ramp(steep, .9, 1.3)); del steep
road = np.isin(mat, [k for k, n in enumerate(names) if n.startswith("sdm_road") or n.startswith("sdm_side_walk") or n.startswith("sdm_arena_jump")]); cor, _ = driven(src, lo, shape); D = np.minimum(far_from(road, 70.0), far_from(cor & lawn if area != "stunt" else road, 70.0)); 
soil = np.isin(mat, [k for k, n in enumerate(names) if n in ("sdm_road_medium", "sdm_road_soft_mark", "sdm_road_dirt", "sdm_road_dirt_side")]) | lawn; fringe = np.zeros(shape, bool); G_COL = None
if "fringe" in O:                                      # colour there: that of the grass next to it
    full_ = grow > .5; fd = far_from(full_, 2.0); fr = (~full_) & (fd < O["fringe"]) & soil & (h > -1e8) & (free > .2) & ~((oh > h + .4) & (lum < .055)); few = np.where(fr, (1 - fd / O["fringe"]) * .8 * ramp(noise(.55, 31), .45, .65), 0); fringe = fr & (few > grow); grow = np.maximum(grow, few); G_COL = np.stack([soft(U[..., c], full_, 4) for c in range(3)], 2); print(f"  single tufts beyond the edge on {(fringe & (few > .03)).sum() * C * C:.0f} m2")
print(f"{'/'.join(src.parts[-3:])}: lawn {lawn.sum() * C * C:.0f} m2, grass {(grow > .5).sum() * C * C:.0f} m2, markings {line.sum() * C * C:.0f} m2, weathers {weather}")
if area == "stunt": reach = None
else:                                                  # where a car or a fixed camera can be, as in lawn_w.py
    rm = np.frombuffer((src / "data/resetmap.4b").read_bytes(), np.uint8); rm = np.stack([rm & 15, rm >> 4], 1).reshape(256, 256); (rx, rz), (sx, sz) = [[float(v) for v in re.findall(r"-?[\d.]+", t)] for t in (src / "data/resetmap.bed").read_text().strip().splitlines()[:2]]; xs, zs = lo[0] + (np.arange(shape[0]) + .5) * C, lo[1] + (np.arange(shape[1]) + .5) * C; at = lambda v, a, e: np.clip(((v - a) / (e - a) * 256).astype(int), 0, 255)
    reach = cor | (rm[at(zs, rz, sz)][:, at(xs, rx, sx)].T == 8); cams = np.array(re.findall(r"\tPosition=\{(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\}", (src / "data/camera.ini").read_text(encoding="latin1"))).astype(float).reshape(-1, 3); reach[cell_(cams[:, 0], cams[:, 2])] = True; near = far_from(reach, 90.0); print(f"  a car can be on {reach.sum() * C * C:.0f} m2")
# ---- tufts: every quarter metre gets its share, so that no holes and no rows show
p = read_plants(src, w0); X = p.xyz(); box = np.array(p.box, float); SMIN = np.array([[.40, .40], [.40, .45], *[O[k][0] for k in ("short", "tall")]], "<f4"); SMAX = np.array([[1.2, 1.4], [1.2, 1.4], *[O[k][1] for k in ("short", "tall")]], "<f4"); assert np.abs(p.size_min - [[.4, .4], [.4, .45], [.4, .45], [.4, .4]]).max() < 1e-5 and np.abs(p.size_max - [1.2, 1.4]).max() < 1e-5
patch = noise(1.1, 21) * .5 + noise(3.6, 22) * .5; HIGH = along(D, O["high"]); free1 = np.minimum(far_from(line, 3.0) - .25, 9) if line.any() else np.full(shape, 9., np.float32); WALL = np.zeros(shape, np.float32)
if "wall" in O: stand = (oh > h + .5) & (ol < h + .45) & (ol > h - .6) & (h > -1e8); WALL = (1 - ramp(far_from(stand, 3.0), .5, 1.9)) if stand.any() else WALL; HIGH = np.maximum(HIGH, HIGH + (O["wall"] - HIGH) * WALL); print(f"  longer grass along things that stand there on {((WALL > .3) & (grow > .5)).sum() * C * C:.0f} m2")
bump = (noise(.75, 23) - .5) * O["clump"]; HIGH = HIGH * np.exp((patch - .5) * O["uneven"] + bump) * (1 - .25 * fringe); HIGH = np.minimum(HIGH, .055 + .04 * np.maximum(free1, 0) + 9 * (free1 > 2.0)); MANY = along(D, O["many"]) * grow * np.clip(1 + (CL - .5) * O["thin"][0], *O["thin"][1:]) * np.exp(bump * .8)
if reach is not None: MANY = MANY * (near < 72); MANY = np.where(near > 14, MANY * np.maximum(1 - np.sqrt(np.clip((near - 14) / 46, 0, 1)), .10), MANY)      # the shader takes most cards away by then anyway
three = ramp(HIGH, .095, .125) * ("mown" not in O); n3 = 1 + 2 * three; e = MANY * C * C / n3; e = np.floor(e + rng.random(shape).astype(np.float32)).astype(np.int32); i, j = np.nonzero(e); k = np.repeat(np.arange(len(i)), e[i, j]); i, j = i[k], j[k]; m = len(i); x, z = lo[0] + (i + rng.random(m)) * C, lo[1] + (j + rng.random(m)) * C; tall3 = rng.random(m) < three[i, j]
t = np.repeat(np.arange(m), np.where(tall3, 3, 1)); first = np.r_[0, np.cumsum(np.where(tall3, 3, 1))[:-1]]; nth = np.arange(len(t)) - first[t]; n = len(t); hgt = np.minimum(HIGH[i, j][t] * np.exp(rng.normal(0, O["vary"], m))[t] * rng.uniform(.82, 1.18, n), O["most"] * rng.uniform(.85, 1, n)); turn = ((rng.random(m)[t] + nth / 3 + rng.normal(0, .035, n)) * .5 % 1 * 256).astype(int) + rng.integers(0, 2, n) * 128; turn %= 256; x, z = x[t] + rng.normal(0, .03, n) * (nth > 0), z[t] + rng.normal(0, .03, n) * (nth > 0)
kind = np.where(rng.random(m)[t] < along(hgt, O["far"]), 3, 2); hgt = np.clip(hgt, SMIN[kind, 1], SMAX[kind, 1]); size = np.round((hgt - SMIN[kind, 1]) / (SMAX[kind, 1] - SMIN[kind, 1]) * 255).astype(int); hw = SMIN[kind, 0] + (SMAX[kind, 0] - SMIN[kind, 0]) * size / 255; page = ((kind == 2) & (hgt > .15)).astype(int); mown = "mown" in O
r_ = rng.integers(0, 16, n); s_ = rng.random(m)[t]; pic = np.where(kind == 3, r_, 8 + r_ % 8) if mown else np.where(kind == 3, np.where(s_ < .8, r_ % 8, np.where(s_ < .95, 8 + r_ % 4, 12 + r_ % 4)), np.where(page == 1, r_ % 12, np.where(hgt < .115, r_ % 8, 8 + r_ % 8)))
qx, qz = np.round((x - box[0]) / (box[1] - box[0]) * 4095).astype(int), np.round((z - box[4]) / (box[5] - box[4]) * 4095).astype(int); inside = (qx >= 0) & (qx < 4096) & (qz >= 0) & (qz < 4096); print(f"  cards {n}, outside the box of the file {int((~inside).sum())}, the grid is {(box[1] - box[0]) / 4095:.3f} x {(box[5] - box[4]) / 4095:.3f} m"); qx, qz = np.clip(qx, 0, 4095), np.clip(qz, 0, 4095); x, z = box[0] + qx * (box[1] - box[0]) / 4095, box[4] + qz * (box[5] - box[4]) / 4095
# ---- colour: that of the ground below, once per weather; the coding as in lawn_w.py
S_ = np.asarray(Image.open(sys.argv[5]).convert("RGBA"))
def means(x0, y0, w, h, foot, tip): a = S_[y0:y0 + h, x0:x0 + w].astype(float); al = a[..., 3:] / 255; g = np.linspace(tip, foot, h)[:, None, None]; return (a[..., :3] * al * g).sum((0, 1)) / al.sum() / 255
PM = {(2, 0): [means(2048 + q % 4 * 512, q // 4 * 128, 512, 128, .70, 1.58) for q in range(16)], (3, 0): [means(2048 + q % 4 * 512, 512 + q // 4 * 384, 512, 384, .55, 1.20) for q in range(16)], (2, 1): [means(2048 + q % 4 * 512, 2048 + q // 4 * 256, 512, 256, .70, 1.25) for q in range(12)]}; PC = np.empty((n, 3))
for (a, b), v in PM.items(): q = (kind == a) & (page == b); PC[q] = np.array(v)[pic[q]]
def pack(c):                                           # 4, 5 and 4 bits hold the square root; the three are rounded together, so that neither brightness nor hue jumps
    f = np.array([16, 32, 16]); r = np.empty(c.shape, int); T_ = np.array([(a, b, d) for a in (0, 1) for b in (-1, 0, 1, 2) for d in (0, 1)])
    for a in range(0, len(c), 400000): q = np.clip(c[a:a + 400000], 1e-4, .8); t_ = np.clip(np.floor(np.sqrt(q / .8) * f - .5)[:, None] + T_, 0, f - 1); v = .8 * ((t_ + .5) / f) ** 2; lq, lv = (q @ W3)[:, None], v @ W3; k_ = (5 * (lv / lq - 1) ** 2 + ((v / lv[..., None] - (q / lq)[:, None]) ** 2 * np.where(v / lv[..., None] > (q / lq)[:, None], [2, 1, 3], [2, 1, .4])).sum(2) + rng.random(lv.shape) * .003).argmin(1); r[a:a + 400000] = t_[np.arange(len(q)), k_]
    return r
tone = np.exp((noise(1.2, 11)[i, j][t] - .5) * O["tone"][0] + rng.normal(0, O["tone"][1], m)[t]); tone = np.maximum(tone, O.get("dark", 0)); tone /= tone.mean(); hue = rng.normal(0, 1, m)[t]; dry = (rng.random(m)[t] < O["dry"] * (1 + 2 * ramp(hgt, .1, .25))) & tall3[t]; ok = inside.copy(); HI = {}
iu, ju = cell_(x, z); off_ = edge[iu, ju] < .3; iu, ju = np.where(off_, i[t], iu), np.where(off_, j[t], ju)      # a card moved off the lawn by the grid of the file keeps the colour of its own place
for w in weather:
    u = under(iu, ju, w).astype(float); q = fringe[i[t], j[t]]
    if q.any(): u[q] = G_COL[i[t][q], j[t][q]]
    l = np.maximum(u @ W3, 1e-3); lift = O["lift"] * O.get("by", {}).get(str(w).lstrip("w"), 1); goal = u * (tone * lift)[:, None] * np.exp(hue[:, None] * [.035, .008, -.05]); d_ = np.array([1.13, 1.0, .60]) * (l * 1.08 * lift)[:, None] * tone[:, None]; goal = np.where(dry[:, None], goal * .35 + d_ * .65, goal); c = goal / (2 * PC); HI[w] = pack(c)
    if w == w0: print("  too bright for the format", float((c.max(1) > .8).mean().round(4)))
ux, uz = np.cos((turn - 128) / 256 * 2 * np.pi), np.sin((turn - 128) / 256 * 2 * np.pi); way = rng.integers(0, 4, n); step = np.where(kind == 3, .08, .04); Y, CODE = {}, {}
for w in weather:                                      # the high bits of the colour also move a card by up to 12 cm, so its height is another one in every weather: the lowest counts, all lawns with more than one are flat
    hi = HI[w]; X1 = x + ((hi @ [.3125, .5625, .1875]) % 1 - .46875) * .25; Z1 = z + ((hi @ [.4375, .1875, .8125]) % 1 - .46875) * .25; m1 = ground(X1, Z1); e1, e2 = [ground(X1 + s * ux * hw * .6, Z1 + s * uz * hw * .6) for s in (1, -1)]; ok &= np.minimum.reduce([m1, e1, e2]) > -1e8; Y[w] = np.minimum(m1, (e1 + e2) / 2)
    for s in (1, 0, -1): a, b = cell_(X1 + s * ux * hw * .85, Z1 + s * uz * hw * .85); ok &= (soil if "fringe" in O else lawn)[a, b] & (free[a, b] > .05) & ((grow[a, b] > .08) | fringe[i[t], j[t]])
    CODE[w] = np.clip(np.floor((e1 - e2) / 1.6 / step + 3.5 + rng.random(n)), 0, 7).astype(int)
y = np.min([Y[w] for w in weather], 0) - np.where(kind == 3, .04, .008)
if reach is not None:                                  # cards the shader has taken away before any car gets near enough to see them
    hi = HI[w0]; rnd = (hi @ [.3771, .6193, .2837] + way * .37 + (pic & 3) * .23 + (pic >> 2) * .41 + CODE[w0] * .137) % 1; ok &= near[i, j][t] < np.where(kind == 3, 16 + 62 * rnd, 13 + 46 * rnd ** 2) + 8 + 9
    q = np.nonzero(ok)[0]; far = near[i, j][t]
    G4 = 4.0; nx, nz = int(shape[0] * C / G4) + 1, int(shape[1] * C / G4) + 1; cx, cz = np.meshgrid(lo[0] + (np.arange(nx) + .5) * G4, lo[1] + (np.arange(nz) + .5) * G4, indexing="ij"); at4 = ((x - lo[0]) / G4).astype(int) * nz + ((z - lo[1]) / G4).astype(int); V = []
    for _, _, c_ in ai_routes(src):
        r = c_[:, [0, 2]].astype(float); a = np.r_[0, np.cumsum(np.hypot(*np.diff(r, axis=0).T))]; s = np.arange(0, a[-1], 10.0); E, F = [np.stack([np.interp(s + o_, a, r[:, k]) for k in (0, 1)], 1) for o_ in (0, 10)]
        for (ex, ez), v in zip(E, F - E):
            if np.hypot(*v) >= .5: v = v / np.hypot(*v); f_ = (cx - ex) * v[0] + (cz - ez) * v[1]; V.append(np.nonzero(((np.hypot(cx - ex, cz - ez) < 107) & (f_ > -2) & (np.abs((cx - ex) * v[1] - (cz - ez) * v[0]) < np.maximum(f_, 0) * 1.4 + 3)).ravel())[0])
    if V:
        def views(s): c = np.bincount(at4[s], minlength=cx.size); k = np.array([c[v].sum() for v in V]); most = np.zeros(cx.size); [np.maximum.at(most, v, a) for v, a in zip(V, k)]; return k, most
        k0, most = views(ok); need = np.minimum(1, O["cap"] / np.maximum(most, 1))[at4]; keep = np.where(need < 1, need ** np.interp(D[i, j][t], [0, 8, 25], [.25, 1, 1.8]), 1); hs = (qx * .8191725134 + qz * .6710436067) % 1; ok &= hs < keep; k1, _ = views(ok); print(f"  cards in one view along the routes: median {np.median(k0):.0f}, most {k0.max()}; after thinning {np.median(k1):.0f}, {k1.max()}")
q = np.nonzero(ok)[0]; x, y, z, qx, qz, turn, size, kind, pic, way, hw, hgt, page, D_ = [v[q] for v in (x, y, z, qx, qz, turn, size, kind, pic, way, hw, hgt, page, D[i, j][t])]; n = len(q)
def colours(w): hi, code = HI[w][q], CODE[w][q]; return hi[:, 0] << 4 | (kind & 1) | (pic & 1) << 1 | (pic >> 2) << 2, hi[:, 1] << 3 | way, hi[:, 2] << 4 | page << 3 | code
print("  cards that stay", n, "tall", int((kind == 3).sum()), "medium", int(page.sum()), "| by metres from the road:", ", ".join(f"{a}-{b} m {((D_ >= a) & (D_ < b)).sum() / max(((D >= a) & (D < b) & (grow > .5)).sum() * C * C, 1):.1f} per m2 {hgt[(D_ >= a) & (D_ < b)].mean() * 100 if ((D_ >= a) & (D_ < b)).any() else 0:.0f} cm" for a, b in ((0, 5), (5, 12), (12, 25), (25, 45), (45, 71))))
# ---- the plants of the original, then cells and files, as in lawn_w.py
N0 = len(p.rec); N = n + N0; J = lambda a, b: np.concatenate([a, b]); ok_, ov = p.kind(), p.variant().astype(int); okl = np.isin(ok_, (1, 2)).astype(int); os_ = p.size(); y0, y1 = min(box[2], y.min() - .05), max(box[3], y.max() + .05); grown = y0 < box[2] or y1 > box[3]; Yq = lambda v: np.clip(np.round((v - y0) / (y1 - y0) * 65535), 0, 65535).astype(np.uint32); qy = J(Yq(y), Yq(X[:, 1]) if grown else p.rec[:, 1].astype(np.uint32) & 0xffff)
QX, QZ = J(qx, p.rec[:, 0].astype(int) & 0xfff), J(qz, p.rec[:, 0].astype(int) >> 12 & 0xfff); x, y, z, hw, hgt = J(x, X[:, 0]), J(y, X[:, 1]), J(z, X[:, 2]), J(hw, os_[:, 0]), J(hgt, os_[:, 1]); rec = np.stack([QX.astype(np.uint32) | QZ.astype(np.uint32) << 12 | J(pic & 3, ov).astype(np.uint32) << 24 | J(kind, okl).astype(np.uint32) << 26 | J(np.zeros(n, int), p.wind().astype(int)).astype(np.uint32) << 28, qy | J(turn, p.turn().astype(int)).astype(np.uint32) << 16 | J(size, p.scale().astype(int)).astype(np.uint32) << 24], 1)
nodes, cells, P, todo = {}, [], np.stack([x, z], 1), [(1, np.arange(N))]; FULL = O.get("full", 600)
while todo:
    k, s = todo.pop(); e = np.ptp(P[s], axis=0); ax = int(e[1] > e[0])
    if len(s) <= FULL and (e.max() <= 18 or k >= 1 << 14) or len(s) < 2 or e.max() < .5: nodes[k] = ("leaf", len(cells)); cells.append(s); continue
    v = P[s, ax]
    for at_ in (np.median(v), (v.min() + v.max()) / 2):          # on a narrow strip more than half of them can lie on the first column of the grid: then in the middle
        cut = np.frombuffer(np.uint32(np.float32(at_).view(np.uint32) & ~np.uint32(3) | np.uint32(2 * ax)).tobytes(), "<f4")[0]; l = v < cut
        if l.any() and not l.all(): break
    if not l.any() or l.all(): nodes[k] = ("leaf", len(cells)); cells.append(s); continue
    nodes[k] = ("split", cut, ax); todo += [(2 * k + 1, s[~l]), (2 * k, s[l])]
nn = max(nodes); cmin = np.array([[(x[s] - hw[s]).min() - .7, y[s].min() - .25, (z[s] - hw[s]).min() - .7] for s in cells]); cmax = np.array([[(x[s] + hw[s]).max() + .7, (y[s] + hgt[s]).max() + .35, (z[s] + hw[s]).max() + .7] for s in cells]); vb = (src / "geometry/plant_vdb.gen").read_bytes(); _, ob = read_cells(src); nobj = int(np.frombuffer(vb, "<u4", 8, 16)[6]); cid = np.arange(len(ob)) + nobj
if (src / "geometry/track_spvs.gen").exists():
    S = (src / "geometry/track_spvs.gen").read_bytes(); u4 = np.frombuffer(S, "<u4", 32); o1, o2, o5, o6, o7 = (int(u4[k]) for k in (1, 2, 5, 6, 7)); zone = np.frombuffer(S, "<i2", (o2 - o1) // 2, o1); remap = np.frombuffer(S, "<i2", (o5 - o2) // 2, o2); off = np.frombuffer(S, "<u4", (o6 - o5) // 4, o5); H_ = np.frombuffer(S, "<i2", (o7 - o6) // 2, o6).tolist(); bl = np.unpackbits(np.frombuffer(S, np.uint8, -1, o7), bitorder="little").tolist(); nb = (int(remap.max()) + 8) // 8; sets = np.zeros((len(off), nb), np.uint8)
    for a in range(len(off)):
        at = int(off[a])
        for byte in range(nb):
            t_, v = 0, H_[0]
            while v >= 0:
                b1 = bl[at]; at += 1; t_ += 1
                if b1: t_ = v
                v = H_[t_]
            sets[a, byte] = v & 255
    seen = np.unpackbits(sets, axis=1, bitorder="little")[:, np.maximum(remap, 0)] | (remap < 0); share = seen[zone[zone >= 0]].mean(0)
else: share = np.ones(nobj + len(ob))
bv = (src / "geometry/track_bvh.gen").read_bytes(); BB = np.frombuffer(bv, "<f4", 8 * struct.unpack_from("<3I", bv, 0)[2], 12).reshape(-1, 8); bc = np.r_[BB[:, :3], ob[:, :3]]; bh = np.r_[BB[:, 3:6], ob[:, 3:]]; ids = np.r_[BB.view("<u4")[:, 6].astype(int), cid]; good = (bh[:, [0, 2]].max(1) < 60) & (ids < len(share)); bc, bh, ids = bc[good], bh[good], ids[good]; use = np.zeros(len(cells), int)
for c in range(len(cells)):                            # the visibility number of the thing that overlaps the cell and is seen from the most places
    m_ = ((bc - bh < cmax[c]) & (bc + bh > cmin[c])).all(1)
    if not m_.any(): d = np.maximum(np.abs(bc - (cmin[c] + cmax[c]) / 2) - bh, 0).sum(1); m_ = d <= d.min() + 1
    a = ids[m_]; use[c] = a[np.argmax(share[a])]
vdb = bytearray(struct.pack("<4I", *struct.unpack_from("<3I", vb, 0), len(cells)))
for c in range(len(cells)): vdb += struct.pack("<6f2I", *((cmin[c] + cmax[c]) / 2), *((cmax[c] - cmin[c]) / 2), int(use[c]), c)
tree = np.full(nn, 3, "<u4")
for k, v in nodes.items(): tree[k - 1] = (32 * v[1]) | 3 if v[0] == "leaf" else np.float32(v[1]).view(np.uint32)
vdb += struct.pack("<I", nobj) + struct.pack("<6f", *cmin.min(0), *cmax.max(0)) + struct.pack("<I", nn) + tree.tobytes(); order = np.concatenate(cells); cnt = np.array([len(s) for s in cells]); box[2], box[3] = y0, y1; assert cnt.max() <= 2048; print(f"  largest cell {cnt.max()} plants, {max(np.ptp(P[s], axis=0).max() for s in cells):.0f} m")
for w in weather:
    r, g, b = colours(w); oc = read_plants(src, w).colours; o3 = oc[:, [2, 1, 0]].astype(int); flag = okl & 1 | (ov & 1) << 1 | np.isin(ok_, (2, 3)).astype(int) << 2; red = np.clip(np.round((o3[:, 0] - flag) / 8.0), 0, 31).astype(int) * 8 + flag; col = np.c_[J(b, o3[:, 2]), J(g, o3[:, 1]), J(r, red), J(np.full(n, 255), oc[:, 3])].astype(np.uint8); write_plants(Plants(None, SMIN, SMAX, box, rec[order], np.stack([cnt, np.cumsum(cnt) - cnt], 1).astype(np.uint32), col[order]), out, w)
    t = (src / f"lighting/sh_{w}.ini").read_text(); m_ = re.match(r"(\s*r\s*=\s*\{\s*[-\d.]+\s*,\s*([-\d.]+)\s*,\s*)([-\d.]+)", t); c1, c2 = float(m_[2]), float(m_[3]); g_ = .051064 / .435885 * 1024 % 1; new = c1 * (round(c2 / c1 * 1024 - g_) + g_) / 1024; assert abs(new - c2) < .0007; (out / f"lighting/sh_{w}.ini").write_bytes((m_[1] + "%.6f" % new + t[m_.end():]).replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
(out / "geometry/plant_vdb.gen").write_bytes(vdb); back = read_plants(out, w0).xyz()[np.argsort(order)][n:]; print(f"  plants {N0} -> {N}, cells {len(ob)} -> {len(cells)}, the original's moved by at most {np.abs(back - X).max():.4f} m, height of the box {p.box[2]:.2f}..{p.box[3]:.2f} -> {y0:.2f}..{y1:.2f}, files {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")
