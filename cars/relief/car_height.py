"""Height map of a car body from what ALL its paint jobs have in common, so that numbers, stickers and flames do not become relief.
usage: car_height.py folder prefix out.png [x0,y0,x1,y1 ...left out, see below]      folder/prefixskin1..5, skinai1 .png or .dds (colour + gloss in alpha, 2048 x 2048 or shrunk to it)
The gloss carries every gap, vent, handle and screw of the body as a dark mark; a mark counts only as far as it is there in every paint job."""
import base64, json, os, sys, cv2, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from scipy import ndimage as nd; from scipy.spatial import cKDTree
ROLL, EDGE, RIDGE = 12, 5.0, 2.6                                                                 # texels, millimetres, millimetres
folder, pre, out, holes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def islands(f):                                                                                   # which texels the body uses, as separate patches (mesh of the check page: position, normal, uv)
    t = open(f).read(); p = json.loads(t[t.index(",") + 1:t.rindex(")")]); m = np.zeros((2048, 2048), np.uint8)
    for q in p["parts"]:
        if q["k"] or q["t"] != "skin": continue
        v = np.frombuffer(base64.b64decode(q["v"]), "<f4").reshape(-1, 3, 8)[..., 6:8]; v = (v - np.floor(v.min(1, keepdims=True) + 1e-4)) * 2048 - .5
        for a in v: cv2.fillConvexPoly(m, np.rint(a * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    return cv2.connectedComponents(m, connectivity=8)
def body(f, S=4):                                                                                 # where on the car the texels lie (every fourth), and which texel is the mirrored one on the other half
    t = open(f).read(); p = json.loads(t[t.index(",") + 1:t.rindex(")")]); n = 2048 // S; P, N, own = np.zeros((n, n, 3), np.float32), np.zeros((n, n, 3), np.float32), np.zeros((n, n), bool)
    for q in p["parts"]:
        if q["k"] or q["t"] != "skin": continue
        v = np.frombuffer(base64.b64decode(q["v"]), "<f4").reshape(-1, 3, 8); uv = (v[..., 6:8] - np.floor(v[..., 6:8].min(1, keepdims=True) + 1e-4)) * n - .5
        for a, w in zip(uv, v):
            x0, y0, x1, y1 = [int(z) for z in (*np.floor(a.min(0)), *np.ceil(a.max(0)))]; x0, y0, x1, y1 = max(0, x0), max(0, y0), min(n - 1, x1), min(n - 1, y1); d = (a[1, 1] - a[2, 1]) * (a[0, 0] - a[2, 0]) + (a[2, 0] - a[1, 0]) * (a[0, 1] - a[2, 1])
            if x1 < x0 or y1 < y0 or abs(d) < 1e-9: continue
            Y, X = np.mgrid[y0:y1 + 1, x0:x1 + 1]; b0 = ((a[1, 1] - a[2, 1]) * (X - a[2, 0]) + (a[2, 0] - a[1, 0]) * (Y - a[2, 1])) / d; b1 = ((a[2, 1] - a[0, 1]) * (X - a[2, 0]) + (a[0, 0] - a[2, 0]) * (Y - a[2, 1])) / d; b = np.stack([b0, b1, 1 - b0 - b1], -1); i = (b > -.02).all(-1)
            P[Y[i], X[i]] = b[i] @ w[:, :3]; N[Y[i], X[i]] = b[i] @ w[:, 3:6]; own[Y[i], X[i]] = True
    y, x = np.nonzero(own); pos, nor = P[y, x], N[y, x]; mid = (pos[:, 0].min() + pos[:, 0].max()) / 2; tree = cKDTree(np.c_[pos, .2 * nor]); here = np.full((n, n), -1); here[y, x] = np.arange(len(y)); return y, x, pos, nor, mid, tree, here
def both(f, x_, reach=5, S=4):                                                                    # for rusty cars: only what the other half of the car has at the same place, and of that only what still is a line
    y, x, pos, nor, mid, tree, here = body(f); dist, g = tree.query(np.c_[pos * [-1, 1, 1] + [2 * mid, 0, 0], .2 * nor * [-1, 1, 1]]); near = cv2.dilate(x_, K(reach)); w = np.ones(here.shape, np.float32); w[y, x] = np.where(dist < .05, near[y[g] * S + S // 2, x[g] * S + S // 2], 1)
    w = cv2.resize(w, x_.shape[::-1], interpolation=cv2.INTER_LINEAR); return x_ * (step(w, .2, .5) if x_.dtype == np.float32 else (w > .4))
def crumbs(f, marks, size=90, S=4):                                                               # small marks of irregular shape that the mirrored other half of the car does not have are bits of stickers or scratches, not sheet metal: returns where they are
    y, x, pos, nor, mid, tree, here = body(f); near = cv2.dilate(marks.astype(np.uint8), K(8)) > 0; lab, k = nd.label(marks, np.ones((3, 3))); bad = np.zeros(k + 1, bool)
    free, _ = nd.label(cv2.dilate(marks.astype(np.uint8), K(3)) == 0); safe = np.zeros(marks.shape, bool)      # what frames an even field (filler cap, flap, number plate) is sheet metal
    for i, o in enumerate(nd.find_objects(free), 1):
        h, w = o[0].stop - o[0].start, o[1].stop - o[1].start
        if 25 <= min(h, w) and max(h, w) < 220 and (free[o] == i).mean() > .75: safe[max(0, o[0].start - 14):o[0].stop + 14, max(0, o[1].start - 14):o[1].stop + 14] = True
    for i, o in enumerate(nd.find_objects(lab), 1):
        h, w = o[0].stop - o[0].start, o[1].stop - o[1].start; m = lab[o] == i
        if max(h, w) > size: continue
        (_, (rw, rh), _) = cv2.minAreaRect(np.argwhere(m).astype(np.float32)); full = m.sum() / ((rw + 1) * (rh + 1))
        if full > .7: continue                                                                    # straight strokes, dots and plain rectangles stay
        if safe[o][m].mean() > .6: continue
        a, b = np.nonzero(m); j = here[((a + o[0].start) // S), ((b + o[1].start) // S)]; j = np.unique(j[j >= 0])
        if not len(j): continue
        q = pos[j] * [-1, 1, 1] + [2 * mid, 0, 0]; dist, g = tree.query(np.c_[q, .2 * nor[j] * [-1, 1, 1]]); ok = dist < .05; bad[i] = (ok & near[(y[g] * S + S // 2), (x[g] * S + S // 2)]).mean() < .5
    return bad[lab], int(bad.sum()), k
TONE = None
if os.environ.get("TONE"):                                                                         # "low,paint": writing that the gloss holds as a middle grey between low and paint becomes paint; what is darker than low (gaps) stays, the curve has no step
    low, paint = map(int, os.environ["TONE"].split(",")); TONE = np.arange(256.); TONE = np.rint(np.where(TONE < low, TONE * paint / low, np.maximum(TONE, paint))).astype(np.uint8)
RUST = bool(os.environ.get("RUST"))                                                                # rust patches in the gloss: long lines only, and only what both halves of the car have
def gloss(n):
    f = [g for g in (f"{folder}/{pre}{n}.png", f"{folder}/{pre}{n}.dds") if os.path.exists(g)]; im = Image.open(f[0]) if f else None
    return None if im is None else np.asarray(im.convert("RGBA").resize((2048, 2048), Image.BOX) if im.width != 2048 else im.convert("RGBA"))[..., 3].copy() if TONE is None else TONE[np.asarray(im.convert("RGBA").resize((2048, 2048), Image.BOX) if im.width != 2048 else im.convert("RGBA"))[..., 3]]
A = [a for a in map(gloss, os.environ.get("SKINS", "skin1,skin2,skin3,skin4,skin5,skinai1").split(",")) if a is not None]
K = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); step = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); soft = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
def least_of(g):                                                                                  # one after the other, for the memory
    out = None
    for x in g: out = x if out is None else np.minimum(out, x, out=out)
    return out
def most_of(g):
    out = None
    for x in g: out = x if out is None else np.maximum(out, x, out=out)
    return out
def common(f): return least_of(cv2.dilate(f(soft(a.astype(np.float32) / 255, .7)), K(1)) for a in A)          # one pixel of play between the paint jobs
def dark(r): return common(lambda a: (lambda c: np.clip((c - a) / (c + .06), 0, 1))(cv2.morphologyEx(a, cv2.MORPH_CLOSE, K(r))))
def light(r): return common(lambda a: (lambda c: np.clip((a - c) / (a + .06), 0, 1))(cv2.morphologyEx(a, cv2.MORPH_OPEN, K(r))))
def grain(m, area, length):                                                                       # throws away specks: neither a screw nor a line
    lab, n = nd.label(m > 0, np.ones((3, 3))); s = nd.find_objects(lab); size = np.bincount(lab.ravel()); keep = np.zeros(n + 1, bool)
    for i, o in enumerate(s, 1): h, w = o[0].stop - o[0].start, o[1].stop - o[1].start; keep[i] = size[i] >= area and (max(h, w) >= length or size[i] > .55 * h * w)
    return m * keep[lab]
def bar(n, deg):                                                                                  # a straight line of n texels in one direction
    k = np.zeros((n, n), np.uint8); c = (n - 1) / 2; x, y = np.cos(np.radians(deg)) * c, np.sin(np.radians(deg)) * c; cv2.line(k, (round(c - x), round(c - y)), (round(c + x), round(c + y)), 1); return k
def along(m, join=9, least=35 if RUST else 19):                                                                   # a line has to run straight on for `least` texels in some direction, then small breaks in it are closed along that direction only (slots side by side stay apart); short scratches and frayed edges go, compact dots (screws, locks) stay
    m = cv2.copyMakeBorder(m.astype(np.float32), 24, 24, 24, 24, cv2.BORDER_REPLICATE); return np.clip(np.maximum(most_of(cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, bar(least, d)), cv2.MORPH_CLOSE, bar(join, d)) for d in range(0, 180, 10)), cv2.morphologyEx(m, cv2.MORPH_OPEN, K(3)))[24:-24, 24:-24], 0, 1)
def sure(m):                                                                                     # along() only says where a line is; its shape stays the soft one of the picture, otherwise the straight bars leave a saw-tooth on slanting lines
    k = along(m); return np.clip(np.maximum(m * soft(cv2.dilate((k > .3).astype(np.float32), K(2)), .8), soft((k - m > .5).astype(np.float32), .8)), 0, 1)
def comb(m, strip=512, edge=64):                                                                  # in strips, for the memory
    return np.concatenate([comb_(m[max(0, y - edge):y + strip + edge])[min(y, edge):][:strip] for y in range(0, m.shape[0], strip)])
def comb_(m, reach=9):                                                                             # evens a line out along its own direction (the gloss of the game has steps of two texels on slanting lines); corners and dots stay
    b = soft(m, 1.5); gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1); xx, yy, xy = soft(gx * gx, 5), soft(gy * gy, 5), soft(gx * gy, 5); d = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2); coh = step(d / (xx + yy + 1e-6), .80, .95) * step(xx + yy, 1e-5, 1e-3); ang = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2; vx, vy = np.cos(ang), np.sin(ang)
    X, Y = np.meshgrid(np.arange(m.shape[1], dtype=np.float32), np.arange(m.shape[0], dtype=np.float32)); w = np.hanning(2 * reach + 3)[1:-1]; t = np.arange(-reach, reach + 1); out = sum(float(k) * cv2.remap(m, (X + float(i) * vx).astype(np.float32), (Y + float(i) * vy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k, i in zip(w / w.sum(), t))
    return (m + coh * (out - m)).astype(np.float32)
def follow(x, weak, strong, area, length):                                                       # weak marks count where they carry on a strong one
    lab, n = nd.label(x > weak, np.ones((3, 3))); keep = np.zeros(n + 1, bool); keep[np.unique(lab[x > strong])] = True; keep[0] = False
    return grain(step(x, weak, weak + .22) * keep[lab], area, length)
gap = comb(sure(follow(dark(6), .17, .34, 14, 26))); ridge = comb(sure(follow(light(6), .15, .30, 14, 40)))
# wider sunk places (handles, vents, openings): the whole edge has to be there in every paint job, otherwise two numbers lie over each other
edge = least_of(cv2.dilate(np.hypot(cv2.Sobel(soft(a, .8), cv2.CV_32F, 1, 0) / 8, cv2.Sobel(soft(a, .8), cv2.CV_32F, 0, 1) / 8), K(2)) for a in (a.astype(np.float32) / 255 for a in A)) > .022
wide = step(dark(26), .30, .50); lab, n = nd.label(wide > .5); rim = (wide > .5) & ~cv2.erode((wide > .5).astype(np.uint8), K(1)).astype(bool); ids = np.arange(1, n + 1)
held = nd.mean(edge.astype(float), np.where(rim, lab, 0), ids) if n else []; size = nd.sum(np.ones_like(wide), lab, ids); ok = np.zeros(n + 1, bool); ok[1:] = (np.array(held) > .8) & (size > 60)
flat = ok[lab].astype(np.uint8); open_ = cv2.dilate((rim & ok[lab] & ~edge).astype(np.uint8), K(1)); runs, r = nd.label(open_, np.ones((3, 3))); far_ = [i for i, o in enumerate(nd.find_objects(runs), 1) if max(o[0].stop - o[0].start, o[1].stop - o[1].start) > 22]; moved = 0
for i in np.unique(lab[np.isin(runs, far_) & (lab > 0)]):                                           # a sunk place that ends in the middle of an even field (the closing makes arcs there): let it run on to the next edge, or drop it
    if not ok[i]: continue
    o = nd.find_objects((lab == i).astype(np.uint8))[0]; y, x = slice(max(0, o[0].start - 130), o[0].stop + 130), slice(max(0, o[1].start - 130), o[1].stop + 130); m = (lab[y, x] == i).astype(np.uint8); free = (~edge[y, x]).astype(np.uint8); g = m & free; was = -1
    while g.sum() != was: was = g.sum(); g = cv2.dilate(g, K(2)) & free
    flat[y, x][m > 0] = 0; moved += 1
    if g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any() or was > 6 * m.sum(): continue
    flat[y, x] |= cv2.dilate(g, K(3)) | (m & cv2.dilate(g, K(9)))
if RUST:
    gap = both(os.environ["MESH"], gap); ridge = both(os.environ["MESH"], ridge); gap, ridge = [grain(np.maximum(w * q, .9 * soft(w, .6)), 60, 34) for q in (gap, ridge) for w in [along(q, 45, 35)]]; flat = cv2.morphologyEx(both(os.environ["MESH"], flat), cv2.MORPH_OPEN, K(4))
sunk = comb(soft(cv2.medianBlur(flat * 255, 9).astype(np.float32) / 255, .8))
keep = np.ones(gap.shape, np.uint8)                                                                # places left out by hand: a box, or with more numbers a polygon; "+" in front brings a box back, "=" makes the box one clean slot, "~" draws a gap along the points (for lines that are in the picture but torn by rust), "-" makes the box the even ground of a sunk place, "@" takes the white shapes of a picture as sunk places
slot, ground, lines = np.zeros(gap.shape, np.float32), np.zeros(gap.shape, np.float32), np.zeros(gap.shape, np.uint8)
for a in holes:
    if a[0] == "@": continue
    if a[0] == "-": v = np.array(a[1:].split(","), int); ground[v[1]:v[3], v[0]:v[2]] = 1; continue
    if a[0] in "=~":
        v = np.array(a[1:].split(","), int)
        if a[0] == "=": keep[v[1] - 5:v[3] + 5, v[0] - 5:v[2] + 5] = 0; slot[v[1]:v[3], v[0]:v[2]] = 1
        else: cv2.polylines(lines, [v.reshape(-1, 1, 2) * 16], False, 1, 5, cv2.LINE_8, 4)
        continue
    v = np.array(a.lstrip("+").split(","), int)
    if len(v) == 4: keep[v[1]:v[3], v[0]:v[2]] = a[0] == "+"
    else: cv2.fillPoly(keep, [v.reshape(-1, 1, 2)], 0)
gap[keep == 0] = ridge[keep == 0] = sunk[keep == 0] = 0; sunk = np.maximum(np.maximum(sunk, soft(slot, .6)), ground); gap *= 1 - ground; ridge *= 1 - ground; gap = np.maximum(gap, soft(lines.astype(np.float32), .8))
if os.environ.get("MESH"):
    gone, cut, _ = crumbs(os.environ["MESH"], (gap > .25) | (ridge > .25) | (sunk > .25)); gone = 1 - soft(cv2.dilate(gone.astype(np.float32), K(2)), .7); gap *= gone; ridge *= gone; sunk *= gone; print("crumbs away", cut, end=" ")
for a in holes:
    if a[0] == "@": sunk = np.maximum(sunk, np.asarray(Image.open(a[1:]), np.float32) / 255)
band = ((sunk > .5) & (cv2.morphologyEx((sunk > .5).astype(np.uint8), cv2.MORPH_OPEN, K(12)) == 0)).astype(np.uint8); band = cv2.morphologyEx(band, cv2.MORPH_OPEN, K(3)); near = cv2.dilate((gap > .5).astype(np.uint8), K(3)); lab, n2 = nd.label(band); ids = np.arange(1, n2 + 1)
part = np.zeros(n2 + 1); size = np.zeros(n2 + 1); part[1:], size[1:] = (nd.mean(near.astype(float), lab, ids), nd.sum(band, lab, ids)) if n2 else ([], []); line = comb(np.maximum(gap, soft(((part[lab] > .12) & (size[lab] > 400)).astype(np.float32), .7)))      # a narrow band that carries on a gap is the same gap (wheel arches)
lab, n3 = nd.label(line > .5, np.ones((3, 3))); long_ = np.isin(lab, [i for i, o in enumerate(nd.find_objects(lab), 1) if max(o[0].stop - o[0].start, o[1].stop - o[1].start) >= 60]).astype(np.float32)      # only the edge of a sheet is bent, not the paint round a lock or a screw
del A, edge, wide, rim, flat, open_, runs
PATCH = islands(os.environ["MESH"]) if os.environ.get("MESH") else (1, None)
if PATCH[1] is not None:                                                                          # what lies between the patches is not on the car
    used = cv2.dilate((PATCH[1] > 0).astype(np.uint8), K(1)); line *= used; ridge *= used; sunk *= used; long_ *= used; far0 = np.full(line.shape, 99, np.float32)
if PATCH[1] is None: fine = cv2.resize(line * cv2.dilate(long_, K(2)), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) > .5; far = cv2.resize(cv2.distanceTransform((~fine).astype(np.uint8), cv2.DIST_L2, 5), (line.shape[1], line.shape[0]), interpolation=cv2.INTER_AREA) / 3      # distance to the edge of the line, finer than a pixel
if PATCH[1] is not None:                                                                          # the bend beside a gap stays on its own patch
    near = cv2.dilate((long_ > .5).astype(np.uint8), K(ROLL + 2)) > 0; box = nd.find_objects(PATCH[1])
    for i in np.unique(PATCH[1][near & (PATCH[1] > 0)]):
        y, x = box[i - 1]; y, x = slice(max(0, y.start - 2), y.stop + 2), slice(max(0, x.start - 2), x.stop + 2); me = PATCH[1][y, x] == i; mine = cv2.dilate(me.astype(np.uint8), K(1)) > 0
        z = cv2.resize((line * cv2.dilate(long_, K(2)))[y, x] * mine, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) > .5
        if z.any(): d = cv2.resize(cv2.distanceTransform((~z).astype(np.uint8), cv2.DIST_L2, 5), (me.shape[1], me.shape[0]), interpolation=cv2.INTER_AREA) / 3; far0[y, x][me] = d[me]
    far = far0
ridge *= 1 - soft(cv2.dilate(((line > .5) & (long_ < .5)).astype(np.float32), K(8)), 1)              # no ridge between a lock and the gap beside it
roll = soft((np.clip(1 - far / ROLL, 0, 1) ** 2).astype(np.float32), 1.5)                                                        # sheet metal is bent round at a gap, about 2 cm wide
mm = -3.0 * soft(np.maximum(line, .8 * soft(sunk, 1.2)), .8) - EDGE * np.maximum(roll * (1 - line), soft(long_, .8) * line) + RIDGE * soft(ridge * (1 - line), 1.3)
mm = soft(mm, .8); mm[np.abs(mm) < .03] = 0
if PATCH[1] is not None:                                                                          # outside a patch: the height of the next texel on it, so that nothing shows at the seams
    _, (iy, ix) = nd.distance_transform_edt(PATCH[1] == 0, return_indices=True); mm = mm[iy, ix]
a = np.clip(np.rint((mm + 9) * 255 / 12), 0, 255).astype(np.uint8)       # 12 mm over the 255 steps, flat = 191
cv2.imwrite(out, a); print("run on", moved, "flat share", round(float((a == 191).mean()), 3), "gap", round(float((gap > .5).mean()), 4), "ridge", round(float((ridge > .5).mean()), 4), "sunk", round(float((sunk > .5).mean()), 4), "wide parts", n, "kept", int(ok.sum()), "lowest", a.min(), "highest", a.max())
