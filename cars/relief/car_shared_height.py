"""Height map of the pictures that all cars share (engine and underbody: common, inside: interior, wheels: tire_*). They are photographs: what is raised is lit, gaps, holes and seams are dark,
so the height is the brightness freed of its large-scale changes, each step limited, and left out where the brightness is print, rust or a mirrored sky (list of boxes).
usage: car_shared_height.py picture.dds name out.png viewer-data-folder [boxes.txt]
boxes.txt: "name x0,y0,x1,y1 [factor]" in texels of 2048: the height there is multiplied by the factor (0 = flat)"""
import base64, glob, json, os, sys, cv2, numpy as np; from PIL import Image
src, name, out, data = sys.argv[1:5]; boxes = sys.argv[5] if len(sys.argv) > 5 else ""
im = Image.open(src).convert("RGB"); W, H = im.size; k = 2048 // W
a = np.asarray(im, np.float32) / 255; L = a @ np.array([.3, .59, .11], np.float32)
def density(S=4):                                                                                 # millimetres per texel of 2048, from the triangles of all cars, and which texels are used at all
    n, m = H // S * 1, W // S; s, w = np.zeros((n, m), np.float32), np.zeros((n, m), np.float32)
    for f in sorted(glob.glob(data + "/mesh_*.js")):
        t = open(f).read(); p = json.loads(t[t.index(",") + 1:t.rindex(")")])
        for q in p["parts"]:
            if q["t"] != ("tire" if name.startswith("tire") else name) or q["k"] not in (1, 4): continue
            v = np.frombuffer(base64.b64decode(q["v"]), "<f4").reshape(-1, 3, 8); uv = v[..., 6:8] - np.floor(v[..., 6:8].min(1, keepdims=True) + 1e-4)
            e, g = v[:, 1, :3] - v[:, 0, :3], v[:, 2, :3] - v[:, 0, :3]; A = np.linalg.norm(np.cross(e, g), axis=1); x, y = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; T = np.abs(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) * W * H
            for tri, d, big in zip(uv, np.sqrt(A / np.maximum(T, 1e-9)) * 1000, T):
                if big < 1: continue
                one = np.zeros((n, m), np.uint8) if big > 2e5 else None; c = np.rint((tri * [m, n] - .5) * 16).astype(np.int32); x0, y0 = np.maximum(c.min(0) // 16 - 1, 0); x1, y1 = np.minimum(c.max(0) // 16 + 2, [m, n]); z = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), np.uint8)
                cv2.fillConvexPoly(z, c - [x0 * 16, y0 * 16], 1, cv2.LINE_8, 4); s[y0:y1, x0:x1] += z[:y1 - y0, :x1 - x0] * np.log(max(d, .05)); w[y0:y1, x0:x1] += z[:y1 - y0, :x1 - x0]
    used = w > 0; d = np.exp(s / np.maximum(w, 1)); b = cv2.GaussianBlur(d * used, (0, 0), 6) / np.maximum(cv2.GaussianBlur(used.astype(np.float32), (0, 0), 6), 1e-3); return cv2.resize(np.where(used, d, b), (W, H), interpolation=cv2.INTER_LINEAR), cv2.resize(used.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
f = str(out).rsplit(".", 1)[0] + "_density.npz"
if not os.path.exists(f): d, used = density(); np.savez_compressed(f, d=d.astype(np.float16), used=used)
z = np.load(f); d, used = z["d"].astype(np.float32), z["used"]
G = lambda x, s: cv2.GaussianBlur(x, (0, 0), s / k) if s / k > .3 else x
l = np.log(L + .035); h = np.zeros_like(l); steps = ((1.0, 2.4, .28, 1.0), (2.4, 5.5, .32, 2.1), (5.5, 13., .36, 3.2))      # band from, to (texels of 2048), limit of the brightness step, height of that step in texels
for s0, s1, lim, up in steps: b = G(l, s0) - G(l, s1); h += lim * np.tanh(b / lim) * up
mm = h * np.clip(d, .2, 6) * k                                                                     # as high as wide: the same slope on every part, whatever its scale
mm *= 1.6; F = np.ones_like(mm)                                                          # as clear as the relief of the body
for row in open(boxes).read().splitlines() if boxes else []:
    q = row.split("#")[0].split()
    if len(q) < 2 or q[0] != name or q[1] == "round": continue
    x0, y0, x1, y1 = [int(int(c) / k) for c in q[1].split(",")]; F[y0:y1, x0:x1] = float(q[2]) if len(q) > 2 else 0
mm = 5.7 * np.tanh(mm / 5.7) * G(F, 2.5)
for row in open(boxes).read().splitlines() if boxes else []:                                       # "name round x,y,r": a turned part with a mirrored sky on it: the middle value along each ring
    q = row.split("#")[0].split()
    if len(q) < 3 or q[0] != name or q[1] != "round": continue
    x, y, r = [float(c) / k for c in q[2].split(",")]; best = None
    for dx in np.arange(-5, 5.1, 1):
        for dy in np.arange(-5, 5.1, 1): p = cv2.warpPolar(mm, (int(r), 360), (x + dx, y + dy), r, cv2.WARP_POLAR_LINEAR); v = float(np.median(p, 0).var()); best = max(best or (v, 0, 0), (v, dx, dy))
    x, y = x + best[1], y + best[2]; ring = np.median(cv2.warpPolar(mm, (int(r), 360), (x, y), r, cv2.WARP_POLAR_LINEAR), 0); Y, X = np.mgrid[0:H, 0:W]; far = np.hypot(X - x, Y - y); w = np.clip((r - 2 - far) / 3, 0, 1); mm = mm * (1 - w) + w * np.interp(far, np.arange(len(ring)) + .0, ring); print("round", round(x * k), round(y * k), best[1:])
o = np.clip(np.rint(127 + mm * 255 / 12), 0, 255).astype(np.uint8); o[~cv2.dilate(used.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)] = 127
Image.fromarray(o).save(out); print(name, o.shape, "used", round(float(used.mean()), 3), "mm per texel", np.percentile(d[used], [5, 50, 95]).round(2), "height mm", np.percentile(mm[used], [1, 25, 50, 75, 99]).round(2), "cut off", round(float(((o == 0) | (o == 255)).mean()), 5))
