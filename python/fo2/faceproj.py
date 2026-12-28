"""Paint a face from a picture onto a MakeHuman head's texture (used by fo2.heads).

The picture is either a menu portrait (data/menu/character_images*.dds, upscaled
4x; the characters from the front or turned a little, in studio light) or the
game's own face: the old head with the character's skin, seen from the front
(render_old_face). For one character:

1. landmarks on the model: the front of each eyeball, the tip of the nose, the
   corners of the mouth and the underside of the chin are vertices of the
   character's own head (found by their place on MakeHuman's base mesh, so the
   same on every head shape);
2. a scaled orthographic camera (rotation from a grid search with a small prior
   towards a front view) maps them onto the portrait's hand-placed landmarks
   (docs/driver-portraits.json); the outline of the face at mouth and at eye
   height (jaw, temples) is then read off the head in that view;
3. a thin-plate spline moves every projected point so that all landmarks land
   exactly on the portrait's;
4. every texel of the head's texture takes the portrait's colour at its point,
   weighted by how squarely it faces the portrait's camera, whether it is in
   view there (z-buffer), the portrait's alpha and its place on the head (not the
   ears, the neck below the chin or the scalp unless asked). Where the face is
   turned away the mirrored point on the other side fills in.

Before that the picture's light can be taken out (flatten: its large-scale
brightness, divided out under the alpha) and its colours pulled towards the
face's typical hue (chroma); fo2.heads then scales the colours to the
character's skin tone. Hair painted over forehead or temples can be left out
(hair_mask: there only texels about the colour of the cheeks count).

The result is in texture space (MakeHuman's UVs), so it fits every head shape
built from the same base mesh: the shared head without the plugin and the
character's own head with it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

P0 = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # front view: image x = -model x, image y = -model y


def smoothstep(x, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def rotations(ang: np.ndarray) -> np.ndarray:
    """(N, 3) yaw, pitch, roll in radians -> (N, 3, 3), applied to the model (y up, z to the face)."""
    y, p, r = ang[:, 0], ang[:, 1], ang[:, 2]
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    o, z = np.ones_like(y), np.zeros_like(y)
    ry = np.stack([np.stack([cy, z, sy], -1), np.stack([z, o, z], -1), np.stack([-sy, z, cy], -1)], 1)
    rx = np.stack([np.stack([o, z, z], -1), np.stack([z, cp, -sp], -1), np.stack([z, sp, cp], -1)], 1)
    rz = np.stack([np.stack([cr, -sr, z], -1), np.stack([sr, cr, z], -1), np.stack([z, z, o], -1)], 1)
    return rz @ rx @ ry


class Camera:
    """Scaled orthographic view of the model: image = s * P0 R p + t; depth (R p)_z grows towards the camera."""

    def __init__(self, R: np.ndarray, s: float, t: np.ndarray, angles: np.ndarray, rms: float):
        self.R, self.s, self.t, self.angles, self.rms = R, s, t, angles, rms
        self.view = R.T @ np.array([0.0, 0.0, 1.0])  # towards the camera, in model space

    def project(self, p: np.ndarray) -> np.ndarray:
        return self.s * (p @ (P0 @ self.R).T) + self.t

    def depth(self, p: np.ndarray) -> np.ndarray:
        return p @ self.R[2]


def fit_camera(X: np.ndarray, x: np.ndarray, prior=(3e-5, 4e-4, 3e-5)) -> Camera:
    """Camera that maps model points X (n, 3) onto image points x (n, 2). The rotation is searched on a
    grid (then a finer one); `prior` (m^2 per rad^2 of yaw, pitch, roll) keeps it near a front view
    when the points leave it open (they lie nearly in one plane). Pitch gets the strongest: a face
    whose proportions differ from the model's (a shorter nose) otherwise reads as tilted."""
    prior = np.broadcast_to(np.asarray(prior, float), (3,))
    Xm, xm = X.mean(0), x.mean(0)
    Xc, xc = X - Xm, x - xm

    def cost(ang):
        R = rotations(ang)
        Y = np.einsum("ij,njk,mk->nmi", P0, R, Xc)
        s = (Y * xc[None]).sum((1, 2)) / np.maximum((Y * Y).sum((1, 2)), 1e-12)
        res = ((s[:, None, None] * Y - xc[None]) ** 2).sum((1, 2)) / np.maximum(s, 1e-9) ** 2 / len(X)
        return res + (prior * ang ** 2).sum(1), s, res

    d = np.radians
    g = np.stack(np.meshgrid(d(np.arange(-45, 46, 3)), d(np.arange(-30, 31, 3)), d(np.arange(-25, 26, 3)), indexing="ij"), -1).reshape(-1, 3)
    c, _, _ = cost(g)
    best = g[np.argmin(c)]
    f = np.arange(-3, 3.01, 0.5)
    g2 = best + np.stack(np.meshgrid(d(f), d(f), d(f), indexing="ij"), -1).reshape(-1, 3)
    c, s, res = cost(g2)
    k = int(np.argmin(c))
    R = rotations(g2[k:k + 1])[0]
    t = xm - s[k] * (P0 @ R @ Xm)
    return Camera(R, float(s[k]), t, np.degrees(g2[k]), float(np.sqrt(res[k])))


class TPS:
    """2D thin-plate spline through point pairs (src -> dst), with an optional smoothing."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, reg: float = 0.0):
        self.c = src.mean(0)
        self.k = max(np.ptp(src, 0).max(), 1e-9)
        p = (src - self.c) / self.k
        n = len(p)
        K = self._u(np.linalg.norm(p[:, None] - p[None], axis=-1)) + reg * np.eye(n)
        P = np.column_stack([np.ones(n), p])
        L = np.zeros((n + 3, n + 3))
        L[:n, :n], L[:n, n:], L[n:, :n] = K, P, P.T
        Y = np.zeros((n + 3, 2))
        Y[:n] = (dst - self.c) / self.k
        self.w = np.linalg.solve(L, Y)
        self.p = p

    @staticmethod
    def _u(r):
        return np.where(r > 1e-12, r * r * np.log(np.maximum(r, 1e-12)), 0.0)

    def __call__(self, q: np.ndarray) -> np.ndarray:
        q = (np.asarray(q, float) - self.c) / self.k
        n = len(self.p)
        out = np.zeros((len(q), 2))
        for i in range(0, len(q), 200000):
            b = q[i:i + 200000]
            U = self._u(np.linalg.norm(b[:, None] - self.p[None], axis=-1))
            out[i:i + 200000] = U @ self.w[:n] + self.w[n] + b @ self.w[n + 1:]
        return out * self.k + self.c


def raster(xy: np.ndarray, tris: np.ndarray, w: int, h: int, depth: np.ndarray | None = None):
    """Triangle id (h, w; -1 = none) and barycentrics (h, w, 3) per pixel centre. With depth per vertex
    the nearest (largest depth) triangle wins; returns (tid, bary, zbuf)."""
    tid = np.full((h, w), -1, np.int64)
    bary = np.zeros((h, w, 3))
    zb = np.full((h, w), -np.inf)
    for i, (a, b, c) in enumerate(tris):
        pa, pb, pc = xy[a], xy[b], xy[c]
        x0 = max(int(np.floor(min(pa[0], pb[0], pc[0]) - 0.5)), 0)
        x1 = min(int(np.ceil(max(pa[0], pb[0], pc[0]) - 0.5)), w - 1)
        y0 = max(int(np.floor(min(pa[1], pb[1], pc[1]) - 0.5)), 0)
        y1 = min(int(np.ceil(max(pa[1], pb[1], pc[1]) - 0.5)), h - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((pb[1] - pc[1]) * (gx - pc[0]) + (pc[0] - pb[0]) * (gy - pc[1])) / den
        l1 = ((pc[1] - pa[1]) * (gx - pc[0]) + (pa[0] - pc[0]) * (gy - pc[1])) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not ins.any():
            continue
        sub_t, sub_b, sub_z = tid[y0:y1 + 1, x0:x1 + 1], bary[y0:y1 + 1, x0:x1 + 1], zb[y0:y1 + 1, x0:x1 + 1]
        if depth is not None:
            z = l0 * depth[a] + l1 * depth[b] + l2 * depth[c]
            ins &= z > sub_z
            sub_z[ins] = z[ins]
        sub_t[ins] = i
        sub_b[ins] = np.stack([l0, l1, l2], -1)[ins]
    return tid, bary, zb


def sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample of img (H, W, C) at pixel coordinates xy (N, 2) (pixel centres at +0.5)."""
    h, w = img.shape[:2]
    fx = np.clip(xy[:, 0] - 0.5, 0, w - 1.001)
    fy = np.clip(xy[:, 1] - 0.5, 0, h - 1.001)
    ix, iy = fx.astype(int), fy.astype(int)
    tx, ty = (fx - ix)[:, None], (fy - iy)[:, None]
    return (img[iy, ix] * (1 - tx) * (1 - ty) + img[iy, ix + 1] * tx * (1 - ty)
            + img[iy + 1, ix] * (1 - tx) * ty + img[iy + 1, ix + 1] * tx * ty)


def gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D float array: three box blurs (edges clamped)."""
    r = max(1, int(round((np.sqrt(4 * sigma * sigma + 1) - 1) / 2)))
    out = np.asarray(a, float)
    for axis in (0, 1):
        for _ in range(3):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
            n = out.shape[axis]
            hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            out = (hi - lo) / (2 * r + 1)
    return out


def _min_filter(a: np.ndarray, r: int) -> np.ndarray:
    out = a.copy()
    for axis in (0, 1):
        src = out.copy()
        for k in range(1, r + 1):
            out = np.minimum(out, np.roll(src, k, axis))
            out = np.minimum(out, np.roll(src, -k, axis))
    return out


def model_landmarks(head, hum) -> dict[str, np.ndarray]:
    """Eyes (front of the eyeball), nose tip, mouth corners, chin of the character's own head, in
    driver space. _l is the image's left in a front view: the figure's right, driver +x."""
    q, p = head.info["neutral"], head.pos
    out = {}
    for grp in ("helper-l-eye", "helper-r-eye"):
        ids = np.unique(np.concatenate([hum.base.faces[f][:, 0] for f in hum.base.group_faces(grp)]))
        e = hum.to_driver(hum.v[ids])
        out["eye_l" if e[:, 0].mean() > 0 else "eye_r"] = e[np.argmax(e[:, 2])]
    m = (np.abs(q[:, 0]) < 0.03) & (q[:, 1] > -0.6) & (q[:, 1] < -0.2)
    out["nose"] = p[np.flatnonzero(m)[np.argmax(q[m, 2])]]
    for name, qx in (("mouth_l", -0.25), ("mouth_r", 0.25)):  # MakeHuman x is mirrored in driver space
        c = np.flatnonzero(q[:, 2] > -0.4)
        k = c[np.argmin((q[c, 0] - qx) ** 2 + (q[c, 1] + 0.665) ** 2)]
        out[name] = p[k]
    out["chin"] = hum.to_driver(hum.chin())
    return out


def _outline(pp: np.ndarray, ok: np.ndarray, a: np.ndarray, b: np.ndarray, band: float):
    """Outermost projected points along the line through a and b (image left, right)."""
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    n = np.array([-u[1], u[0]])
    sel = ok & (np.abs((pp - a) @ n) < band)
    if sel.sum() < 2:
        return None, None
    t = (pp[sel] - a) @ u
    idx = np.flatnonzero(sel)
    return pp[idx[np.argmin(t)]], pp[idx[np.argmax(t)]]


def project_portrait(head, hum, portrait: Image.Image, lm: dict, cfg: dict, texsize: tuple[int, int], log=print):
    """Colours of the portrait on the head's texture. portrait: RGBA crop; lm: landmark -> (x, y) in the
    crop; cfg: alpha (the portrait's own alpha cuts it out), scalp (also onto the scalp), top (q_y of the
    fade at the top of the forehead), flatten (0..1: take out the portrait's large-scale light); the
    other options are listed in docs/driver-heads.json ("portrait").
    Returns (box (x0, y0, x1, y1) in texels, rgb (h, w, 3) linear 0..1, weight (h, w) 0..1, info)."""
    W, H = texsize
    q, p, n = head.info["neutral"], head.pos, head.normals()
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ml = model_landmarks(head, hum)
    core = [k for k in ("eye_l", "eye_r", "nose", "mouth_l", "mouth_r", "chin") if k in lm]
    cam = fit_camera(np.array([ml[k] for k in core]), np.array([lm[k] for k in core], float), cfg.get("prior", (3e-5, 4e-4, 3e-5)))
    pp = cam.project(p)
    src = {k: cam.project(ml[k][None])[0] for k in core}
    face = (q[:, 2] > -0.6) & (q[:, 1] > -1.3) & (q[:, 1] < 0.7)
    band = 0.004 * cam.s
    jl, jr = _outline(pp, face, src["mouth_l"], src["mouth_r"], band)
    tl, tr = _outline(pp, face, src["eye_l"], src["eye_r"], band)
    for k, v in (("jaw_l", jl), ("jaw_r", jr), ("temple_l", tl), ("temple_r", tr)):
        if v is not None and k in lm and k not in cfg.get("skip_landmarks", []):
            src[k] = v
    names = list(src)
    S = np.array([src[k] for k in names])
    D = np.array([lm[k] for k in names], float)
    warp = TPS(S, D, cfg.get("tps_reg", 0.0))
    resid = {k: round(float(np.linalg.norm(S[i] - D[i]) / cam.s * 1000), 1) for i, k in enumerate(names)}
    log(f"    portrait camera: yaw {cam.angles[0]:.0f}, pitch {cam.angles[1]:.0f}, roll {cam.angles[2]:.0f} deg, "
        f"{cam.s / 1000:.2f} px/mm, fit rms {cam.rms * 1000:.1f} mm; warp moves (mm): {resid}")

    img = np.asarray(portrait.convert("RGBA")).astype(np.float64)
    ph, pw = img.shape[:2]
    rgb_lin = (img[..., :3] / 255.0) ** 2.2
    eye_d = float(np.linalg.norm(np.asarray(lm["eye_l"], float) - np.asarray(lm["eye_r"], float)))
    if cfg.get("alpha", True):
        a = img[..., 3] / 255.0
        a = _min_filter(a, max(1, int(round(eye_d * cfg.get("alpha_erode", 0.06)))))
        alpha = smoothstep(np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(eye_d * cfg.get("alpha_blur", 0.03)))) / 255.0, 0.5, 0.95)
    else:  # small icons: an ellipse around the face
        c = (np.asarray(lm["eye_l"], float) + np.asarray(lm["eye_r"], float)) / 2 * 0.55 + np.asarray(lm["chin"], float) * 0.45
        rx = 0.62 * np.linalg.norm(np.asarray(lm["temple_l"], float) - np.asarray(lm["temple_r"], float))
        ry = 1.05 * np.linalg.norm(np.asarray(lm["chin"], float) - c)
        gy, gx = np.mgrid[0:ph, 0:pw] + 0.5
        alpha = 1 - smoothstep(np.sqrt(((gx - c[0]) / rx) ** 2 + ((gy - c[1]) / ry) ** 2), 0.85, 1.05)
    fl, chroma = cfg.get("flatten", 0.0), cfg.get("chroma", 1.0)
    if fl > 0 or chroma < 1:
        # brightness = large-scale light (blur under the alpha) x detail; `flatten` takes out that much of the
        # light, `chroma` pulls every colour that far towards the face's typical hue (rim lights, coloured shadows)
        luma = np.maximum((rgb_lin * [0.2126, 0.7152, 0.0722]).sum(-1), 1e-5)
        sig = eye_d * cfg.get("flatten_size", 0.5)
        light = np.maximum(gauss(luma * alpha, sig) / np.maximum(gauss(alpha, sig), 1e-4), 1e-5)
        pts = np.array([lm[k] for k in ("eye_l", "eye_r", "mouth_l", "mouth_r") if k in lm], float)
        bx0, by0 = pts.min(0) - [0.25 * eye_d, 0.1 * eye_d]
        bx1, by1 = pts.max(0) + [0.25 * eye_d, 0.0]
        gy, gx = np.mgrid[0:ph, 0:pw] + 0.5
        facebox = (gx > bx0) & (gx < bx1) & (gy > by0) & (gy < by1) & (alpha > 0.5)
        ref = float(np.median(light[facebox])) if facebox.sum() > 20 else float(np.median(light))
        detail = np.clip(luma / light, cfg.get("detail_min", 0.15), cfg.get("detail_max", 4.0))
        new_l = ref * (light / ref) ** (1 - fl) * detail
        hue = rgb_lin / luma[..., None]
        hmed = np.median(hue[facebox], axis=0) if facebox.sum() > 20 else np.median(hue.reshape(-1, 3), axis=0)
        ch = np.full((ph, pw), float(chroma))
        if "chroma_mouth" in cfg and "mouth_l" in lm and "mouth_r" in lm:  # the lips keep (more of) their colour
            ml_, mr_ = np.asarray(lm["mouth_l"], float), np.asarray(lm["mouth_r"], float)
            mc, mw = (ml_ + mr_) / 2 + [0.0, 0.04 * eye_d], np.linalg.norm(mr_ - ml_)  # the lips sit a little below the corners
            r = np.sqrt(((gx - mc[0]) / (0.6 * mw)) ** 2 + ((gy - mc[1]) / (0.15 * eye_d)) ** 2)
            ch += (cfg["chroma_mouth"] - chroma) * (1 - smoothstep(r, 0.7, 1.0))
        hue = hmed * np.clip(hue / np.maximum(hmed, 1e-6), 0.25, 4.0) ** ch[..., None]  # as a ratio: the colour gain cannot blow it up
        rgb_lin = np.clip(np.maximum(hue, 0) * new_l[..., None], 0, 1)

    # zbuffer of the head in the portrait's view (before the warp: the warp moves the picture, not depth order)
    dep = cam.depth(p)
    zw, zh = int(pw), int(ph)
    _, _, zbuf = raster(pp, head.tris, zw, zh, depth=dep)
    zbuf = np.where(np.isfinite(zbuf), zbuf, -10.0)

    # texels of the head
    uv = head.uv * [W, H]
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 2, [W, H])
    tid, bary, _ = raster(uv - [x0, y0], head.tris, x1 - x0, y1 - y0)
    on = tid >= 0
    t = head.tris[tid[on]]
    bw = bary[on][:, :, None]

    def interp(a):
        return (a[t] * bw).sum(1)

    P, N, Q = interp(p), interp(n), interp(q)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    top = cfg.get("top", [0.75, 1.0])
    reg = smoothstep(Q[:, 2], -0.75, -0.45) * smoothstep(Q[:, 1], -1.35, -1.05)
    if not cfg.get("scalp", False):
        reg *= 1 - smoothstep(Q[:, 1], top[0], top[1])
    if cfg.get("width"):  # |q_x| where the picture fades out (hair hanging beside the face in it)
        reg *= 1 - smoothstep(np.abs(Q[:, 0]), cfg["width"][0], cfg["width"][1])
    if cfg.get("eye_hole", 0.0) > 0:  # keep the head's own eyelids (a painted eye on them reads as a pale rim)
        k = cfg["eye_hole"]
        r = np.sqrt(((np.abs(Q[:, 0]) - 0.31) / (0.17 * k)) ** 2 + ((Q[:, 1] + 0.005) / (0.08 * k)) ** 2)
        reg *= smoothstep(r, 0.75, 1.15)
    xm = float(np.mean([ml["eye_l"][0], ml["eye_r"][0]]))

    def look(P, N):
        pre = cam.project(P)
        z = sample(zbuf[..., None], pre)[:, 0]
        vis = smoothstep(cam.depth(P) - z, -0.004, -0.0015)
        face_on = smoothstep(N @ cam.view, 0.12, 0.5)
        xy = warp(pre)
        inside = (xy[:, 0] > 1) & (xy[:, 1] > 1) & (xy[:, 0] < pw - 2) & (xy[:, 1] < ph - 2)
        al = sample(alpha[..., None], xy)[:, 0] * inside
        col = sample(rgb_lin, xy)
        return col, vis * face_on * al

    c1, w1 = look(P, N)
    if cfg.get("side") in ("l", "r"):  # paint from one half of the portrait only (one side badly lit); the mirror does the other
        sgn = 1.0 if cfg["side"] == "l" else -1.0  # image left = driver +x
        own = smoothstep((P[:, 0] - xm) * sgn, -0.003, 0.003)
        f = cfg.get("side_from", 0.0)  # both halves within this distance of the middle (mouth, nose: asymmetry kept)
        if f > 0:
            own = 1 - (1 - own) * smoothstep(np.abs(P[:, 0] - xm), f, f + 0.01)
        w1 = w1 * own
    Pm, Nm = P.copy(), N.copy()
    Pm[:, 0], Nm[:, 0] = 2 * xm - P[:, 0], -N[:, 0]
    c2, w2 = look(Pm, Nm)
    if not cfg.get("mirror", True):
        w2 = np.zeros_like(w2)
    w1, w2 = w1 * reg, w2 * reg
    w2f = (1 - w1) * w2
    tot = w1 + w2f
    col = (c1 * w1[:, None] + c2 * w2f[:, None]) / np.maximum(tot, 1e-6)[:, None]
    ax = np.abs(Q[:, 0])
    if cfg.get("hair_mask"):
        # hair painted over forehead and temples (low hairlines, a fringe, an afro): there only texels in
        # about the colour of the cheeks count (log ratios: brightness and hue apart)
        hmk = cfg["hair_mask"] if isinstance(cfg["hair_mask"], dict) else {}
        ck = (ax > 0.2) & (ax < 0.55) & (Q[:, 1] > -0.6) & (Q[:, 1] < -0.15) & (Q[:, 2] > -0.5) & (tot > 0.6)
        if ck.sum() > 50:
            d = np.log(np.maximum(col, 1e-4)) - np.log(np.maximum(np.median(col[ck], 0), 1e-4))
            dl = d.mean(1)
            dc = np.linalg.norm(d - dl[:, None], axis=1)
            if hmk.get("only") == "lighter":  # pale hair: shaded skin is darker, not hair
                dl = np.maximum(dl, 0.0)
            elif hmk.get("only") == "darker":
                dl = np.minimum(dl, 0.0)
            dist = np.sqrt((dl / hmk.get("luma", 0.9)) ** 2 + (dc / hmk.get("chroma", 0.25)) ** 2)
            f = hmk.get("from", 0.32)
            sx, sy = hmk.get("side", (0.5, 0.6)), hmk.get("side_y", (-0.15, -0.05))  # temples; lower: hair hanging beside the face
            where = np.maximum(smoothstep(Q[:, 1], f, f + 0.08),
                               smoothstep(ax, sx[0], sx[1]) * smoothstep(Q[:, 1], sy[0], sy[1]))
            keep = 1 - where * smoothstep(dist, 0.7, 1.3)
            g = int(hmk.get("grow", 0))
            if g > 0:  # the shade between strands too: grow what is left out by g texels (inside `where`)
                k2 = np.ones((y1 - y0, x1 - x0))
                k2[on] = keep
                k2 = gauss(_min_filter(k2, g), g / 2)
                keep = np.minimum(keep, 1 - where * (1 - k2[on]))
            log(f"    hair over the face: {int(((keep < 0.5) & (tot > 0.1)).sum())} texels left out")
            tot = tot * keep
    # typical colour of the face in the portrait: cheeks and forehead, where the portrait is sure
    cheek = (((ax > 0.2) & (ax < 0.55) & (Q[:, 1] > -0.6) & (Q[:, 1] < -0.15) & (Q[:, 2] > -0.5))
             | ((ax < 0.4) & (Q[:, 1] > 0.35) & (Q[:, 1] < 0.65) & (Q[:, 2] > -0.3))) & (w1 > 0.6)
    med = np.median(col[cheek], 0) if cheek.sum() > 50 else np.median(col[tot > 0.6], 0)
    rgb = np.zeros((y1 - y0, x1 - x0, 3))
    wt = np.zeros((y1 - y0, x1 - x0))
    rgb[on] = col
    wt[on] = tot
    info = {"camera": cam, "median_lin": med, "median_srgb": (med ** (1 / 2.2) * 255).round().astype(int).tolist(),
            "warp_mm": resid, "texels": int(on.sum()), "covered": float((tot > 0.5).sum() / max(on.sum(), 1))}
    log(f"    portrait on the head: {info['texels']} texels, {info['covered'] * 100:.0f}% mostly from the portrait, "
        f"typical face colour {info['median_srgb']}")
    return (x0, y0, x1, y1), rgb, wt, info


def composite(image: Image.Image, box, rgb_lin: np.ndarray, weight: np.ndarray, gain_lin, strength: float = 1.0,
              grow: int = 6) -> Image.Image:
    """Blend the projected colours (linear light, times gain_lin per channel) into the texture."""
    x0, y0, x1, y1 = box
    a = np.asarray(image.convert("RGBA")).astype(np.float64)
    base = (a[y0:y1, x0:x1, :3] / 255.0) ** 2.2
    w = np.clip(weight * strength, 0, 1)
    new = np.clip(rgb_lin * np.asarray(gain_lin, float), 0, 1)
    out = base * (1 - w[..., None]) + new * w[..., None]
    # carry the change a few texels beyond the triangles (texture filtering reads there)
    delta = np.where(w[..., None] > 0, out - base, np.nan)
    for _ in range(grow):
        free = np.isnan(delta[..., 0])
        if not free.any():
            break
        pad = np.pad(delta, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
        around = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
        cnt = (~np.isnan(around[..., 0])).sum(0)
        fill = np.nansum(around, 0) / np.maximum(cnt, 1)[..., None]
        delta = np.where((free & (cnt > 0))[..., None], fill, delta)
    out = np.clip(base + np.nan_to_num(delta, nan=0.0), 0, 1)
    a[y0:y1, x0:x1, :3] = out ** (1 / 2.2) * 255
    return Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8), "RGBA")


def render_old_face(bgm_path, skin: Image.Image, landmarks: dict, size: int = 1024, head_bone: int = 6):
    """The game's own face as a portrait: the old driver's head (front view, orthographic) with its
    skin. landmarks: model (x, y) of the old head (driver-portraits.json, "models"). Returns
    (RGBA image, landmarks in its pixels). For the players, whose only menu pictures are dark icons."""
    from fo2.bgm import layout, read_bgm, surface_mesh
    b = read_bgm(bgm_path)
    v, t = surface_mesh(b, 0)
    lay = layout(b, 0)
    bone = np.ascontiguousarray(v[:, lay["color"]]).view(np.uint8).reshape(-1, 4)[:, 0]
    tris = t[(bone[t] == head_bone).all(1)]
    pos = v[:, :3].astype(np.float64)
    uv = v[:, lay["uv0"]:lay["uv0"] + 2].astype(np.float64)
    sel = np.unique(tris)
    lo, hi = pos[sel].min(0), pos[sel].max(0)
    c = (lo + hi) / 2
    k = size * 0.9 / max(hi[0] - lo[0], hi[1] - lo[1])

    def px(x, y):
        return np.stack([-(np.asarray(x) - c[0]) * k + size / 2, -(np.asarray(y) - c[1]) * k + size / 2], -1)

    xy = px(pos[:, 0], pos[:, 1])
    tid, bary, _ = raster(xy, tris, size, size, depth=pos[:, 2])
    on = tid >= 0
    tt = tris[tid[on]]
    puv = (uv[tt] * bary[on][:, :, None]).sum(1)
    sk = np.asarray(skin.convert("RGBA")).astype(np.float64)
    col = sample(sk, puv * [sk.shape[1], sk.shape[0]])
    img = np.zeros((size, size, 4))
    img[on, :3] = col[:, :3]
    img[on, 3] = np.where(col[:, 3] > 128, 255, 0)  # women's hair cards are cut out by alpha
    lm = {n: px(*p) for n, p in landmarks.items()}
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA"), lm


def debug_sheet(portrait: Image.Image, lm: dict, info: dict, head, hum, path) -> None:
    """The portrait crop with its landmarks (green) and the model's, projected by the fitted camera
    before the warp (red), and the head's outline in that view (grey)."""
    from PIL import ImageDraw
    cam = info["camera"]
    im = portrait.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    pp = cam.project(head.pos)
    for x, y in pp[::7]:
        d.point((x, y), fill=(150, 150, 150))
    ml = model_landmarks(head, hum)
    for k, v in ml.items():
        x, y = cam.project(v[None])[0]
        d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255, 40, 40), width=2)
    for k, (x, y) in lm.items():
        d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(40, 255, 40), width=2)
    im.save(path)
