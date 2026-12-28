"""New heads and hair for the driver ragdolls (data/drivers/ragdoll/*.bgm).

The 2006 drivers are one skinned surface with a mannequin head; every man and
every woman shares one shape. This replaces the head (not the body) with a
MakeHuman head (fo2.mh: base mesh + morph targets, CC0), eyes, and hair, and
builds a 2048x2048 skin whose top half is the old body skin and whose bottom
half holds the head and the hair:

  +-----------------------------+
  | body (old UVs, v halved)    |
  +-------+---------------------+
  | head  | hair slots, eyes    |
  +-------+---------------------+

Two models come out of the same parts, with the same UVs, so one skin serves both:
  shared/<gender>.bgm    one head shape per gender, the hair of every character of
                         that gender (each in its own slot of the skin; a skin is
                         opaque only in its own slot, the cut-out driver shader
                         drops the rest)
  char/<skin>.bgm        the character's own head shape and hair (for the plugin)

Usage: python -m fo2.heads --config docs/driver-heads.json --mh DIR --assets DIR
           --drivers DIR --skins DIR --out DIR [--only male_4]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from fo2 import mh
from fo2.bgm import layout, read_bgm, replace_surface, surface_mesh, write_bgm
from fo2.drivers import encode_skin
from fo2.meshview import Part, render, vertex_normals

HEAD_BONE, TORSO_BONE, NBONES = 6, 5, 11
ATLAS = 2048
REGION = {"body": (0, 0, 2048, 1024), "head": (0, 1024, 568, 2048)}
SLOT0, SLOT_W, SLOT_H, SLOT_COLS = (568, 1024), 493, 512, 3  # hair slots 0..4, slot 5 = eyes
PAD = 4


def slot_region(i: int) -> tuple[int, int, int, int]:
    x = SLOT0[0] + (i % SLOT_COLS) * SLOT_W
    y = SLOT0[1] + (i // SLOT_COLS) * SLOT_H
    return (x, y, x + SLOT_W, y + SLOT_H)


def region_of(slot: str, hair_slots: dict[str, int]) -> tuple[int, int, int, int]:
    if slot in REGION:
        return REGION[slot]
    if slot == "eyes":
        x, y, _, _ = slot_region(5)
        return (x, y, x + 128, y + 128)
    if slot == "neck":
        x, y, _, _ = slot_region(5)
        return (x + 160, y, x + 480, y + 128)
    if slot.startswith("hair:"):
        return slot_region(hair_slots[slot[5:]])
    raise ValueError(f"no atlas region for slot {slot!r}")


# ---------------------------------------------------------------- old driver

@dataclass
class Body:
    path: Path
    verts: np.ndarray  # (N, stride/4) float32, head removed
    tris: np.ndarray
    lay: dict
    head_pos: np.ndarray  # the removed head
    head_tris: np.ndarray
    head_col: np.ndarray  # its skin bytes [bone, weight, bone, weight]
    flip: bool  # True: front faces have cross(b-a, c-a) against the normal


def _components(n: int, tris: np.ndarray) -> np.ndarray:
    par = np.arange(n)

    def find(a: int) -> int:
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b, c in tris:
        ra = find(a)
        par[find(b)] = ra
        par[find(c)] = ra
    return np.array([find(i) for i in range(n)])


def load_body(path: Path) -> Body:
    """Split the driver into body and head: the UV islands whose vertices mostly hang on the
    head bone (face with neck, hair, ears) are the head."""
    b = read_bgm(path)
    v, t = surface_mesh(b, 0)
    lay = layout(b, 0)
    by = np.ascontiguousarray(v[:, lay["color"]]).view(np.uint8).reshape(-1, 4)
    root = _components(len(v), t)
    is_head = np.zeros(len(v), bool)
    for r in np.unique(root):
        m = root == r
        if (by[m, 0] == HEAD_BONE).mean() > 0.5:
            is_head |= m
    th = is_head[t[:, 0]]
    n = v[:, lay["normal"]:lay["normal"] + 3]
    fn = np.cross(v[t[:, 1], :3] - v[t[:, 0], :3], v[t[:, 2], :3] - v[t[:, 0], :3])
    flip = bool(np.sum((fn * n[t[:, 0]]).sum(1) < 0) > len(t) / 2)

    def sub(mask_t):
        used = np.unique(t[mask_t])
        remap = np.full(len(v), -1)
        remap[used] = np.arange(len(used))
        return v[used], remap[t[mask_t]]

    bv, bt = sub(~th)
    hv, ht = sub(th)
    return Body(path, bv, bt, lay, hv[:, :3].astype(np.float64), ht,
                np.ascontiguousarray(hv[:, lay["color"]]).view(np.uint8).reshape(-1, 4), flip)


# ---------------------------------------------------------------- geometry helpers

def ray_hits(origin: np.ndarray, dirs: np.ndarray, pos: np.ndarray, tris: np.ndarray,
             nearest: bool = False) -> np.ndarray:
    """Distance along each ray (origin[i] + s * dirs[i]) to the farthest (or nearest) hit; nan = miss."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    e1, e2 = b - a, c - a
    out = np.full(len(origin), np.nan)
    for i in range(0, len(origin), 256):
        o, d = origin[i:i + 256, None, :], dirs[i:i + 256, None, :]
        p = np.cross(d, e2[None])
        det = (e1[None] * p).sum(-1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - a[None]
        u = (s * p).sum(-1) * inv
        q = np.cross(s, e1[None])
        w = (d * q).sum(-1) * inv
        dist = (e2[None] * q).sum(-1) * inv
        hit = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (dist > 1e-9)
        if nearest:
            best = np.where(hit, dist, np.inf).min(1)
        else:
            best = np.where(hit, dist, -np.inf).max(1)
        out[i:i + 256] = np.where(np.isfinite(best), best, np.nan)
    return out


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def closest_on_tris(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """Closest point of each triangle (a, b, c: (T, 3)) to one point p: (points (T, 3), barycentrics (T, 3))."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-30, va + vb + vc, 1.0)
    v, w = vb / den, vc / den
    bary = np.stack([1 - v - w, v, w], 1)

    def put(mask, vals):
        bary[mask] = vals[mask] if vals.ndim == 2 else vals

    t_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-30, d1 - d3, 1.0), 0, 1)
    t_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-30, d2 - d6, 1.0), 0, 1)
    t_bc = np.clip((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-30, (d4 - d3) + (d5 - d6), 1.0), 0, 1)
    z = np.zeros(len(a))
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - t_ab, t_ab, z], 1))
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t_ac, z, t_ac], 1))
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.stack([z, 1 - t_bc, t_bc], 1))
    put((d1 <= 0) & (d2 <= 0), np.array([1.0, 0, 0]))
    put((d3 >= 0) & (d4 <= d3), np.array([0, 1.0, 0]))
    put((d6 >= 0) & (d5 <= d6), np.array([0, 0, 1.0]))
    pts = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
    return pts, bary


# ---------------------------------------------------------------- parts in driver space

@dataclass
class Mesh:
    """A part in driver space (metres, y up, z to the face, +x the figure's right)."""
    name: str
    pos: np.ndarray
    uv: np.ndarray  # v down, in `image`
    tris: np.ndarray  # wound so that cross(b-a, c-a) points out of the surface
    image: Image.Image
    normal: np.ndarray | None = None
    two_sided: bool = False
    slot: str = ""  # atlas region: body, head, eyes, hair:<skin>
    info: dict = field(default_factory=dict)

    def normals(self) -> np.ndarray:
        return self.normal if self.normal is not None else vertex_normals(self.pos, self.tris)

    def part(self) -> Part:
        return Part(self.pos, self.normals(), self.uv, self.tris, self.image)


def orient_outward(pos: np.ndarray, tris: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Reverse all triangles if most face normals point towards center."""
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    out = ((pos[tris].mean(1) - center) * fn).sum(1)
    return tris[:, ::-1].copy() if (out < 0).sum() > len(tris) / 2 else tris


def orient_parts(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Every connected piece (eyeballs, hair shells) wound outward from its own middle."""
    _, w = np.unique(np.round(pos, 6), axis=0, return_inverse=True)
    w = w.ravel()
    comp = _components(w.max() + 1, w[tris])[w]
    out = tris.copy()
    for c in np.unique(comp):
        m = comp[tris[:, 0]] == c
        out[m] = orient_outward(pos, tris[m], pos[comp == c].mean(0))
    return out


def uv_islands(mesh: Mesh) -> np.ndarray:
    """Island id per vertex (vertices are split at UV seams, so islands are the components)."""
    return _components(len(mesh.pos), mesh.tris)


def submesh(mesh: Mesh, tri_mask: np.ndarray) -> Mesh:
    used = np.unique(mesh.tris[tri_mask])
    remap = np.full(len(mesh.pos), -1)
    remap[used] = np.arange(len(used))
    return Mesh(mesh.name, mesh.pos[used], mesh.uv[used], remap[mesh.tris[tri_mask]], mesh.image,
                None if mesh.normal is None else mesh.normal[used], mesh.two_sided, mesh.slot,
                {k: (v[used] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(mesh.pos) else v)
                 for k, v in mesh.info.items()})


class Human:
    """The MakeHuman figure of one target set, placed on the driver's neck."""

    def __init__(self, mhroot: Path, assets: Path, targets: dict[str, float]):
        self.assets = assets
        self.base = mh.load_obj(mhroot / "3dobjs/base.obj")
        self.v = mh.apply_targets(self.base.v, mhroot / "targets", targets)  # MakeHuman space
        self.xf_scale = 0.1
        self.xf_off = np.zeros(3)

    def group_center(self, group: str) -> np.ndarray:
        ids = np.unique(np.concatenate([self.base.faces[f][:, 0] for f in self.base.group_faces(group)]))
        return self.v[ids].mean(0)

    def eye_mid(self) -> np.ndarray:
        return (self.group_center("helper-l-eye") + self.group_center("helper-r-eye")) / 2

    def chin(self) -> np.ndarray:
        """Underside of the chin (MakeHuman space): on the middle line, the lowest point that is
        not more than 0.19 dm behind the foremost point below the mouth."""
        ids = np.unique(np.concatenate([self.base.faces[f][:, 0] for f in self.base.group_faces("body")]))
        v, eye = self.v[ids], self.eye_mid()
        m = (np.abs(v[:, 0]) < 0.1) & (v[:, 1] < eye[1] - 0.77) & (v[:, 1] > eye[1] - 1.8) & (v[:, 2] > eye[2] - 0.6)
        front = v[m, 2].max()
        return np.array([0.0, v[m & (v[:, 2] > front - 0.19), 1].min(), front])

    def place(self, eye_mid, scale: float, chin_y: float | None = None, top_max: float | None = None) -> None:
        """Driver space = (MakeHuman * scale, x mirrored) moved so the eyes' midpoint is eye_mid.

        With chin_y the figure is then moved up or down until the underside of the chin is at that
        height (the old head's: the driving pose and the collar are made for it), and with top_max
        it is made smaller until the skull also stays below that height."""
        ids = np.unique(np.concatenate([self.base.faces[f][:, 0] for f in self.base.group_faces("body")]))
        self.xf_scale = scale
        for _ in range(2):
            self.xf_off = np.zeros(3)
            self.xf_off = np.asarray(eye_mid, float) - self.to_driver(self.eye_mid())
            if chin_y is None:
                break
            self.xf_off[1] += chin_y - self.to_driver(self.chin())[1]
            top = self.to_driver(self.v[ids])[:, 1].max()
            if top_max is None or top <= top_max + 1e-6:
                break
            self.xf_scale *= (top_max - chin_y) / (top - chin_y)
        self.eye_y = float(self.to_driver(self.eye_mid())[1])

    def neutral(self, vi: np.ndarray) -> np.ndarray:
        """The given base vertices before any morph, relative to the midpoint of the eyes (dm)."""
        def c(group):
            ids = np.unique(np.concatenate([self.base.faces[f][:, 0] for f in self.base.group_faces(group)]))
            return self.base.v[ids].mean(0)
        return self.base.v[vi] - (c("helper-l-eye") + c("helper-r-eye")) / 2

    def to_driver(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p, float) * self.xf_scale * np.array([-1.0, 1.0, 1.0]) + self.xf_off

    def head(self, image: Image.Image, y_min: float, r_max: float = 0.22) -> Mesh:
        """Skin of head and neck: the UV island of the face, above y_min (driver space)."""
        p = self.to_driver(self.v)
        vi, ti, tris = self.base.corners(self.base.group_faces("body"))
        uv = self.base.vt[ti] * [1, -1] + [0, 1]
        m = Mesh("head", p[vi], uv, tris, image, slot="head", info={"mh_vertex": vi})
        isl = uv_islands(m)
        up = m.pos[:, 1] > y_min + 0.1
        nose = np.nonzero(up)[0][np.argmax((m.pos[:, 2] - 2 * np.abs(m.pos[:, 0]))[up])]  # frontmost, on the midline
        face = isl == isl[nose]
        box = (uv[face].min(0), uv[face].max(0))  # of the whole island: the same for every head shape
        ok = face & (m.pos[:, 1] > y_min) & (np.abs(m.pos[:, 0]) < r_max)
        m = submesh(m, ok[m.tris].all(1))
        m.info["uv_box"] = box
        m.tris = orient_outward(m.pos, m.tris, m.pos.mean(0))
        return m

    def asset(self, rel: str, image: Image.Image | None = None, slot: str = "", two_sided: bool = False) -> Mesh:
        a = mh.fit_asset(self.assets / rel, self.v)
        vi, ti, tris = a.obj.corners()
        uv = a.obj.vt[ti] * [1, -1] + [0, 1]
        if image is None:
            tex = mh.material_texture((self.assets / rel).parent / a.info["material"])
            image = Image.open(tex).convert("RGBA")
        pos = self.to_driver(a.v[vi])
        return Mesh(a.name, pos, uv, tris[:, ::-1].copy(), image, slot=slot, two_sided=two_sided)


def body_mesh(body: Body, image: Image.Image) -> Mesh:
    lay = body.lay
    tris = body.tris[:, ::-1] if body.flip else body.tris
    return Mesh("body", body.verts[:, :3].astype(np.float64),
                body.verts[:, lay["uv0"]:lay["uv0"] + 2].astype(np.float64), tris, image,
                normal=body.verts[:, lay["normal"]:lay["normal"] + 3].astype(np.float64), slot="body")


def extend_neck(head: Mesh, y_bottom: float, taper: float = 0.85, band: float = 0.04) -> tuple[int, np.ndarray]:
    """Hang a skirt from the open lower edge of the neck down to y_bottom (it ends inside the
    clothes): one ring of new vertices below the boundary, pulled towards the neck's middle."""
    t = head.tris
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    wid = {}
    for k, p in enumerate(np.round(head.pos, 6)):
        wid.setdefault(tuple(p), k)
    w = np.array([wid[tuple(p)] for p in np.round(head.pos, 6)])  # welded id (UV seams closed)
    count: dict[tuple[int, int], int] = {}
    for a, b in edges:
        key = (min(w[a], w[b]), max(w[a], w[b]))
        count[key] = count.get(key, 0) + 1
    y_low = head.pos[:, 1].min()
    open_e = [(a, b) for a, b in edges if count[(min(w[a], w[b]), max(w[a], w[b]))] == 1]
    if not open_e:
        return 0, head.pos[head.pos[:, 1] < y_low + band].mean(0)
    # the rim of the neck: the open loops that come down to the lower end (within band) and are
    # not small (the end of the mouth cavity). The whole loop counts, however high it climbs at
    # the sides: leaving out its high edges left a hole in the neck below each ear.
    comp = _components(len(head.pos), np.array([(w[a], w[b], w[b]) for a, b in open_e]))
    loops = {c: [a for a, b in open_e if comp[w[a]] == c] for c in {comp[w[a]] for a, _ in open_e}}
    keep = {c for c, ids in loops.items()
            if head.pos[ids, 1].min() < y_low + band and np.ptp(head.pos[ids][:, [0, 2]], axis=0).sum() > 0.05}
    if not keep:
        keep = {min(loops, key=lambda c: head.pos[loops[c], 1].min())}
    open_e = [(a, b) for a, b in open_e if comp[w[a]] in keep]
    ids = np.unique(np.array(open_e))
    c = head.pos[ids].mean(0)
    if y_low <= y_bottom:
        return 0, c
    new = head.pos[ids].copy()
    new[:, [0, 2]] = c[[0, 2]] + (new[:, [0, 2]] - c[[0, 2]]) * taper
    new[:, 1] = y_bottom
    at = {int(i): len(head.pos) + k for k, i in enumerate(ids)}
    quads = []
    for a, b in open_e:  # the triangle runs a -> b along the edge, so the skirt runs b -> a
        quads += [(b, a, at[int(a)]), (b, at[int(a)], at[int(b)])]
    # texture of the skirt: the neck above it, mirrored at the edge (UVs walk back into the island)
    on_edge = np.zeros(len(head.pos), bool)
    on_edge[ids] = True
    nb_uv = np.zeros((len(head.pos), 2))
    nb_pos = np.zeros((len(head.pos), 3))
    nb_n = np.zeros(len(head.pos))
    for tri in t[on_edge[t].any(1)]:
        for a in tri:
            if on_edge[a]:
                for b in tri:
                    if not on_edge[b]:
                        nb_uv[a] += head.uv[b]
                        nb_pos[a] += head.pos[b]
                        nb_n[a] += 1
    new_uv = head.uv[ids].copy()
    for k, a in enumerate(ids):
        if nb_n[a]:
            l3 = np.linalg.norm(nb_pos[a] / nb_n[a] - head.pos[a])
            s = min(np.linalg.norm(new[k] - head.pos[a]) / max(l3, 1e-6), 2.5)
            new_uv[k] = head.uv[a] + (nb_uv[a] / nb_n[a] - head.uv[a]) * s
    head.pos = np.concatenate([head.pos, new])
    head.uv = np.concatenate([head.uv, new_uv])
    head.tris = np.concatenate([head.tris, np.array(quads)])
    for k, v in list(head.info.items()):
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(head.pos) - len(ids):
            head.info[k] = np.concatenate([v, v[ids]])
    return len(ids), c


def open_loops(pos: np.ndarray, tris: np.ndarray) -> list[np.ndarray]:
    """The open edges of a mesh as loops: each an array of vertex indices in order (of vertices
    that share a position, the first)."""
    first: dict[tuple, int] = {}
    w = np.array([first.setdefault(tuple(q), k) for k, q in enumerate(np.round(pos, 5))])
    count: dict[tuple[int, int], int] = {}
    edges = w[np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])]
    for a, b in edges:
        key = (min(a, b), max(a, b))
        count[key] = count.get(key, 0) + 1
    nxt = {int(a): int(b) for a, b in edges if count[(min(a, b), max(a, b))] == 1}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, a = [], start
        while a not in seen and a in nxt:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        if len(loop) >= 3:
            loops.append(np.array(loop))
    return loops


def _inner_color(image: np.ndarray, uv: np.ndarray, tris: np.ndarray, ring: np.ndarray, back: float = 0.6) -> np.ndarray:
    """Colour at each ring vertex, read a little inside the mesh (towards the neighbours that
    are not on the ring), where the texture is not yet its background."""
    on = np.zeros(len(uv), bool)
    on[ring] = True
    acc = np.zeros((len(uv), 2))
    n = np.zeros(len(uv))
    for tri in tris[on[tris].any(1)]:
        for a in tri:
            if on[a]:
                for b in tri:
                    if not on[b]:
                        acc[a] += uv[b]
                        n[a] += 1
    h, w = image.shape[:2]
    out = np.zeros((len(ring), 3))
    for k, a in enumerate(ring):
        p = uv[a] + (acc[a] / n[a] - uv[a]) * back if n[a] else uv[a]
        out[k] = image[int(np.clip(p[1] * h, 0, h - 1)), int(np.clip(p[0] * w, 0, w - 1)), :3]
    return out


def skin_like(rgb: np.ndarray) -> np.ndarray:
    """True where a colour (0..255) is bare skin and not cloth or shadow."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 110) & (r > g) & (g > b) & (r - b > 25)


def make_neck(head: Mesh, body: Body, body_image: Image.Image, chin_y: float, radii=(0.054, 0.056), drop: float = 0.008,
              rise: float = 0.006, cols: int = 40, size=(256, 64)) -> Mesh:
    """A neck of its own between the open lower edge of the head (the line of the jaw) and the
    hole the old neck left in the body, for a figure whose throat shows (the women's open
    collars). It ends exactly on both edges. In between it is a column (radii x / z) around the
    vertical through the middle of the hole: its upper ring `drop` below the chin, so the
    underside of the jaw runs back to the throat, its lower ring `rise` above the hole, where it
    widens to the shoulders. Its texture is a strip (around x down) that runs from the colours
    of the head's edge to the bare skin at the body's edge, with a shadow under the jaw."""
    hl = [l for l in open_loops(head.pos, head.tris) if head.pos[l, 1].mean() < head.pos[:, 1].min() + 0.08]
    rim = max(hl, key=lambda l: np.ptp(head.pos[l, 0]) + np.ptp(head.pos[l, 2]))
    bp = body.verts[:, :3].astype(np.float64)
    loop = max(open_loops(bp, body.tris), key=len)
    lay = body.lay
    b_uv = body.verts[:, lay["uv0"]:lay["uv0"] + 2].astype(np.float64)
    b_n = body.verts[:, lay["normal"]:lay["normal"] + 3].astype(np.float64)
    himg = np.asarray(head.image.convert("RGB")).astype(np.float64)
    bimg = np.asarray(body_image.convert("RGB")).astype(np.float64)
    hn = head.normals()
    ax, az = bp[loop, 0].mean(), bp[loop, 2].mean()
    az_top = az + 0.008  # a neck leans forward a little on its way up

    def ring_of(pos, idx, colors, normals, cz):
        th = np.arctan2(pos[idx, 0] - ax, pos[idx, 2] - cz)  # 0 at the front, the seam at the back
        o = np.argsort(th)
        u = (th[o] + np.pi) / (2 * np.pi)
        o = np.append(o, o[0])
        q = pos[idx][o]
        return {"pos": q, "u": np.append(u, u[0] + 1), "col": colors[o], "n": normals[idx][o], "id": idx[o],
                "r": np.hypot(q[:, 0] - ax, q[:, 2] - cz)[:, None], "y": q[:, 1:2]}

    bcol = _inner_color(bimg, b_uv, body.tris, loop)
    ok = skin_like(bcol)
    if ok.any():  # where the hole's edge is cloth (the collar's lining), the neck ends in the skin's colour all the same
        bcol[~ok] = np.median(bcol[ok], axis=0)
    top = ring_of(head.pos, rim, _inner_color(himg, head.uv, head.tris, rim), hn, az_top)
    bot = ring_of(bp, loop, bcol, b_n, az)

    def at(ring, key, u):  # value on the ring at parameter u (periodic)
        uu = np.concatenate([ring["u"][:-1] - 1, ring["u"], ring["u"][1:] + 1])
        vv = np.concatenate([ring[key][:-1], ring[key], ring[key][1:]])
        return np.stack([np.interp(u, uu, vv[:, k]) for k in range(vv.shape[1])], -1)

    um = np.linspace(0, 1, cols + 1)
    th = um * 2 * np.pi - np.pi
    r_col = 1 / np.sqrt((np.sin(th) / radii[0]) ** 2 + (np.cos(th) / radii[1]) ** 2)
    r_rim, r_loop = at(top, "r", um)[:, 0], at(bot, "r", um)[:, 0]
    y1 = np.full(len(um), chin_y - drop)
    y2 = np.minimum(at(bot, "y", um)[:, 0] + rise, y1 - 0.004)
    r1 = np.minimum(r_rim * 0.96, r_col)
    r2 = np.minimum(np.maximum(r1, r_col), r_loop)

    def column(r, y, cz):
        p = np.column_stack([ax + r * np.sin(th), y, cz + r * np.cos(th)])
        n = np.column_stack([np.sin(th), np.zeros(len(th)), np.cos(th)])
        return p, n

    p1, n1 = column(r1, y1, az_top)
    p2, n2 = column(r2, y2, az)
    levels = [(top["pos"], top["u"], top["n"], 0.0), (p1, um, n1, 0.3), (p2, um, n2, 0.85), (bot["pos"], bot["u"], bot["n"], 1.0)]
    pos = np.concatenate([l[0] for l in levels])
    uv = np.concatenate([np.column_stack([l[1], np.full(len(l[1]), l[3])]) for l in levels])
    normal = np.concatenate([l[2] for l in levels])
    start = np.cumsum([0] + [len(l[0]) for l in levels])
    tris = []
    for k in range(len(levels) - 1):  # zip two rings of different vertex counts along u
        ua, ub = levels[k][1], levels[k + 1][1]
        i = j = 0
        while i < len(ua) - 1 or j < len(ub) - 1:
            if j == len(ub) - 1 or (i < len(ua) - 1 and ua[i + 1] <= ub[j + 1]):
                tris.append((start[k] + i, start[k] + i + 1, start[k + 1] + j))
                i += 1
            else:
                tris.append((start[k] + i, start[k + 1] + j + 1, start[k + 1] + j))
                j += 1
    tris = orient_outward(pos, np.array(tris), pos.mean(0))
    w, h = size
    u = (np.arange(w) + 0.5) / w
    v = ((np.arange(h) + 0.5) / h)[:, None, None]
    ct, cb = at(top, "col", u), at(bot, "col", u)
    f = smoothstep(v, 0.2, 0.8)
    front = np.cos((u - 0.5) * 2 * np.pi) * 0.5 + 0.5
    shade = 1 - (0.06 + 0.22 * front)[None, :, None] * np.exp(-((v - 0.3) / 0.22) ** 2)
    tex = np.dstack([np.clip((ct[None] * (1 - f) + cb[None] * f) * shade, 0, 255), np.full((h, w, 1), 255.0)])
    return Mesh("neck", pos, uv, tris, Image.fromarray(tex.round().astype(np.uint8), "RGBA"), normal=normal, slot="neck",
                info={"uv_box": (np.zeros(2), np.ones(2)), "skinning": "neck",
                      "skin_copy": (np.arange(start[-2], start[-1]), bot["id"])})

def fit_collar(head: Mesh, body: Body, y_top: float, center: np.ndarray, margin: float = 0.004) -> dict:
    """Keep the new neck inside the collar: seen from the neck's axis (vertical, through center),
    no vertex below y_top may come closer than margin to the clothes."""
    p = head.pos
    axis = np.array([center[0], 0.0, center[2]])
    sel = np.nonzero(p[:, 1] < y_top)[0]
    d = p[sel] - axis
    d[:, 1] = 0
    r = np.linalg.norm(d, axis=1)
    dirs = d / np.maximum(r, 1e-9)[:, None]
    org = np.repeat(axis[None], len(sel), 0)
    org[:, 1] = p[sel, 1]
    r_cloth = ray_hits(org, dirs, body.verts[:, :3].astype(np.float64), body.tris, nearest=True)
    lim = np.where(np.isfinite(r_cloth), np.maximum(r_cloth - margin, 0.005), np.inf)
    r_new = np.minimum(r, lim)
    out = p.copy()
    out[sel] = org + dirs * r_new[:, None]
    head.pos = out
    moved = r - r_new
    return {"axis": axis, "moved": int((moved > 1e-6).sum()), "max_mm": float(1000 * moved.max()) if len(moved) else 0.0}


def neck_weights(pos: np.ndarray, body: Body, rigid: bool = False, chin: np.ndarray | None = None,
                 hang: bool = False) -> np.ndarray:
    """(N, NBONES) skin weights: head bone, blending into the torso bone down the neck the way
    the old neck did. There the weight of the head bone rises with the height and towards the
    front (the chin moves with the head, the nape bends), so it is fitted to the old head as a
    plane over height and depth. With chin (the point under the chin) the plane is raised until
    that point hangs on the head bone alone: the old women's hair, which is part of their head,
    pulls the fit down. rigid: all on the head bone (eyes, short hair). hang: long hair, rigid
    down to the chin and following the neck and the shoulders below it."""
    w = np.zeros((len(pos), NBONES))
    if rigid:
        w[:, HEAD_BONE] = 1.0
        return w
    old = body.head_pos
    c = body.head_col.astype(np.float64)
    w_head = (np.where(c[:, 0] == HEAD_BONE, c[:, 1], 0) + np.where(c[:, 2] == HEAD_BONE, c[:, 3], 0)) / 255.0
    mixed = (w_head > 0.02) & (w_head < 0.98)
    if mixed.sum() >= 8:
        a = np.column_stack([old[mixed, 1], old[mixed, 2], np.ones(mixed.sum())])
        ky, kz, d = np.linalg.lstsq(a, w_head[mixed], rcond=None)[0]
    else:
        ky, kz, d = 20.0, 0.0, -20.0 * old[:, 1].min()
    if chin is not None:
        d += max(0.0, 1.0 - (ky * chin[1] + kz * chin[2] + d))
    wh = np.clip(ky * pos[:, 1] + kz * pos[:, 2] + d, 0.0, 1.0)
    if hang and chin is not None:
        wh = np.maximum(wh, smoothstep(pos[:, 1], chin[1] - 0.03, chin[1] + 0.01))
    w[:, HEAD_BONE] = wh
    w[:, TORSO_BONE] = 1 - wh
    return w


# ---------------------------------------------------------------- textures

def tone(image: Image.Image, target_rgb, uv: np.ndarray | None = None, strength: float = 1.0) -> Image.Image:
    """Scale the colours (in linear light) so the image's typical skin colour becomes target_rgb.

    The typical colour is the median over the pixels at the given UVs (the face) or the whole image."""
    a = np.asarray(image.convert("RGBA")).astype(np.float64) / 255.0
    lin = a[..., :3] ** 2.2
    if uv is not None:
        h, w = lin.shape[:2]
        px = lin[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
    else:
        px = lin.reshape(-1, 3)
    src = np.median(px, axis=0)
    gain = (np.asarray(target_rgb, float) / 255.0) ** 2.2 / np.maximum(src, 1e-6)
    gain = 1 + (gain - 1) * strength
    out = np.clip(lin * gain, 0, 1) ** (1 / 2.2)
    return Image.fromarray((np.dstack([out, a[..., 3:]]) * 255).round().astype(np.uint8), "RGBA")


def body_skin_tone(bm: Mesh) -> tuple[list[int], int]:
    """Typical colour of the bare skin of the body (hands, arms): the median over the skin-coloured
    texels under the body's triangles. Returns (sRGB, number of samples)."""
    a = np.asarray(bm.image.convert("RGB")).astype(np.float64) / 255.0
    h, w = a.shape[:2]
    uv = bm.uv[bm.tris]  # (T, 3, 2)
    bary = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
    bary /= bary.sum(1, keepdims=True)
    pts = np.einsum("kc,tcd->tkd", bary, uv).reshape(-1, 2)
    px = a[np.clip((pts[:, 1] * h).astype(int), 0, h - 1), np.clip((pts[:, 0] * w).astype(int), 0, w - 1)]
    mx, mn = px.max(1), px.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    # orange-brown: red > green > blue, hue about 10..35 degrees
    hue = 60 * (px[:, 1] - px[:, 2]) / np.maximum(mx - mn, 1e-6)
    skin = (px[:, 0] >= px[:, 1]) & (px[:, 1] >= px[:, 2]) & (hue > 10) & (hue < 35) & (sat > 0.25) & (sat < 0.8) & (mx > 0.3)
    if skin.sum() < 50:
        raise ValueError("no bare skin found in the body texture")
    lin = np.median(px[skin] ** 2.2, axis=0)
    return [int(round(c)) for c in lin ** (1 / 2.2) * 255], int(skin.sum())


def recolor_iris(image: Image.Image, gain=(1.0, 1.0, 1.0), white: float = 1.0, color=None) -> Image.Image:
    """Multiply the iris (the reddish part of MakeHuman's brown eye texture, which is orange) by
    gain (r, g, b) and the rest of the eyeball by white. With color the iris takes this colour
    instead (sRGB, its typical value), keeping its light and dark."""
    a = np.asarray(image.convert("RGBA")).astype(np.float64)
    iris = smoothstep(a[..., 0] - a[..., 1], 40, 70)[..., None]
    tinted = a[..., :3] * np.asarray(gain, float)
    if color is not None:
        luma = (a[..., :3] * [0.299, 0.587, 0.114]).sum(-1)
        ref = np.median(luma[iris[..., 0] > 0.5]) if (iris > 0.5).any() else 1.0
        tinted = np.clip(luma / max(ref, 1e-6), 0, 2.5)[..., None] * np.asarray(color, float)
    a[..., :3] = np.clip(a[..., :3] * white, 0, 255) * (1 - iris) + np.clip(tinted, 0, 255) * iris
    return Image.fromarray(a.round().astype(np.uint8), "RGBA")


def fit_room(mesh: Mesh, center, radii, soft: float = 0.75) -> int:
    """Keep hair inside the room the car leaves around the head: the upper half of an ellipsoid
    (center, radii x / up / z). What lies beyond `soft` of the way out is squeezed smoothly into
    the rest, so the surface keeps its relief. Returns the number of vertices moved."""
    c, r = np.asarray(center, float), np.asarray(radii, float)
    d = (mesh.pos - c) / r
    up = d[:, 1] > 0
    rad = np.linalg.norm(d, axis=1)
    over = up & (rad > soft)
    new = soft + (1 - soft) * (1 - np.exp(-(rad[over] - soft) / (1 - soft)))
    mesh.pos = mesh.pos.copy()
    mesh.pos[over] = c + (d[over] * (new / rad[over])[:, None]) * r
    return int(over.sum())


def recolor_hair(image: Image.Image, gray: float = 0.0, gain=(1.0, 1.0, 1.0), gamma: float = 1.0,
                 levels=None) -> Image.Image:
    """Hair colour: towards its own grey value by `gray`, then value ** gamma * gain. With
    levels (low, high percentile of the brightness of the hair texels) the values are first
    stretched so that these become black and white: dark hair then keeps light strands."""
    a = np.asarray(image.convert("RGBA")).astype(np.float64) / 255.0
    luma = (a[..., :3] * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
    rgb = a[..., :3] * (1 - gray) + luma * gray
    if levels is not None:
        lo, hi = np.percentile(luma[a[..., 3] > 0.5], levels)
        rgb = (rgb - lo) / max(hi - lo, 1e-6)
    rgb = np.clip(rgb, 0, 1) ** gamma * np.asarray(gain, float)
    return Image.fromarray((np.dstack([np.clip(rgb, 0, 1), a[..., 3:]]) * 255).round().astype(np.uint8), "RGBA")


def bleed(image: Image.Image, thr: float = 0.5) -> Image.Image:
    """Give the transparent texels the colour of the opaque ones around them (push-pull over a
    pyramid). MakeHuman's hair textures are black where they are transparent: filtering and mip
    maps at the cut-out edge pulled that in, a dark outline along every strand and the hairline."""
    a = np.asarray(image.convert("RGBA")).astype(np.float64)
    hole = a[..., 3] < thr * 255
    if not hole.any() or hole.all():
        return image
    w = (~hole).astype(np.float64)
    levels = [(a[..., :3] * w[..., None], w)]
    while min(levels[-1][1].shape) > 1:
        c, ww = levels[-1]
        h2, w2 = (c.shape[0] + 1) // 2, (c.shape[1] + 1) // 2
        c = np.pad(c, ((0, 2 * h2 - c.shape[0]), (0, 2 * w2 - c.shape[1]), (0, 0)))
        ww = np.pad(ww, ((0, 2 * h2 - ww.shape[0]), (0, 2 * w2 - ww.shape[1])))
        levels.append((c.reshape(h2, 2, w2, 2, 3).sum((1, 3)), ww.reshape(h2, 2, w2, 2).sum((1, 3))))
    fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-9)[..., None]
    for c, ww in reversed(levels[:-1]):
        up = np.repeat(np.repeat(fill, 2, 0), 2, 1)[:c.shape[0], :c.shape[1]]
        fill = np.where(ww[..., None] > 0, c / np.maximum(ww, 1e-9)[..., None], up)
    out = a.copy()
    out[hole, :3] = fill[hole]
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8), "RGBA")


def hair_root_color(image: Image.Image, dark: float = 0.85) -> list[float]:
    """A darker typical colour of the hair (its lower brightness band), for the skin under it."""
    a = np.asarray(image.convert("RGBA")).astype(np.float64)
    px = a[a[..., 3] > 200][:, :3]
    if len(px) < 10:
        return [40.0, 32.0, 26.0]
    luma = px @ [0.299, 0.587, 0.114]
    lo, hi = np.percentile(luma, [20, 45])
    sel = px[(luma >= lo) & (luma <= hi)]
    return (np.median(sel if len(sel) else px, 0) * dark).round(1).tolist()


def nearest_points(p: np.ndarray, q: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each point p to the nearest of the points q, and its index."""
    d = np.empty(len(p))
    k = np.empty(len(p), np.int64)
    qq = (q * q).sum(1)
    for i in range(0, len(p), chunk):
        b = p[i:i + chunk]
        d2 = (b * b).sum(1)[:, None] + qq[None] - 2 * b @ q.T
        k[i:i + chunk] = d2.argmin(1)
        d[i:i + chunk] = np.sqrt(np.maximum(d2[np.arange(len(b)), k[i:i + chunk]], 0))
    return d, k


def style_hair(hair: Mesh, head: Mesh, st: dict, seed: int = 5) -> str:
    """Reshape a hair asset (MakeHuman has few styles): `lengthen` {below, factor} stretches what hangs
    below a height; `spikes` {height, size, rise, forward, y_min} pushes tufts `size` apart out from
    the scalp above y_min (the outer layers more than the roots), leaning up by `rise` and to the
    face by `forward`; `waves` {amplitude, period, below, twist} bends the hair below a height in
    and out around the head. Returns a summary."""
    rng = np.random.default_rng(seed)
    p = hair.pos.copy()
    done = []
    if "lengthen" in st:
        y0, f = st["lengthen"]["below"], st["lengthen"]["factor"]
        low = p[:, 1] < y0
        p[low, 1] = y0 - (y0 - p[low, 1]) * f
        done.append(f"lengthened {int(low.sum())} vertices x{f}")
    if "spikes" in st:
        s = st["spikes"]
        dist, idx = nearest_points(p, head.pos)
        out = p - head.pos[idx]
        n = head.normals()[idx]
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        dirn = np.where((dist > 1e-4)[:, None], out / np.maximum(dist, 1e-9)[:, None], n)
        dirn = dirn + np.array([0.0, s.get("rise", 0.5), s.get("forward", 0.15)])
        dirn /= np.linalg.norm(dirn, axis=1, keepdims=True)
        size = s.get("size", 0.022)
        lo, mid, hi = np.percentile(dist, [10, 50, 85])
        cand = rng.permutation(np.flatnonzero(dist >= mid))  # on the outer layers
        seeds = np.empty((0, 3))
        for i in cand:  # tuft centres at least `size` apart
            if not len(seeds) or ((seeds - p[i]) ** 2).sum(1).min() > size * size:
                seeds = np.vstack([seeds, p[i]])
        sd, _ = nearest_points(p, seeds)
        tuft = np.clip(1 - sd / size, 0, 1) ** 2
        grow = smoothstep(dist, lo, hi)  # the roots stay, the outer strands rise
        above = smoothstep(p[:, 1], s.get("y_min", -1.0), s.get("y_min", -1.0) + 0.02)
        p += dirn * (s.get("height", 0.012) * tuft * grow * above)[:, None]
        done.append(f"{len(seeds)} tufts")
    if "waves" in st:
        w = st["waves"]
        c = head.pos.mean(0)
        rd = p[:, [0, 2]] - c[[0, 2]]
        ang = np.arctan2(rd[:, 0], rd[:, 1])
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-9)
        y0 = w.get("below", 0.6)
        depth = np.maximum(y0 - p[:, 1], 0)
        phase = 2 * np.pi * depth / w.get("period", 0.05) + ang * w.get("twist", 2.0)
        amp = w.get("amplitude", 0.006) * smoothstep(depth, 0.0, 0.03)
        p[:, 0] += rd[:, 0] * amp * np.sin(phase)
        p[:, 2] += rd[:, 1] * amp * np.sin(phase)
        done.append(f"waves below {y0:.3f}")
    hair.pos = p
    hair.normal = None
    return ", ".join(done)


def near_scalp(hair: Mesh, head: Mesh, reach: float = 0.010, y_min: float | None = None, face=None) -> Mesh:
    """The triangles of the hair that lie on the scalp (every corner within reach of the head's
    vertices, and above y_min): where the skin under the hair shows through its gaps. face (eye
    height, eye depth): hair in front of the face below the brows does not count (long hair beside
    the cheeks, a fringe)."""
    hp = head.pos if y_min is None else head.pos[head.pos[:, 1] > y_min - 0.02]
    d = np.empty(len(hair.pos))
    hh = (hp * hp).sum(1)
    for i in range(0, len(hair.pos), 1024):
        b = hair.pos[i:i + 1024]
        d2 = (b * b).sum(1)[:, None] + hh[None] - 2 * b @ hp.T
        d[i:i + 1024] = np.sqrt(np.maximum(d2.min(1), 0))
    ok = d < reach
    if y_min is not None:
        ok &= hair.pos[:, 1] > y_min
    if face is not None:
        ok &= (hair.pos[:, 1] > face[0] + 0.03) | (hair.pos[:, 2] < face[1] - 0.035)
    return submesh(hair, ok[hair.tris].all(1))


def inflate_hair(hair: Mesh, head: Mesh, thickness: float, y_min: float, top: float | None = None) -> None:
    """Make the hair `thickness` times as thick: every vertex moves away from the closest point
    of the scalp (the head above y_min), by its distance to it times (thickness - 1). The rim,
    which lies on the skin, stays. `top` is the factor straight up (under a car roof), blending
    into `thickness` towards the sides."""
    top = thickness if top is None else top
    tp = head.pos[head.tris]
    ht = head.tris[tp[:, :, 1].min(1) > y_min]
    a, b, c = head.pos[ht[:, 0]], head.pos[ht[:, 1]], head.pos[ht[:, 2]]
    out = hair.pos.copy()
    for i, p in enumerate(hair.pos):
        pts, _ = closest_on_tris(p, a, b, c)
        k = np.argmin(((pts - p) ** 2).sum(1))
        d = p - pts[k]
        up = max(d[1], 0.0) / max(np.linalg.norm(d), 1e-9)
        out[i] = p + d * (top + (thickness - top) * (1 - up * up) - 1)
    hair.pos = out


def draw_textured(dst: np.ndarray, dst_xy: np.ndarray, src: np.ndarray, src_uv: np.ndarray) -> None:
    """Alpha-blend one textured triangle into dst (H, W, 4 float): dst_xy (3, 2) pixels, src_uv (3, 2) 0..1."""
    x0, y0 = np.floor(dst_xy.min(0)).astype(int)
    x1, y1 = np.ceil(dst_xy.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, dst.shape[1]), min(y1, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    (ax, ay), (bx, by), (cx, cy) = dst_xy
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(den) < 1e-12:
        return
    l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
    l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
    l2 = 1 - l0 - l1
    inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
    if not inside.any():
        return
    uv = l0[..., None] * src_uv[0] + l1[..., None] * src_uv[1] + l2[..., None] * src_uv[2]
    sh, sw = src.shape[:2]
    fx = np.clip(uv[..., 0] * sw - 0.5, 0, sw - 1.001)
    fy = np.clip(uv[..., 1] * sh - 0.5, 0, sh - 1.001)
    ix, iy = fx.astype(int), fy.astype(int)
    tx, ty = (fx - ix)[..., None], (fy - iy)[..., None]
    s = (src[iy, ix] * (1 - tx) * (1 - ty) + src[iy, ix + 1] * tx * (1 - ty)
         + src[iy + 1, ix] * (1 - tx) * ty + src[iy + 1, ix + 1] * tx * ty)
    al = s[..., 3:4] * inside[..., None]
    view = dst[y0:y1, x0:x1]
    view[..., :3] = view[..., :3] * (1 - al) + s[..., :3] * al


def _plane_uv(p: np.ndarray, tri_pos: np.ndarray, tri_uv: np.ndarray) -> np.ndarray:
    """UV of point p in the plane of one head triangle, continued beyond its edges."""
    a, b, c = tri_pos
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-18:
        return tri_uv[0]
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    return (1 - v - w) * tri_uv[0] + v * tri_uv[1] + w * tri_uv[2]


def bake_decal(head: Mesh, decal: Mesh, strength: float = 1.0, darken: float = 1.0, coverage: bool = False):
    """Paint a thin mesh that lies on the skin (eyebrows, lashes, cropped hair) into the head's texture.

    Every decal vertex is moved to the closest point of the head surface; its UV there says
    where the decal's texture goes. coverage=True paints nothing and returns how much of each
    texel the decal covers (H, W, 0..1)."""
    img = np.asarray(head.image.convert("RGBA")).astype(np.float64) / 255.0
    # shrink the decal's texture to the scale it gets on the skin, or thin hairs alias away
    h, w = img.shape[:2]
    e_uv = np.linalg.norm(decal.uv[decal.tris[:, 1]] - decal.uv[decal.tris[:, 0]], axis=1).sum()
    e_3d = np.linalg.norm(decal.pos[decal.tris[:, 1]] - decal.pos[decal.tris[:, 0]], axis=1).sum()
    h_uv = np.linalg.norm((head.uv[head.tris[:, 1]] - head.uv[head.tris[:, 0]]) * [w, h], axis=1).sum()
    h_3d = np.linalg.norm(head.pos[head.tris[:, 1]] - head.pos[head.tris[:, 0]], axis=1).sum()
    dst_px_per_m = h_uv / h_3d
    want = max(16, int(round(e_3d / e_uv * dst_px_per_m)))  # decal texture width in skin pixels
    dimg = decal.image.convert("RGBA")
    if want < dimg.size[0]:
        pm = np.asarray(dimg).astype(np.float64) / 255.0
        pm[..., :3] *= pm[..., 3:]
        small = Image.fromarray((pm * 255).round().astype(np.uint8), "RGBA").resize(
            (want, max(1, round(want * dimg.size[1] / dimg.size[0]))), Image.BOX)
        s = np.asarray(small).astype(np.float64) / 255.0
        s[..., :3] /= np.maximum(s[..., 3:], 1e-6)
        src = np.clip(s, 0, 1)
    else:
        src = np.asarray(dimg).astype(np.float64) / 255.0
    src[..., :3] *= darken
    src[..., 3] = np.clip(src[..., 3] * strength, 0, 1)
    if coverage:
        src[..., :3] = 1.0
        img = np.zeros_like(img)
    lo, hi = decal.pos.min(0) - 0.01, decal.pos.max(0) + 0.01
    tp = head.pos[head.tris]
    near = np.all((tp.max(1) >= lo) & (tp.min(1) <= hi), axis=1)
    ht = head.tris[near]
    a, b, c = head.pos[ht[:, 0]], head.pos[ht[:, 1]], head.pos[ht[:, 2]]
    duv = np.zeros((len(decal.pos), 2))
    hit = np.zeros(len(decal.pos), np.int64)
    for i, p in enumerate(decal.pos):
        pts, bary = closest_on_tris(p, a, b, c)
        k = np.argmin(((pts - p) ** 2).sum(1))
        duv[i] = (bary[k][:, None] * head.uv[ht[k]]).sum(0)
        hit[i] = k

    def torn(xy, t):  # far larger in the texture than on the skin: its corners lie on two sides of a seam
        size_px = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1).max()
        size_3d = np.linalg.norm(decal.pos[t] - np.roll(decal.pos[t], 1, axis=0), axis=1).max()
        return size_px > 4 * size_3d * dst_px_per_m + 4

    for t in decal.tris:
        xy = duv[t] * [w, h]
        if not torn(xy, t):
            draw_textured(img, xy, src, decal.uv[t])
            continue
        # across a seam (the back of the head): drawn once on each side, continued beyond the seam
        # in the plane of the head triangle under each corner
        for i in t:
            tri = ht[hit[i]]
            xy2 = np.array([_plane_uv(decal.pos[j], head.pos[tri], head.uv[tri]) for j in t]) * [w, h]
            if not torn(xy2, t):
                draw_textured(img, xy2, src, decal.uv[t])
    if coverage:
        return img[..., 0]
    head.image = Image.fromarray((img * 255).round().astype(np.uint8), "RGBA")


def paint_scalp(head: Mesh, hair: Mesh, color, strength: float = 0.8, soft: float = 0.006, noise: float = 0.3,
                seed: int = 11, edge=(0.3, 0.8)) -> None:
    """Cropped hair: the skin under a hair asset gets the colour, with a soft hairline (`soft`
    metres) and grain. Only where the asset lies; its texture decides nothing but the outline.
    edge: where the blurred coverage turns from bare (first) to full (second); a low first value
    reaches beyond the asset's own edge."""
    from PIL import ImageFilter
    cov = bake_decal(head, hair, coverage=True)
    h, w = cov.shape
    px_per_m = (np.linalg.norm((head.uv[head.tris[:, 1]] - head.uv[head.tris[:, 0]]) * [w, h], axis=1).sum()
                / np.linalg.norm(head.pos[head.tris[:, 1]] - head.pos[head.tris[:, 0]], axis=1).sum())
    inside = np.zeros((h, w))
    xy = head.uv * [w, h]
    for t in head.tris:
        draw_values(inside, xy[t], np.ones(3))
    grid = np.where(inside > 0, cov, np.nan)
    for _ in range(int(np.ceil(2.5 * soft * px_per_m))):
        free = np.isnan(grid)
        pad = np.pad(grid, 1, constant_values=np.nan)
        around = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
        cnt = (~np.isnan(around)).sum(0)
        grid = np.where(free & (cnt > 0), np.nansum(around, 0) / np.maximum(cnt, 1), grid)
    cov = np.nan_to_num(grid, nan=0.0)
    blur = Image.fromarray((cov * 255).round().astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(float(soft * px_per_m)))
    al = smoothstep(np.asarray(blur).astype(np.float64) / 255.0, edge[0], edge[1])
    grain = np.random.default_rng(seed).random((h, w))
    al = np.clip(al * strength * (1 - noise + 2 * noise * grain), 0, 1)[..., None]
    img = np.asarray(head.image.convert("RGBA")).astype(np.float64)
    img[..., :3] = img[..., :3] * (1 - al) + np.asarray(color, float) * al
    head.image = Image.fromarray(np.clip(img, 0, 255).round().astype(np.uint8), "RGBA")

def _band(v: np.ndarray, lo: float, hi: float, soft: float) -> np.ndarray:
    return smoothstep(v, lo - soft, lo + soft) * (1 - smoothstep(v, hi - soft, hi + soft))


def _ellipse(a: np.ndarray, y: np.ndarray, cx: float, cy: float, rx: float, ry: float, soft: float = 0.35) -> np.ndarray:
    r = np.sqrt(((a - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
    return 1 - smoothstep(r, 1 - soft, 1 + soft)


def face_mask(shape: str, q: np.ndarray) -> np.ndarray:
    """Where a named part of the face is, 0..1 per point. q: points of the base mesh before any
    morph, relative to the midpoint of the eyes, in MakeHuman's decimetres, so one description
    fits every head shape. There the nose ends at y -0.50, the lips run from -0.60 to -0.77
    (the mouth at -0.665, its corners at x 0.25), the chin from -0.85 to its underside at -1.12,
    an eye is at x 0.31; the face looks to +z, the ears are at z -0.9."""
    a, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    face = smoothstep(z, -0.95, -0.7)  # not the ears and what lies behind them
    lips = _ellipse(a, y, 0, -0.685, 0.28, 0.10)
    droop = (a / 0.3) ** 2
    if shape == "moustache":
        return _band(y + 0.07 * droop, -0.60, -0.50, 0.015) * (1 - smoothstep(a, 0.27, 0.36)) * face
    if shape == "moustache_thin":  # a narrow line on the upper lip whose ends hang down a little
        return _band(y + 0.08 * droop, -0.598, -0.548, 0.012) * (1 - smoothstep(a, 0.29, 0.37)) * face
    if shape == "goatee":  # chin, the strips from the corners of the mouth down to it, the tuft under the lip
        chin = _ellipse(a, y, 0, -0.99, 0.27, 0.20) * smoothstep(z, -0.45, -0.2)
        strips = _band(a, 0.25, 0.35, 0.03) * _band(y, -0.95, -0.60, 0.04)
        tuft = _ellipse(a, y, 0, -0.83, 0.07, 0.045)
        return np.clip(np.maximum(np.maximum(chin, strips), tuft) * (1 - lips), 0, 1) * face
    if shape == "chin_strip":  # a narrow beard down the middle of the chin
        return np.maximum(_ellipse(a, y, 0, -0.98, 0.10, 0.17) * smoothstep(z, -0.45, -0.2),
                          _ellipse(a, y, 0, -0.83, 0.07, 0.045)) * (1 - lips)
    if shape == "stubble":  # the lower face: from under the nose and the cheeks down to the throat
        line = -0.52 + 0.10 * smoothstep(a, 0.30, 0.62)
        m = (1 - smoothstep(y, line - 0.06, line + 0.06)) * smoothstep(y, -1.75, -1.3)
        return m * (1 - lips) * smoothstep(z, -0.85, -0.6)
    if shape == "lips":
        return lips * smoothstep(z, -0.3, 0.0)
    if shape == "eyeshadow":  # the upper lids up to under the brows
        return _ellipse(a, y, 0.31, 0.10, 0.22, 0.075) * smoothstep(z, -0.5, -0.2)
    if shape == "eyeline":  # around the eyes
        return _ellipse(a, y, 0.31, 0.0, 0.25, 0.11) * smoothstep(z, -0.5, -0.2)
    if shape == "cheeks":
        return _ellipse(a, y, 0.50, -0.38, 0.22, 0.17) * face
    raise ValueError(f"unknown face part {shape!r}")

def paint_face(head: Mesh, shapes: list[dict], seed: int = 7) -> None:
    """Paint parts of the face into the head's texture: beard, moustache, stubble, lips, lids.
    Each: shape (see face_mask), color (sRGB), strength 0..1, noise 0..1 (how grainy: hairs)."""
    q = head.info["neutral"]
    img = np.asarray(head.image.convert("RGBA")).astype(np.float64)
    h, w = img.shape[:2]
    xy = head.uv * [w, h]
    x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 2, [w, h])
    rng = np.random.default_rng(seed)
    grain = rng.random((y1 - y0, x1 - x0))
    # the face coordinates of every texel, so the shapes are as sharp as the texture
    qmap = np.full((3, y1 - y0, x1 - x0), np.nan)
    for t in head.tris[::-1]:
        for k in range(3):
            draw_values(qmap[k], xy[t] - [x0, y0], q[t, k])
    on = ~np.isnan(qmap[0])
    for s in shapes:
        grid = np.zeros((y1 - y0, x1 - x0))
        grid[on] = face_mask(s["shape"], qmap[:, on].T)
        noise = s.get("noise", 0.0)
        al = np.clip(grid * s.get("strength", 1.0) * (1 - noise + 2 * noise * grain), 0, 1)[..., None]
        view = img[y0:y1, x0:x1, :3]
        if s.get("mode") == "multiply":
            view[:] = view * (1 - al + al * np.asarray(s["color"], float) / 255.0)
        else:
            view[:] = view * (1 - al) + np.asarray(s["color"], float) * al
    head.image = Image.fromarray(np.clip(img, 0, 255).round().astype(np.uint8), "RGBA")


def cut_hair(hair: Mesh, y_min: float, ragged: float = 0.012, seed: int = 3, where: np.ndarray | None = None) -> int:
    """Cut hair off below y_min (long hair would hang through the shoulders and the seat). The
    edge is ragged by +-`ragged`, so it does not read as a ruler line. where: only these
    vertices are cut (a fringe: the hair in front of the face). Returns triangles removed."""
    rng = np.random.default_rng(seed)
    cell = np.floor(hair.pos[:, [0, 2]] / 0.012).astype(int)
    key = cell[:, 0] * 7919 + cell[:, 1]
    _, inv = np.unique(key, return_inverse=True)
    level = y_min + (rng.random(inv.max() + 1)[inv.ravel()] * 2 - 1) * ragged  # y_min: one height or one per vertex
    below = hair.pos[:, 1] < level
    if where is not None:
        below &= where
    keep = ~below[hair.tris].all(1)
    removed = int((~keep).sum())
    pos, uv = hair.pos.copy(), hair.uv.copy()
    # vertices below the line that stay (in triangles that cross it) move up the edge to it
    for t in hair.tris[keep & below[hair.tris].any(1)]:
        up = [i for i in t if not below[i]]
        for i in t:
            if below[i] and pos[i, 1] < level[i]:
                j = up[0]
                f = float(np.clip((hair.pos[j, 1] - level[i]) / max(hair.pos[j, 1] - hair.pos[i, 1], 1e-9), 0, 1))
                pos[i] = hair.pos[j] + (hair.pos[i] - hair.pos[j]) * f
                uv[i] = hair.uv[j] + (hair.uv[i] - hair.uv[j]) * f
    hair.pos, hair.uv = pos, uv
    cut = submesh(hair, keep)
    hair.pos, hair.uv, hair.tris, hair.normal = cut.pos, cut.uv, cut.tris, None
    return removed


def clear_body(hair: Mesh, body: Body, y_top: float, center, margin: float = 0.006, reach: float = 0.035) -> tuple[int, int]:
    """Keep hair out of the clothes below y_top: seen from the vertical axis through center, a
    vertex that is inside the body by up to `reach` moves out in front of the cloth; triangles
    with a vertex deeper inside are removed. Returns (vertices moved, triangles removed)."""
    p = hair.pos
    axis = np.array([center[0], 0.0, center[2]])
    sel = np.nonzero(p[:, 1] < y_top)[0]
    if not len(sel):
        return 0, 0
    d = p[sel] - axis
    d[:, 1] = 0
    r = np.linalg.norm(d, axis=1)
    dirs = d / np.maximum(r, 1e-9)[:, None]
    org = np.repeat(axis[None], len(sel), 0)
    org[:, 1] = p[sel, 1]
    r_cloth = ray_hits(org, dirs, body.verts[:, :3].astype(np.float64), body.tris, nearest=False)
    r_cloth[r_cloth > 0.5] = np.nan  # a grazing hit far away is no cloth around the neck
    inside = np.isfinite(r_cloth) & (r < r_cloth + margin)
    deep = inside & (r < r_cloth - reach)
    r_new = np.where(inside & ~deep, r_cloth + margin, r)
    out = p.copy()
    out[sel] = org + dirs * r_new[:, None]
    hair.pos = out
    bad = np.zeros(len(p), bool)
    bad[sel[deep]] = True
    keep = ~bad[hair.tris].any(1)
    cut = submesh(hair, keep)
    hair.pos, hair.uv, hair.tris, hair.normal = cut.pos, cut.uv, cut.tris, None
    return int((inside & ~deep).sum()), int((~keep).sum())


def add_studs(hair: Mesh, head: Mesh, eye_y: float, radius: float = 0.004, color=(238, 236, 228)) -> int:
    """A small pearl on each earlobe, as part of the character's hair mesh (so the shared model
    shows it for this character only). Its colour is a patch painted into a corner of the hair
    texture that no hair uses. Returns the number of studs (0: no free corner)."""
    img = np.asarray(hair.image.convert("RGBA")).copy()
    h, w = img.shape[:2]
    s = max(16, w // 24)
    lo = (hair.uv[hair.tris].min(1) * [w, h]) - 3
    hi = (hair.uv[hair.tris].max(1) * [w, h]) + 3
    spot = None
    for y0 in (0, h - s):
        for x0 in range(0, w - s + 1, s):
            if not np.any((lo[:, 0] < x0 + s) & (hi[:, 0] > x0) & (lo[:, 1] < y0 + s) & (hi[:, 1] > y0)):
                spot = (x0, y0)
                break
        if spot:
            break
    if spot is None:
        return 0
    img[spot[1]:spot[1] + s, spot[0]:spot[0] + s] = [*color, 255]
    hair.image = Image.fromarray(img, "RGBA")
    uv = np.array([(spot[0] + s / 2) / w, (spot[1] + s / 2) / h])
    g = (1 + 5 ** 0.5) / 2
    ico = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g],
                    [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    ico /= np.linalg.norm(ico[0])
    faces = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                      [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                      [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    n = head.normals()
    pos, tris = [hair.pos], [hair.tris]
    count = len(hair.pos)
    for side in (1.0, -1.0):
        x = head.pos[:, 0] * side
        # the earlobe: the outermost point of the ear at the height of the base of the nose
        zone = ((np.abs(head.pos[:, 2] + 0.015) < 0.04) & (head.pos[:, 1] > eye_y - 0.048)
                & (head.pos[:, 1] < eye_y - 0.036) & (x > 0.04))
        if not zone.any():
            continue
        i = np.flatnonzero(zone)[np.argmax(x[zone])]
        c = head.pos[i] + n[i] / max(np.linalg.norm(n[i]), 1e-12) * radius * 0.5
        p = c + ico * radius
        pos.append(p)
        tris.append(orient_outward(p, faces, c) + count)
        count += len(p)
    made = len(pos) - 1
    hair.pos = np.concatenate(pos)
    hair.tris = np.concatenate(tris)
    hair.uv = np.concatenate([hair.uv, np.tile(uv, (made * len(ico), 1))])
    hair.normal = None
    return made


_OCCLUSION: dict = {}


def vertex_occlusion(pos: np.ndarray, normal: np.ndarray, tris: np.ndarray, reach: float = 0.05,
                     rays: int = 16) -> np.ndarray:
    """How closed in each vertex is, 0..1: over a fan of directions around its normal, the mean
    of (1 - distance to the mesh / reach), 0 for the directions that are free up to reach."""
    key = (pos.tobytes(), tris.tobytes(), reach, rays)
    if key in _OCCLUSION:
        return _OCCLUSION[key]
    k = np.arange(rays) + 0.5
    r = np.sqrt(k / rays)  # cosine weighted: more directions near the normal
    phi = k * 2.399963
    lx, ly, lz = r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)
    helper = np.where(np.abs(normal[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t = np.cross(normal, helper)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(normal, t)
    dirs = lx[None, :, None] * t[:, None] + ly[None, :, None] * b[:, None] + lz[None, :, None] * normal[:, None]
    org = np.repeat(pos + normal * 2e-4, rays, axis=0)
    d = np.nan_to_num(ray_hits(org, dirs.reshape(-1, 3), pos, tris, nearest=True), nan=np.inf)
    occ = np.clip(1 - d / reach, 0, 1).reshape(len(pos), rays).mean(1)
    _OCCLUSION[key] = occ
    return occ


def draw_values(dst: np.ndarray, xy: np.ndarray, vals: np.ndarray) -> None:
    """Fill one triangle of dst (H, W) with values interpolated between its corners (xy (3, 2) pixels)."""
    x0, y0 = np.floor(xy.min(0)).astype(int)
    x1, y1 = np.ceil(xy.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, dst.shape[1]), min(y1, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    (ax, ay), (bx, by), (cx, cy) = xy
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(den) < 1e-12:
        return
    l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
    l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
    l2 = 1 - l0 - l1
    inside = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
    dst[y0:y1, x0:x1][inside] = (l0 * vals[0] + l1 * vals[1] + l2 * vals[2])[inside]


def bake_shading(head: Mesh, amount: float = 0.3, ao: float = 0.5, reach: float = 0.05) -> None:
    """Paint soft shading into the head's texture. The game lights a driver almost flatly, so a
    face needs it to read as one: what looks down (under the brows, the nose, the lower lip, the
    chin) gets darker by up to `amount` and what looks up a little lighter; creases (eye sockets,
    beside the nose, in the ears) get darker by up to `ao`."""
    n = head.normals()
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 1 + amount * (0.4 * np.maximum(n[:, 1], 0) - np.maximum(-n[:, 1], 0))
    if ao:
        shade *= 1 - ao * smoothstep(vertex_occlusion(head.pos, n, head.tris, reach), 0.05, 0.6)
    img = np.asarray(head.image.convert("RGBA")).astype(np.float64)
    h, w = img.shape[:2]
    xy = head.uv * [w, h]
    x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int) - 8, 0)
    x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 8, [w, h])
    grid = np.full((y1 - y0, x1 - x0), np.nan)
    for t in head.tris[::-1]:  # the neck skirt (last) shares texels with the neck: the neck wins
        draw_values(grid, xy[t] - [x0, y0], shade[t])
    for _ in range(6):  # the texels around the triangles, which texture filtering also reads
        free = np.isnan(grid)
        pad = np.pad(grid, 1, constant_values=np.nan)
        around = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
        cnt = (~np.isnan(around)).sum(0)
        grid = np.where(free & (cnt > 0), np.nansum(around, 0) / np.maximum(cnt, 1), grid)
    img[y0:y1, x0:x1, :3] = np.clip(img[y0:y1, x0:x1, :3] * np.nan_to_num(grid, nan=1.0)[..., None], 0, 255)
    head.image = Image.fromarray(img.round().astype(np.uint8), "RGBA")


def pack_atlas(meshes: list[Mesh], hair_slots: dict[str, int], paint: set[str] | None = None,
               size: int = ATLAS) -> tuple[Image.Image, list[np.ndarray]]:
    """Atlas image and the atlas UVs of every mesh. Hair slots not in `paint` (if given) stay transparent."""
    atlas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    k = size / ATLAS
    uvs = []
    done = set()
    for m in meshes:
        x0, y0, x1, y1 = [int(round(c * k)) for c in region_of(m.slot, hair_slots)]
        if m.slot == "body":
            lo, hi = np.zeros(2), np.ones(2)
            pad = 0
        else:
            lo, hi = m.info["uv_box"] if "uv_box" in m.info else (m.uv.min(0), m.uv.max(0))
            pad = max(1, int(round(PAD * k)))
        span = np.maximum(hi - lo, 1e-9)
        w, h = x1 - x0 - 2 * pad, y1 - y0 - 2 * pad
        uvs.append(((m.uv - lo) / span * [w, h] + [x0 + pad, y0 + pad]) / size)
        if m.slot in done or (paint is not None and m.slot not in paint and m.slot.startswith("hair:")):
            continue
        done.add(m.slot)
        iw, ih = m.image.size
        # the crop is `pad` pixels larger on every side, so the texture's own surroundings fill the
        # gutter (edge pixels repeated where the crop leaves the image)
        gx, gy = pad * span[0] / w, pad * span[1] / h
        box = np.array([(lo[0] - gx) * iw, (lo[1] - gy) * ih, (hi[0] + gx) * iw, (hi[1] + gy) * ih])
        src = m.image.convert("RGBA")
        over = int(np.ceil(max(0.0, -box[0], -box[1], box[2] - iw, box[3] - ih)))
        if over:
            src = Image.fromarray(np.pad(np.asarray(src), ((over, over), (over, over), (0, 0)), mode="edge"), "RGBA")
            box += over
        tile = src.resize((x1 - x0, y1 - y0), Image.LANCZOS, box=tuple(box), reducing_gap=3.0)
        atlas.paste(tile, (x0, y0))
    return atlas, uvs


# ---------------------------------------------------------------- model

def build_model(body: Body, meshes: list[Mesh], uvs: list[np.ndarray], dst: Path) -> dict:
    """Body plus the given parts (the body mesh in the list is skipped) as the driver's single surface."""
    lay = body.lay
    stride = body.verts.shape[1]
    bv = body.verts.copy()
    bv[:, lay["uv0"] + 1] *= np.float32(0.5)

    rows, tris, base = [bv], [body.tris], len(bv)
    for m, uv in zip(meshes, uvs):
        if m.slot == "body":
            continue
        n = m.normals()
        t = m.tris[:, ::-1] if body.flip else m.tris
        v = np.zeros((len(m.pos), stride), np.float32)
        v[:, :3] = m.pos
        v[:, lay["normal"]:lay["normal"] + 3] = n
        v[:, lay["uv0"]:lay["uv0"] + 2] = uv
        how = m.info.get("skinning", "neck" if m.slot == "head" else "rigid")
        v[:, lay["color"]] = encode_skin(neck_weights(m.pos, body, rigid=how == "rigid", chin=m.info.get("chin"),
                                                      hang=how == "hang")).view(np.float32)
        if "skin_copy" in m.info:  # vertices that lie on body vertices move exactly like them
            mine, theirs = m.info["skin_copy"]
            v[mine, lay["color"]] = body.verts[theirs, lay["color"]]
        rows.append(v)
        tris.append(t + base)
        base += len(v)
        if m.two_sided:  # back faces: same vertices, mirrored normals
            v2 = v.copy()
            v2[:, lay["normal"]:lay["normal"] + 3] *= -1
            rows.append(v2)
            tris.append(t[:, ::-1] + base)
            base += len(v2)
    verts = np.concatenate(rows)
    alltris = np.concatenate(tris)
    b = read_bgm(body.path)
    replace_surface(b, 0, verts, alltris)
    write_bgm(b, dst)
    return {"vertices": len(verts), "triangles": len(alltris)}


def preview(meshes: list[Mesh], out: Path, size: int = 640, center=(0.0, 0.60, 0.01), radius: float = 0.20,
            views=((0, 0), (-40, 5), (-90, 0), (180, 0))) -> None:
    render([m.part() for m in meshes], list(views), size, center=np.array(center), radius=radius,
           mirror_x=True).save(out)


def atlas_meshes(meshes: list[Mesh], uvs: list[np.ndarray], atlas: Image.Image) -> list[Mesh]:
    """The same parts, textured from the atlas (what the game will draw)."""
    out = []
    for m, uv in zip(meshes, uvs):
        out.append(Mesh(m.name, m.pos, uv, m.tris, atlas, m.normal, m.two_sided, m.slot))
    return out


def character_parts(hum: Human, body: Body, g: dict, ch: dict, skin: str, assets: Path, body_tone=None,
                    paint: bool = True, body_image: Image.Image | None = None, portrait=None,
                    debug: Path | None = None) -> list[Mesh]:
    """Head, eyes and hair of one character on the given figure (not the body). tone "body" in
    the configuration gives the face the colour of the body's bare skin (body_tone), "portrait"
    the portrait's. paint=False leaves out the work on the head's texture, for a figure whose
    texture is not used. portrait: (RGBA crop, landmarks in it, options) to paint onto the face
    (fo2.faceproj)."""
    from fo2 import faceproj
    img = Image.open(assets / ch["skin"]).convert("RGBA")
    head = hum.head(img, g["neck_bottom"])
    head.info["neutral"] = hum.neutral(head.info["mh_vertex"])
    chin = hum.to_driver(hum.chin())
    head.info["chin"] = chin
    proj = None
    if paint and portrait is not None:
        pimg, plm, pcfg = portrait
        proj = faceproj.project_portrait(head, hum, pimg, plm, pcfg, head.image.size)
        if debug is not None:
            faceproj.debug_sheet(pimg, plm, proj[3], head, hum, debug)
    if "tone" in ch:
        # the typical colour is read on the cheeks and the forehead (not the lips, whose many vertices
        # would pull it red and dark and so leave the face pale and yellow)
        q = head.info["neutral"]
        ax = np.abs(q[:, 0])
        face = head.uv[((ax > 0.2) & (ax < 0.55) & (q[:, 1] > -0.6) & (q[:, 1] < -0.15) & (q[:, 2] > -0.5))
                       | ((ax < 0.4) & (q[:, 1] > 0.35) & (q[:, 1] < 0.65) & (q[:, 2] > -0.3))]
        if ch["tone"] == "portrait" and proj is not None:
            target = proj[3]["median_srgb"]
        elif ch["tone"] in ("body", "portrait"):
            target = body_tone
        else:
            target = ch["tone"]
        target = np.asarray(target, float) * ch.get("tone_gain", 1.0)
        head.image = tone(head.image, target, face)
        if proj is not None:
            pcfg = portrait[2]
            k = pcfg.get("tone_strength", 1.0)  # 1: the portrait takes the face's colour; 0: keeps its own
            gain = ((np.clip(target, 1, 255) / 255.0) ** 2.2 / np.maximum(proj[3]["median_lin"], 1e-6)) ** k
            proj[3]["gain"] = gain
            print(f"    face colour {target.round().astype(int).tolist()} (portrait {proj[3]['median_srgb']}, gain {np.round(gain, 2).tolist()})")
    join = g.get("neck") == "join"
    if join:
        skirt, rep = 0, {"moved": 0, "max_mm": 0.0}
        neck_c = head.pos[head.pos[:, 1] < head.pos[:, 1].min() + 0.03].mean(0)
    else:
        skirt, neck_c = extend_neck(head, g["neck_bottom"])
        rep = fit_collar(head, body, g["collar_top"], neck_c)
    wh = neck_weights(head.pos, body, chin=chin)[:, HEAD_BONE]
    low = (head.pos[:, 2] > head.pos[:, 2].max() - 0.06) & (head.pos[:, 1] < hum.eye_y - 0.05) & (head.pos[:, 1] > chin[1])
    print(f"    scale {hum.xf_scale:.4f}, eyes y {hum.eye_y:.3f}, chin y {chin[1]:.3f}; "
          f"head bone on the lower face: mean {wh[low].mean():.2f}, least {wh[low].min():.2f}")
    print(f"    head {len(head.pos)} vertices / {len(head.tris)} triangles (neck skirt {skirt}), y {head.pos[:, 1].min():.3f}.."
          f"{head.pos[:, 1].max():.3f}, z {head.pos[:, 2].min():.3f}..{head.pos[:, 2].max():.3f}; "
          f"collar fit moved {rep['moved']} vertices, up to {rep['max_mm']:.1f} mm")
    shading = ch.get("shading", g.get("shading"))
    if paint and shading:
        bake_shading(head, **shading)
    if paint and ch.get("scalp"):  # cropped hair: a hair asset painted onto the skin
        s = ch["scalp"]
        sm = hum.asset(f"hair/{s['asset']}/{s['asset']}.mhclo")
        paint_scalp(head, sm, s["color"], s.get("strength", 0.8), s.get("soft", 0.006), s.get("noise", 0.3))
    if paint and ch.get("paint"):
        paint_face(head, ch["paint"])
    if paint and ch.get("eyebrows"):
        e = ch["eyebrows"]
        brow = hum.asset(f"eyebrows/{e['asset']}/{e['asset']}.mhclo")
        if "color" in e:
            ba = np.asarray(brow.image.convert("RGBA")).copy()
            ba[..., :3] = e["color"]
            brow.image = Image.fromarray(ba, "RGBA")
        bake_decal(head, brow, e.get("strength", 1.0), e.get("darken", 1.0))
    if paint and ch.get("eyelashes"):
        e = ch["eyelashes"]
        lash = hum.asset(f"eyelashes/{e['asset']}/{e['asset']}.mhclo")
        bake_decal(head, lash, e.get("strength", 1.0), e.get("darken", 1.0))
    if proj is not None:
        box, rgb, wt, info = proj
        head.image = faceproj.composite(head.image, box, rgb, wt, info.get("gain", 1.0), portrait[2].get("strength", 1.0))
    eyes = hum.asset("eyes/low-poly/low-poly.mhclo", slot="eyes",
                     image=Image.open(assets / f"eyes/materials/{ch.get('eyes', 'brown')}_eye.png").convert("RGBA"))
    eyes.tris = orient_parts(eyes.pos, eyes.tris)
    if "iris" in ch or "iris_color" in ch:
        eyes.image = recolor_iris(eyes.image, ch.get("iris", (1.0, 1.0, 1.0)), ch.get("eye_white", 1.0), ch.get("iris_color"))
    parts = [head, eyes]
    if join:
        neck = make_neck(head, body, body_image, chin[1], **g.get("neck_shape", {}))
        neck.info["chin"] = chin
        print(f"    neck of its own: {len(neck.pos)} vertices / {len(neck.tris)} triangles")
        parts.append(neck)
    hair = ch.get("hair")
    if hair and hair.get("asset"):
        hm = hum.asset(f"hair/{hair['asset']}/{hair['asset']}.mhclo", slot=f"hair:{skin}", two_sided=True)
        hm.tris = orient_outward(hm.pos, hm.tris, head.pos[head.pos[:, 1] > hum.eye_y].mean(0))
        hm.info["chin"] = chin
        if hair.get("hang"):
            hm.info["skinning"] = "hang"
        if "fringe" in hair:  # the hair in front of the face ends this far above the line of the eyes
            ex, _, ez = g["eye_mid"]
            front = (hm.pos[:, 2] > ez - 0.015) & (np.abs(hm.pos[:, 0] - ex) < hair.get("fringe_width", 0.075))
            level = hum.eye_y + hair["fringe"] - hair.get("fringe_slope", 0.0) * (hm.pos[:, 0] - ex)
            print(f"    fringe: {cut_hair(hm, level, ragged=0.005, where=front)} triangles removed")
        if "cut_below" in hair:
            print(f"    hair cut below {chin[1] - hair['cut_below']:.3f}: {cut_hair(hm, chin[1] - hair['cut_below'])} triangles removed")
        on_scalp = near_scalp(hm, head, hair.get("under_reach", 0.025), hum.eye_y - 0.06, (hum.eye_y, g["eye_mid"][2])) if paint else None
        if hair.get("style"):
            print(f"    hair styled: {style_hair(hm, head, hair['style'])}")
        if hair.get("thickness", 1.0) != 1.0:
            inflate_hair(hm, head, hair["thickness"], hum.eye_y - 0.09, hair.get("thickness_top"))
        if "hair_room" in g:
            fit_room(hm, **g["hair_room"])
        if hair.get("clear_body", "cut_below" in hair):
            print("    hair out of the clothes: %d vertices moved, %d triangles removed" % clear_body(hm, body, g["collar_top"], neck_c))
        if "color" in hair:
            hm.image = recolor_hair(hm.image, **hair["color"])
        hm.image = bleed(hm.image)
        print(f"    hair {hair['asset']}: {len(hm.pos)} vertices / {len(hm.tris)} triangles, top y {hm.pos[:, 1].max():.3f}, "
              f"width {np.ptp(hm.pos[:, 0]):.3f}, depth {np.ptp(hm.pos[:, 2]):.3f}")
        u = hair.get("under", {})
        if paint and u is not False and len(on_scalp.tris):
            # the skin under the hair in its root colour, with a soft edge: gaps between the strands and the
            # cut-out edge of the hairline then show hair, not bare scalp
            col = u.get("color") or hair_root_color(hm.image)
            print(f"    skin under the hair: {len(on_scalp.tris)} triangles on the scalp, colour {col}")
            paint_scalp(head, on_scalp, col, u.get("strength", 0.85), u.get("soft", 0.006), u.get("noise", 0.25),
                        edge=u.get("edge", (0.06, 0.5)))
        if ch.get("studs"):
            print(f"    ear studs: {add_studs(hm, head, hum.eye_y, **ch['studs'])}")
        parts.append(hm)
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--mh", type=Path, required=True, help="makehuman/data of the MakeHuman repository")
    ap.add_argument("--assets", type=Path, required=True, help="unpacked makehuman_system_assets pack")
    ap.add_argument("--drivers", type=Path, required=True, help="folder with male.bgm / female.bgm (smoothed)")
    ap.add_argument("--skins", type=Path, required=True, help="body skins <skin>.png (old layout)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="comma-separated skins; the others are not written")
    ap.add_argument("--no-shared", action="store_true", help="only the characters' own models (faster)")
    ap.add_argument("--portraits", type=Path, help="the menu portrait atlases <atlas>.png (upscaled)")
    ap.add_argument("--landmarks", type=Path, help="docs/driver-portraits.json: the portraits' landmarks")
    a = ap.parse_args()
    a.only = set(a.only.split(",")) if a.only else None
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    lmcfg = json.loads(a.landmarks.read_text(encoding="utf-8-sig")) if a.landmarks else None
    atlas_cache: dict[str, Image.Image] = {}

    def portrait_of(skin: str, ch: dict):
        """(crop, landmarks in it, options) of the character's menu portrait, or None."""
        pc = ch.get("portrait")
        if not pc:
            return None
        if not lmcfg:
            print(f"    {skin}: a portrait is asked for but there are no landmarks (--landmarks); face from MakeHuman alone")
            return None
        pc = pc if isinstance(pc, dict) else {}
        if pc.get("source") == "game":  # the game's own painted face, from the old head
            from fo2 import faceproj
            gender = skin.split("_")[0]
            img, lm = faceproj.render_old_face(a.drivers / f"{gender}.bgm", Image.open(a.skins / f"{skin}.png"),
                                               lmcfg["models"][gender])
            return img, lm, {"alpha": True, **pc}
        if not a.portraits or not a.portraits.is_dir() or skin not in lmcfg["skins"]:
            print(f"    {skin}: no menu picture (--portraits); face from MakeHuman alone")
            return None
        e = lmcfg["skins"][skin]
        if e["atlas"] not in atlas_cache:
            atlas_cache[e["atlas"]] = Image.open(a.portraits / f"{e['atlas']}.png").convert("RGBA")
        im = atlas_cache[e["atlas"]]
        k = im.size[0] / lmcfg["atlases"][e["atlas"]][0]
        names = ("eye_l", "eye_r", "nose", "mouth_l", "mouth_r", "chin", "jaw_l", "jaw_r", "hairline", "temple_l", "temple_r")
        pts = {n: np.asarray(e[n], float) * k for n in names if n in e}
        arr = np.array(list(pts.values()))
        c, r = arr.mean(0), np.ptp(arr, 0).max() * 1.1
        box = [int(max(0, c[0] - r)), int(max(0, c[1] - r)), int(min(im.size[0], c[0] + r)), int(min(im.size[1], c[1] + r))]
        crop = im.crop(box)
        opts = {"alpha": e.get("alpha", True), **pc}
        return crop, {n: v - box[:2] for n, v in pts.items()}, opts
    for sub in ("shared", "char", "tex", "preview"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)

    for gender, g in cfg["genders"].items():
        chars = [s for s in cfg["characters"] if s.startswith(gender + "_")]
        if a.only and not a.only & set(chars):
            continue
        hair_slots = {s: int(s.split("_")[1]) - 1 for s in chars}
        body = load_body(a.drivers / f"{gender}.bgm")
        print(f"{gender}: body {len(body.verts)} vertices / {len(body.tris)} triangles (old head: "
              f"{len(body.head_pos)} / {len(body.head_tris)}, z {body.head_pos[:, 2].min():.3f}.."
              f"{body.head_pos[:, 2].max():.3f}), winding flip {body.flip}")
        shared = Human(a.mh, a.assets, g["targets"])
        shared.place(g["eye_mid"], g["scale"], g.get("chin_y"), g.get("top_max"))
        shared_parts: dict[str, list[Mesh]] = {}
        for skin in chars:
            ch = cfg["characters"][skin]
            wanted = not a.only or skin in a.only
            if a.no_shared and not wanted:
                continue
            print(f"  {skin} ({ch.get('name', '')})")
            bm = body_mesh(body, Image.open(a.skins / f"{skin}.png").convert("RGBA"))
            body_tone, n_skin = body_skin_tone(bm)
            print(f"    body skin colour {body_tone} ({n_skin} samples)")
            if g.get("neck") == "join":  # the throat shows: the face takes the colour of the skin around the neck
                loop = max(open_loops(body.verts[:, :3].astype(np.float64), body.tris), key=len)
                px = _inner_color(np.asarray(bm.image.convert("RGB")).astype(np.float64), bm.uv, body.tris, loop)
                if skin_like(px).sum() >= 3:
                    body_tone = [int(round(c)) for c in np.median(px[skin_like(px)], axis=0)]
                print(f"    skin colour at the neck {body_tone} ({int(skin_like(px).sum())} of {len(px)} points of the edge are skin)")
            if wanted:  # the character's own figure
                hum = Human(a.mh, a.assets, {**g["targets"], **ch.get("targets", {})})
                hum.place(g["eye_mid"], g["scale"], g.get("chin_y"), g.get("top_max"))
                own = [bm] + character_parts(hum, body, g, ch, skin, a.assets, body_tone, body_image=bm.image,
                                             portrait=portrait_of(skin, ch),
                                             debug=a.out / "preview" / f"{skin}_portrait_fit.png")
                atlas, uvs = pack_atlas(own, hair_slots)
            if wanted:
                atlas.save(a.out / "tex" / f"{skin}.png")
                rep = build_model(body, own, uvs, a.out / "char" / f"{skin}.bgm")
                print(f"    char/{skin}.bgm: {rep['vertices']} vertices, {rep['triangles']} triangles")
                am = atlas_meshes(own, uvs, atlas)
                ex, ey, ez = g["eye_mid"]
                preview(am, a.out / "preview" / f"{skin}_char.png", center=(ex, ey - 0.001, ez - 0.07))
                preview(am, a.out / "preview" / f"{skin}_char_face.png", center=(ex, ey - 0.03, ez - 0.03), radius=0.105,
                        views=((0, 0), (-35, 0)))
                preview(am, a.out / "preview" / f"{skin}_char_neck.png", radius=0.13, center=(ex, ey - 0.10, ez - 0.06),
                        views=((0, 0), (0, 50), (180, 40), (-90, 20)))
                preview(am, a.out / "preview" / f"{skin}_char_body.png", radius=0.48, center=(ex, ey - 0.25, ez + 0.07),
                        views=((0, 10), (35, 15), (90, 10), (180, 10)))

            # the same character on the shared figure
            if not a.no_shared:
                shared_parts[skin] = character_parts(shared, body, g, ch, skin, a.assets, body_tone, paint=False,
                                                     body_image=bm.image)
        if a.no_shared:
            continue
        # shared model: head and eyes once, the hair of every character
        first = shared_parts[chars[0]]
        parts = [body_mesh(body, Image.new("RGBA", (8, 8)))] + [m for m in first if not m.slot.startswith("hair:")]
        for skin in chars:
            parts += [m for m in shared_parts[skin] if m.slot.startswith("hair:")]
        _, uvs = pack_atlas(parts, hair_slots)
        rep = build_model(body, parts, uvs, a.out / "shared" / f"{gender}.bgm")
        print(f"  shared/{gender}.bgm: {rep['vertices']} vertices, {rep['triangles']} triangles")
        for skin in chars:
            if a.only and skin not in a.only:
                continue
            tex = Image.open(a.out / "tex" / f"{skin}.png")
            ex, ey, ez = g["eye_mid"]
            preview(atlas_meshes(parts, uvs, tex), a.out / "preview" / f"{skin}_shared.png", center=(ex, ey - 0.001, ez - 0.07))


if __name__ == "__main__":
    main()
