"""MakeHuman data without MakeHuman: base mesh, morph targets, fitted assets.

Reads the files of the MakeHuman repository (makehuman/data: 3dobjs/base.obj and
targets/**.target) and of its "system assets" pack (hair, eyes, eyebrows,
skins). All of these are CC0 (LICENSE.md, section C, of the repository; header
of each asset file); MakeHuman's code is not used.

Units and axes are MakeHuman's: decimetres, y up, z towards the face, +x the
figure's left (right-handed).

  base = load_obj(root / "3dobjs/base.obj")
  v = apply_targets(base.v, root / "targets", {"macrodetails/african-male-young": 1.0, ...})
  hair = fit_asset(assets / "hair/afro01/afro01.mhclo", v)     # Asset: obj + fitted vertices
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Obj:
    v: np.ndarray  # (N, 3)
    vt: np.ndarray  # (M, 2), v up (OpenGL)
    faces: list[np.ndarray]  # per face (k, 2) int: vertex index, uv index (-1 = none)
    group: list[str]  # per face

    def group_faces(self, name: str) -> list[int]:
        return [i for i, g in enumerate(self.group) if g == name]

    def corners(self, faces: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Triangulate: (vertex ids (K,), uv ids (K,), triangles (T, 3) into them).

        One output vertex per distinct (vertex, uv) pair, so UV seams are split."""
        key: dict[tuple[int, int], int] = {}
        tris = []
        for fi in range(len(self.faces)) if faces is None else faces:
            f = self.faces[fi]
            ids = [key.setdefault((int(a), int(b)), len(key)) for a, b in f]
            for k in range(1, len(ids) - 1):
                tris.append((ids[0], ids[k], ids[k + 1]))
        pairs = np.array(list(key.keys()), np.int64).reshape(-1, 2)
        return pairs[:, 0], pairs[:, 1], np.array(tris, np.int64).reshape(-1, 3)


def load_obj(path: str | Path) -> Obj:
    v, vt, faces, group = [], [], [], []
    cur = ""
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("g "):
            cur = line.split()[1] if len(line.split()) > 1 else ""
        elif line.startswith("f "):
            f = []
            for c in line.split()[1:]:
                p = c.split("/")
                f.append((int(p[0]) - 1, int(p[1]) - 1 if len(p) > 1 and p[1] else -1))
            faces.append(np.array(f, np.int64))
            group.append(cur)
    return Obj(np.array(v, np.float64), np.array(vt, np.float64).reshape(-1, 2), faces, group)


def load_target(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    idx, d = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        p = line.split()
        if len(p) == 4 and not line.startswith("#"):
            idx.append(int(p[0]))
            d.append([float(x) for x in p[1:]])
    return np.array(idx, np.int64), np.array(d, np.float64).reshape(-1, 3)


def apply_targets(v: np.ndarray, root: str | Path, weights: dict[str, float]) -> np.ndarray:
    """v + sum of weight * target; names are paths below root without '.target'."""
    out = v.copy()
    for name, w in weights.items():
        if w == 0:
            continue
        idx, d = load_target(Path(root) / f"{name}.target")
        out[idx] += w * d
    return out


@dataclass
class Asset:
    name: str
    obj: Obj
    v: np.ndarray  # fitted vertices (same order as obj.v)
    info: dict = field(default_factory=dict)


def fit_asset(mhclo: str | Path, base_v: np.ndarray) -> Asset:
    """Fit a .mhclo asset (hair, eyes, eyebrows, ...) to the morphed base mesh.

    Each asset vertex hangs on three base vertices: weights plus an offset that
    is scaled by the size of the figure (x/y/z_scale: distance of two reference
    vertices divided by the distance the asset was made for)."""
    mhclo = Path(mhclo)
    info: dict = {}
    refs, wts, offs = [], [], []
    in_verts = False
    for raw in open(mhclo, encoding="utf-8", errors="replace"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        try:
            nums = [float(x) for x in p]
        except ValueError:
            nums = None  # a key line; they may also follow "verts"
        if nums is not None:
            if in_verts:
                if len(nums) == 1:
                    refs.append([int(nums[0])] * 3)
                    wts.append([1.0, 0.0, 0.0])
                    offs.append([0.0, 0.0, 0.0])
                elif len(nums) == 9:
                    refs.append([int(x) for x in nums[:3]])
                    wts.append(nums[3:6])
                    offs.append(nums[6:9])
                else:
                    raise ValueError(f"{mhclo}: vertex line with {len(nums)} numbers")
            continue
        if p[0] == "verts":
            in_verts = True
        elif p[0] in ("delete_verts", "weights"):
            in_verts = False  # numbers of another section
        elif p[0] in ("x_scale", "y_scale", "z_scale"):
            info[p[0]] = (int(p[1]), int(p[2]), float(p[3]))
        elif p[0] in ("obj_file", "material", "name", "basemesh"):
            info[p[0]] = p[1]
    refs_a, wts_a, offs_a = np.array(refs), np.array(wts), np.array(offs)
    scale = np.ones(3)
    for ax, key in enumerate(("x_scale", "y_scale", "z_scale")):
        if key in info:
            a, b, den = info[key]
            scale[ax] = abs(base_v[a, ax] - base_v[b, ax]) / den
    v = (base_v[refs_a] * wts_a[:, :, None]).sum(1) + offs_a * scale
    obj = load_obj(mhclo.parent / info["obj_file"])
    if len(obj.v) != len(v):
        raise ValueError(f"{mhclo}: {len(v)} fitted vertices, obj has {len(obj.v)}")
    return Asset(info.get("name", mhclo.stem), obj, v, info)


def material_texture(mhmat: str | Path) -> Path | None:
    for line in open(mhmat, encoding="utf-8", errors="replace"):
        p = line.split()
        if len(p) >= 2 and p[0] == "diffuseTexture":
            return Path(mhmat).parent / p[1]
    return None
