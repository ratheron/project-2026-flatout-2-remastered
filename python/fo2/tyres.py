"""Round off the shared tyre models (data/cars/shared/tire_*.bgm).

The tyres and rims are surfaces of revolution about the model x axis with only
16 segments, which shows as a polygonal silhouette at 4K. Each tyre and rim
surface is subdivided (every triangle into four, `--levels` times). A midpoint
of an edge that runs around the axis (both ends at about the same radius, less
than 45 degrees apart) is put back on the circle and its normal is rotated with
it; other edges get the plain average. Sidewalls stay flat and spokes keep
their shape, but the silhouette goes from 16 to 16 * 2**levels sides.
Shadow surfaces (shader 13) are left alone.

Usage: python -m fo2.tyres --src DIR_WITH_BGMS --out DIR [--levels 2]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fo2.bgm import layout, read_bgm, replace_surface, surface_mesh, write_bgm

SHADOW_SHADER = 13


def _cyl(p: np.ndarray):
    """(x, radius, angle) about the x axis."""
    return p[..., 0], np.hypot(p[..., 1], p[..., 2]), np.arctan2(p[..., 2], p[..., 1])


def _to_local(n: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Normal components (axial, radial, tangential) at angle ang."""
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([n[..., 0], n[..., 1] * c + n[..., 2] * s, -n[..., 1] * s + n[..., 2] * c], -1)


def _from_local(l: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([l[..., 0], l[..., 1] * c - l[..., 2] * s, l[..., 1] * s + l[..., 2] * c], -1)


def subdivide(verts: np.ndarray, tris: np.ndarray, lay: dict[str, int], rmax: float):
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(edges, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    a, b = verts[uniq[:, 0]], verts[uniq[:, 1]]
    mid = (a + b) / 2

    pa, pb = a[:, 0:3], b[:, 0:3]
    xa, ra, ta = _cyl(pa)
    xb, rb, tb = _cyl(pb)
    dt = np.angle(np.exp(1j * (tb - ta)))  # wrapped angle difference
    ring = (np.abs(ra - rb) < 0.02 * rmax) & (np.minimum(ra, rb) > 0.02 * rmax) & (np.abs(dt) < np.radians(45))
    tm = ta + dt / 2
    rm = (ra + rb) / 2
    mid[ring, 0] = (xa[ring] + xb[ring]) / 2
    mid[ring, 1] = rm[ring] * np.cos(tm[ring])
    mid[ring, 2] = rm[ring] * np.sin(tm[ring])
    if "normal" in lay:
        o = lay["normal"]
        na, nb = a[:, o : o + 3], b[:, o : o + 3]
        n = (na + nb) / 2
        loc = (_to_local(na, ta) + _to_local(nb, tb)) / 2
        n[ring] = _from_local(loc[ring], tm[ring])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        mid[:, o : o + 3] = n

    base = len(verts)
    m = base + inv.reshape(3, -1).T  # midpoints of edges (0,1), (1,2), (2,0) per triangle
    t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
    m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
    new = np.concatenate([
        np.stack([t0, m01, m20], 1),
        np.stack([m01, t1, m12], 1),
        np.stack([m20, m12, t2], 1),
        np.stack([m01, m12, m20], 1),
    ])
    return np.concatenate([verts, mid.astype(verts.dtype)]), new


def round_tyres(src: Path, dst: Path, levels: int) -> None:
    b = read_bgm(src)
    report = []
    for si, s in enumerate(b.surfaces):
        mat = b.materials[s.material]
        if mat.shader == SHADOW_SHADER:
            continue
        verts, tris = surface_mesh(b, si)
        lay = layout(b, si)
        rmax = float(np.hypot(verts[:, 1], verts[:, 2]).max())
        n0 = len(tris)
        for _ in range(levels):
            verts, tris = subdivide(verts, tris, lay, rmax)
        replace_surface(b, si, verts, tris)
        report.append(f"{mat.name} {n0}->{len(tris)}")
    write_bgm(b, dst)
    print(f"{src.name}: " + ", ".join(report))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in sorted(a.src.glob("tire_*.bgm")):
        round_tyres(f, a.out / f.name, a.levels)


if __name__ == "__main__":
    main()
