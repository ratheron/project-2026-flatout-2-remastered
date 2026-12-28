"""Smoother driver ragdolls (data/drivers/ragdoll/male.bgm, female.bgm).

The drivers are single skinned surfaces of about 2,000 triangles. Each
vertex colour holds the skinning as bytes [bone a, weight a, bone b, weight b]
(weights sum to 255, a is the larger). The surface is PN-tessellated
(fo2.smooth): original vertices are kept bit for bit; new vertices get
interpolated UVs, normals (linear, as the GPU did per pixel before, so shading
is unchanged) and skin weights (blended over all bones of the source triangle,
the two largest kept and renormalised).

Usage: python -m fo2.drivers --src DIR --out DIR [--level 3]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fo2.bgm import layout, read_bgm, replace_surface, surface_mesh, write_bgm
from fo2.smooth import corner_normals, interpolate, tessellate, unit, weld


def decode_skin(col: np.ndarray, nbones: int) -> np.ndarray:
    """(N,) packed colours -> (N, nbones) weights."""
    by = col.view(np.uint8).reshape(-1, 4).astype(np.int64)
    if not np.all(by[:, 1] + by[:, 3] == 255):
        raise ValueError("vertex colours are not [bone, weight, bone, weight] with weights summing to 255")
    w = np.zeros((len(by), nbones))
    np.add.at(w, (np.arange(len(by)), by[:, 0]), by[:, 1] / 255.0)
    np.add.at(w, (np.arange(len(by)), by[:, 2]), by[:, 3] / 255.0)
    return w


def encode_skin(w: np.ndarray) -> np.ndarray:
    """(N, nbones) weights -> (N,) packed colours (two largest bones, larger first)."""
    order = np.argsort(-w, axis=1, kind="stable")
    a, b = order[:, 0], order[:, 1]
    wa, wb = w[np.arange(len(w)), a], w[np.arange(len(w)), b]
    s = np.maximum(wa + wb, 1e-12)
    qa = np.clip(np.rint(255 * wa / s), 128, 255).astype(np.int64)
    qb = 255 - qa
    b = np.where(qb == 0, a, b)  # unused second bone: repeat the first
    by = np.stack([a, qa, b, qb], 1).astype(np.uint8)
    return by.view("<u4").ravel()


def smooth_driver(src: Path, dst: Path, level: int, max_dev: float) -> None:
    b = read_bgm(src)
    for si in range(len(b.surfaces)):
        verts, tris = surface_mesh(b, si)
        lay = layout(b, si)
        pos = verts[:, :3]
        no = lay["normal"]
        nrm = verts[:, no : no + 3].astype(np.float64)
        pid = weld(pos)
        gn = corner_normals(pos, tris, pid, stored=nrm, max_dev_deg=max_dev)
        tess = tessellate(pos, tris, gn, np.full(len(tris), level), pid)

        out = interpolate(verts.astype(np.float64), tris, tess).astype(np.float32)
        out[:, :3] = tess.pos
        out[:, no : no + 3] = unit(interpolate(nrm, tris, tess))
        if "color" in lay:
            c = lay["color"]
            col = np.ascontiguousarray(verts[:, c]).view("<u4")
            nb = int(col.view(np.uint8).reshape(-1, 4)[:, [0, 2]].max()) + 1
            skin = interpolate(decode_skin(col, nb), tris, tess)
            out[:, c] = encode_skin(skin).view(np.float32)
        orig = tess.corner_vertex >= 0
        out[orig] = verts[tess.corner_vertex[orig]]  # original vertices unchanged
        replace_surface(b, si, out, tess.tris)
        print(f"{src.name} surface {si}: {len(verts)} vertices / {len(tris)} triangles -> "
              f"{len(out)} / {len(tess.tris)}")
    write_bgm(b, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--max-dev", type=float, default=50.0,
                    help="stored normals further than this off the face normal are treated as hard corners")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("male.bgm", "female.bgm"):
        smooth_driver(a.src / name, a.out / name, a.level, a.max_dev)


if __name__ == "__main__":
    main()
