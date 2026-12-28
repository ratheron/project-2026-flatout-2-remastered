"""Round off turned objects in track geometry (tanks, barrels, tyre stacks,
pipes, poles, wheels of props) with fo2.smooth PN tessellation.

Per layout: geometry/track_geom.w32 and lighting/vertexcolors_w2.w32.

Geometry is grouped by coordinate space: the static surfaces and tree
trunks/branches (world space) form one group, every prop model (BMOD used by a
compact mesh) its own. Within a group, triangles are split into connected
objects (welded vertices). An object is only touched if all its triangles use
an opaque material of an object shader (SHADERS) that isn't organic (rocks,
cacti, trees: ORGANIC); anything welded to road, terrain, glass, foliage or
water stays as it is, so drivable surfaces and the seams to them never change.
The level per object comes from how faceted its smooth edges are, and objects
whose facets are irregular (rocks again) are skipped
(fo2.smooth.dihedral_levels). Shape normals come from the geometry with a
crease angle; patch offsets are limited (CLAMP_K, MAX_TURN) so long edges next
to short ones don't bow out.

Static vertex colours are not colours: a dword whose top byte isn't 0xFF is
an index into lighting/vertexcolors_w<weather>.w32 (the baked lighting; the top
byte is kept as found). New vertices get the interpolated lighting appended to
every weather's table and an index to it, with the top byte of their nearest
original vertex.

Usage: python -m fo2.props --src TRACKS_SRC --out OUT [--layouts forest1/a ...] [--dry-run]
writes OUT/<area>/<track>/<layout>/{geometry/track_geom.w32,lighting/vertexcolors_w2.w32}
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np

from fo2 import w32edit
from fo2.smooth import components, corner_normals, dihedral_levels, tessellate, unit, weld
from fo2.w32 import VERTEX_NORMAL, _vertex_layout, read_w32

# opaque object shaders: 0 static objects, 3/4 dynamic props, 36 lit buildings
# (19, tree trunks, left out: thin cones whose 7 sides don't show, and PN domes their tips)
SHADERS = {0, 3, 4, 36}
# organic shapes are faceted on purpose and often have thin flaps (cactus spines,
# rock debris) that PN patches inflate; tested on desert1 and forest1
ORGANIC = re.compile(r"rock|kallio|stone|cliff|cact|(^|_)tree|bush|plant|grass|skeleton")
MIN_REGULARITY = 0.45  # see fo2.smooth.dihedral_levels


def included(mat) -> bool:
    return (mat.shader in SHADERS and mat.alpha == 0 and Path(mat.textures[0]).stem.lower() != "colormap"
            and not ORGANIC.search(mat.name.lower()))


class Group:
    """Triangles of several surfaces in one coordinate space, with a combined vertex numbering."""

    def __init__(self, w: w32edit.W32File, surfaces: list[int]):
        self.surfaces = []
        tri_surf, tris = [], []
        for si in surfaces:
            s = w.surfaces[si]
            if len(s.streams) != 2 or s.poly_mode not in (4, 5):
                continue
            vb = w.streams[s.streams[0][0]]
            if vb.kind != 1 or w.streams[s.streams[1][0]].kind != 2:
                continue
            vb_id, t = w32edit.surface_triangles(w, si)
            if len(t) == 0 or t.max() >= vb.count:
                continue
            self.surfaces.append(si)
            tris.append(t + (vb_id << 32))
            tri_surf.append(np.full(len(t), si))
        if not tris:
            self.tris = np.zeros((0, 3), np.int64)
            return
        allt = np.concatenate(tris)
        self.keys, inv = np.unique(allt.ravel(), return_inverse=True)  # (vb id << 32) | vertex index
        self.tris = inv.reshape(-1, 3)
        self.tri_surf = np.concatenate(tri_surf)
        self.vb_of = self.keys >> 32
        self.vi_of = self.keys & 0xFFFFFFFF
        self.pos = np.empty((len(self.keys), 3), np.float32)
        self.nrm = np.full((len(self.keys), 3), np.nan)
        for vb_id in np.unique(self.vb_of):
            st = w.streams[int(vb_id)]
            f = st.floats()
            m = self.vb_of == vb_id
            self.pos[m] = f[self.vi_of[m], :3]
            if st.flags & VERTEX_NORMAL:
                o = _vertex_layout(st.flags)["normal"]
                self.nrm[m] = f[self.vi_of[m], o : o + 3]


def object_levels(g: Group, ok_surface: np.ndarray, max_level: int, step_deg: float, min_radius: float,
                  crease_deg: float, max_dev: float):
    """(candidate triangle ids, their corner normals, level per candidate triangle)."""
    pid = weld(g.pos)
    comp = components(pid, g.tris)
    ncomp = int(comp.max()) + 1
    bad = np.zeros(ncomp, bool)
    np.logical_or.at(bad, comp, ~ok_surface)
    # object size: bounding sphere radius
    lo = np.full((ncomp, 3), np.inf)
    hi = np.full((ncomp, 3), -np.inf)
    p = g.pos[g.tris].astype(np.float64)
    np.minimum.at(lo, comp, p.min(1))
    np.maximum.at(hi, comp, p.max(1))
    radius = np.linalg.norm(hi - lo, axis=1) / 2
    bad |= radius < min_radius
    cand = np.flatnonzero(~bad[comp])
    if len(cand) == 0:
        return cand, None, None, pid, None
    t = g.tris[cand]
    # shape normals always come from the geometry: prop models often have one
    # smoothing group over hard edges (a bottle's cap and side), which would
    # make PN patches balloon; the stored normals are still used for shading
    gn = corner_normals(g.pos.astype(np.float64), t, pid, None, crease_deg=crease_deg, max_dev_deg=max_dev)
    sub_comp = np.unique(comp[cand], return_inverse=True)[1].ravel()
    lv, regular = dihedral_levels(g.pos.astype(np.float64), t, pid, gn, sub_comp, step_deg=step_deg,
                                  max_level=max_level)
    lv[regular < MIN_REGULARITY] = 1
    return cand, gn, lv[sub_comp], pid, sub_comp


def _blend(table: np.ndarray, dw: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """Lighting of new vertices: corner dwords (K,3), literal or indices into table, blended."""
    lit = np.where(dw >> 24 == 0xFF, dw, table[np.minimum(dw & 0xFFFFFF, max(len(table) - 1, 0))])
    by = lit.view(np.uint8).reshape(len(dw), 3, 4).astype(np.float64)
    col = np.clip(np.rint((by * bary[:, :, None]).sum(1)), 0, 255).astype(np.uint8)
    return col.view("<u4").ravel()


CLAMP_K = 0.2  # control point offset <= CLAMP_K x shortest edge at the vertex
MAX_TURN = 80.0  # edges turning more than this between their ends stay straight


def smooth_layout(src: Path, dst: Path | None, max_level: int = 3, step_deg: float = 12.0,
                  min_radius: float = 0.1, crease_deg: float = 65.0, max_dev: float = 45.0) -> dict:
    t0 = time.time()
    geom = src / "geometry/track_geom.w32"
    sem = read_w32(geom)
    w = w32edit.read(geom)
    # one lighting table per weather (stunt layouts have w1..w6, races only w2);
    # they share the indices, so every table gets the same new entries
    vcs = {p.name: np.fromfile(p, "<u4") for p in sorted((src / "lighting").glob("vertexcolors_w*.w32"))}
    if len({len(v) for v in vcs.values()}) > 1:
        raise ValueError(f"{src}: lighting tables differ in length")
    n0 = len(next(iter(vcs.values()))) if vcs else 0
    new_colours: dict[str, list[np.ndarray]] = {k: [] for k in vcs}
    n_colours = n0

    world = sorted(set(sem.static_surfaces) | {si for t in sem.trees for si in t.surfaces})
    groups = [world]
    seen = set(world)
    for m in sorted({m for p in sem.props for m in p.models}):
        ss = [si for si in sem.models[m].surfaces if si not in seen]
        seen.update(ss)
        if ss:
            groups.append(ss)

    packer = w32edit.StreamPacker(w)
    stats = {"tris_before": 0, "tris_after": 0, "surfaces": 0, "objects": 0}
    changed_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for gs in groups:
        g = Group(w, gs)
        if len(g.tris) == 0:
            continue
        ok_surf = np.zeros(len(w.surfaces), bool)
        for si in g.surfaces:
            ok_surf[si] = included(sem.materials[w.surfaces[si].material])
        ok = ok_surf[g.tri_surf]
        if not ok.any():
            continue
        cand, gn, level, pid, cand_comp = object_levels(g, ok, max_level, step_deg, min_radius, crease_deg, max_dev)
        if len(cand) == 0 or level.max() <= 1:
            continue
        # keep every surface's buffers within limits: step objects down until they fit
        while True:
            sel = level > 1
            t = g.tris[cand[sel]]
            tess = tessellate(g.pos, t, gn[sel], level[sel], pid, CLAMP_K, MAX_TURN)
            surf_of_new = g.tri_surf[cand[sel]][tess.tri_src]
            too_big = []
            for si in np.unique(surf_of_new):
                n_old = int((g.tri_surf == si).sum() - (g.tri_surf[cand[sel]] == si).sum())
                nt = int((surf_of_new == si).sum()) + n_old
                nv = len(np.unique(tess.tris[surf_of_new == si])) + 3 * n_old
                if nv > w32edit.StreamPacker.MAX_VERTS or 3 * nt > w32edit.StreamPacker.MAX_INDICES:
                    too_big.append(si)
            if not too_big:
                break
            # lower whole objects (a level must be the same on every surface of an object)
            hit = np.isin(cand_comp, np.unique(cand_comp[np.isin(g.tri_surf[cand], too_big)]))
            level[hit] = np.maximum(level[hit] - 1, 1)
            if level.max() <= 1:
                break
        sel = level > 1
        if not sel.any():
            continue
        tsel = cand[sel]
        stats["objects"] += len(np.unique(cand_comp[sel]))
        tessellated = np.zeros(len(g.tris), bool)
        tessellated[tsel] = True
        # unified vertex ids: original combined ids, then new tessellation vertices
        N = len(g.keys)
        uid = np.where(tess.corner_vertex >= 0, tess.corner_vertex, N + np.arange(len(tess.pos)))
        new_tris_u = uid[tess.tris]
        new_surf = g.tri_surf[tsel][tess.tri_src]
        tess_tri_vertices = g.tris[tsel]  # corners of each source triangle (combined ids)
        for si in np.unique(new_surf):
            s = w.surfaces[si]
            vb_id = s.streams[0][0]
            vb = w.streams[vb_id]
            lay = _vertex_layout(vb.flags)
            f = vb.floats()
            keep = (g.tri_surf == si) & ~tessellated
            tri_u = np.concatenate([g.tris[keep], new_tris_u[new_surf == si]])
            used, local = np.unique(tri_u, return_inverse=True)
            local = local.reshape(-1, 3)
            out = np.empty((len(used), vb.stride // 4), np.float32)
            is_old = used < N
            out[is_old] = f[g.vi_of[used[is_old]]]
            k = used[~is_old] - N  # tessellation vertex ids
            if len(k):
                src_corners = g.vi_of[tess_tri_vertices[tess.src_tri[k]]]  # (K,3) vertex indices in this VB
                bary = tess.bary[k]
                rows = f[src_corners].astype(np.float64)  # (K,3,F)
                interp = (rows * bary[:, :, None]).sum(1).astype(np.float32)
                interp[:, :3] = tess.pos[k]
                if "normal" in lay:
                    o = lay["normal"]
                    interp[:, o : o + 3] = unit((rows[:, :, o : o + 3] * bary[:, :, None]).sum(1))
                if "color" in lay:
                    c = lay["color"]
                    dw = np.ascontiguousarray(f[src_corners, c]).view("<u4")  # (K,3)
                    top = dw >> 24
                    if (top != 0xFF).any() and not vcs:
                        raise ValueError(f"{src}: indexed vertex colours but no lighting table")
                    dom = top[np.arange(len(k)), np.argmax(bary, 1)]
                    idx = n_colours + np.arange(len(k), dtype=np.uint64)
                    if idx.max() >= 1 << 24:
                        raise ValueError("vertex colour table full")
                    for name, table in vcs.items():
                        new_colours[name].append(_blend(table, dw, bary))
                    literal = _blend(next(iter(vcs.values())) if vcs else np.zeros(1, np.uint32), dw, bary)
                    new_dw = np.where(dom == 0xFF, literal, (dom.astype(np.uint64) << 24 | idx).astype(np.uint32))
                    n_colours += len(k)
                    interp[:, c] = new_dw.view(np.float32)
                out[~is_old] = interp
            stats["tris_before"] += int((g.tri_surf == si).sum())
            stats["tris_after"] += len(local)
            stats["surfaces"] += 1
            packer.add(int(si), vb.flags, vb.stride, out, local)
            changed_bounds[int(si)] = (out[:, :3].min(0), out[:, :3].max(0))
    packer.close()
    for b in w.batches:
        if b.surface in changed_bounds:
            lo, hi = changed_bounds[b.surface]
            lo = np.minimum(lo, b.centre - b.half)
            hi = np.maximum(hi, b.centre + b.half)
            b.centre, b.half = (lo + hi) / 2, (hi - lo) / 2
    stats["colours_added"] = n_colours - n0
    stats["seconds"] = round(time.time() - t0, 1)
    if dst is not None and stats["surfaces"]:
        (dst / "geometry").mkdir(parents=True, exist_ok=True)
        w32edit.write(w, dst / "geometry/track_geom.w32")
        if n_colours > n0:
            (dst / "lighting").mkdir(parents=True, exist_ok=True)
            for name, table in vcs.items():
                np.concatenate([table] + new_colours[name]).astype("<u4").tofile(dst / "lighting" / name)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="folder with <area>/<track>/<layout>/geometry")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--layouts", nargs="*", help="e.g. forest1/a (default: all)")
    ap.add_argument("--max-level", type=int, default=3)
    ap.add_argument("--step", type=float, default=12.0)
    ap.add_argument("--min-radius", type=float, default=0.1)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dirs = sorted(p.parent.parent for p in a.src.glob("*/*/*/geometry/track_geom.w32"))
    if a.layouts:
        dirs = [d for d in dirs if f"{d.parent.name}/{d.name}" in a.layouts]
    for d in dirs:
        rel = d.relative_to(a.src)
        st = smooth_layout(d, None if a.dry_run else a.out / rel, a.max_level, a.step, a.min_radius)
        print(rel, st, flush=True)


if __name__ == "__main__":
    main()
