"""Sanity checks for fo2.props output against the original layouts.

Usage: python -m fo2.check_props --orig TRACKS_SRC --new PROPS_OUT

Per layout: both files parse; streams and surfaces of the original are kept
(surfaces not edited are identical, original streams byte for byte); every
surface's indices lie inside its vertex range; every indexed vertex colour
points inside every lighting table; the appended lighting starts with the
original table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fo2 import w32edit
from fo2.w32 import _vertex_layout, read_w32


def check(orig: Path, new: Path) -> list[str]:
    errs = []
    a = w32edit.read(orig / "geometry/track_geom.w32")
    b = w32edit.read(new / "geometry/track_geom.w32")
    read_w32(new / "geometry/track_geom.w32")  # the semantic reader must still get through the tail
    if len(b.surfaces) != len(a.surfaces) or len(b.batches) != len(a.batches):
        errs.append("surface or batch count changed")
    end = 4 + 36 * len(a.batches)  # batch records: 3 ids + box; only the boxes may change
    ids_a = [bytes(a.tail[x.offset : x.offset + 12]) for x in a.batches]
    ids_b = [bytes(b.tail[x.offset : x.offset + 12]) for x in b.batches]
    if a.head != b.head or bytes(a.tail[end:]) != bytes(b.tail[end:]) or ids_a != ids_b:
        errs.append("header, batch ids or tail changed")
    for i, s in enumerate(a.streams):
        t = b.streams[i]
        if (s.kind, s.count, s.stride, s.flags, s.data) != (t.kind, t.count, t.stride, t.flags, t.data):
            errs.append(f"original stream {i} changed")
    tables = {p.name: np.fromfile(p, "<u4") for p in sorted((new / "lighting").glob("vertexcolors_w*.w32"))}
    for p in sorted((orig / "lighting").glob("vertexcolors_w*.w32")):
        o = np.fromfile(p, "<u4")
        n = tables.get(p.name, o)
        if not np.array_equal(n[: len(o)], o):
            errs.append(f"{p.name}: original entries changed")
        tables.setdefault(p.name, o)
    n_table = min((len(t) for t in tables.values()), default=0)
    edited = 0
    for si, (s, t) in enumerate(zip(a.surfaces, b.surfaces)):
        if s != t:
            edited += 1
            if t.poly_mode != 4 or t.indices_used != 3 * t.poly_count:
                errs.append(f"surface {si}: bad counts")
        if len(t.streams) != 2 or t.poly_mode not in (4, 5):
            continue
        vb = b.streams[t.streams[0][0]]
        if vb.kind != 1:
            continue
        _, tri = w32edit.surface_triangles(b, si)
        first = t.streams[0][1] // vb.stride
        if len(tri) and (tri.min() < first or tri.max() >= first + t.vertex_count or tri.max() >= vb.count):
            errs.append(f"surface {si}: indices outside its vertices")
        lay = _vertex_layout(vb.flags)
        if s != t and "color" in lay:
            dw = np.ascontiguousarray(vb.floats()[np.unique(tri), lay["color"]]).view("<u4")
            idx = dw[(dw >> 24) != 0xFF] & 0xFFFFFF
            if len(idx) and idx.max() >= n_table:
                errs.append(f"surface {si}: colour index {idx.max()} >= table {n_table}")
    errs.append(f"ok: {edited} surfaces edited") if not errs else None
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    a = ap.parse_args()
    bad = 0
    for g in sorted(a.new.glob("*/*/*/geometry/track_geom.w32")):
        lay = g.parent.parent
        rel = lay.relative_to(a.new)
        res = check(a.orig / rel, lay)
        bad += not res[-1].startswith("ok")
        print(rel, "; ".join(res[:5]))
    print("layouts with problems:", bad)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
