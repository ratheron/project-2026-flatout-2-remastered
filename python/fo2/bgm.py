"""FlatOut 2 model files (.bgm, version 0x20000): read, edit surfaces, write.

Layout from gaycoderprincess/FlatOutW32BGMTool (w32parser.h / w32writer.h,
MPL-2.0): u32 version, u32 material count + MATC records, u32 stream count +
streams, u32 surface count + surfaces, then models (BMOD), meshes (MESH) and
objects (OBJC). Only streams and surfaces are parsed; the material block and
everything after the surfaces are kept as raw bytes, so a file without edits
is written back byte for byte.

Edits never renumber streams: a replaced surface gets a new vertex and index
buffer appended to the stream list (offset 0, triangle list) and its old data
stays in place, unused.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fo2.w32 import Material, Surface, VertexBuffer, _Reader, _vertex_layout


@dataclass
class Bgm:
    version: int
    materials: list[Material]
    material_block: bytes  # count + records, verbatim
    streams: list  # VertexBuffer | np.ndarray (u16 indices), in file order
    surfaces: list[Surface]
    tail: bytes  # models, meshes, objects, verbatim
    model_names: list[str] = field(default_factory=list)
    model_surfaces: list[list[int]] = field(default_factory=list)


def read_bgm(path: str | Path) -> Bgm:
    data = Path(path).read_bytes()
    r = _Reader(data)
    version = r.u32()
    if version != 0x20000:
        raise ValueError(f"{path}: version {version:#x}, only FlatOut 2 models (0x20000) supported")
    start = r.p
    materials = []
    for _ in range(r.u32()):
        if r.u32() != 0x4354414D:
            raise ValueError("material tag MATC expected")
        name = r.cstr()
        alpha, _v92, _ntex, shader = r.i32(), r.i32(), r.i32(), r.i32()
        r.skip(4 + 4 + 12 + 12 + 4 * 16 + 4)
        materials.append(Material(name, alpha, shader, [r.cstr() for _ in range(3)]))
    material_block = data[start : r.p]

    streams: list = []
    for sid in range(r.u32()):
        kind = r.i32()
        if r.u32() != 0:
            raise ValueError(f"stream {sid}: unexpected extra format")
        if kind == 1:
            count, stride, flags = r.u32(), r.u32(), r.u32()
            streams.append(VertexBuffer(count, stride, flags, r.bytes(count * stride)))
        elif kind == 2:
            count = r.u32()
            streams.append(np.frombuffer(r.bytes(2 * count), dtype="<u2").copy())
        else:
            raise ValueError(f"stream {sid}: unsupported type {kind}")

    surfaces = []
    for _ in range(r.u32()):
        f = [r.i32() for _ in range(8)]
        surfaces.append(Surface(*f[:7], streams=[(r.u32(), r.u32()) for _ in range(f[7])]))
    tail = data[r.p :]

    # model names and surface ids (read only, for reports)
    names, surf = [], []
    t = _Reader(tail)
    for _ in range(t.u32()):
        if t.u32() != 0x444F4D42:
            raise ValueError("model tag BMOD expected")
        t.i32()
        names.append(t.cstr())
        t.skip(28)
        surf.append([t.i32() for _ in range(t.u32())])
    return Bgm(version, materials, material_block, streams, surfaces, tail, names, surf)


def write_bgm(b: Bgm, path: str | Path) -> None:
    out = bytearray(struct.pack("<I", b.version))
    out += b.material_block
    out += struct.pack("<I", len(b.streams))
    for s in b.streams:
        if isinstance(s, VertexBuffer):
            out += struct.pack("<iIIII", 1, 0, s.count, s.stride, s.flags) + s.data
        else:
            out += struct.pack("<iII", 2, 0, len(s)) + s.astype("<u2").tobytes()
    out += struct.pack("<I", len(b.surfaces))
    for s in b.surfaces:
        out += struct.pack("<8i", s.is_vegetation, s.material, s.vertex_count, s.flags, s.poly_count,
                           s.poly_mode, s.indices_used, len(s.streams))
        for sid, off in s.streams:
            out += struct.pack("<II", sid, off)
    out += b.tail
    Path(path).write_bytes(bytes(out))


def surface_mesh(b: Bgm, si: int) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (N, stride/4) float32 used by the surface, triangles (T,3) into them)."""
    s = b.surfaces[si]
    (vb_id, vb_off), (ib_id, ib_off) = s.streams
    vb, ib = b.streams[vb_id], b.streams[ib_id]
    floats = np.frombuffer(vb.data, dtype="<f4").reshape(vb.count, vb.stride // 4)
    first = ib_off // 2
    if s.poly_mode == 5:
        idx = ib[first : first + s.poly_count + 2].astype(np.int64)
        tris = np.stack([idx[:-2], idx[1:-1], idx[2:]], axis=1)
        odd = np.arange(len(tris)) % 2 == 1
        tris[odd] = tris[odd][:, [1, 0, 2]]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    elif s.poly_mode == 4:
        tris = ib[first : first + s.indices_used].astype(np.int64).reshape(-1, 3)
    else:
        raise ValueError(f"surface {si}: poly mode {s.poly_mode} not supported")
    used = np.unique(tris)
    remap = np.full(vb.count, -1, np.int64)
    remap[used] = np.arange(len(used))
    return floats[used].copy(), remap[tris]


def replace_surface(b: Bgm, si: int, verts: np.ndarray, tris: np.ndarray) -> None:
    """Give surface si new geometry (same vertex format) as a fresh triangle list."""
    s = b.surfaces[si]
    old = b.streams[s.streams[0][0]]
    if len(verts) > 65535:
        raise ValueError("too many vertices for 16-bit indices")
    vb = VertexBuffer(len(verts), old.stride, old.flags, np.ascontiguousarray(verts, "<f4").tobytes())
    b.streams.append(vb)
    b.streams.append(np.ascontiguousarray(tris.ravel(), "<u2"))
    s.streams = [(len(b.streams) - 2, 0), (len(b.streams) - 1, 0)]
    s.vertex_count, s.poly_count, s.indices_used, s.poly_mode = len(verts), len(tris), tris.size, 4


def layout(b: Bgm, si: int) -> dict[str, int]:
    return _vertex_layout(b.streams[b.surfaces[si].streams[0][0]].flags)
