"""Reader for FlatOut 2 track geometry (track_geom.w32, version 0x20001).

Layout from gaycoderprincess/FlatOutW32BGMTool (w32parser.h, MPL-2.0); only the
parts needed to get triangles, UVs and materials are read. Static batch surfaces
are stored in world coordinates (engine space: D3D left-handed, y up).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VERTEX_POSITION = 0x2
VERTEX_NORMAL = 0x10
VERTEX_COLOR = 0x40
VERTEX_UV = 0x100
VERTEX_UV2 = 0x200


@dataclass
class Material:
    name: str
    alpha: int
    shader: int
    textures: list[str]


@dataclass
class VertexBuffer:
    count: int
    stride: int
    flags: int
    data: bytes


@dataclass
class Surface:
    is_vegetation: int
    material: int
    vertex_count: int
    flags: int
    poly_count: int
    poly_mode: int
    indices_used: int
    streams: list[tuple[int, int]]  # (stream id, byte offset)


@dataclass
class TreeMesh:
    is_bush: int
    matrix: np.ndarray  # 4x4, D3D row-vector convention
    scale: tuple[float, float, float]
    surfaces: list[int]  # trunk, branch, leaf (valid ids only)


@dataclass
class Model:
    name: str
    surfaces: list[int]


@dataclass
class Prop:
    """A placed prop ("compact mesh"): LOD models + world matrix."""

    name: str
    kind: str
    flags: int
    matrix: np.ndarray  # 4x4, D3D row-vector convention: world = [p 1] @ matrix
    models: list[int]


@dataclass
class W32:
    version: int
    materials: list[Material] = field(default_factory=list)
    vertex_buffers: dict[int, VertexBuffer] = field(default_factory=dict)
    index_buffers: dict[int, np.ndarray] = field(default_factory=dict)
    surfaces: list[Surface] = field(default_factory=list)
    static_surfaces: list[int] = field(default_factory=list)
    trees: list[TreeMesh] = field(default_factory=list)
    models: list[Model] = field(default_factory=list)
    props: list[Prop] = field(default_factory=list)


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.d, self.p)[0]
        self.p += 4
        return v

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.d, self.p)[0]
        self.p += 4
        return v

    def skip(self, n: int) -> None:
        self.p += n

    def bytes(self, n: int) -> bytes:
        b = self.d[self.p : self.p + n]
        self.p += n
        return b

    def cstr(self) -> str:
        end = self.d.index(b"\0", self.p)
        s = self.d[self.p : end].decode("latin-1")
        self.p = end + 1
        return s


def read_w32(path: str | Path) -> W32:
    r = _Reader(Path(path).read_bytes())
    w = W32(version=r.u32())
    if w.version != 0x20001:
        raise ValueError(f"{path}: version {w.version:#x}, only FlatOut 2 tracks (0x20001) supported")
    n = r.u32()  # "nSomeMapValue": 1 on race tracks, 0 on derby arenas; followed by n-1 ints
    r.skip(4 * max(n - 1, 0))

    for _ in range(r.u32()):
        if r.u32() != 0x4354414D:  # "MATC"
            raise ValueError("material tag MATC expected")
        name = r.cstr()
        alpha, _v92, _ntex, shader = r.i32(), r.i32(), r.i32(), r.i32()
        r.skip(4 + 4 + 12 + 12 + 4 * 16 + 4)  # colormap, v74, v108, v109, v98..v101, v102
        textures = [r.cstr() for _ in range(3)]
        w.materials.append(Material(name, alpha, shader, textures))

    for sid in range(r.u32()):
        kind = r.i32()
        if kind == 1:
            r.u32()  # extra format, 0 in FO2
            count, stride, flags = r.u32(), r.u32(), r.u32()
            w.vertex_buffers[sid] = VertexBuffer(count, stride, flags, r.bytes(count * stride))
        elif kind == 2:
            r.u32()
            count = r.u32()
            w.index_buffers[sid] = np.frombuffer(r.bytes(2 * count), dtype="<u2")
        elif kind == 3:  # vegetation vertices, no flags
            r.u32()
            count, stride = r.u32(), r.u32()
            r.skip(count * stride)
        else:
            raise ValueError(f"stream {sid}: unsupported type {kind}")

    for _ in range(r.u32()):
        f = [r.i32() for _ in range(8)]
        streams = [(r.u32(), r.u32()) for _ in range(f[7])]
        w.surfaces.append(Surface(*f[:7], streams=streams))

    for _ in range(r.u32()):
        _id1, bvh1, _bvh2 = r.u32(), r.u32(), r.u32()
        r.skip(24)  # centre, radius
        w.static_surfaces.append(bvh1)

    # --- everything after the static batches (order from ParseW32) ---
    r.skip(4 * r.u32())  # tree colours (present for 0x20001)
    r.skip(28 * r.u32())  # tree LODs: pos[3], scale[2], values[2]
    for _ in range(r.u32()):  # tree meshes, 116 bytes each
        is_bush, _unused, _b1, _b2 = r.i32(), r.i32(), r.i32(), r.i32()
        m = np.frombuffer(r.bytes(64), "<f4").reshape(4, 4).astype(np.float64)
        sc = struct.unpack("<3f", r.bytes(12))
        ids = [r.i32() for _ in range(3)]
        r.skip(12)  # colour id, lod id, material id
        w.trees.append(TreeMesh(is_bush, m, sc, [i for i in ids if 0 <= i < len(w.surfaces)]))
    r.skip(64)  # collision offset matrix
    for _ in range(r.u32()):  # models
        if r.u32() != 0x444F4D42:  # "BMOD"
            raise ValueError("model tag BMOD expected")
        r.i32()
        name = r.cstr()
        r.skip(12 + 12 + 4)  # centre, radius, radius
        w.models.append(Model(name, [r.i32() for _ in range(r.u32())]))
    for _ in range(r.u32()):  # objects (dummies with a matrix, no geometry)
        if r.u32() != 0x434A424F:  # "OBJC"
            raise ValueError("object tag OBJC expected")
        r.cstr(), r.cstr()
        r.skip(4 + 64)
    collidable = []
    for _ in range(r.u32()):
        ids = [r.u32() for _ in range(r.u32())]
        r.skip(24)
        collidable.append(ids)
    assoc = []
    for _ in range(r.u32()):
        r.cstr()
        assoc.append((r.i32(), r.i32()))
    r.u32()  # compact mesh group count
    for _ in range(r.u32()):
        if r.u32() != 0x4853454D:  # "MESH"
            raise ValueError("compact mesh tag MESH expected")
        name, kind = r.cstr(), r.cstr()
        flags, _group = r.u32(), r.i32()
        m = np.frombuffer(r.bytes(64), "<f4").reshape(4, 4).astype(np.float64)
        _unk, damage = r.u32(), r.u32()
        models = collidable[assoc[damage][0]] if damage < len(assoc) and assoc[damage][0] < len(collidable) else []
        w.props.append(Prop(name, kind, flags, m, list(models)))
    return w


def _vertex_layout(flags: int) -> dict[str, int]:
    """Float offsets of attributes inside one vertex (order: pos, normal, colour, uv0, uv1)."""
    off = {"pos": 0}
    o = 3
    if flags & VERTEX_NORMAL:
        off["normal"] = o
        o += 3
    if flags & VERTEX_COLOR:
        off["color"] = o
        o += 1
    if flags & (VERTEX_UV | VERTEX_UV2):
        off["uv0"] = o
        o += 2
    if flags & VERTEX_UV2:
        off["uv1"] = o
        o += 2
    return off


def detail_texture(m: Material) -> tuple[str, int]:
    """(texture name, UV channel) of the material's tiled surface texture.

    Terrain/road materials list "Colormap.tga" first: that slot is bound to the
    layout's lightmap (lighting/lightmap1_w2.dds) on UV0; the tiled detail
    texture is the second name, on UV1.
    """
    if Path(m.textures[0]).stem.lower() == "colormap" and m.textures[1]:
        return m.textures[1], 1
    return m.textures[0], 0


def surface_triangles(w: W32, si: int, uv_channel: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
    """World positions (T,3,3) and UVs (T,3,2) of one surface for the given UV channel, or None."""
    s = w.surfaces[si]
    if len(s.streams) != 2:
        return None
    (vb_id, vb_off), (ib_id, ib_off) = s.streams
    vb = w.vertex_buffers.get(vb_id)
    ib = w.index_buffers.get(ib_id)
    if vb is None or ib is None:
        return None
    lay = _vertex_layout(vb.flags)
    key = f"uv{uv_channel}"
    if key not in lay:
        key = "uv0"
    if key not in lay:
        return None
    floats = np.frombuffer(vb.data, dtype="<f4").reshape(vb.count, vb.stride // 4)
    pos = floats[:, 0:3]
    uv = floats[:, lay[key] : lay[key] + 2]

    first = ib_off // 2
    if s.poly_mode == 5:  # strip
        idx = ib[first : first + s.poly_count + 2].astype(np.int64)
        tris = np.stack([idx[:-2], idx[1:-1], idx[2:]], axis=1)
        odd = np.arange(len(tris)) % 2 == 1
        tris[odd] = tris[odd][:, [1, 0, 2]]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    elif s.poly_mode == 0:  # quads, no index buffer use (per the tool; unverified)
        base = vb_off // vb.stride
        q = base + np.arange(s.poly_count * 4).reshape(-1, 4)
        tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    else:  # triangle list
        tris = ib[first : first + 3 * s.poly_count].astype(np.int64).reshape(-1, 3)
    # Indices are absolute into the vertex buffer (the tool subtracts the base only for export).
    if tris.size == 0 or tris.max() >= vb.count:
        return None
    return pos[tris], uv[tris]
