"""Edit FlatOut 2 track geometry (track_geom.w32, version 0x20001) in place.

Like fo2.bgm: the file is split into the header and material block (raw), the
stream list and surface list (parsed) and everything after the surfaces (raw).
Unchanged files are written back byte for byte. Streams and surfaces are never
renumbered, so the static batches, models, trees and props that refer to them
by id stay valid; edited surfaces point to streams appended at the end.

Static batches (right after the surfaces: three u32 ids and the surface's
axis-aligned box as centre[3], half extent[3]) can have their box updated.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fo2.w32 import Surface, _Reader


@dataclass
class Stream:
    kind: int  # 1 vertices, 2 indices, 3 vegetation vertices
    fmt: int
    count: int
    stride: int = 0
    flags: int = 0
    data: bytes = b""

    def floats(self) -> np.ndarray:
        return np.frombuffer(self.data, "<f4").reshape(self.count, self.stride // 4)

    def indices(self) -> np.ndarray:
        return np.frombuffer(self.data, "<u2")


@dataclass
class StaticBatch:
    offset: int  # byte offset of the record inside tail
    surface: int
    centre: np.ndarray
    half: np.ndarray


@dataclass
class W32File:
    head: bytes
    streams: list[Stream]
    surfaces: list[Surface]
    tail: bytearray
    batches: list[StaticBatch] = field(default_factory=list)


def read(path: str | Path) -> W32File:
    data = Path(path).read_bytes()
    r = _Reader(data)
    if r.u32() != 0x20001:
        raise ValueError(f"{path}: not a FlatOut 2 track (0x20001)")
    n = r.u32()
    r.skip(4 * max(n - 1, 0))
    for _ in range(r.u32()):
        if r.u32() != 0x4354414D:
            raise ValueError("material tag MATC expected")
        r.cstr()
        r.skip(16 + 100)
        for _ in range(3):
            r.cstr()
    head = data[: r.p]
    streams = []
    for _ in range(r.u32()):
        kind = r.i32()
        fmt = r.u32()
        if kind == 1:
            count, stride, flags = r.u32(), r.u32(), r.u32()
            streams.append(Stream(1, fmt, count, stride, flags, r.bytes(count * stride)))
        elif kind == 2:
            count = r.u32()
            streams.append(Stream(2, fmt, count, data=r.bytes(2 * count)))
        elif kind == 3:
            count, stride = r.u32(), r.u32()
            streams.append(Stream(3, fmt, count, stride, data=r.bytes(count * stride)))
        else:
            raise ValueError(f"unknown stream type {kind}")
    surfaces = []
    for _ in range(r.u32()):
        f = [r.i32() for _ in range(8)]
        surfaces.append(Surface(*f[:7], streams=[(r.u32(), r.u32()) for _ in range(f[7])]))
    tail = bytearray(data[r.p :])
    batches = []
    t = _Reader(bytes(tail))
    for _ in range(t.u32()):
        off = t.p
        _id1, surf, _id2 = t.u32(), t.u32(), t.u32()
        v = np.array(struct.unpack("<6f", t.bytes(24)), np.float64)
        batches.append(StaticBatch(off, surf, v[:3], v[3:]))
    return W32File(head, streams, surfaces, tail, batches)


def write(w: W32File, path: str | Path) -> None:
    out = bytearray(w.head)
    out += struct.pack("<I", len(w.streams))
    for s in w.streams:
        if s.kind == 1:
            out += struct.pack("<iIIII", 1, s.fmt, s.count, s.stride, s.flags)
        elif s.kind == 2:
            out += struct.pack("<iII", 2, s.fmt, s.count)
        else:
            out += struct.pack("<iIII", 3, s.fmt, s.count, s.stride)
        out += s.data
    out += struct.pack("<I", len(w.surfaces))
    for s in w.surfaces:
        out += struct.pack("<8i", s.is_vegetation, s.material, s.vertex_count, s.flags, s.poly_count,
                           s.poly_mode, s.indices_used, len(s.streams))
        for sid, off in s.streams:
            out += struct.pack("<II", sid, off)
    tail = bytearray(w.tail)
    for b in w.batches:
        struct.pack_into("<6f", tail, b.offset + 12, *b.centre, *b.half)
    out += tail
    Path(path).write_bytes(bytes(out))


def surface_triangles(w: W32File, si: int) -> tuple[int, np.ndarray]:
    """(vertex stream id, triangles (T,3) of absolute vertex indices) of a surface."""
    s = w.surfaces[si]
    (vb, _), (ib, ib_off) = s.streams
    idx = w.streams[ib].indices()
    first = ib_off // 2
    if s.poly_mode == 5:
        i = idx[first : first + s.indices_used].astype(np.int64)
        t = np.stack([i[:-2], i[1:-1], i[2:]], 1)
        odd = np.arange(len(t)) % 2 == 1
        t[odd] = t[odd][:, [1, 0, 2]]
    elif s.poly_mode == 4:
        t = idx[first : first + s.indices_used].astype(np.int64).reshape(-1, 3)
    else:
        raise ValueError(f"surface {si}: poly mode {s.poly_mode}")
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    return vb, t


class StreamPacker:
    """Appends new geometry as vertex/index streams shared by several surfaces
    (indices are absolute into the vertex stream, as in the originals)."""

    MAX_VERTS = 32000  # the game's own buffers stay below 32768
    MAX_INDICES = 65534

    def __init__(self, w: W32File):
        self.w = w
        self.vb: dict[tuple[int, int], tuple[int, list[bytes], int]] = {}  # (flags, stride) -> (stream id, chunks, count)
        self.ib: tuple[int, list[bytes], int] | None = None

    def _new(self, kind: int, flags: int = 0, stride: int = 0) -> int:
        self.w.streams.append(Stream(kind, 0, 0, stride, flags))
        return len(self.w.streams) - 1

    def add(self, si: int, flags: int, stride: int, verts: np.ndarray, tris: np.ndarray) -> None:
        if len(verts) > self.MAX_VERTS or tris.size > self.MAX_INDICES:
            raise ValueError(f"surface {si}: {len(verts)} vertices / {tris.size} indices is too large for one buffer")
        key = (flags, stride)
        cur = self.vb.get(key)
        if cur is None or cur[2] + len(verts) > self.MAX_VERTS:
            self._flush_vb(key)
            cur = (self._new(1, flags, stride), [], 0)
        vb_id, chunks, base = cur
        chunks.append(np.ascontiguousarray(verts, "<f4").tobytes())
        self.vb[key] = (vb_id, chunks, base + len(verts))
        if self.ib is None or self.ib[2] + tris.size > self.MAX_INDICES:
            self._flush_ib()
            self.ib = (self._new(2), [], 0)
        ib_id, ichunks, ibase = self.ib
        ichunks.append(np.ascontiguousarray(tris.ravel() + base, "<u2").tobytes())
        self.ib = (ib_id, ichunks, ibase + tris.size)
        s = self.w.surfaces[si]
        s.streams = [(vb_id, base * stride), (ib_id, ibase * 2)]
        s.vertex_count, s.poly_count, s.poly_mode, s.indices_used = len(verts), len(tris), 4, tris.size

    def _flush_vb(self, key) -> None:
        cur = self.vb.pop(key, None)
        if cur:
            st = self.w.streams[cur[0]]
            st.data = b"".join(cur[1])
            st.count = cur[2]

    def _flush_ib(self) -> None:
        if self.ib:
            st = self.w.streams[self.ib[0]]
            st.data = b"".join(self.ib[1])
            st.count = self.ib[2]
            self.ib = None

    def close(self) -> None:
        for key in list(self.vb):
            self._flush_vb(key)
        self._flush_ib()
