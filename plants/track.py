"""Reads what the forest prototype needs from a track: materials, triangles, plants and the visible cells of the grass."""
from __future__ import annotations
import struct, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from fo2 import w32edit
from fo2.w32 import _Reader

@dataclass
class Material:
    name: str; ints: tuple; raw: bytes; textures: list; offset: int; end: int
    @property
    def shader(self): return self.ints[1]

def materials(head: bytes):
    r = _Reader(head); r.u32(); n = r.u32(); r.skip(4 * max(n - 1, 0)); out = []
    for _ in range(r.u32()):
        o = r.p; r.u32(); name = r.cstr(); raw = r.bytes(116); out.append(Material(name, struct.unpack("<4i", raw[:16]), raw, [r.cstr() for _ in range(3)], o, r.p))
    return out

@dataclass
class Plants:
    lo_min: np.ndarray; size_min: np.ndarray; size_max: np.ndarray; box: np.ndarray; rec: np.ndarray; groups: np.ndarray; colours: np.ndarray
    @property
    def d0(self): return self.rec[:, 0]
    def xyz(self):
        d = self.rec[:, 0]; y = self.rec[:, 1] & 0xffff; b = self.box
        return np.stack([b[0] + (d & 0xfff) * (b[1] - b[0]) / 4095, b[2] + y * (b[3] - b[2]) / 65535, b[4] + (d >> 12 & 0xfff) * (b[5] - b[4]) / 4095], 1)
    def kind(self): return self.rec[:, 0] >> 26 & 3
    def variant(self): return self.rec[:, 0] >> 24 & 3
    def wind(self): return self.rec[:, 0] >> 28 & 15
    def turn(self): return self.rec[:, 1] >> 16 & 255
    def scale(self): return self.rec[:, 1] >> 24 & 255
    def size(self):
        k = self.kind(); t = self.scale()[:, None] / 255.0
        return self.size_min[k] + (self.size_max[k] - self.size_min[k]) * t       # half width, height

MAGIC = 0x62647370
def read_plants(folder, weather="w2"):
    g = Path(folder); b = (g / "geometry/plant_geom.w32").read_bytes(); m, one = struct.unpack_from("<2I", b, 0); assert m == MAGIC and one == 1
    f = np.frombuffer(b, "<f4", 22, 8); n = struct.unpack_from("<I", b, 96)[0]; rec = np.frombuffer(b, "<u4", 2 * n, 100).reshape(n, 2); p = 100 + 8 * n; k = struct.unpack_from("<I", b, p)[0]
    gr = np.frombuffer(b, "<u4", 2 * k, p + 4).reshape(k, 2); assert p + 4 + 8 * k == len(b)
    c = np.frombuffer((g / f"lighting/plantcolors_{weather}.w32").read_bytes(), np.uint8).reshape(-1, 4); assert len(c) == n
    return Plants(None, f[:8].reshape(4, 2), f[8:16].reshape(4, 2), f[16:22].astype(float), rec, gr, c)

def write_plants(p: Plants, folder, weather="w2"):
    g = Path(folder); (g / "geometry").mkdir(parents=True, exist_ok=True); (g / "lighting").mkdir(parents=True, exist_ok=True)
    b = struct.pack("<2I", MAGIC, 1) + p.size_min.astype("<f4").tobytes() + p.size_max.astype("<f4").tobytes() + p.box.astype("<f4").tobytes() + struct.pack("<I", len(p.rec)) + p.rec.astype("<u4").tobytes() + struct.pack("<I", len(p.groups)) + p.groups.astype("<u4").tobytes()
    (g / "geometry/plant_geom.w32").write_bytes(b); (g / f"lighting/plantcolors_{weather}.w32").write_bytes(p.colours.astype(np.uint8).tobytes())

def read_cells(folder):
    v = (Path(folder) / "geometry/plant_vdb.gen").read_bytes(); n = struct.unpack_from("<4I", v, 0)[3]; return bytearray(v), np.frombuffer(v, "<f4", 8 * n, 16).reshape(n, 8)[:, :6].copy()

def ai_path(folder):
    b = (Path(folder) / "data/trackai.bin").read_bytes(); u = np.frombuffer(b[:len(b) // 4 * 4], "<u4"); n = int(u[3]); a = 4 + 52 * np.arange(n); f = np.frombuffer(b[:len(b) // 4 * 4], "<f4")
    r = np.stack([f[i:i + 52] for i in a]); return r[:, 14:17].copy(), r[:, 17:20].copy(), r[:, 26:29].copy()

def ai_routes(folder):
    """All routes of the computer drivers, the main one first, then the forks: (left edge, right edge, racing line)."""
    b = (Path(folder) / "data/trackai.bin").read_bytes(); u = np.frombuffer(b[:len(b) // 4 * 4], "<u4"); f = u.view("<f4"); out = []
    for k in np.nonzero(u == 0x290276)[0]:
        if k > 2 and u[k - 1] != 0x260276: continue        # the last one is another table
        if not u[k + 1]: continue                           # racing1/b has a fork without a single point
        r = np.stack([f[i:i + 52] for i in k + 2 + 52 * np.arange(int(u[k + 1]))]); out.append((r[:, 14:17].copy(), r[:, 17:20].copy(), r[:, 26:29].copy()))
    return out

def driven(folder, lo, shape, cell=.25):
    """Masks on the ground grid: between the edges of any route, and the racing lines."""
    from PIL import Image, ImageDraw
    a, b = Image.new("L", tuple(shape)), Image.new("L", tuple(shape)); da, db = ImageDraw.Draw(a), ImageDraw.Draw(b); P = lambda v: ((v[0] - lo[0]) / cell, (v[2] - lo[1]) / cell)
    for m, (L, R, C) in enumerate(ai_routes(folder)):
        for i in range(len(C) - (m > 0)): k = (i + 1) % len(C); da.polygon([P(L[i]), P(L[k]), P(R[k]), P(R[i])], fill=1); db.line([P(C[i]), P(C[k])], fill=1, width=2)
    return np.asarray(a).T.astype(bool), np.asarray(b).T.astype(bool)

def triangles(w, want):
    """All triangles of the surfaces whose material number is in want: points (T,3,3), material, surface, vertex ids, stream."""
    P, M, S, I, V = [], [], [], [], []
    for si, s in enumerate(w.surfaces):
        if s.is_vegetation or s.material not in want or not s.poly_count: continue
        vb, t = w32edit.surface_triangles(w, si)
        if not len(t): continue
        P.append(w.streams[vb].floats()[t][:, :, :3]); M.append(np.full(len(t), s.material)); S.append(np.full(len(t), si)); I.append(t); V.append(np.full(len(t), vb))
    return np.concatenate(P).astype(np.float64), np.concatenate(M), np.concatenate(S), np.concatenate(I), np.concatenate(V)

class TopMap:
    """Height, material and triangle of the ground seen from above on a grid (highest hit wins unless a ceiling is given)."""
    def __init__(self, P, cell=0.25, margin=2.0, box=None):
        self.cell = cell; lo = P[:, :, [0, 2]].min((0, 1)) - margin if box is None else np.array(box[:2]); hi = P[:, :, [0, 2]].max((0, 1)) + margin if box is None else np.array(box[2:])
        self.lo = lo; self.nx, self.nz = np.ceil((hi - lo) / cell).astype(int); self.h = np.full(self.nx * self.nz, -1e9); self.tri = np.full(self.nx * self.nz, -1, np.int64)
        a = (P[:, :, 0] - lo[0]) / cell - .5; b = (P[:, :, 2] - lo[1]) / cell - .5
        x0 = np.clip(np.ceil(a.min(1)), 0, self.nx - 1).astype(int); x1 = np.clip(np.floor(a.max(1)), -1, self.nx - 1).astype(int); z0 = np.clip(np.ceil(b.min(1)), 0, self.nz - 1).astype(int); z1 = np.clip(np.floor(b.max(1)), -1, self.nz - 1).astype(int)
        cnt = np.maximum(x1 - x0 + 1, 0) * np.maximum(z1 - z0 + 1, 0); den = (b[:, 1] - b[:, 2]) * (a[:, 0] - a[:, 2]) + (a[:, 2] - a[:, 1]) * (b[:, 0] - b[:, 2]); ids = np.nonzero((cnt > 0) & (np.abs(den) > 1e-12))[0]
        i = 0
        while i < len(ids):
            c = np.cumsum(cnt[ids[i:i + 200000]]); k = max(1, int(np.searchsorted(c, 6_000_000))); t = ids[i:i + k]; i += k; n = cnt[t]; T = np.repeat(t, n); off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); wd = np.repeat(x1[t] - x0[t] + 1, n)
            px = x0[T] + off % wd; pz = z0[T] + off // wd
            u = ((b[T, 1] - b[T, 2]) * (px - a[T, 2]) + (a[T, 2] - a[T, 1]) * (pz - b[T, 2])) / den[T]; v = ((b[T, 2] - b[T, 0]) * (px - a[T, 2]) + (a[T, 0] - a[T, 2]) * (pz - b[T, 2])) / den[T]; o = 1 - u - v
            ok = (u >= -1e-6) & (v >= -1e-6) & (o >= -1e-6); T, px, pz, u, v, o = T[ok], px[ok], pz[ok], u[ok], v[ok], o[ok]; y = u * P[T, 0, 1] + v * P[T, 1, 1] + o * P[T, 2, 1]; q = px * self.nz + pz
            order = np.argsort(y, kind="stable"); q, y, T = q[order], y[order], T[order]; last = np.unique(q[::-1], return_index=True); q2 = last[0]; s = len(q) - 1 - last[1]; up = y[s] > self.h[q2]; self.h[q2[up]] = y[s][up]; self.tri[q2[up]] = T[s][up]
        self.h = self.h.reshape(self.nx, self.nz); self.tri = self.tri.reshape(self.nx, self.nz)
    def index(self, x, z): return np.clip(((np.asarray(x) - self.lo[0]) / self.cell).astype(int), 0, self.nx - 1), np.clip(((np.asarray(z) - self.lo[1]) / self.cell).astype(int), 0, self.nz - 1)

# ---- distances on the ground grid
def line_dist(m, cap):                                 # cells to the nearest True along the second axis
    idx = np.arange(m.shape[1], dtype=np.float32)[None]; a = np.where(m, idx, -1e6).astype(np.float32); f = idx - np.maximum.accumulate(a, 1); a = np.where(m, idx, 1e6).astype(np.float32); g = np.minimum.accumulate(a[:, ::-1], 1)[:, ::-1] - idx; return np.minimum(np.minimum(f, g), cap)
def edt_cap(m, cap):                                   # exact distance in cells to the nearest True cell, up to cap
    g = line_dist(m, cap) ** 2; e = g.copy()
    for d in range(1, int(cap) + 1): np.minimum(e[d:], g[:-d] + d * d, out=e[d:]); np.minimum(e[:-d], g[d:] + d * d, out=e[:-d])
    return np.sqrt(np.minimum(e, cap * cap))
def far_from(m, cap, C=.25, k=4):                      # distance in metres to the nearest True cell: exact near by, on a 1 m grid further away
    near = min(cap, 9.0); f = edt_cap(m, near / C) * C
    if cap <= near: return f
    n0, n1 = [-(-v // k) * k for v in m.shape]; q = np.zeros((n0, n1), bool); q[:m.shape[0], :m.shape[1]] = m; c = edt_cap(q.reshape(n0 // k, k, n1 // k, k).any((1, 3)), cap / C / k) * C * k; c = np.kron(c.astype(np.float32), np.ones((k, k), np.float32))[:m.shape[0], :m.shape[1]]; t = np.clip((f - 6.5) / 2, 0, 1); return f * (1 - t) + np.maximum(c, f) * t
