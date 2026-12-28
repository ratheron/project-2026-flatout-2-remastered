"""Curved PN-triangle tessellation (Vlachos et al. 2001) for low-poly meshes.

Every triangle becomes a cubic Bezier patch built from its corner positions and
normals and is split into level**2 triangles. Original vertices stay where they
are; only edges and interiors bulge, so silhouettes get round while the shape,
texture mapping and skinning stay those of the original.

Cracks are avoided by computing every edge curve once per *welded* edge
(vertices with bit-identical positions count as one), from the normals of all
triangles on it:
- both sides agree on the normal at an end: tangent plane of that normal;
- they disagree (hard edge, UV seams with split normals): the end follows the
  crease line, the cross product of the two normals;
- more than two triangles on the edge: straight.
All copies of an edge point get the same position, bit for bit.

Callers interpolate their own attributes (UVs, colours, skin weights) from the
returned source triangle and barycentric weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAME_NORMAL_COS = np.cos(np.radians(2.0))


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-20)


def weld(pos: np.ndarray) -> np.ndarray:
    """Id per vertex; vertices with bit-identical positions share an id."""
    key = np.ascontiguousarray(pos.astype(np.float32)).view(np.dtype((np.void, 12))).ravel()
    _, inv = np.unique(key, return_inverse=True)
    return inv.ravel()


def face_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = pos[tris]
    return unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))


def edges(pid: np.ndarray, tris: np.ndarray):
    """Half-edges (corner k -> k+1) grouped into welded undirected edges.

    Returns (edge id per half-edge (T,3), lo, hi welded ids per edge, count per edge).
    """
    a = pid[tris]
    b = pid[np.roll(tris, -1, axis=1)]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * (int(pid.max()) + 1) + hi
    uk, inv, cnt = np.unique(key.ravel(), return_inverse=True, return_counts=True)
    m = int(pid.max()) + 1
    return inv.reshape(tris.shape), uk // m, uk % m, cnt


def components(pid: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Connected component id per triangle (connected through welded vertices)."""
    a = pid[tris]
    # min-label propagation over triangle corners with pointer jumping; a
    # label is always a vertex id of the same component
    label = np.arange(int(pid.max()) + 1)
    while True:
        new = label.copy()
        np.minimum.at(new, a.ravel(), np.repeat(label[a].min(axis=1), 3))
        while True:
            jumped = new[new]
            if np.array_equal(jumped, new):
                break
            new = jumped
        if np.array_equal(new, label):
            break
        label = new
    return np.unique(label[a[:, 0]], return_inverse=True)[1].ravel()


def corner_normals(pos: np.ndarray, tris: np.ndarray, pid: np.ndarray, stored: np.ndarray | None = None,
                   crease_deg: float = 75.0, max_dev_deg: float = 40.0) -> np.ndarray:
    """Normals (T,3,3) that define the patch shape at each triangle corner.

    With stored vertex normals: the stored normal, unless it is more than
    max_dev_deg off the face normal (a box smoothed into one group would
    balloon); then the face normal, which keeps that corner flat.
    Without: angle-weighted average of the faces around the welded vertex
    whose normals are within crease_deg of this face's normal.
    """
    fn = face_normals(pos, tris)
    if stored is not None:
        n = unit(stored[tris].astype(np.float64))
        dev = np.einsum("tkc,tc->tk", n, fn)
        bad = dev < np.cos(np.radians(max_dev_deg))
        n[bad] = np.repeat(fn[:, None, :], 3, axis=1)[bad]
        return n
    p = pos[tris]
    ang = np.empty(tris.shape)
    for k in range(3):
        e1 = unit(p[:, (k + 1) % 3] - p[:, k])
        e2 = unit(p[:, (k + 2) % 3] - p[:, k])
        ang[:, k] = np.arccos(np.clip(np.einsum("tc,tc->t", e1, e2), -1, 1))
    corner_pid = pid[tris].ravel()
    corner_tri = np.repeat(np.arange(len(tris)), 3)
    order = np.argsort(corner_pid, kind="stable")
    sp = corner_pid[order]
    starts = np.flatnonzero(np.r_[True, sp[1:] != sp[:-1]])
    ends = np.r_[starts[1:], len(sp)]
    out = np.empty((len(tris) * 3, 3))
    cos_c = np.cos(np.radians(crease_deg))
    w = ang.ravel()
    for s, e in zip(starts, ends):  # one welded vertex at a time; fans are small
        idx = order[s:e]
        f = fn[corner_tri[idx]]
        sim = f @ f.T >= cos_c
        out[idx] = unit(sim.astype(np.float64) @ (f * w[idx, None]))
    out = out.reshape(len(tris), 3, 3)
    bad = np.einsum("tkc,tc->tk", out, fn) < np.cos(np.radians(max_dev_deg))
    out[bad] = np.repeat(fn[:, None, :], 3, axis=1)[bad]
    return out


def _edge_controls(P, lo, hi, cnt, he_edge, tris, pid, gn, clamp_k=None, max_turn_deg=None):
    """Control points near lo and near hi for every welded edge (E,3) each.

    clamp_k: the offset of a control point from the straight edge is limited to
    clamp_k times the shortest edge at that vertex (long edges next to short
    ones would otherwise bow out far more than the feature they round).
    max_turn_deg: edges whose end normals differ by more than this stay straight.
    """
    E = len(lo)
    # normals at lo / hi end from each half-edge
    k = np.arange(3)
    a_pid = pid[tris]
    start_is_lo = a_pid == lo[he_edge]
    n_start = gn
    n_end = gn[:, (k + 1) % 3]
    n_lo = np.where(start_is_lo[..., None], n_start, n_end).reshape(-1, 3)
    n_hi = np.where(start_is_lo[..., None], n_end, n_start).reshape(-1, 3)
    e = he_edge.ravel()
    order = np.argsort(e, kind="stable")
    starts = np.searchsorted(e[order], np.arange(E))
    first = order[starts]  # first half-edge of every edge
    second = first.copy()
    two = cnt == 2
    second[two] = order[starts[two] + 1]

    Plo, Phi = P[lo], P[hi]

    def control(Pa, d, n1, n2, count):
        c = Pa + d / 3.0
        # boundary or agreeing normals: project onto tangent plane of the (mean) normal
        agree = (count == 1) | ((count == 2) & (np.einsum("ec,ec->e", n1, n2) >= SAME_NORMAL_COS))
        n = unit(np.where((count == 2)[:, None], n1 + n2, n1))
        proj = d - np.einsum("ec,ec->e", d, n)[:, None] * n
        c = np.where(agree[:, None], Pa + proj / 3.0, c)
        crease = (count == 2) & ~agree
        t = np.cross(n1, n2)
        tl = np.linalg.norm(t, axis=1)
        ok = crease & (tl > 1e-6)
        t = t / np.maximum(tl, 1e-20)[:, None]
        along = np.einsum("ec,ec->e", t, d)[:, None] * t
        c = np.where(ok[:, None], Pa + along / 3.0, c)
        return c  # count > 2 stays straight

    d = Phi - Plo
    c_lo = control(Plo, d, n_lo[first], n_lo[second], cnt)
    c_hi = control(Phi, -d, n_hi[first], n_hi[second], cnt)
    straight_lo, straight_hi = Plo + d / 3.0, Phi - d / 3.0
    if max_turn_deg is not None:
        turn = np.einsum("ec,ec->e", unit(n_lo[first] + n_lo[second]), unit(n_hi[first] + n_hi[second]))
        sharp = turn < np.cos(np.radians(max_turn_deg))
        c_lo[sharp], c_hi[sharp] = straight_lo[sharp], straight_hi[sharp]
    if clamp_k is not None:
        length = np.linalg.norm(d, axis=1)
        shortest = np.full(int(pid.max()) + 1, np.inf)
        np.minimum.at(shortest, lo, np.where(length > 0, length, np.inf))
        np.minimum.at(shortest, hi, np.where(length > 0, length, np.inf))
        for c, s, end in ((c_lo, straight_lo, lo), (c_hi, straight_hi, hi)):
            off = c - s
            n = np.linalg.norm(off, axis=1)
            lim = clamp_k * shortest[end]
            scale = np.where(n > lim, lim / np.maximum(n, 1e-20), 1.0)
            c[:] = s + off * scale[:, None]
    return c_lo, c_hi


@dataclass
class Tessellation:
    src_tri: np.ndarray  # (V,) triangle each new vertex was made from
    bary: np.ndarray  # (V,3) weights of that triangle's corners
    pos: np.ndarray  # (V,3)
    tris: np.ndarray  # (T',3) into the new vertices
    tri_src: np.ndarray  # (T',) original triangle of each new triangle
    corner_vertex: np.ndarray  # (V,) original vertex index if the new vertex is an original corner, else -1


def _grid(n: int):
    pts = [(i, j) for j in range(n + 1) for i in range(n + 1 - j)]
    index = {p: k for k, p in enumerate(pts)}
    sub = []
    for j in range(n):
        for i in range(n - j):
            sub.append((index[(i, j)], index[(i + 1, j)], index[(i, j + 1)]))
            if i + j < n - 1:
                sub.append((index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]))
    return np.array(pts), np.array(sub)


def tessellate(pos: np.ndarray, tris: np.ndarray, gn: np.ndarray, level: np.ndarray,
               pid: np.ndarray | None = None, clamp_k: float | None = None,
               max_turn_deg: float | None = None) -> Tessellation:
    """PN-tessellate; level (T,) >= 1 per triangle, equal within a welded component.
    clamp_k / max_turn_deg: see _edge_controls."""
    P = pos.astype(np.float64)
    tris = np.asarray(tris, np.int64)
    if pid is None:
        pid = weld(pos)
    # positions per welded id (all copies identical)
    W = np.zeros((int(pid.max()) + 1, 3))
    W[pid] = P
    he_edge, lo, hi, cnt = edges(pid, tris)
    c_lo, c_hi = _edge_controls(W, lo, hi, cnt, he_edge, tris, pid, gn, clamp_k, max_turn_deg)

    keys, src_tri, bary, posl, sub_all, sub_src = [], [], [], [], [], []
    base = 0
    for n in np.unique(level):
        sel = np.flatnonzero(level == n)
        if len(sel) == 0:
            continue
        g, sub = _grid(int(n))
        G = len(g)
        i, j = g[:, 0], g[:, 1]
        w = np.stack([(n - i - j) / n, i / n, j / n], 1)  # weights of corners 0,1,2
        t = tris[sel]
        # --- keys for dedupe
        kind = np.full((len(sel), G), 2)
        k1 = np.repeat(sel[:, None], G, 1)
        k2 = np.repeat((i * (n + 1) + j)[None], len(sel), 0)
        k3 = np.zeros((len(sel), G), np.int64)
        on_corner = (np.count_nonzero(w, axis=1) == 1)
        on_edge = (np.count_nonzero(w, axis=1) == 2)
        for g_idx in np.flatnonzero(on_corner):
            c = int(np.argmax(w[g_idx]))
            kind[:, g_idx] = 0
            k1[:, g_idx] = t[:, c]
            k2[:, g_idx] = 0
        # edge points: corners (c0, c1) with integer step from the lower vertex index
        edge_info = []
        for g_idx in np.flatnonzero(on_edge):
            cs = np.flatnonzero(w[g_idx])
            c0, c1 = int(cs[0]), int(cs[1])
            s1 = round(float(w[g_idx][c1] * n))  # steps from c0 toward c1
            va, vb = t[:, c0], t[:, c1]
            low_first = va < vb
            kind[:, g_idx] = 1
            k1[:, g_idx] = np.minimum(va, vb)
            k2[:, g_idx] = np.maximum(va, vb)
            k3[:, g_idx] = np.where(low_first, s1, n - s1)
            edge_info.append((g_idx, c0, c1, s1))
        # --- positions
        Pc = P[t]  # (S,3,3)
        # edge control points per triangle edge k: near corner k (b_k) and near corner k+1 (b_k')
        e = he_edge[sel]
        start_lo = pid[t] == lo[e]
        near_k = np.where(start_lo[..., None], c_lo[e], c_hi[e])
        near_k1 = np.where(start_lo[..., None], c_hi[e], c_lo[e])
        # name them as in the paper: b210 near P0 on edge 0-1, b120 near P1 on edge 0-1, ...
        b210, b120 = near_k[:, 0], near_k1[:, 0]
        b021, b012 = near_k[:, 1], near_k1[:, 1]
        b102, b201 = near_k[:, 2], near_k1[:, 2]
        E = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0
        V = Pc.mean(1)
        b111 = E + (E - V) / 2.0
        W0, U, Vv = w[:, 0], w[:, 1], w[:, 2]
        B = (Pc[:, None, 0] * (W0**3)[None, :, None] + Pc[:, None, 1] * (U**3)[None, :, None]
             + Pc[:, None, 2] * (Vv**3)[None, :, None]
             + 3 * b210[:, None] * (W0**2 * U)[None, :, None] + 3 * b120[:, None] * (W0 * U**2)[None, :, None]
             + 3 * b201[:, None] * (W0**2 * Vv)[None, :, None] + 3 * b021[:, None] * (U**2 * Vv)[None, :, None]
             + 3 * b102[:, None] * (W0 * Vv**2)[None, :, None] + 3 * b012[:, None] * (U * Vv**2)[None, :, None]
             + 6 * b111[:, None] * (W0 * U * Vv)[None, :, None])
        # exact corners
        for g_idx in np.flatnonzero(on_corner):
            B[:, g_idx] = Pc[:, int(np.argmax(w[g_idx]))]
        # canonical edge points (same bits for every copy of a welded edge)
        for g_idx, c0, c1, s1 in edge_info:
            k = c0 if (c1 == (c0 + 1) % 3) else c1  # triangle edge index
            ee = e[:, k]
            pa = pid[t[:, c0]]
            m = np.where(pa == lo[ee], s1, n - s1).astype(np.float64)  # steps from lo
            s = m / n
            r = 1.0 - s
            B[:, g_idx] = ((r**3)[:, None] * W[lo[ee]] + (3 * r * r * s)[:, None] * c_lo[ee]
                           + (3 * r * s * s)[:, None] * c_hi[ee] + (s**3)[:, None] * W[hi[ee]])
        keys.append(np.stack([kind, k1, k2, k3], -1).reshape(-1, 4))
        src_tri.append(np.repeat(sel, G))
        bary.append(np.tile(w, (len(sel), 1)))
        posl.append(B.reshape(-1, 3))
        sub_all.append((np.arange(len(sel))[:, None, None] * G + sub[None]).reshape(-1, 3) + base)
        sub_src.append(np.repeat(sel, len(sub)))
        base += len(sel) * G
    keys = np.concatenate(keys)
    uk, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    src_tri = np.concatenate(src_tri)[first]
    bary = np.concatenate(bary)[first]
    posa = np.concatenate(posl)[first]
    new_tris = inv[np.concatenate(sub_all)]
    corner_vertex = np.where(uk[:, 0] == 0, uk[:, 1], -1)
    return Tessellation(src_tri, bary, posa, new_tris, np.concatenate(sub_src), corner_vertex)


def interpolate(attr: np.ndarray, tris: np.ndarray, tess: Tessellation) -> np.ndarray:
    """Barycentric interpolation of a per-vertex attribute (N, ...) onto the new vertices."""
    a = attr[tris[tess.src_tri]]  # (V,3,...)
    w = tess.bary.reshape(tess.bary.shape + (1,) * (a.ndim - 2))
    return (a * w).sum(1)


def dihedral_levels(pos, tris, pid, gn, comp, step_deg: float = 12.0, max_level: int = 4,
                    percentile: float = 90.0) -> tuple[np.ndarray, np.ndarray]:
    """(level, regularity) per component from how faceted its smooth edges are.

    A smooth edge (both sides agree on the corner normals) whose faces meet at
    angle a gets about a/level after tessellation; the level is chosen so the
    component's `percentile` smooth-edge angle drops under step_deg.
    Regularity is the share of those angles within 35% of their median: about
    1 for turned shapes (tanks, barrels, tyres, pipes), 0.2-0.4 for rocks and
    trunks, whose facets are uneven on purpose.
    """
    fn = face_normals(pos, tris)
    he_edge, lo, _, cnt = edges(pid, tris)
    e = he_edge.ravel()
    tri_of = np.repeat(np.arange(len(tris)), 3)
    order = np.argsort(e, kind="stable")
    es = e[order]
    two = np.flatnonzero(cnt == 2)
    starts = np.searchsorted(es, two)
    t1, t2 = tri_of[order[starts]], tri_of[order[starts + 1]]
    ang = np.degrees(np.arccos(np.clip(np.einsum("ec,ec->e", fn[t1], fn[t2]), -1, 1)))
    # smooth if the corner normals agree at both ends (same normal on both triangles)
    k1, k2 = order[starts] % 3, order[starts + 1] % 3

    def ends(t, k):
        a = gn[t, k]
        b = gn[t, (k + 1) % 3]
        start_lo = pid[tris[t, k]] == lo[two]
        return np.where(start_lo[:, None], a, b), np.where(start_lo[:, None], b, a)

    a_lo, a_hi = ends(t1, k1)
    b_lo, b_hi = ends(t2, k2)
    smooth = (np.einsum("ec,ec->e", a_lo, b_lo) >= SAME_NORMAL_COS) & (np.einsum("ec,ec->e", a_hi, b_hi) >= SAME_NORMAL_COS)
    ncomp = int(comp.max()) + 1
    level = np.ones(ncomp, np.int64)
    regular = np.zeros(ncomp)
    c = comp[t1]
    sel = smooth & (ang > 1.0)
    if sel.any():
        order_c = np.argsort(c[sel], kind="stable")
        cs, angs = c[sel][order_c], ang[sel][order_c]
        st = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        en = np.r_[st[1:], len(cs)]
        for s_, e_ in zip(st, en):
            a = angs[s_:e_]
            q = np.percentile(a, percentile)
            level[cs[s_]] = int(np.clip(np.ceil(q / step_deg), 1, max_level))
            big = a[a > 3.0]
            if len(big):
                med = np.median(big)
                regular[cs[s_]] = float(np.mean(np.abs(big - med) < 0.35 * med))
    return level, regular
