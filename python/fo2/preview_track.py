"""Before/after renders of track objects (fo2.props output).

Usage: python -m fo2.preview_track --orig LAYOUT_DIR --new LAYOUT_DIR --tex TEXTURE_DIR
           --material red_rock [--count 3] [--wire] --out sheet.png

Picks the `count` largest objects (welded components) whose material name
contains --material and renders the box around each from the original and the
new layout: textured, lit with the baked vertex lighting, three directions.
Prop models (compact meshes) are matched too and drawn in their own space.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw

from fo2 import w32edit
from fo2.smooth import components, weld
from fo2.w32 import VERTEX_COLOR, VERTEX_UV, VERTEX_UV2, _vertex_layout, read_w32

VERT = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos; in vec2 in_uv; in vec3 in_col;
out vec2 v_uv; out vec3 v_col; out vec3 v_pos;
void main() { gl_Position = u_mvp * vec4(in_pos, 1.0); v_uv = in_uv; v_col = in_col; v_pos = in_pos; }
"""
FRAG = """
#version 330
uniform sampler2D u_tex;
uniform float u_wire;
in vec2 v_uv; in vec3 v_col; in vec3 v_pos; out vec4 o;
void main() {
    if (u_wire > 0.5) { o = vec4(1.0, 0.85, 0.1, 1.0); return; }
    vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    float facet = 0.85 + 0.15 * abs(n.y);
    o = vec4(texture(u_tex, v_uv).rgb * min(v_col * 2.0, vec3(1.0)) * facet, 1.0);
}
"""


def load_texture(path: Path) -> Image.Image:
    if not path.exists():
        return Image.new("RGB", (4, 4), (180, 180, 180))
    b = bytearray(path.read_bytes())
    if path.suffix.lower() == ".dds" and b[76] == 24:
        b[76] = 32  # Bugbear headers
    return Image.open(io.BytesIO(bytes(b))).convert("RGB")


class Layout:
    def __init__(self, d: Path):
        self.sem = read_w32(d / "geometry/track_geom.w32")
        self.w = w32edit.read(d / "geometry/track_geom.w32")
        p = d / "lighting/vertexcolors_w2.w32"
        self.vc = np.fromfile(p, "<u4") if p.exists() else np.zeros(1, np.uint32)

    def triangles(self, si: int):
        """positions (T,3,3), uv (T,3,2), rgb (T,3,3) of a surface, or None."""
        s = self.w.surfaces[si]
        if len(s.streams) != 2 or s.poly_mode not in (4, 5):
            return None
        vb_id, t = w32edit.surface_triangles(self.w, si)
        vb = self.w.streams[vb_id]
        if vb.kind != 1 or len(t) == 0:
            return None
        f = vb.floats()
        lay = _vertex_layout(vb.flags)
        pos = f[:, :3]
        uv = f[:, lay["uv0"] : lay["uv0"] + 2] if vb.flags & (VERTEX_UV | VERTEX_UV2) else np.zeros((vb.count, 2))
        if vb.flags & VERTEX_COLOR:
            dw = np.ascontiguousarray(f[:, lay["color"]]).view("<u4")
            lit = np.where(dw >> 24 == 0xFF, dw, self.vc[np.minimum(dw & 0xFFFFFF, len(self.vc) - 1)])
            by = lit.view(np.uint8).reshape(-1, 4)
            rgb = by[:, [2, 1, 0]] / 255.0
        else:
            rgb = np.full((vb.count, 3), 0.5)
        return pos[t], uv[t], rgb[t]

    def model_surfaces(self) -> set[int]:
        return {si for p in self.sem.props for m in p.models for si in self.sem.models[m].surfaces}


def pick(lay: Layout, pattern: str, count: int):
    """[(label, surfaces, box lo, box hi)] for the largest matching objects."""
    mats = {i for i, m in enumerate(lay.sem.materials) if pattern in m.name.lower()}
    model_surfs = lay.model_surfaces()
    out = []
    # prop models: one entry per model
    for mi, m in enumerate(lay.sem.models):
        ss = [si for si in m.surfaces if lay.w.surfaces[si].material in mats]
        if not ss:
            continue
        tri = [lay.triangles(si) for si in m.surfaces]
        p = np.concatenate([t[0].reshape(-1, 3) for t in tri if t is not None])
        out.append((f"model {m.name}", list(m.surfaces), p.min(0), p.max(0), float(np.ptp(p, 0).max())))
    # world objects
    surfs = [si for si, s in enumerate(lay.w.surfaces) if s.material in mats and si not in model_surfs]
    tris, owner = [], []
    for si in surfs:
        t = lay.triangles(si)
        if t is not None:
            tris.append(t[0])
            owner.append(np.full(len(t[0]), si))
    if tris:
        P = np.concatenate(tris)
        flat = P.reshape(-1, 3)
        pid = weld(flat)
        comp = components(pid, np.arange(len(flat)).reshape(-1, 3))
        for c in np.unique(comp):
            q = P[comp == c].reshape(-1, 3)
            out.append((f"object {pattern}", None, q.min(0), q.max(0), float(np.ptp(q, 0).max())))
    out.sort(key=lambda e: -e[4])
    return out[:count]


def render(ctx, prog, lay: Layout, tex_dir: Path, surfaces, lo, hi, views, S, wire, cache):
    pad = (hi - lo) * 0.08 + 0.05
    lo, hi = lo - pad, hi + pad
    c = (lo + hi) / 2
    r = np.linalg.norm(hi - lo) / 2
    batches = []
    cand = surfaces if surfaces is not None else [
        si for si in range(len(lay.w.surfaces)) if si not in lay.model_surfaces()]
    for si in cand:
        t = lay.triangles(si)
        if t is None:
            continue
        p, uv, rgb = t
        if surfaces is None:
            m = ((p >= lo) & (p <= hi)).all(axis=(1, 2))
            if not m.any():
                continue
            p, uv, rgb = p[m], uv[m], rgb[m]
        name = Path(lay.sem.materials[lay.w.surfaces[si].material].textures[0]).stem.lower()
        if name not in cache:
            img = load_texture(tex_dir / f"{name}.dds")
            tex = ctx.texture(img.size, 3, img.tobytes())
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = True
            cache[name] = tex
        data = np.concatenate([(p - c).reshape(-1, 3), uv.reshape(-1, 2), rgb.reshape(-1, 3)], 1).astype("f4")
        vbo = ctx.buffer(data.tobytes())
        batches.append((cache[name], ctx.vertex_array(prog, [(vbo, "3f 2f 3f", "in_pos", "in_uv", "in_col")]), len(p)))
    fbo = ctx.simple_framebuffer((S, S), samples=8)
    res = ctx.simple_framebuffer((S, S))
    imgs = []
    ntri = sum(b[2] for b in batches)
    for yaw, pitch in views:
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        R = rx @ ry @ np.diag([-1.0, 1.0, 1.0])
        m = np.eye(4)
        m[:3, :3] = R / r
        m[2, :3] *= -0.5
        fbo.use()
        fbo.clear(0.55, 0.65, 0.75, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        for passes in ([False, True] if wire else [False]):
            prog["u_wire"].value = 1.0 if passes else 0.0
            ctx.wireframe = passes
            mm = m.copy()
            if passes:
                mm[2, 3] = -0.002
            prog["u_mvp"].write(mm.T.astype("f4").tobytes())
            for tex, vao, _ in batches:
                tex.use(0)
                vao.render(moderngl.TRIANGLES)
        ctx.wireframe = False
        ctx.copy_framebuffer(res, fbo)
        imgs.append(Image.frombytes("RGB", (S, S), res.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM))
    return imgs, ntri


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--tex", type=Path, required=True)
    ap.add_argument("--material", required=True)
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--wire", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ctx = moderngl.create_standalone_context(backend="egl")
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    orig, new = Layout(a.orig), Layout(a.new)
    picks = pick(orig, a.material.lower(), a.count)
    views = [(0.3, 0.25), (2.0, 0.15), (4.0, 0.5)]
    S = a.size
    sheet = Image.new("RGB", (S * len(views) * 2, S * max(len(picks), 1)), "black")
    cache_o, cache_n = {}, {}
    for row, (label, surfaces, lo, hi, _) in enumerate(picks):
        for k, (lay, cache) in enumerate(((orig, cache_o), (new, cache_n))):
            imgs, ntri = render(ctx, prog, lay, a.tex, surfaces, lo, hi, views, S, a.wire, cache)
            for col, im in enumerate(imgs):
                sheet.paste(im, ((k * len(views) + col) * S, row * S))
            ImageDraw.Draw(sheet).text((k * len(views) * S + 6, row * S + 6),
                                       f"{'new' if k else 'original'}: {label}, {ntri} triangles", fill="black")
    sheet.save(a.out)


if __name__ == "__main__":
    main()
