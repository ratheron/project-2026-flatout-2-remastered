"""Offscreen previews of textured meshes with cut-out alpha, as the game draws them.

  parts = [Part(pos, normal, uv, tris, image), ...]
  sheet = render(parts, views=[(yaw_deg, pitch_deg), ...], size=640, center=c, radius=r)

Orthographic, y up; yaw 0 looks at the side the +z axis points to (the face of
a MakeHuman or FlatOut driver head). `mirror_x=True` for FlatOut models, whose
+x is the figure's right (left-handed), so pictures are not mirrored. Texels
with alpha below 0.5 are discarded; back faces are drawn unless cull is set.
UV v is 0 at the top of the image (D3D).
"""

from __future__ import annotations

from dataclasses import dataclass

import moderngl
import numpy as np
from PIL import Image

VERT = """
#version 330
uniform mat4 u_mvp; uniform mat3 u_rot;
in vec3 in_pos; in vec3 in_n; in vec2 in_uv;
out vec3 v_n; out vec2 v_uv;
void main() { gl_Position = u_mvp * vec4(in_pos, 1.0); v_n = u_rot * in_n; v_uv = in_uv; }
"""
FRAG = """
#version 330
uniform sampler2D u_tex; uniform float u_flat;
in vec3 v_n; in vec2 v_uv; out vec4 o;
void main() {
    vec4 c = texture(u_tex, v_uv);
    if (c.a < 0.5) discard;
    vec3 n = normalize(v_n);
    float d = max(dot(n, normalize(vec3(-0.3, 0.5, 0.8))), 0.0);
    float amb = 0.55 + 0.20 * n.y;
    float l = mix(amb + 0.55 * d, 1.0, u_flat);
    o = vec4(c.rgb * l, 1.0);
}
"""


@dataclass
class Part:
    pos: np.ndarray  # (N, 3)
    normal: np.ndarray  # (N, 3)
    uv: np.ndarray  # (N, 2), v down
    tris: np.ndarray  # (T, 3)
    image: Image.Image  # RGBA


def vertex_normals(pos: np.ndarray, tris: np.ndarray, weld: bool = True) -> np.ndarray:
    """Area-weighted normals; vertices at the same position share one (UV seams stay smooth)."""
    if weld:
        _, inv = np.unique(np.round(pos, 6), axis=0, return_inverse=True)
        inv = inv.ravel()
    else:
        inv = np.arange(len(pos))
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    acc = np.zeros((inv.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, inv[tris[:, k]], fn)
    n = acc[inv]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _rot(yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry


def render(parts: list[Part], views: list[tuple[float, float]], size: int = 640,
           center: np.ndarray | None = None, radius: float | None = None, mirror_x: bool = False,
           cull: bool = False, flat: bool = False, bg=(0.16, 0.17, 0.2)) -> Image.Image:
    ctx = moderngl.create_standalone_context(backend="egl")
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    allp = np.concatenate([p.pos for p in parts])
    c = (allp.max(0) + allp.min(0)) / 2 if center is None else np.asarray(center, float)
    r = np.linalg.norm(allp - c, axis=1).max() * 1.05 if radius is None else radius
    fbo = ctx.simple_framebuffer((size, size), samples=8)
    res = ctx.simple_framebuffer((size, size))
    ctx.enable(moderngl.DEPTH_TEST)
    if cull:
        ctx.enable(moderngl.CULL_FACE)
    gl = []
    for p in parts:
        img = p.image.convert("RGBA")
        tex = ctx.texture(img.size, 4, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = 16.0
        data = np.concatenate([p.pos - c, p.normal, p.uv], 1)[p.tris.ravel()].astype("f4")
        vao = ctx.vertex_array(prog, [(ctx.buffer(data.tobytes()), "3f 3f 2f", "in_pos", "in_n", "in_uv")])
        gl.append((tex, vao))
    prog["u_flat"].value = 1.0 if flat else 0.0
    sheet = Image.new("RGB", (size * len(views), size))
    flip = np.diag([-1.0, 1.0, 1.0]) if mirror_x else np.eye(3)
    for col, (yaw, pitch) in enumerate(views):
        # yaw 0: camera on +z looking at the face; x to the right of the picture is -x of a
        # right-handed figure seen from the front
        R = _rot(np.radians(yaw), np.radians(pitch)) @ flip
        m = np.eye(4)
        m[:3, :3] = R / r
        m[2, :3] *= -0.5
        prog["u_mvp"].write(m.T.astype("f4").tobytes())
        prog["u_rot"].write(R.T.astype("f4").tobytes())
        fbo.use()
        fbo.clear(*bg, depth=1.0)
        for tex, vao in gl:
            tex.use(0)
            vao.render(moderngl.TRIANGLES)
        ctx.copy_framebuffer(res, fbo)
        im = Image.frombytes("RGB", (size, size), res.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
        sheet.paste(im, (col * size, 0))
    ctx.release()
    return sheet
