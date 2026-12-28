"""Texture importance from in-game camera poses.

Renders a track (static geometry, trees, the layout's props) from every camera
pose logged by scripts/drive.ps1 (camera world + projection matrices read from
game memory) and measures per texture:
  share        - share of all screen pixels it covers over the lap
  need2_share  - share of pixels where it is magnified (rho < 1 texel/pixel),
                 i.e. where a 2x upscale shows more detail
  need4_share  - share with rho < 0.5, where a 4x upscale still adds detail
rho = texels per screen pixel along the worse screen axis (mip selection metric),
measured at the target resolution (default native 4K).
Materials with alpha are alpha-tested against their real texture, so fences and
foliage don't hide what is behind them.

Usage:
  python -m fo2.coverage --geom track_geom.w32 --log log.csv --textures DIR --out OUT [--layout a]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

from fo2.w32 import detail_texture, read_w32, surface_triangles

VERT = """
#version 330
uniform mat4 u_vp;
uniform vec2 u_size;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    vec4 c = u_vp * vec4(in_pos, 1.0);
    c.z = 2.0 * c.z - c.w;          // D3D depth [0,w] -> GL [-w,w]
    gl_Position = c;
    v_uv = in_uv;
}
"""
FRAG = """
#version 330
uniform sampler2D u_tex;
uniform vec2 u_size;
uniform int u_id;
uniform bool u_alpha_test;
in vec2 v_uv;
layout(location = 0) out int o_tex;
layout(location = 1) out float o_rho;
void main() {
    if (u_alpha_test && texture(u_tex, v_uv).a < 0.5) discard;
    vec2 t = v_uv * u_size;         // UV in texels
    o_tex = u_id;
    o_rho = max(length(dFdx(t)), length(dFdy(t)));
}
"""

# Prop flags hold one bit per layout the prop appears in (seen on city1/a:
# 0x2000, 0x4000, 0x8000 in all combinations).
LAYOUT_FLAG = {"a": 0x2000, "b": 0x4000, "c": 0x8000}


def tex_key(name: str) -> str:
    return Path(name.replace("\\", "/")).stem.lower()


def geometry_parts(w, layout: str):
    """(surface id, 4x4 matrix or None) for static surfaces, trees and the layout's props."""
    for si in sorted(set(w.static_surfaces)):
        yield si, None
    for t in w.trees:
        # trunk and branch surfaces are per tree and already in world space
        # (checked on city1); the shared leaf surface uses the vegetation
        # stream (type 3), which surface_triangles can't decode and skips
        for si in t.surfaces:
            yield si, None
    flag = LAYOUT_FLAG.get(layout, 0)
    for p in w.props:
        if not p.models or (flag and not p.flags & flag):
            continue
        model = w.models[p.models[0]]  # LOD 0
        for si in model.surfaces:
            yield si, p.matrix


def load_mesh(geom: Path, layout: str):
    """Triangles grouped by (texture, alpha-tested): list of (name, alpha, pos (N,3), uv (N,2))."""
    w = read_w32(geom)
    groups: dict[tuple[str, bool], tuple[list, list]] = {}
    skipped = 0
    for si, matrix in geometry_parts(w, layout):
        mat = w.materials[w.surfaces[si].material]
        tname, channel = detail_texture(mat)
        tri = surface_triangles(w, si, channel)
        if tri is None:
            skipped += 1
            continue
        p, t = tri
        if matrix is not None:
            p = p @ matrix[:3, :3] + matrix[3, :3]
        g = groups.setdefault((tex_key(tname or "none"), mat.alpha != 0), ([], []))
        g[0].append(p.reshape(-1, 3))
        g[1].append(t.reshape(-1, 2))
    shown = sum(1 for p in w.props if p.flags & LAYOUT_FLAG.get(layout, 0xFFFF))
    out = [(k[0], k[1], np.concatenate(v[0]).astype("f4"), np.concatenate(v[1]).astype("f4")) for k, v in groups.items()]
    tris = sum(len(g[2]) for g in out) // 3
    print(f"{geom.name}: {len(w.static_surfaces)} static surfaces, {len(w.trees)} trees, "
          f"{shown}/{len(w.props)} props in layout {layout}, {skipped} surfaces skipped, {tris} triangles")
    return out


def find_texture(dirs: list[Path], name: str) -> Path | None:
    for d in dirs:
        for ext in (".dds", ".tga"):
            p = d / f"{name}{ext}"
            if p.exists():
                return p
    return None


def read_log(path: Path):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            cam = np.array([float(row[f"Cam{i}"]) for i in range(16)], "f8").reshape(4, 4)
            proj = np.array([float(row[f"Proj{i}"]) for i in range(16)], "f8").reshape(4, 4)
            yield row, cam, proj


def id_colours(n: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    c = rng.integers(40, 256, size=(n + 1, 3), dtype=np.uint8)
    c[0] = 0
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--textures", type=Path, nargs="+", required=True, help="folders with the area's textures")
    ap.add_argument("--out", type=Path, required=True)
    # target output: native 4K (texel density is measured at this resolution)
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--previews", type=int, default=12, help="frames to save as side-by-side images")
    ap.add_argument("--layout", default="a", help="track layout a/b/c (selects props)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    groups = load_mesh(a.geom, a.layout)
    names = sorted({g[0] for g in groups})
    ids = {n: i + 1 for i, n in enumerate(names)}  # 0 = background

    ctx = moderngl.create_standalone_context(backend="egl")
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    sizes: dict[str, tuple[int, int]] = {}
    gltex: dict[str, moderngl.Texture] = {}
    white = ctx.texture((1, 1), 4, b"\xff\xff\xff\xff")
    missing = []
    for n in names:
        f = find_texture(a.textures, n)
        if f is None:
            missing.append(n)
            sizes[n] = (256, 256)
            continue
        img = Image.open(f).convert("RGBA")
        sizes[n] = img.size
        t = ctx.texture(img.size, 4, img.tobytes())
        t.build_mipmaps()
        t.repeat_x = t.repeat_y = True
        gltex[n] = t
    if missing:
        print(f"textures not found ({len(missing)}): {missing[:12]}")

    draws = []
    for name, alpha, pos, uv in groups:
        vbo = ctx.buffer(np.concatenate([pos, uv], axis=1).tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "3f 2f", "in_pos", "in_uv")])
        draws.append((name, alpha and name in gltex, vao))

    W, H = a.width, a.height
    t_tex = ctx.texture((W, H), 1, dtype="i4")
    t_rho = ctx.texture((W, H), 1, dtype="f4")
    fbo = ctx.framebuffer([t_tex, t_rho], ctx.depth_renderbuffer((W, H)))
    fbo.use()
    ctx.enable(moderngl.DEPTH_TEST)

    n = len(names) + 1
    pixels = np.zeros(n, "f8")
    need2 = np.zeros(n, "f8")
    need4 = np.zeros(n, "f8")
    colours = id_colours(len(names))
    rows = list(read_log(a.log))
    preview_at = set(np.linspace(0, len(rows) - 1, min(a.previews, len(rows))).astype(int).tolist())
    zero = np.zeros((H, W), "i4").tobytes()

    for k, (row, cam, proj) in enumerate(rows):
        view = np.linalg.inv(cam)  # row-vector convention: clip = [p 1] @ view @ proj
        prog["u_vp"].write((view @ proj).astype("f4").tobytes())  # row-major bytes = GL transpose
        fbo.clear()
        t_tex.write(zero)
        for name, alpha_test, vao in draws:
            (gltex.get(name) or white).use(0)
            prog["u_tex"].value = 0
            prog["u_size"].value = sizes[name]
            prog["u_id"].value = ids[name]
            prog["u_alpha_test"].value = alpha_test
            vao.render(moderngl.TRIANGLES)
        idimg = np.frombuffer(t_tex.read(), "i4").reshape(H, W)[::-1]
        rho = np.frombuffer(t_rho.read(), "f4").reshape(H, W)[::-1]
        flat = idimg.ravel()
        pixels += np.bincount(flat, minlength=n)
        need2 += np.bincount(flat, weights=(rho < 1.0).ravel(), minlength=n)
        need4 += np.bincount(flat, weights=(rho < 0.5).ravel(), minlength=n)

        if k in preview_at:
            render = Image.fromarray(colours[idimg]).resize((1280, 720), Image.NEAREST)
            shot_file = a.log.parent / row["File"] if row.get("File") else None
            shot = (Image.open(shot_file).convert("RGB").resize((1280, 720)) if shot_file and shot_file.is_file()
                    else render)  # synthetic pose: no screenshot
            mag = np.clip(1.0 / np.maximum(rho, 1e-6), 1, 4)
            heat = (np.stack([(mag - 1) / 3, 1 - (mag - 1) / 3, np.zeros_like(mag)], -1) * 255).astype(np.uint8)
            heat[idimg == 0] = 0
            heat = Image.fromarray(heat).resize((1280, 720), Image.NEAREST)
            sheet = Image.new("RGB", (2560, 1440))
            sheet.paste(shot, (0, 0))
            sheet.paste(render, (1280, 0))
            sheet.paste(Image.blend(shot, render, 0.5), (0, 720))
            sheet.paste(heat, (1280, 720))
            sheet.save(a.out / f"preview_{int(row['Frame']):04d}.jpg", quality=88)

    total = pixels[1:].sum()
    order = np.argsort(-pixels[1:]) + 1
    with open(a.out / "coverage.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["texture", "width", "height", "share", "need2_share", "need4_share", "pixels"])
        for i in order:
            name = names[i - 1]
            wh = sizes[name]
            wr.writerow([name, wh[0], wh[1], f"{pixels[i] / total:.6f}",
                         f"{need2[i] / total:.6f}", f"{need4[i] / total:.6f}", int(pixels[i])])
    print(f"{len(rows)} frames at {W}x{H}; background {pixels[0] / pixels.sum():.1%}; wrote {a.out / 'coverage.csv'}")


if __name__ == "__main__":
    main()
