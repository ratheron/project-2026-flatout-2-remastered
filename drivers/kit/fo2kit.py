"""FlatOut 2 driver kit for Blender 4.5 (also imports in plain Python with numpy + Pillow, then without the bpy parts).

VIEW SPACE (everything here): X = right in the front picture, Y = up, Z = towards the camera of the front picture, metres.
The character's own left is at +X. In Blender the same model stands as (X, -Z, Y): Z up, face towards -Y.
The game's files are mirrored (left-handed); load/export convert, never flip anything yourself.
Pictures: every orthographic T-pose view is a 2.0 m wide square; its centre is FRAME[gender] (x, y, z in view space).
"""
import re, sys, struct
from pathlib import Path
import numpy as np
K = Path(__file__).resolve().parent; sys.path.insert(0, str(K))
from bgm import read_bgm, write_bgm, surface_mesh, replace_surface, layout
try: import bpy
except ImportError: bpy = None

BONES = ["lower_torso", "upper_leg_l", "lower_leg_l", "upper_leg_r", "lower_leg_r", "upper_torso", "head", "upper_arm_l", "lower_arm_l", "upper_arm_r", "lower_arm_r"]
PARENT = [-1, 0, 1, 0, 3, 0, 5, 5, 7, 5, 9]
FRAME = {"male": (0., -.1860, .0162), "female": (0., -.0004, .0005)}
SKIN = {"playerman": "male_1", "jack": "male_2", "jason": "male_3", "ray": "male_4", "frank": "male_5", "playerwoman": "female_1", "sofia": "female_2", "katie": "female_3", "sally": "female_4"}
MIR = np.array([-1., 1., 1.])

def joints(gender):
    """(11,3) joint positions (view space) = pivots of the bones"""
    t = (K / f"{gender}_bones.ini").read_text().split("Segments")[0]
    return np.array([[float(v) for v in m.split(",")] for m in re.findall(r"Position\s*=\s*\{([^}]*)\}", t)][:11]) * MIR

def load(path):
    """dict(pos, normal, uv (v down, 0 = top of the picture), tris, W (N,11) bone weights) of a .bgm driver"""
    b = read_bgm(path); v, t = surface_mesh(b, 0); l = layout(b, 0)
    by = np.ascontiguousarray(v[:, l["color"]]).view(np.uint8).reshape(-1, 4).astype(int); W = np.zeros((len(v), 11)); r = np.arange(len(v))
    np.add.at(W, (r, by[:, 0]), by[:, 1] / 255.); np.add.at(W, (r, by[:, 2]), by[:, 3] / 255.)
    return dict(pos=v[:, :3] * MIR, normal=v[:, l["normal"]:l["normal"] + 3] * MIR, uv=v[:, l["uv0"]:l["uv0"] + 2].copy(), tris=t[:, ::-1].copy(), W=W)

def base(gender):
    """the game's smoothed body incl. its old head: the reference for proportions, hands and bone weights"""
    return load(K / f"base_{gender}.bgm")

def current(name):
    """today's model of a character (old body + MakeHuman head, eyes, hair) and its texture path; "part": 0 body, 1 head, 2 neck/eyes, 3 hair"""
    s = SKIN[name]; m = load(K / f"current/{s}.bgm"); u, v = (m["uv"] * 2048).T
    m["part"] = np.where(v < 1024, 0, np.where(u < 568, 1, np.where((v >= 1536) & (u >= 1554), 2, 3))); return m, K / f"current/{s}.png"

def closest_weights(pos, gender, src=None, k=6, tris=None, smooth=6):
    """bone weights for new vertices from the base body: inverse-distance mean of the nearest base vertices, smoothed over the new mesh"""
    s = src or base(gender); out = np.zeros((len(pos), 11)); P = s["pos"]
    for i in range(0, len(pos), 2000):
        d = np.linalg.norm(pos[i:i + 2000, None] - P[None], axis=2); n = np.argpartition(d, k, axis=1)[:, :k]; w = 1 / (np.take_along_axis(d, n, 1) + 1e-4) ** 2; out[i:i + 2000] = (s["W"][n] * w[..., None]).sum(1) / w.sum(1)[:, None]
    if tris is not None and smooth:
        key = np.unique(np.round(pos, 5), axis=0, return_inverse=True)[1].ravel(); e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]); a, b = key[e].T; n = key.max() + 1; W = np.zeros((n, 11)); c = np.zeros(n); np.add.at(W, key, out); np.add.at(c, key, 1); W /= c[:, None]
        for _ in range(smooth):
            S = np.zeros_like(W); c = np.zeros(n); np.add.at(S, a, W[b]); np.add.at(S, b, W[a]); np.add.at(c, a, 1); np.add.at(c, b, 1); W = np.where(c[:, None] > 0, .5 * W + .5 * S / np.maximum(c, 1)[:, None], W)
        out = W[key]
    return out

def two(W):
    """keep the two largest weights, as the game stores them: ids a,b and byte weights"""
    o = np.argsort(-W, 1, kind="stable"); r = np.arange(len(W)); a, b = o[:, 0], o[:, 1]; wa, wb = W[r, a], W[r, b]; q = np.clip(np.rint(255 * wa / np.maximum(wa + wb, 1e-9)), 128, 255).astype(int); return a, q, np.where(q == 255, a, b), 255 - q

def rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]

POSES = {   # joint rotations (parent space); "seat" is close to how the drivers sit in the car, head bowed, hands on the wheel
 "seat": {1: rot("x", -82), 3: rot("x", -82), 2: rot("x", 62), 4: rot("x", 62), 5: rot("x", 6), 6: rot("x", 14), 7: rot("y", -62) @ rot("z", -38), 9: rot("y", 62) @ rot("z", 38), 8: rot("y", -28), 10: rot("y", 28)},
 "arms_up": {7: rot("z", 60), 9: rot("z", -60), 8: rot("z", 45), 10: rot("z", -45), 6: rot("y", 35)}, "walk": {1: rot("x", -35), 3: rot("x", 25), 4: rot("x", 50), 7: rot("z", -75), 9: rot("z", 75), 6: rot("y", -30)}}

def pose(m, name, gender):
    """vertices and normals of m in a pose, skinned exactly like the game (two bones, linear)"""
    J = joints(gender); R = [None] * 11; T = [None] * 11
    for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        L = POSES[name].get(i, np.eye(3)); p = PARENT[i]
        if p < 0: R[i] = L; T[i] = J[i] - L @ J[i]
        else: R[i] = R[p] @ L; q = R[p] @ J[i] + T[p]; T[i] = q - R[i] @ J[i]
    a, wa, b, wb = two(m["W"]); R, T = np.array(R), np.array(T); f = lambda i, x, t: np.einsum("nij,nj->ni", R[i], x) + (T[i] if t else 0); wa, wb = wa[:, None] / 255., wb[:, None] / 255.
    n = f(a, m["normal"], 0) * wa + f(b, m["normal"], 0) * wb; return dict(m, pos=f(a, m["pos"], 1) * wa + f(b, m["pos"], 1) * wb, normal=n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None])

def check(m, gender):
    """list of problems with an array model"""
    e = []; P = m["pos"]; B = base(gender)["pos"]; n = len(P); t = len(m["tris"])
    if n > 65000: e.append(f"too many vertices: {n} (limit 65000)")
    if t > 65400: e.append(f"too many triangles: {t} (limit 65400)")
    if not np.isfinite(P).all() or not np.isfinite(m["uv"]).all(): e.append("nan in the data")
    if (m["uv"] < -1e-4).any() or (m["uv"] > 1.0001).any(): e.append("uv outside 0..1")
    lo, hi = B.min(0) - (.03, .02, .06), B.max(0) + (.03, .05, .06)
    for i, x in enumerate("xyz"):
        if P[:, i].min() < lo[i] or P[:, i].max() > hi[i]: e.append(f"{x} range {P[:, i].min():.3f}..{P[:, i].max():.3f} leaves {lo[i]:.3f}..{hi[i]:.3f}")
    top = {"male": .745, "female": .900}[gender]
    if P[:, 1].max() > top: e.append(f"top of the hair {P[:, 1].max():.3f} above {top}: it would go through the car roofs")
    if np.abs(m["W"].sum(1) - 1).max() > .02: e.append("weights don't sum to 1")
    return e

def export(m, out, gender):
    """write the array model as a .bgm for the game; returns the problems found"""
    e = check(m, gender); src = K / f"base_{gender}.bgm"; b = read_bgm(src); l = layout(b, 0); st = b.streams[b.surfaces[0].streams[0][0]].stride // 4; v = np.zeros((len(m["pos"]), st), np.float32); v[:, :3] = m["pos"] * MIR; v[:, l["normal"]:l["normal"] + 3] = m["normal"] * MIR; v[:, l["uv0"]:l["uv0"] + 2] = m["uv"]
    a, qa, c, qc = two(m["W"]); v[:, l["color"]] = np.ascontiguousarray(np.stack([a, qa, c, qc], 1).astype(np.uint8)).view("<f4").ravel(); replace_surface(b, 0, v, m["tris"][:, ::-1]); Path(out).parent.mkdir(parents=True, exist_ok=True); write_bgm(b, out); return e

# ---- Blender ------------------------------------------------------------------------------------------------
def to_blender(m, name, image=None, faces=None):
    """array model -> object with UVs, custom normals and one vertex group per bone (faces = bool mask of triangles)"""
    t = m["tris"] if faces is None else m["tris"][faces]; use = np.unique(t); re_ = np.full(len(m["pos"]), -1); re_[use] = np.arange(len(use)); t = re_[t]; p = m["pos"][use]; p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1); n = m["normal"][use]; n = np.stack([n[:, 0], -n[:, 2], n[:, 1]], 1)
    me = bpy.data.meshes.new(name); me.from_pydata(p.tolist(), [], t.tolist()); uv = me.uv_layers.new(name="uv"); li = np.array([l.vertex_index for l in me.loops]); q = m["uv"][use][li]; uv.data.foreach_set("uv", np.stack([q[:, 0], 1 - q[:, 1]], 1).ravel().astype(np.float32)); me.normals_split_custom_set_from_vertices(n.tolist())
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); W = m["W"][use]
    for i, g in enumerate(BONES):
        vg = ob.vertex_groups.new(name=g)
        for k in np.where(W[:, i] > .002)[0]: vg.add([int(k)], float(W[k, i]), "REPLACE")
    if image: me.materials.append(material(name, image))
    return ob

def material(name, image):
    """texture times the game's flat light; alpha below 0.5 is cut out"""
    im = bpy.data.images.load(str(image), check_existing=True); mt = bpy.data.materials.new(name); mt.use_nodes = True; N, L = mt.node_tree.nodes, mt.node_tree.links; N.clear(); tx = N.new("ShaderNodeTexImage"); tx.image = im; g = N.new("ShaderNodeNewGeometry"); d = N.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"; d.inputs[1].default_value = (-.25, -.85, .45); mr = N.new("ShaderNodeMapRange"); mr.inputs[1].default_value = 0; mr.inputs[2].default_value = 1; mr.inputs[3].default_value = .62; mr.inputs[4].default_value = 1.; em = N.new("ShaderNodeEmission"); tr = N.new("ShaderNodeBsdfTransparent"); mx = N.new("ShaderNodeMixShader"); gt = N.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = .5; o = N.new("ShaderNodeOutputMaterial")
    L.new(g.outputs["Normal"], d.inputs[0]); L.new(d.outputs["Value"], mr.inputs[0]); L.new(mr.outputs[0], em.inputs["Strength"]); L.new(tx.outputs["Color"], em.inputs["Color"]); L.new(tx.outputs["Alpha"], gt.inputs[0]); L.new(gt.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], o.inputs[0]); return mt

def from_blender(objs):
    """objects -> one array model (triangulated, modifiers applied, one vertex per corner normal/uv, weights from the vertex groups)"""
    dg = bpy.context.evaluated_depsgraph_get(); C = []; T = []; k = 0
    for ob in objs:
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); me.calc_loop_triangles(); M = np.array(ob.matrix_world); vi = np.array([l.vertex_index for l in me.loops]); co = np.array([v.co[:] for v in me.vertices]); co = co @ M[:3, :3].T + M[:3, 3]; no = np.array([n.vector[:] for n in me.corner_normals]) @ np.linalg.inv(M[:3, :3]); no /= np.maximum(np.linalg.norm(no, axis=1), 1e-9)[:, None]; uv = np.zeros(2 * len(vi), np.float32); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2); W = np.zeros((len(co), 11)); ix = {g.index: BONES.index(g.name) for g in ob.vertex_groups if g.name in BONES}
        for v in me.vertices:
            for g in v.groups:
                if g.group in ix: W[v.index, ix[g.group]] = g.weight
        W /= np.maximum(W.sum(1), 1e-9)[:, None]; tr = np.array([t.loops[:] for t in me.loop_triangles]); d = np.concatenate([co[vi], no, uv, W[vi]], 1); C.append(d); T.append(tr + k); k += len(d); ev.to_mesh_clear()
    d = np.concatenate(C); t = np.concatenate(T); key = np.concatenate([np.round(d[:, :3], 6), np.round(d[:, 3:6], 3), np.round(d[:, 6:8], 6)], 1); _, f, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); d = d[f]; t = inv.ravel()[t]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    v = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1); return dict(pos=v(d[:, :3]), normal=v(d[:, 3:6]), uv=np.stack([d[:, 6], 1 - d[:, 7]], 1), tris=t, W=d[:, 8:])

def render(objs, out, gender, view="front", size=1000, width=2.0, center=None, samples=12):
    """orthographic picture (view: front, back, left, right, 34, 34l or a yaw in degrees) with the framing of the T-pose pictures.
    width/center (view space) zoom in, e.g. the head: width=.42, center=(0,.60,.02) male / (0,.76,-.01) female"""
    import mathutils
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = samples; s.cycles.use_denoising = False; s.cycles.max_bounces = 0; s.cycles.transparent_max_bounces = 24; s.render.resolution_x = s.render.resolution_y = size; s.render.resolution_percentage = 100; s.view_settings.view_transform = "Standard"; s.render.film_transparent = False; s.render.image_settings.file_format = "PNG"
    w = s.world or bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.2159, .2159, .2159, 1)
    cam = bpy.data.objects.get("kitcam") or bpy.data.objects.new("kitcam", bpy.data.cameras.new("kitcam")); (cam.name in s.collection.objects) or s.collection.objects.link(cam); cam.data.type = "ORTHO"; cam.data.ortho_scale = width; cam.data.clip_end = 20; s.camera = cam
    a = np.radians({"front": 0, "left": 90, "back": 180, "right": -90, "34": 35, "34l": -35}.get(view, view)); c = np.array(center or FRAME[gender], float); d = np.array([np.sin(a), 0, np.cos(a)]); e = c + d * 5; f = lambda p: mathutils.Vector((p[0], -p[2], p[1])); cam.location = f(e); cam.rotation_euler = (f(c) - f(e)).to_track_quat("-Z", "Y").to_euler()
    keep = set(o.name for o in objs); old = {o: o.hide_render for o in s.objects}
    for o in s.objects: o.hide_render = o.type == "MESH" and o.name not in keep
    s.render.filepath = str(out); bpy.ops.render.render(write_still=True)
    for o, h in old.items(): o.hide_render = h

def posed(m, name, gender, image):
    """a posed copy of an array model as an object (to look at joints, collar and hair)"""
    return to_blender(pose(m, name, gender), f"pose_{name}", image)
