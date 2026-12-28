"""Pictures of the game's cars in all their paints, for the split-screen menu (scripts/split-cars.ps1).

blender -b -P carpics.py -- <originals> <textures as png> <out> <width> <height> <samples> <car>:<paint>[,<paint>] ...

The models are the ones the game shows in its own garage (data/menu/cars/menucar_<car>.bgm, a finished car with wheels
and a painted shadow on the ground) with its 1024 pixel paints. The camera stands where it stood for the game's own
small pictures (car_icons.dds): nose to the lower right, seen from above. Every car fills its picture. FO2_GPU=1
renders on the graphics card.
"""
import os
import sys, math, time
from pathlib import Path
import numpy as np, bpy, mathutils
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fo2.bgm import read_bgm, surface_mesh, layout
a = sys.argv[sys.argv.index('--') + 1:]; SRC, PNG, OUT = (Path(x).resolve() for x in a[:3]); W, H, SAMPLES = (int(x) for x in a[3:6]); jobs = a[6:]
OUT.mkdir(parents=True, exist_ok=True)
ASPECT = 1.795                                            # the shape the picture has in the menu
GAIN = 2.6                                                # the paint files are darker than the cars in the game's light
YAW, PITCH = 40, 24                                       # as the game's own small pictures: nose to the lower right, seen from above

bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene
s.render.engine = 'CYCLES'; s.cycles.samples = SAMPLES; s.cycles.use_denoising = True; s.cycles.transparent_max_bounces = 16; s.cycles.max_bounces = 5
s.render.use_persistent_data = False                      # it would keep every paint in the memory of the graphics card
if os.environ.get('FO2_GPU'):
  p = bpy.context.preferences.addons['cycles'].preferences
  for kind in ('OPTIX', 'CUDA', 'HIP'):
    try:
        p.compute_device_type = kind; p.get_devices()
        if any(d.type == kind for d in p.devices):
            for d in p.devices: d.use = d.type == kind
            s.cycles.device = 'GPU'; s.cycles.denoiser = 'OPTIX' if kind == 'OPTIX' else 'OPENIMAGEDENOISE'; print('renders on', kind); break
    except TypeError: pass
s.render.resolution_x, s.render.resolution_y = W, H; s.render.pixel_aspect_x = 1; s.render.pixel_aspect_y = max(1, (W / H) / ASPECT); s.render.pixel_aspect_x = max(1, ASPECT / (W / H))
s.render.film_transparent = True; s.view_settings.view_transform = 'Standard'; s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'

# light: a bright sky, darker towards the ground, a soft sun from the front left, two long lamps for the shine on the paint
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; bg = N['Background']
tc = N.new('ShaderNodeTexCoord'); sp = N.new('ShaderNodeSeparateXYZ'); cr = N.new('ShaderNodeValToRGB'); L.new(tc.outputs['Generated'], sp.inputs[0]); L.new(sp.outputs['Z'], cr.inputs[0]); L.new(cr.outputs[0], bg.inputs[0])
e = cr.color_ramp.elements; e[0].position = 0.0; e[0].color = (.10, .095, .09, 1); e[1].position = 1; e[1].color = (.95, 1, 1.08, 1); m = e.new(.12); m.color = (.62, .60, .57, 1); m = e.new(.02); m.color = (.16, .15, .14, 1); bg.inputs[1].default_value = .75
def light(kind, name, energy, at, **k):
    d = bpy.data.lights.new(name, kind); d.energy = energy
    for n, v in k.items(): setattr(d, n, v)
    o = bpy.data.objects.new(name, d); s.collection.objects.link(o); o.location = at; o.rotation_euler = (mathutils.Vector((0, 0, .5)) - o.location).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False; return o
light('SUN', 'sun', 3.6, (-2.0, -5, 6), angle=.12, color=(1, .97, .92))
light('AREA', 'long', 70, (-4.5, -1.5, 3.4), shape='RECTANGLE', size=6, size_y=1.0)
light('AREA', 'rim', 40, (3.5, 4.5, 3.0), shape='RECTANGLE', size=5, size_y=1.0)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); s.collection.objects.link(cam); s.camera = cam; cam.data.lens = 85; cam.data.sensor_width = 36; cam.data.clip_end = 200

def image(name):
    f = PNG / "data/cars/shared" / (Path(name).stem + ".png"); return bpy.data.images.load(str(f), check_existing=True) if f.exists() else None
def material(m, skin):
    mt = bpy.data.materials.new(m.name); mt.use_nodes = True; n, l = mt.node_tree.nodes, mt.node_tree.links; b = n['Principled BSDF']; t = n.new('ShaderNodeTexImage')
    body = m.textures[0].lower().startswith('skin'); t.image = skin if body else image(m.textures[0]); t.interpolation = 'Cubic' if body else 'Linear'
    if not t.image: print('no picture', m.textures[0]); return mt
    b.inputs['Specular IOR Level'].default_value = .4; b.inputs['Roughness'].default_value = .55; mu = n.new('ShaderNodeMix'); mu.data_type = 'RGBA'; mu.blend_type = 'MULTIPLY'; mu.clamp_result = True; mu.inputs[0].default_value = 1; mu.inputs[7].default_value = (GAIN, GAIN, GAIN, 1); l.new(t.outputs[0], mu.inputs[6]); l.new(mu.outputs[2], b.inputs['Base Color'])
    if m.name == 'groundplane':                             # only the shadow the game has painted under its cars
        b.inputs['Specular IOR Level'].default_value = 0; b.inputs['Roughness'].default_value = 1; l.new(t.outputs[1], b.inputs['Alpha'])
        n.remove(b); em = n.new('ShaderNodeEmission'); em.inputs[0].default_value = (0, 0, 0, 1); tr = n.new('ShaderNodeBsdfTransparent'); mx = n.new('ShaderNodeMixShader'); l.new(t.outputs[1], mx.inputs[0]); l.new(tr.outputs[0], mx.inputs[1]); l.new(em.outputs[0], mx.inputs[2]); l.new(mx.outputs[0], n['Material Output'].inputs[0]); return mt
    if body:                                                # the file's alpha says how much the paint shines
        b.inputs['Roughness'].default_value = .42; b.inputs['Specular IOR Level'].default_value = .3; b.inputs['Coat Roughness'].default_value = .08; k = n.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = .3; l.new(t.outputs[1], k.inputs[0]); l.new(k.outputs[0], b.inputs['Coat Weight'])
    elif m.name.startswith('window'): b.inputs['Base Color'].default_value = (.01, .014, .018, 1); l.remove(b.inputs['Base Color'].links[0]); b.inputs['Roughness'].default_value = .04; b.inputs['Specular IOR Level'].default_value = .5; b.inputs['Alpha'].default_value = .5; return mt
    elif m.name == 'rim': b.inputs['Roughness'].default_value = .32; b.inputs['Metallic'].default_value = .35
    if m.alpha: l.new(t.outputs[1], b.inputs['Alpha'])
    return mt

def load(car):
    b = read_bgm(SRC / f'data/menu/cars/menucar_{car}.bgm'); obs = []; box = []
    for si in b.model_surfaces[0] if len(b.model_surfaces) == 1 else range(len(b.surfaces)):
        su = b.surfaces[si]; v, t = surface_mesh(b, si); l = layout(b, si); m = b.materials[su.material]
        if not len(t): continue
        P = np.stack([v[:, 0], v[:, 2], v[:, 1]], 1)       # the game is left-handed, y up; here z up: the swap mirrors it back
        nn = v[:, l["normal"]:l["normal"] + 3]; NN = np.stack([nn[:, 0], nn[:, 2], nn[:, 1]], 1); g = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); d = (g * NN[t].sum(1)).sum(1)
        t = np.where((d < 0)[:, None], t[:, [0, 2, 1]], t)   # wind every triangle the way its normals point
        me = bpy.data.meshes.new(m.name); me.from_pydata(P.tolist(), [], t.tolist()); uv = me.uv_layers.new(); li = np.array([x.vertex_index for x in me.loops]); q = v[:, l['uv0']:l['uv0'] + 2][li]
        uv.data.foreach_set('uv', np.stack([q[:, 0], 1 - q[:, 1]], 1).ravel().astype(np.float32)); me.normals_split_custom_set_from_vertices(NN.tolist())
        o = bpy.data.objects.new(m.name, me); s.collection.objects.link(o); o['mat'] = su.material; obs.append(o)
        if m.name != 'groundplane': box.append(P)
        else: o.visible_diffuse = o.visible_glossy = o.visible_shadow = False
    return b, obs, np.concatenate(box)

def frame(P):                                             # every car equally large in its picture, with room for the shadow below
    y, z = math.radians(YAW), math.radians(PITCH); d = mathutils.Vector((math.sin(y) * math.cos(z), math.cos(y) * math.cos(z), math.sin(z))); q = (-d).to_track_quat('-Z', 'Y'); cam.rotation_euler = q.to_euler()
    R = np.array(q.to_matrix()); k = cam.data.sensor_width / cam.data.lens / 2; c = (P.min(0) + P.max(0)) / 2; dist = 12.0
    for _ in range(30):
        x = (P - (c + np.array(d) * dist)) @ R; u, v = x[:, 0] / -x[:, 2] / k, x[:, 1] / -x[:, 2] / k * ASPECT
        c = c + R @ np.array([(u.max() + u.min()) / 2 * dist * k, ((v.max() + v.min()) / 2 - .06) * dist * k / ASPECT, 0]); dist *= max((u.max() - u.min()) / 2 / .93, (v.max() - v.min()) / 2 / .87)
    cam.location = c + np.array(d) * dist

def tidy(path):
    """The denoiser leaves the alpha of glass one looks through noisy, and the empty pixels next to the car are black."""
    im = bpy.data.images.load(str(path)); im.alpha_mode = 'CHANNEL_PACKED'; p = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(p); p = np.pad(p.reshape(H, W, 4), ((14, 14), (14, 14), (0, 0))); c, a = p[..., :3], p[..., 3]
    near = [np.roll(a, (y, x), (0, 1)) for y in range(-2, 3) for x in range(-2, 3)]; soft = np.max(near, 0) < .98; mean = np.mean(near, 0); soft &= mean > .04
    lin = c ** 2.2 * a[..., None]; c[soft] = np.clip(lin[soft] / mean[soft][:, None], 0, 1) ** (1 / 2.2); a[soft] = mean[soft]
    a[:14 + int(.08 * H)] *= np.clip(np.arange(-14, int(.08 * H)) / (.08 * H), 0, 1)[:, None]      # the shadow ends softly below the car, not at the border
    full = a > .02; c[~full] = 0
    for _ in range(12):                                   # their colour goes outwards, else the edge gets dark in smaller sizes
        n = sum(np.roll(full, d, x).astype(np.float32) for x in (0, 1) for d in (1, -1)); q = sum(np.roll(c, d, x) for x in (0, 1) for d in (1, -1)); new = ~full & (n > 0)
        c[new] = q[new] / n[new][:, None]; full |= new
    im.pixels.foreach_set(p[14:-14, 14:-14].ravel()); im.filepath_raw = str(path); im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)

for job in jobs:
    car, paints = job.split(':'); b, obs, P = load(car); frame(P)
    for paint in paints.split(','):
        if (OUT / f'car_{car}_{paint}.png').exists(): continue
        t0 = time.time(); skin = bpy.data.images.load(str(PNG / f"data/menu/cars/car_{car}/skin{paint}.png"))
        mats = [material(m, skin) for m in b.materials]
        for o in obs: o.data.materials.clear(); o.data.materials.append(mats[o['mat']])
        raw = OUT.parent / 'raw.png'; s.render.filepath = str(raw); bpy.ops.render.render(write_still=True); t1 = time.time(); tidy(raw); raw.replace(OUT / f'car_{car}_{paint}.png'); print(f'car {car} paint {paint}: {t1 - t0:.1f} + {time.time() - t1:.1f} s', flush=True)
        for m in mats: bpy.data.materials.remove(m)
        bpy.data.images.remove(skin)
    for o in obs: me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
