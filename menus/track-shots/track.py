# renders a track layout from any camera: colour + depth along the view axis (GPU, EGL)
import sys, re, json, io, os
sys.path.insert(0, os.path.expanduser('~/fo2work/menupart/gl')); sys.path.insert(0, os.path.expanduser('~/repos/project-2026-flatout-2-remastered/python'))
import numpy as np, moderngl
from pathlib import Path
from PIL import Image
from fo2.coverage import find_texture, tex_key, LAYOUT_FLAG
from fo2.w32 import read_w32, surface_triangles, detail_texture, _vertex_layout, VERTEX_COLOR
W = Path(os.path.expanduser('~/fo2work'))
VERT = '''#version 330
uniform mat4 u_vp; in vec3 in_pos; in vec2 in_uv; in vec2 in_lm; in vec3 in_col; out vec2 v_lm; out vec3 v_col; out vec2 v_uv; out vec3 v_pos; out float v_d;
void main(){ vec4 c = u_vp * vec4(in_pos, 1.0); v_d = c.w; c.z = 2.0*c.z - c.w; gl_Position = c; v_uv = in_uv; v_lm = in_lm; v_col = in_col; v_pos = in_pos; }'''
FRAG = '''#version 330
uniform sampler2D u_tex; uniform sampler2D u_lm; uniform bool u_alpha; uniform bool u_ground; in vec2 v_lm; in vec3 v_col; in vec2 v_uv; in vec3 v_pos; in float v_d;
layout(location=0) out vec4 o; layout(location=1) out float o_d;
void main(){ vec4 t = texture(u_tex, v_uv); if (u_alpha && t.a < 0.4) discard;
 vec3 l = u_ground ? texture(u_lm, v_lm).rgb*2.0 : v_col*1.9 + 0.08;
 o = vec4(mix(min(t.rgb*l, vec3(1.0)), vec3(0.72,0.78,0.85), 1.0-exp(-v_d/900.0)), 1.0); o_d = v_d; }'''
_ctx = None
def ctx():
    global _ctx
    if _ctx is None: _ctx = moderngl.create_standalone_context(backend='egl', **({'device_index': 1} if os.environ.get('MENU_INTEL') else {}))       # 1: the processor's own graphics (with Mesa's EGL)
    return _ctx
def load_tex(f):
    b = bytearray(Path(f).read_bytes())
    if str(f).lower().endswith('.dds') and b[76] == 24: b[76] = 32
    im = Image.open(io.BytesIO(bytes(b))).convert('RGBA'); im.thumbnail((1024, 1024), Image.BOX); return im        # renders are 1280 wide at most
_tex = {}
def tri_index(w, si):
    s = w.surfaces[si]; ib = w.index_buffers[s.streams[1][0]]; first = s.streams[1][1]//2
    if s.poly_mode == 5:
        i = ib[first:first+s.poly_count+2].astype(np.int64); t = np.stack([i[:-2], i[1:-1], i[2:]], 1); odd = np.arange(len(t)) % 2 == 1; t[odd] = t[odd][:, [1,0,2]]
        return t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]
    return ib[first:first+3*s.poly_count].astype(np.int64).reshape(-1,3)
class Track:
    def __init__(self, layout):
        self.layout = layout; area, t, l = layout.split('/'); d = W/'tracks'/layout; self.d = d
        w = read_w32(d/'track_geom.w32'); groups = {}; flag = LAYOUT_FLAG.get(l, 0); self.ground = []
        L = W/'tracks-src'/layout/'lighting'; vf = sorted(L.glob('vertexcolors_w2.w32')); vc = np.fromfile(vf[0], '<u4') if vf else np.zeros(1, np.uint32)
        def colours(si, uv):
            s = w.surfaces[si]; vb = w.vertex_buffers[s.streams[0][0]]; lay = _vertex_layout(vb.flags); f = np.frombuffer(vb.data, '<f4').reshape(vb.count, vb.stride//4)
            if not vb.flags & VERTEX_COLOR: return None
            dw = np.ascontiguousarray(f[:, lay['color']]).view('<u4'); lit = np.where(dw >> 24 == 0xFF, dw, vc[np.minimum(dw & 0xFFFFFF, len(vc)-1)]); return lit.astype('<u4').view(np.uint8).reshape(-1,4)[:, [2,1,0]]/255.0
        def put(si, m, ground=False):
            mat = w.materials[w.surfaces[si].material]; tn, ch = detail_texture(mat); tri = surface_triangles(w, si, ch)
            if tri is None: return
            p, uv = tri; lm = surface_triangles(w, si, 0)[1] if ch else np.zeros_like(uv); col = tri_index(w, si); cc = colours(si, uv)
            rgb = cc[col] if cc is not None and m is None else np.full(p.shape, 0.42)
            if m is not None: p = p @ m[:3,:3] + m[3,:3]
            if ground: self.ground.append(p)
            g = groups.setdefault((tex_key(tn or 'none'), mat.alpha != 0, ch == 1), ([], [], [], [])); g[0].append(p.reshape(-1,3)); g[1].append(uv.reshape(-1,2)); g[2].append(lm.reshape(-1,2)); g[3].append(rgb.reshape(-1,3))
        for si in sorted(set(w.static_surfaces)): put(si, None, True)
        for tr in w.trees:
            for si in tr.surfaces: put(si, None)
        for p in w.props:
            if not p.models or (flag and not p.flags & flag): continue
            for si in w.models[p.models[0]].surfaces: put(si, p.matrix)
        self.ground = np.concatenate(self.ground)
        c = ctx(); self.prog = c.program(vertex_shader=VERT, fragment_shader=FRAG); self.draws = []; self.bufs = []; self.area = area
        lf = sorted(L.glob('lightmap1_w2.dds')); im = load_tex(lf[0]) if lf else Image.new('RGBA',(4,4),(128,)*4); self.lm = c.texture(im.size, 4, im.tobytes()); self.lm.build_mipmaps()
        for (n, a, gr), (p, uv, lm, rgb) in groups.items():
            k = (area, n)
            if k not in _tex:
                f = find_texture([W/'textures'/area], n); im = load_tex(f) if f else Image.new('RGBA', (4,4), (150,150,150,255))
                x = c.texture(im.size, 4, im.tobytes()); x.build_mipmaps(); x.anisotropy = 8; x.repeat_x = x.repeat_y = True; _tex[k] = x
            vb = c.buffer(np.concatenate([np.concatenate(p), np.concatenate(uv), np.concatenate(lm), np.concatenate(rgb)], 1).astype('f4').tobytes()); self.bufs.append(vb)
            self.draws.append((_tex[k], a, gr, c.vertex_array(self.prog, [(vb, '3f 2f 2f 3f', 'in_pos', 'in_uv', 'in_lm', 'in_col')])))
        self.fbo = {}
    def release(self, textures=True):
        """moderngl frees nothing by itself"""
        for *_, vao in self.draws: vao.release()
        for b in self.bufs: b.release()
        for a, d, f in self.fbo.values(): z = f.depth_attachment; f.release(); a.release(); d.release(); z.release()
        self.lm.release(); self.prog.release(); self.draws, self.bufs, self.fbo = [], [], {}
        if textures:
            for k in [k for k in _tex if k[0] == self.area]: _tex.pop(k).release()
    def target(self, w, h):
        if (w,h) not in self.fbo:
            c = ctx(); a = c.texture((w,h), 4); d = c.texture((w,h), 1, dtype='f4'); self.fbo[(w,h)] = (a, d, c.framebuffer([a, d], c.depth_renderbuffer((w,h))))
        return self.fbo[(w,h)]
    def render(self, cam, f, w, h, depth=True):
        """cam: 4x4 row-vector world matrix (right, up, forward, position); f: focal length in pixels"""
        c = ctx(); a, d, fbo = self.target(w, h); n, fr = 0.3, 3000.0
        P = np.zeros((4,4)); P[0,0] = 2*f/w; P[1,1] = 2*f/h; P[2,2] = fr/(fr-n); P[2,3] = 1; P[3,2] = -n*fr/(fr-n)
        self.prog['u_vp'].write((np.linalg.inv(cam) @ P).astype('f4').tobytes())
        fbo.use(); fbo.clear(0.45, 0.62, 0.85, 1.0); c.enable(moderngl.DEPTH_TEST)
        d.write(np.zeros((h,w),'f4').tobytes())
        self.prog['u_tex'].value = 0
        self.prog['u_lm'].value = 1; self.lm.use(1)
        for t, al, gr, vao in self.draws: t.use(0); self.prog['u_alpha'].value = bool(al); self.prog['u_ground'].value = bool(gr); vao.render(moderngl.TRIANGLES)
        rgb = np.frombuffer(a.read(), 'u1').reshape(h, w, 4)[::-1, :, :3].copy()
        if not depth: return rgb
        z = np.frombuffer(d.read(), 'f4').reshape(h, w)[::-1].copy(); z[z > 2900] = 0; z[z == 0.45] = 0
        return rgb, z
def look(pos, yaw, pitch, roll=0.0):
    """yaw 0 = +z, positive to +x; pitch positive up (radians)"""
    f = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)]); r = np.cross([0,1.0,0], f); r /= np.linalg.norm(r); u = np.cross(f, r)
    if roll: r, u = r*np.cos(roll)+u*np.sin(roll), u*np.cos(roll)-r*np.sin(roll)
    m = np.eye(4); m[0,:3], m[1,:3], m[2,:3], m[3,:3] = r, u, f, pos; return m
class Heights:
    def __init__(self, tris, cell=6.0):
        n = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0]); ny = np.abs(n[:,1])/np.maximum(np.linalg.norm(n,axis=1),1e-12); self.t = tris[ny > 0.5]; self.c = cell; self.g = {}
        lo = np.floor(self.t[:,:,[0,2]].min(1)/cell).astype(int); hi = np.floor(self.t[:,:,[0,2]].max(1)/cell).astype(int)
        for i,(a,b) in enumerate(zip(lo,hi)):
            if (b-a).max() > 60: continue
            for x in range(a[0],b[0]+1):
                for z in range(a[1],b[1]+1): self.g.setdefault((x,z),[]).append(i)
    def at(self, x, z):
        idx = self.g.get((int(np.floor(x/self.c)), int(np.floor(z/self.c))))
        if not idx: return np.empty(0)
        t = self.t[idx]; a,b,c = t[:,0],t[:,1],t[:,2]; v0=b[:,[0,2]]-a[:,[0,2]]; v1=c[:,[0,2]]-a[:,[0,2]]; p=np.array([x,z])-a[:,[0,2]]
        den=v0[:,0]*v1[:,1]-v1[:,0]*v0[:,1]; ok=np.abs(den)>1e-9; dn=np.where(ok,den,1)
        u=np.where(ok,(p[:,0]*v1[:,1]-v1[:,0]*p[:,1])/dn,-1); v=np.where(ok,(v0[:,0]*p[:,1]-p[:,0]*v0[:,1])/dn,-1); i=(u>=0)&(v>=0)&(u+v<=1)
        return np.unique(np.round((a[:,1]+u*(b[:,1]-a[:,1])+v*(c[:,1]-a[:,1]))[i],1))
