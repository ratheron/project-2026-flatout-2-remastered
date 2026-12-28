"""Draws a car the way the game does (pro_car_body: texture x light, then reflection by the shine mask in alpha), with any set of textures.
usage: carview.py jobs.json     jobs: [{"car":10,"tex":{"skin":"a.png","skin_damaged":"b.png",...},"damage":0..1,"cams":["chase","front34",...],"size":[w,h],"out":"x.png","tire":2}]
textures not given come from the originals in ~/fo2work/cars26/src"""
import json, re, struct, sys
from pathlib import Path
import moderngl, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.bgm import layout, read_bgm, surface_mesh
R=Path.home()/"fo2work/cars26"; O=R/"orig"; S=R/"src"
VS="""#version 330
uniform mat4 vp; in vec3 p; in vec3 n; in vec2 uv; out vec3 w; out vec3 nn; out vec2 t; void main(){ gl_Position=vp*vec4(p,1); w=p; nn=n; t=uv; }"""
FS="""#version 330
uniform sampler2D a; uniform sampler2D b; uniform int kind; uniform float dmg; uniform vec3 eye; in vec3 w; in vec3 nn; in vec2 t; out vec4 o;
vec3 sun=normalize(vec3(-.45,.75,-.35));
vec3 env(vec3 r){ float h=r.y; vec3 s=mix(vec3(.86,.89,.92),vec3(.33,.50,.74),smoothstep(0.,.7,h)); vec3 g=mix(vec3(.44,.41,.36),vec3(.20,.19,.18),smoothstep(0.,.6,-h)); vec3 c=mix(g,s,smoothstep(-.015,.03,h));
 float hill=.10+.05*sin(atan(r.x,r.z)*5.)+.03*sin(atan(r.x,r.z)*13.); c=mix(vec3(.25,.27,.20),c,smoothstep(hill-.02,hill+.02,h)*step(0.,h)+step(h,0.)); return c; }
void main(){ vec3 v=normalize(eye-w), n=normalize(nn); if(dot(n,v)<0.) n=-n; vec3 r=reflect(-v,n); vec4 c=texture(a,t); if(kind==0) c=mix(c,texture(b,t),dmg);
 float d=max(dot(n,sun),0.); vec3 L=mix(vec3(.33,.32,.30),vec3(.62,.66,.72),n.y*.5+.5)+vec3(.80,.76,.68)*d; float f=pow(1.-abs(dot(v,n)),5.); float sp=pow(max(dot(r,sun),0.),40.);
 if(kind==0){ float k=c.a*(.15+.85*f); o=vec4(mix(c.rgb*L,env(r),k)+vec3(.9,.85,.75)*sp*c.a,1); }
 else if(kind==1){ o=vec4(c.rgb*L,1); }                                   // common, interior, shocks
 else if(kind==2){ float k=.25+.5*f; if(dmg>.5){ o=vec4(c.rgb*L,max(c.a,.0)); o.rgb+=env(r)*k*c.a*.3; if(c.a<.05) discard; } else o=vec4(env(r)*k+sp*.8,k*.9+.25); }  // glass
 else if(kind==3){ o=vec4(c.rgb*L*1.15+env(r)*.12+sp*.5,c.a); }          // lamps
 else { if(c.a<.4) discard; float k=.06+.25*f; o=vec4(mix(c.rgb*L,env(r),k),1); } }        // tyres and rims"""
def lookat(eye,at,fov,asp):
    eye,at=np.array(eye,float),np.array(at,float); f=at-eye; f/=np.linalg.norm(f); r=np.cross([0,1,0],f); r/=np.linalg.norm(r); u=np.cross(f,r)   # left-handed, as in Direct3D
    V=np.eye(4); V[0,:3],V[1,:3],V[2,:3]=r,u,f; V[:3,3]=-V[:3,:3]@eye; n,fa=.05,60.; s=1/np.tan(np.radians(fov)/2); P=np.zeros((4,4)); P[0,0]=s/asp; P[1,1]=s; P[2,2]=(fa+n)/(fa-n); P[2,3]=-2*fa*n/(fa-n); P[3,2]=1; return P@V
CAMS={"c_front":((2.4,1.35,3.5),(0,.42,.12),25),"c_rear":((-2.2,1.35,-3.4),(0,.45,-.2),26),"z_door":((-2.1,.95,.2),(-.6,.42,.12),17),"z_rear":((-1.5,1.05,-3.0),(-.3,.55,-1.5),18),"z_nose":((1.5,1.05,3.1),(.35,.48,1.4),19),"z_wing":((-2.3,.85,1.7),(-.6,.42,1.05),18),"z_hood":((.7,1.75,2.7),(.05,.65,.85),21),"z_wheel":((-1.9,.45,1.7),(-.7,.22,1.12),17),"z_lamp":((1.0,.75,2.9),(.42,.42,1.6),15),"z_tail":((-1.0,.95,-2.9),(-.45,.5,-1.6),15),
   # eye, target, vertical field of view; lengths in m, z = driving direction, scaled with the car's length
 "chase":((0,1.45,-3.9),(0,.62,.3),50),"rear34":((-2.2,1.35,-3.4),(0,.52,-.3),38),"front34":((2.4,1.35,3.5),(0,.45,.35),38),"front34l":((-2.4,1.35,3.5),(0,.45,.35),38),"side":((-4.6,.9,0),(0,.55,0),32),"sider":((4.6,.9,0),(0,.55,0),32),"top":((-.01,4.2,-.9),(0,.4,0),50),
 "door":((-2.1,.95,.2),(0,.55,0),40),"rear":((-.5,.95,-3.2),(0,.6,-1.),36),"front":((.6,.9,3.4),(0,.5,1.),34),"hood":((.9,1.7,2.9),(0,.6,.8),36),"wheel":((-2.0,.55,1.9),(-.7,.38,1.25),30),"lamp":((-1.25,.75,2.9),(-.45,.55,1.5),26),"tail":((-1.2,.95,-2.9),(-.35,.62,-1.5),28),"tailtop":((-.7,1.9,-2.7),(0,.7,-1.0),34)}
def rd(d,o):
    e=d.index(b"\0",o); return d[o:e].decode("latin1"),e+1
def load(car):
    b=read_bgm(O/f"car_{car}/body.bgm"); t=b.tail; M=[]; J={}; o=4
    for _ in range(struct.unpack_from("<I",t,0)[0]):   # models
        o+=8; _,o=rd(t,o); o+=28; k=struct.unpack_from("<I",t,o)[0]; o+=4+4*k
    k=struct.unpack_from("<I",t,o)[0]; o+=4
    for _ in range(k):
        o+=4; n,o=rd(t,o); _,o=rd(t,o); fl,g=struct.unpack_from("<Ii",t,o); o+=8; m=np.frombuffer(t,"<f4",16,o).reshape(4,4); o+=64; c=struct.unpack_from("<I",t,o)[0]; o+=4; ids=struct.unpack_from(f"<{c}i",t,o); o+=4*c; M.append((n,m,ids))
    k=struct.unpack_from("<I",t,o)[0]; o+=4
    for _ in range(k):
        o+=4; n,o=rd(t,o); _,o=rd(t,o); o+=4; J[n]=np.frombuffer(t,"<f4",16,o).reshape(4,4); o+=64
    return b,M,J
def geo(b,si):
    v,tr=surface_mesh(b,si); l=layout(b,si); return v[:,:3],v[:,l["normal"]:l["normal"]+3],v[:,l["uv0"]:l["uv0"]+2],tr
KIND={5:0,8:1,11:1,12:1,7:1,6:2,10:3}
def parts(car,tire=None):
    b,M,J=load(car); D=[]
    for name,m,ids in M:
        for si in b.model_surfaces[ids[0]]:
            mt=b.materials[b.surfaces[si].material]
            if mt.shader not in KIND: continue
            p,n,uv,tr=geo(b,si); p=p@m[:3,:3]+m[3,:3]; n=n@m[:3,:3]; D.append((KIND[mt.shader],Path(mt.textures[0]).stem.lower(),np.concatenate([p,n,uv],1)[tr].reshape(-1,8).astype("f4"),name))
    if tire:
        q=read_bgm(O/f"shared/tire_{tire}.bgm")
        for i,nm in enumerate(q.model_names):
            if "shadow" in nm: continue
            j=J["placeholder_"+nm]
            for si in q.model_surfaces[i]:
                p,n,uv,tr=geo(q,si); p=p+j[3,:3]; D.append((4,"tire_%s"%re.sub(r"\D","",Path(q.materials[q.surfaces[si].material].textures[0]).stem),np.concatenate([p,n,uv],1)[tr].reshape(-1,8).astype("f4"),nm))
    return D
class View:
    def __init__(s): s.c=moderngl.create_standalone_context(backend="egl"); s.p=s.c.program(vertex_shader=VS,fragment_shader=FS); s.t={}; s.white=s.c.texture((1,1),4,b"\x80\x80\x80\xff")
    def tex(s,f):
        f=Path(f).expanduser(); k=str(f)
        if k not in s.t:
            im=Image.open(f).convert("RGBA"); t=s.c.texture(im.size,4,im.tobytes()); t.build_mipmaps(); t.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR); t.anisotropy=16.; s.t[k]=t
        return s.t[k]
    def draw(s,j):
        W,H=j.get("size",[1600,1000]); ss=j.get("ss",2); w,h=W*ss,H*ss; D=parts(j["car"],j.get("tire")); T=j.get("tex",{}); dm=float(j.get("damage",0)); out=[]
        body=np.concatenate([d[2] for d in D if d[0]==0]); lo,hi=body[:,:3].min(0),body[:,:3].max(0); k=(hi[2]-lo[2])/3.65; z0=(hi[2]+lo[2])/2
        def pick(n):
            if n.startswith("skin"): n="skin"
            q=n+"_damaged" if dm>.5 and n in("lights","windows") else n
            if q in T: return s.tex(T[q])
            if q in ("skin","skin_damaged"): return s.tex(S/f"car_{j['car']}-skin1{'_damaged' if 'dam' in q else ''}.png")
            f=S/f"shared-{q}.png"; return s.tex(f) if f.exists() else s.white
        fb=s.c.framebuffer([s.c.renderbuffer((w,h),4,samples=4)],s.c.depth_renderbuffer((w,h),samples=4)); rs=s.c.simple_framebuffer((w,h),4)
        for cam in j["cams"]:
            e,a,fov=CAMS[cam] if isinstance(cam,str) else cam; f=lambda q:(q[0]*k,q[1]*(.5+.5*k),q[2]*k+z0); m=lookat(f(e),f(a),fov,W/H); fb.use(); fb.clear(.42,.44,.46,1,depth=1); s.c.enable(moderngl.DEPTH_TEST); s.c.enable(moderngl.CULL_FACE); s.c.front_face="cw"; s.c.cull_face="back"; s.p["vp"].write(m.T.astype("f4").tobytes()); s.p["eye"].value=tuple(f(e))
            for blend in (0,1):
                for kind,tx,g,_ in D:
                    if (kind in(2,3))!=bool(blend): continue
                    if blend: s.c.enable(moderngl.BLEND); s.c.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
                    else: s.c.disable(moderngl.BLEND)
                    pick(tx).use(0); 
                    if kind==0: (s.tex(T["skin_damaged"]) if "skin_damaged" in T else s.tex(S/f"car_{j['car']}-skin1_damaged.png")).use(1)
                    s.p["a"].value=0; s.p["b"].value=1; s.p["kind"].value=kind; s.p["dmg"].value=dm; vb=s.c.buffer(g.tobytes()); va=s.c.vertex_array(s.p,[(vb,"3f 3f 2f","p","n","uv")]); va.render(); va.release(); vb.release()
            s.c.copy_framebuffer(rs,fb); im=Image.frombytes("RGB",(w,h),rs.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM).resize((W,H),Image.LANCZOS); out.append(im)
        fb.release(); rs.release(); return out
if __name__=="__main__":
    v=View()
    for j in json.loads(Path(sys.argv[1]).read_text()):
        I=v.draw(j); c=j.get("cols",len(I)); W,H=I[0].size; r=-(-len(I)//c); s=Image.new("RGB",(c*W,r*H))
        for i,im in enumerate(I): s.paste(im,((i%c)*W,(i//c)*H))
        s.save(j["out"],quality=92); print(j["out"],s.size,flush=True)
