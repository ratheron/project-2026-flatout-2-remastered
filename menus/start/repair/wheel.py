"""One old race car wheel with real geometry (tread blocks, side wall, steel rim with five slots, hub, nuts), seen exactly as a wheel of the title picture.
blender -b -P wheel.py -- <out.png> <size px> <scale px per canvas px> <cx> <cy> <R> <tilt deg> <direction of the axis in the picture deg> <width/R> <roll deg> <seed> [sun x,y,z]
cx,cy = centre of the rim lip inside the box (canvas px), direction: 0 = the face looks to the right, 90 = down (y down)"""
import bpy, sys, numpy as np, math; from mathutils import Matrix, Vector
a=sys.argv[sys.argv.index("--")+1:]; out,box,k=a[0],float(a[1]),float(a[2]); cx,cy,R,tilt,dirn,wr,roll=map(float,a[3:10]); seed=int(a[10]); sun=tuple(map(float,a[11].split(","))) if len(a)>11 else (-.45,.75,.65)
bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene; rng=np.random.default_rng(seed); sm=lambda x,a_,b_: (lambda t:t*t*(3-2*t))(np.clip((x-a_)/(b_-a_),0,1))
def grid(name,P,closed=True):
    n,m,_=P.shape; me=bpy.data.meshes.new(name); i=np.arange(n*m).reshape(n,m); i2=np.roll(i,-1,0); q=np.stack([i[:,:-1],i2[:,:-1],i2[:,1:],i[:,1:]],-1).reshape(-1,4); me.from_pydata(P.reshape(-1,3).tolist(),[],q.tolist()); me.polygons.foreach_set("use_smooth",np.ones(len(me.polygons),bool)); me.update(); o=bpy.data.objects.new(name,me); S.collection.objects.link(o); return o
def attr(o,name,v): t=o.data.attributes.new(name,"FLOAT","POINT"); t.data.foreach_set("value",np.asarray(v,np.float32).ravel())
# ---- tyre: z = axis (towards the viewer = +), rim lip lies at z=0
rr=.625; W=wr; nt=2880; th=np.linspace(0,2*np.pi,nt,endpoint=False)
c=[(rr-.005,.0),(rr+.012,.028),(rr+.045,.052),(rr+.10,.071),(rr+.17,.078),(rr+.235,.070),(rr+.29,.047),(rr+.325,.015),(rr+.348,-.03),(rr+.362,-.09),(rr+.372,-.17)]; mid=-W/2; c=np.array(c); back=np.stack([c[:,0],2*mid-c[:,1]],1)[::-1]; prof=np.concatenate([c,[[1.0,mid]],back]); d=np.r_[0,np.cumsum(np.hypot(*np.diff(prof,axis=0).T))]; t=np.linspace(0,d[-1],760)
def smooth(v,n): kn=np.hanning(n); kn/=kn.sum(); return np.convolve(np.pad(v,(n//2,n//2),mode="edge"),kn,"valid")[:len(v)]
pr=smooth(np.interp(t,d,prof[:,0]),41); pz=smooth(np.interp(t,d,prof[:,1]),41); T,Rr=np.meshgrid(th,pr,indexing="ij"); Z=np.broadcast_to(pz,T.shape).copy()
u=(Z-mid)/(W/2+.03)      # -1..1 across the tread
nb=34; ph=T/(2*np.pi)*nb; g=lambda x,w: 1-sm(np.abs((x+.5)%1-.5),w*.55,w)      # groove at whole numbers
crown=sm(Rr,.945,.972); jit=.10*np.sin(T*7+seed)+.06*np.sin(T*13+1)
lat=np.where(np.abs(u)>.62,g(ph+.5*np.sign(u)*.5+.35*u+jit*.3,.17),np.where(np.abs(u)>.2,g(ph+.42*np.sign(u)+.25-.55*u,.13),g(ph*1.0+.9*u,.10)))
circ=np.maximum.reduce([1-sm(np.abs(np.abs(u)-.62),.028,.052),1-sm(np.abs(np.abs(u)-.20),.022,.042)]); gro=np.maximum(lat,circ*crown); shoulder=sm(Rr,.905,.935)
wear=1-.35*np.clip(np.sin(T*3+seed)*np.sin(T*5),0,1); dep=.040*gro*shoulder*wear
n1=sum(np.sin(T*f+p)*a_ for f,p,a_ in ((23,1,.4),(41,2,.3),(67,5,.3)))
side=(1-sm(Rr,.905,.935)); rib=.0045*(1-sm(np.abs(Rr-.735),.004,.008))+.004*(1-sm(np.abs(Rr-.90),.005,.010))+.0035*(1-sm(np.abs(Rr-.675),.003,.007)); fine=.0018*(.5+.5*np.sign(np.sin(T*300)))*sm(Rr,.855,.865)*(1-sm(Rr,.885,.892)); bulge=.004*n1*side
n=np.stack([np.gradient(pz,t),-np.gradient(pr,t)],0); n=-n/np.hypot(*n); h=-dep+side*(rib+fine)+bulge*.5; RR=Rr+h*n[0]; ZZ=Z+h*n[1]; ty=grid("tyre",np.stack([RR*np.cos(T),RR*np.sin(T),ZZ],-1)); attr(ty,"groove",np.clip(gro*shoulder,0,1)); attr(ty,"side",side); attr(ty,"rad",Rr)
# ---- rim: lip, barrel, face with five slots as one height field over (angle, radius)
r=np.concatenate([np.linspace(.0,.13,60),np.linspace(.132,.47,420),np.linspace(.4705,.60,150),np.linspace(.6005,rr+.018,60)]); T,Q=np.meshgrid(np.linspace(0,2*np.pi,1800,endpoint=False),r,indexing="ij")
face=-.13-.045*sm(Q,.16,.30)+.040*sm(Q,.30,.42)-.03*sm(Q,.44,.475); lip=np.interp(Q,[0,.474,.482,.50,.54,.57,.585,.600,.612,.622,.632,.643],[-9,-9,-.205,-.20,-.155,-.075,-.035,-.018,.006,.014,.010,-.01]); z=np.where(Q<.476,face,np.maximum(lip,-.21)); z=np.where((Q>.462)&(Q<.476),face-.02*sm(Q,.462,.476),z)
al=(T-math.radians(90)+math.pi/5)%(2*math.pi/5)-math.pi/5; X=Q*np.cos(al)-.345; Yy=Q*np.sin(al); L_=.066; dd=np.hypot(X/1.0,np.maximum(np.abs(Yy)-L_*(.8+1.3*X),0))-.064; slot=1-sm(dd,-.012,.010); flare=.016*np.exp(-(np.maximum(dd,0)/.016)**2)*(1-slot); z=z+flare-.24*slot
bolt=(T-math.radians(90))%(2*math.pi/5)-math.pi/5; pk=np.hypot(Q*np.cos(bolt)-.175,Q*np.sin(bolt)); z=z-.012*(1-sm(pk,.030,.040)); ob=grid("rim",np.stack([Q*np.cos(T),Q*np.sin(T),z],-1)); attr(ob,"slot",slot); attr(ob,"rad",Q)
def prism(nm,n,r1,r2,z0,z1,x,y,rot,cap=None):
    p=[(r1,z0),(r1,z1-.010),(r2,z1),(r2*.55,z1+(.004 if cap is None else cap)),(0,z1+(.004 if cap is None else cap))]; q=np.array([[[x+a_*math.cos(rot+2*math.pi*i/n),y+a_*math.sin(rot+2*math.pi*i/n),b_] for a_,b_ in p] for i in range(n)]); o=grid(nm,q); o.data.polygons.foreach_set("use_smooth",np.full(len(o.data.polygons),n>12)); 
    bv=o.modifiers.new("b","BEVEL"); bv.width=.003; bv.segments=2; bv.limit_method="ANGLE"; return o
parts=[]
for i in range(5):
    q=math.radians(90)+math.pi/5+i*2*math.pi/5; x,y=.175*math.cos(q),.175*math.sin(q); parts.append(prism("nut",6,.027,.021,-.16,-.098+.004*rng.random(),x,y,rng.random()*2)); parts.append(prism("stud",20,.011,.009,-.12,-.082,x,y,0))
parts+= [prism("hub",64,.098,.086,-.16,-.075,0,0,0),prism("hub2",64,.066,.058,-.09,-.040,0,0,0),prism("hubnut",6,.036,.028,-.05,-.014,0,0,.3),prism("pin",24,.015,.012,-.03,.002,0,0,0)]
# ---- materials
def mat(nm,build): m=bpy.data.materials.new(nm); m.use_nodes=True; N,K=m.node_tree.nodes,m.node_tree.links; build(N,K,N["Principled BSDF"] if "Principled BSDF" in N else next(x for x in N if x.type=="BSDF_PRINCIPLED")); return m
def tools(N,K):
    co=N.new("ShaderNodeTexCoord").outputs["Object"]
    def noise(s,det=8,rough=.6,off=0.): q=N.new("ShaderNodeTexNoise"); q.inputs["Scale"].default_value=s; q.inputs["Detail"].default_value=det; q.inputs["Roughness"].default_value=rough; mp=N.new("ShaderNodeVectorMath"); mp.inputs[1].default_value=(off+seed*3.1,off,0); K.new(co,mp.inputs[0]); K.new(mp.outputs[0],q.inputs["Vector"]); return q.outputs[0]
    def M(op,x,y=0.,z_=0.,cl=False):
        q=N.new("ShaderNodeMath"); q.operation=op; q.use_clamp=cl
        for i,v in enumerate((x,y,z_)):
            if isinstance(v,(int,float)): q.inputs[i].default_value=v
            else: K.new(v,q.inputs[i])
        return q.outputs[0]
    ramp=lambda x,lo,hi: M("MULTIPLY",M("SUBTRACT",x,lo),1/(hi-lo),cl=True)
    def mix(f,x,y):
        q=N.new("ShaderNodeMix"); q.data_type="RGBA"; K.new(f,q.inputs[0]) if not isinstance(f,float) else setattr(q.inputs[0],"default_value",f)
        for s,v in ((6,x),(7,y)): K.new(v,q.inputs[s]) if not isinstance(v,tuple) else setattr(q.inputs[s],"default_value",(*v,1))
        return q.outputs[2]
    def at(n_): q=N.new("ShaderNodeAttribute"); q.attribute_name=n_; return q.outputs["Fac"]
    def ao(dist): q=N.new("ShaderNodeAmbientOcclusion"); q.inputs["Distance"].default_value=dist; q.samples=16; return q.outputs["AO"]
    def bump(h_,s,b,dist=.01): q=N.new("ShaderNodeBump"); q.inputs["Strength"].default_value=s; q.inputs["Distance"].default_value=dist; K.new(h_,q.inputs["Height"]); K.new(q.outputs[0],b.inputs["Normal"])
    return noise,M,ramp,mix,at,ao,bump
def rubber(N,K,b):
    noise,M,ramp,mix,at,ao,bump=tools(N,K); base=mix(ramp(noise(9),.35,.7),(.016,.015,.014),(.034,.031,.029)); dust=M("ADD",M("MULTIPLY",ramp(noise(5,10,.65),.40,.72),.55),M("MULTIPLY",ramp(noise(38,6,.7,5),.42,.75),.30)); crev=M("SUBTRACT",1.,ramp(ao(.035),.45,.95)); dust=M("ADD",M("MULTIPLY",dust,.95),M("MULTIPLY",crev,.55),cl=True); dust=M("ADD",dust,M("MULTIPLY",at("groove"),.45),cl=True); col=mix(M("MULTIPLY",dust,.85),base,(.20,.125,.075)); clod=ramp(noise(16,5,.55,11),.66,.70); col=mix(M("MULTIPLY",clod,.8),col,(.17,.095,.055)); K.new(col,b.inputs["Base Color"]); K.new(M("ADD",.62,M("MULTIPLY",dust,.3)),b.inputs["Roughness"]); bump(M("ADD",M("MULTIPLY",noise(120,6,.7),.5),M("ADD",M("MULTIPLY",noise(30,6,.6,3),.7),M("MULTIPLY",clod,1.2))),.55,b)
def steel(N,K,b):
    noise,M,ramp,mix,at,ao,bump=tools(N,K); paint=mix(ramp(noise(7),.3,.7),(.30,.285,.26),(.47,.45,.42)); crev=M("SUBTRACT",1.,ramp(ao(.06),.35,.92)); sc=ramp(noise(3.5,10,.7,2),.50,.66); rust=mix(ramp(noise(30,6,.7),.35,.7),(.17,.070,.030),(.075,.032,.018)); fl=ramp(M("ADD",M("MULTIPLY",noise(11,10,.72,7),.75),M("MULTIPLY",crev,.22)),.435,.505); scr=ramp(noise(55,3,.4,9),.60,.64); dirt=M("ADD",M("MULTIPLY",sc,.70),M("MULTIPLY",crev,.95),cl=True); col=mix(fl,paint,rust); col=mix(M("MULTIPLY",scr,.35),col,(.10,.075,.055)); col=mix(M("MULTIPLY",dirt,.85),col,(.15,.095,.058)); col=mix(at("slot"),col,(.012,.010,.009)); K.new(col,b.inputs["Base Color"]); wetal=M("MULTIPLY",M("SUBTRACT",1.,fl),M("SUBTRACT",1.,dirt),cl=True); K.new(M("MULTIPLY",wetal,.75),b.inputs["Metallic"]); K.new(M("SUBTRACT",.80,M("MULTIPLY",wetal,.42)),b.inputs["Roughness"]); bump(M("ADD",M("MULTIPLY",noise(70,8,.7),.4),M("ADD",M("MULTIPLY",fl,-.5),M("MULTIPLY",noise(9,3,.5),.9))),.35,b)
ty.data.materials.append(mat("rubber",rubber)); st=mat("steel",steel); ob.data.materials.append(st); [p.data.materials.append(st) for p in parts]
# ---- place it: axis z -> (sin tilt * dir, cos tilt) ; camera looks along -z, picture y is down
e=bpy.data.objects.new("e",None); S.collection.objects.link(e)
for o in [ty,ob]+parts: o.parent=e
ti,di=math.radians(tilt),math.radians(dirn); ax=Vector((math.sin(ti)*math.cos(di),-math.sin(ti)*math.sin(di),math.cos(ti))); q=Vector((0,0,1)).rotation_difference(ax).to_matrix().to_4x4(); H=box/R; e.matrix_world=Matrix.Translation(Vector(((cx-box/2)/R,-(cy-box/2)/R,0)))@q@Matrix.Rotation(math.radians(roll),4,"Z")
cam=bpy.data.cameras.new("c"); cam.type="ORTHO"; cam.ortho_scale=H; co=bpy.data.objects.new("c",cam); co.location=(0,0,8); S.collection.objects.link(co); S.camera=co
L=bpy.data.lights.new("s","SUN"); L.energy=3.6; L.angle=math.radians(1.2); L.color=(1,.95,.86); lo=bpy.data.objects.new("s",L); lo.rotation_mode="QUATERNION"; lo.rotation_quaternion=Vector(sun).to_track_quat("Z","Y"); S.collection.objects.link(lo)
w=bpy.data.worlds.new("w"); S.world=w; w.use_nodes=True; N,K=w.node_tree.nodes,w.node_tree.links; g_=N.new("ShaderNodeTexGradient"); mp=N.new("ShaderNodeMapping"); mp.inputs["Rotation"].default_value=(0,0,-math.pi/2); tc=N.new("ShaderNodeTexCoord"); cr=N.new("ShaderNodeValToRGB"); mp.inputs["Location"].default_value=(.5,0,0); mp.inputs["Scale"].default_value=(.5,.5,.5); K.new(tc.outputs["Generated"],mp.inputs[0]); K.new(mp.outputs[0],g_.inputs[0]); K.new(g_.outputs[0],cr.inputs[0]); E=cr.color_ramp.elements; E[0].position=.40; E[0].color=(.20,.13,.085,1); E[1].position=.62; E[1].color=(.72,.72,.74,1); bg=next(x for x in N if x.type=="BACKGROUND"); K.new(cr.outputs[0],bg.inputs[0]); bg.inputs[1].default_value=.75
S.render.engine="CYCLES"; cy_=S.cycles; cy_.samples=160; cy_.use_denoising=True; S.render.film_transparent=True; S.render.resolution_x=S.render.resolution_y=int(box*k); S.render.resolution_percentage=100; S.view_settings.view_transform="Standard" if "Standard" in [i.identifier for i in S.view_settings.bl_rna.properties["view_transform"].enum_items] else S.view_settings.view_transform
S.render.image_settings.file_format="PNG"; S.render.image_settings.color_mode="RGBA"; S.render.filepath=out
try:
    P=bpy.context.preferences.addons["cycles"].preferences; P.compute_device_type="CUDA"; P.get_devices(); [setattr(v,"use",v.type=="CUDA") for v in P.devices]; cy_.device="GPU"
except Exception as x: print("cpu",x); cy_.device="CPU"
bpy.ops.render.render(write_still=True); print("rendered",out)
