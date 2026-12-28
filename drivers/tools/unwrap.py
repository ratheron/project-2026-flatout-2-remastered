"""Blender, once per gender: body (no head) welded, cut into charts (torso, arms, hands, legs, shoes; front and back) and packed.
Writes tools/cache/body_<gender>.npz: pos, tris (welded), uvt (T,3,2 in 0..1, v down), W, region per triangle, olduv (T,3,2)."""
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/'kit'),str(R/'tools')]
from fo2kit import *
import bmesh
def run(who,gender,cuff,hem,neck):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m,_=current(who); T=m['tris'][(m['part'][m['tris']]==0).all(1)]; P=m['pos']*1000
    u,first,key=np.unique(P.round(2),axis=0,return_index=True,return_inverse=True); key=key.ravel(); t=key[T]; ok=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2]); T=T[ok]; t=t[ok]
    use=np.unique(t); re_=np.full(len(u),-1); re_[use]=np.arange(len(use)); t=re_[t]; pos=u[use]; W=m['W'][first[use]]
    fn=np.cross(pos[t[:,1]]-pos[t[:,0]],pos[t[:,2]]-pos[t[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1),1e-9)[:,None]; c=pos[t].mean(1); J=joints(gender)*1000
    # vertex normals decide front/back, smoother than faces
    vn=np.zeros_like(pos); [np.add.at(vn,t[:,k],fn) for k in range(3)]; vn/=np.maximum(np.linalg.norm(vn,axis=1),1e-9)[:,None]; fz=vn[t].mean(1)[:,2]
    ax=np.abs(c[:,0]); side=(c[:,0]>0).astype(int); part=np.zeros(len(t),int); arm=ax>abs(J[7][0])+45; part[arm]=1+side[arm]; hand=ax>cuff; part[hand]=3+side[hand]; leg=c[:,1]<hem; part[leg]=5+side[leg]
    reg=part*2+(fz<0)
    # majority smoothing of the chart borders
    E={}; 
    for i,f in enumerate(t):
        for a,b in((0,1),(1,2),(2,0)): E.setdefault(tuple(sorted((f[a],f[b]))),[]).append(i)
    nb=[[] for _ in t]
    for q in E.values():
        if len(q)==2: nb[q[0]].append(q[1]); nb[q[1]].append(q[0])
    for _ in range(6):
        r2=reg.copy()
        for i,n in enumerate(nb):
            same=[reg[j] for j in n if part[j]==part[i]]
            if len(same)>=2 and same.count(reg[i])==0 or (len(same)==3 and same.count(reg[i])==1 and max(same.count(v) for v in same)==2): r2[i]=max(set(same),key=same.count)
        reg=r2
    ob=to_blender(dict(pos=pos/1000,normal=vn,uv=np.zeros((len(pos),2)),tris=t,W=W),'b'); me=ob.data; bpy.context.view_layer.objects.active=ob; ob.select_set(True)
    # polygons keep their order; seams between regions
    for e in me.edges:
        q=E.get(tuple(sorted(e.vertices[:])),[]); e.use_seam=bool(len(q)!=2 or reg[q[0]]!=reg[q[1]])
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='MINIMUM_STRETCH',iterations=60,margin=.003); bpy.ops.uv.average_islands_scale(); lower=part>=5
    for g in (0,1):
        bpy.ops.mesh.select_all(action='DESELECT'); bpy.ops.object.mode_set(mode='OBJECT'); me.polygons.foreach_set('select',lower==bool(g)); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.select_all(action='SELECT') if False else None; bpy.ops.uv.pack_islands(rotate=True,scale=True,margin=.008,shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')
    uv=np.zeros(2*len(me.loops),np.float32); me.uv_layers.active.data.foreach_get('uv',uv); uv=uv.reshape(-1,2); li=np.array([p.loop_start for p in me.polygons]); vi=np.array([l.vertex_index for l in me.loops]); L=li[:,None]+np.arange(3); assert (vi[L]==t).all(); q=uv[L]; q[...,1]=1-q[...,1]
    a=q[:,1]-q[:,0]; b=q[:,2]-q[:,0]; area=np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()/2; print('UNWRAP',gender,len(pos),len(t),'charts',len(np.unique(reg)),'fill %.2f'%area,'range',q.min(),q.max())
    np.savez(R/f'tools/cache/body_{gender}.npz',pos=pos,tris=t,uvt=q,W=W,part=part,reg=reg,olduv=m['uv'][T]*2048,normal=vn)
run('jack','male',716,-128.5,0); run('katie','female',650,60,0)
