"""blender -b -P unwrap.py -- <seams.npz> <flat.npz> [method]: lays the charts flat; uv per corner of every triangle"""
import bpy,sys,numpy as np
a=sys.argv[sys.argv.index('--')+1:]; z=np.load(a[0]); bpy.ops.wm.read_factory_settings(use_empty=True)
m=bpy.data.meshes.new('h'); m.from_pydata(z['pos'].tolist(),[],z['tris'].tolist()); m.update(); o=bpy.data.objects.new('h',m); bpy.context.collection.objects.link(o); bpy.context.view_layer.objects.active=o; o.select_set(True)
S={tuple(sorted(e)) for e in z['seams'].tolist()}; n=0
for e in m.edges:
    if tuple(sorted(e.vertices)) in S: e.use_seam=True; n+=1
print('seams',n,'of',len(S)); m.uv_layers.new(name='u'); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.unwrap(method='ANGLE_BASED',margin=.01)
if len(a)<3: bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='MINIMUM_STRETCH',margin=.01,iterations=60,no_flip=True)
bpy.ops.object.mode_set(mode='OBJECT'); m=o.data; uv=np.zeros(len(m.loops)*2); m.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2); T=z['tris']; out=np.zeros((len(T),3,2))
for p in m.polygons:
    v=[m.loops[i].vertex_index for i in p.loop_indices]; d=dict(zip(v,p.loop_indices)); out[p.index]=[uv[d[x]] for x in T[p.index]]
np.savez(a[1],uv=out); print('flat')
