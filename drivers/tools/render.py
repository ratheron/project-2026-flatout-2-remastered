"""Blender background renderer. Arguments after -- are the driver folder and views."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
tool=Path(__file__).resolve().parent
arg=sys.argv[sys.argv.index('--')+1:]
root=tool.parent/arg[0]
sys.path[:0]=[str(tool),str(root/'work')]
from surface import *
from types import SimpleNamespace
male=kit.SKIN[arg[0]].startswith('male'); cfg=SimpleNamespace(name=arg[0],gender='male' if male else 'female',head_frame=(.322,(0.,.592,.019)) if male else (.335,(0.,.752,-.01)))
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
S=bpy.context.scene
S.render.image_settings.color_mode='RGB'
S.render.use_file_extension=True
S.render.dither_intensity=.25
bpy.context.preferences.filepaths.save_version=0
d=root/('work' if '--preview' in arg else 'model')
tex=d/(cfg.name+'.png')
m=dict(np.load(d/(cfg.name+'.npz')))
base=kit.to_blender(m,cfg.name,tex)
ob=[base]
kit.POSES['bow']={6:kit.rot('x',25)}
views={
    'head':['front','34l','34','right','left','back'],
    'body':['front','right','left','back'],
    'seat':['34','34l','right'],
    'arms_up':['34l'],
    'walk':['34'],
    'bow':['right','34l']}
for action in arg[1:]:
    if action.startswith('--'): continue
    kind,_,view=action.partition('.')
    if kind=='save':
        bpy.ops.file.pack_all()
        # Save a clean T-pose with the game material and all weight groups.
        bpy.context.view_layer.objects.active=base
        base.select_set(True)
        bpy.ops.wm.save_as_mainfile(filepath=str(d/(cfg.name+'.blend')))
        continue
    if kind in ('head','body'): obj=base
    else: obj=kit.posed(m,kind,cfg.gender,tex)
    for v in ([view] if view else views[kind]):
        size=1000 if kind in ('head','bow') else 1280
        w,cen=cfg.head_frame if kind in ('head','bow') else (2.,None)
        if kind in ('walk','arms_up','seat'):
            p=kit.pose(m,kind,cfg.gender)['pos']
            cen=tuple((p.min(0)+p.max(0))/2)
            w=np.ptp(p,axis=0).max()*1.14
        if kind=='bow': w*=1.24
        out=root/'work'/('render_'+kind+'_'+v+'.png')
        kit.render([obj],out,cfg.gender,v,size,w,cen,samples=2 if '--fast' in arg else 6)
    if obj!=base: bpy.data.objects.remove(obj,do_unlink=True)
