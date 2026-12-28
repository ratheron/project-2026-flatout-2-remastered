"""blender -b -P heads.py -- <folder with <name>/work> <out folder> <views,comma> <width> name...: renders of the preview models (EEVEE). HIDE=Hair,HairIn leaves parts away, POSE=... bends it (kit.POSES).
view: yaw in degrees (0 front, -90 the side of head_left.png, 180 back), 'low<yaw>' 40 degrees from below, 'top<yaw>' 50 degrees from above, 'body<front|back|34>', or yaw:x:y:z:width in mm from the middle of the head"""
import sys,os; from pathlib import Path
A=sys.argv[sys.argv.index('--')+1:]; K=Path(A[0]); S=Path(A[1]); views,width,*names=A[2:]; sys.dont_write_bytecode=True; sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'kit')]
import fo2kit as kit, numpy as np, bpy, inspect
exec(inspect.getsource(kit.render).replace('"CYCLES"','"BLENDER_EEVEE_NEXT"').replace('s.cycles.samples = samples','s.eevee.taa_render_samples = 16').replace('d = np.array([np.sin(a), 0, np.cos(a)])','d = np.array([np.sin(a)*np.cos(PITCH), np.sin(PITCH), np.cos(a)*np.cos(PITCH)])'),kit.__dict__)
for n in names:
    g=kit.SKIN[n].split('_')[0]; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.threads_mode='FIXED'; bpy.context.scene.render.threads=3; bpy.context.scene.render.image_settings.color_mode='RGB'; d=K/n/'work'; m=dict(np.load(d/f'{n}.npz')); q=np.load(d/f'{n}.parts.npz',allow_pickle=True); lab=np.repeat(q['names'],q['tris']); m=kit.pose(m,os.environ['POSE'],g) if os.environ.get('POSE') else m; hide=os.environ.get('HIDE','').split(','); o=kit.to_blender(m,n,d/f'{n}.png',~np.isin(lab,hide) if hide!=[''] else None); c=(0.,.592,.019) if g=='male' else (0.,.752,-.01)
    for v in views.split(','):
        kit.PITCH=0.; f=S/f"h_{n}_{v.replace(':','_')}.png"
        if v.startswith('low'): kit.PITCH=-np.radians(40); kit.render([o],f,g,float(v[3:] or 0),1000,float(width),c)
        elif v.startswith('top'): kit.PITCH=np.radians(50); kit.render([o],f,g,float(v[3:] or 0),1000,float(width),c)
        elif ':' in v: a,x,y,z,w,*r=map(float,v.split(':')); kit.PITCH=np.radians(r[0]) if r else 0.; kit.render([o],f,g,a,1200,w/1000,(c[0]+x/1000,c[1]+y/1000,c[2]+z/1000))
        elif v.startswith('body'): kit.render([o],f,g,v[4:],1400,1.5,None)
        else: kit.render([o],f,g,float(v),1000,float(width),c)
