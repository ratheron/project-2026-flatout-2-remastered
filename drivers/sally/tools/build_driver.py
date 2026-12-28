import sys
from pathlib import Path


import driver as cfg
from project import Atlas,Registration
from surface import Model,kit
import portrait

def main():
    args=sys.argv[1:]
    preview='--preview' in args
    reg=Registration(cfg)
    model=Model(cfg.gender,Atlas())
    assert kit.SKIN[cfg.name]==cfg.skin
    if '--body-only' not in args:
        portrait.fit(model,reg)
        if '--face' not in args and hasattr(cfg,'shell') and (not cfg.shell.get('grown') or cfg.shell['grown'].get('hang')): import shell; shell.build(model,reg)
        elif '--face' not in args and hasattr(cfg,'hair'):
            try: import haircut
            except ImportError: haircut=None
            haircut and haircut.build(model,reg)
        import ear; ear.calm(model,reg)
        if getattr(cfg,'nose_tip',None): import tip; tip.build(model,reg); tip.lips(model,reg)      # tip of the nose in 34, paint between the lips
        if getattr(cfg,'nose_flank',None): import nose; nose.build(model,reg)      # before the clothes: they give up the triangles for it
        import eyeball; eyeball.build(model,reg)      # last thing on the face, before the clothes: they give up the triangles for it
    if not any(a in args for a in ('--head','--face')):
        import costume
        costume.build(model,reg)
    if getattr(cfg,'even_light',0):      # the pictures of skin and hair carry their own shading: the directions lean to the light from above and in front, so that the game does not shade them a second time. (head, hair)
        import numpy as np; from surface import unit,mix,smooth
        T=unit(np.array([[0,.65,.76]])); kh,ks=cfg.even_light[::-1]
        for name,q in list(model.parts)+list(getattr(model,'low',[]) or []):
            y=q['pos'][:,1]*1000
            if name in('Portrait','Neck','Ear','Eyes','Hair','HairIn'): k=kh*smooth(y,455,600) if name in('Hair','HairIn') else ks*smooth(y,600,655)*(.6 if name=='Eyes' else 1); q['normal']=unit(mix(q['normal'],np.broadcast_to(T,q['normal'].shape),k))
    model.finish(cfg.root/('work' if preview else 'model'),cfg.name)
if __name__=='__main__': main()
