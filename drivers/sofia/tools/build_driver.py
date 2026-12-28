import sys
from pathlib import Path


import driver as cfg
from project import Atlas,Registration
from surface import Model,kit
import portrait

def lashes_off(model):
    if getattr(cfg,'lashes_off',None): import lashes; q=[q for l,q in model.parts if l=='Portrait'][0]; lashes.clean(model.atlas.pixels,q['tris'],q['uv']*4096,q['pos'].astype(float)*1000,cfg)      # paint only
def stay(model,x,y,z):
    """stays=((x0,x1),(y0,y1),z): the line between the lips is not thinned in the shared model (it broke into dark patches there). Same way as eyeball.hold: simplify.py never moves a point whose place is there twice"""
    import numpy as np
    for l,q in model.parts:
        if l!='Portrait': continue
        c=q['pos'][q['tris']].mean(1)*1000; k=(c[:,0]>x[0])&(c[:,0]<x[1])&(c[:,1]>y[0])&(c[:,1]<y[1])&(c[:,2]>z)
        v=q['tris'][k].ravel(); i=len(q['pos']); t=q['tris'].copy(); t[k]=np.arange(i,i+len(v)).reshape(-1,3); q.update({a:np.concatenate([b,b[v]]) for a,b in q.items() if a!='tris'},tris=t); print('lips:',int(k.sum()),'triangles stay in the shared model')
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
        if getattr(cfg,'nose_flank',None): import nose; nose.build(model,reg)      # wing and nostril from the side
        import eyeball; eyeball.build(model,reg)
        if getattr(cfg,'stays',None): held=eyeball.hold; eyeball.hold=lambda m,r: (held(m,r),stay(m,*cfg.stays),lashes_off(m))      # at the very end, together with the skin beside the lids
    if not any(a in args for a in ('--head','--face')):
        import costume
        costume.build(model,reg)
    model.finish(cfg.root/('work' if preview else 'model'),cfg.name)
if __name__=='__main__': main()
