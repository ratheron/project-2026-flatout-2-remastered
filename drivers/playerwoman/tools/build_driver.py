import sys
from pathlib import Path


import driver as cfg
from project import Atlas,Registration
from surface import Model,kit
import portrait

def main():
    try: import resource; resource.setrlimit(resource.RLIMIT_AS,(24<<30,24<<30))      # an own mistake ends this build, not the jobs of the others
    except ImportError: pass
    args=sys.argv[1:]
    preview='--preview' in args
    reg=Registration(cfg)
    model=Model(cfg.gender,Atlas())
    assert kit.SKIN[cfg.name]==cfg.skin
    snap=Path(cfg.__file__).resolve().parent/'snap.pkl'; fast=getattr(cfg,'fast',None)
    if fast and snap.exists(): import snap as sn; model,reg=sn.load(snap); print('from the snapshot')
    elif '--body-only' not in args:
        portrait.fit(model,reg)
        if '--face' not in args and hasattr(cfg,'shell') and (not cfg.shell.get('grown') or cfg.shell['grown'].get('hang')): import shell; shell.build(model,reg)
        elif '--face' not in args and hasattr(cfg,'hair'):
            try: import haircut
            except ImportError: haircut=None
            haircut and haircut.build(model,reg)
    if not any(a in args for a in ('--head','--face')):
        if not fast: import snap as sn; sn.save(snap,model,reg)
        if getattr(cfg,'nose_flank',None): import nose; nose.build(model,reg)      # before the clothes: they give up their own triangles for it
        import eyeball; eyeball.build(model,reg)      # last thing on the face, before the clothes: they give up the triangles for it
        if not fast: import costume; costume.build(model,reg)
    model.finish(cfg.root/('work' if preview else 'model'),cfg.name)
if __name__=='__main__': main()
