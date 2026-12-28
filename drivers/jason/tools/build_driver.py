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
        if getattr(cfg,'nose_flank',None): import nose; nose.build(model,reg)      # wing and nostril from the side
        if '--face' not in args and hasattr(cfg,'shell') and (not cfg.shell.get('grown') or cfg.shell['grown'].get('hang')): import shell; shell.build(model,reg)
        elif '--face' not in args and hasattr(cfg,'hair'):
            try: import haircut
            except ImportError: haircut=None
            haircut and haircut.build(model,reg)
        import eyeball,iris; iris.hook(cfg); eyeball.build(model,reg)      # real eyeballs, the last thing on the face
    if not any(a in args for a in ('--head','--face')):
        import costume
        costume.build(model,reg)
        if getattr(cfg,'neck_even',None): import nape; nape.even(model,reg,cfg.neck_even)      # neck below the ear lobe in one tone
    model.finish(cfg.root/('work' if preview else 'model'),cfg.name)
if __name__=='__main__': main()
