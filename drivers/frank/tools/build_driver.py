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
        if getattr(cfg,'nose_flank',None): import nose; nose.build(model,reg)   # before the clothes: they give up their own triangles for it
        if (getattr(cfg,'shell',{}).get('grown') or {}).get('hood'): import hood; hood.build(model,reg)      # one smooth shell for crown, sides and back, own places on the skin
        import eyeball; eyeball.build(model,reg)      # last thing on the face, before the clothes 
    if not any(a in args for a in ('--head','--face')):
        import costume
        costume.build(model,reg)
    model.finish(cfg.root/('work' if preview else 'model'),cfg.name)
    if getattr(cfg,'tone_even',None) and '--body-only' not in args and not any(x in args for x in ('--head','--face')): import tone; tone.run(cfg.root/('work' if preview else 'model'),cfg.name,cfg.tone_even)      # one skin tone from the face to the hands; only the picture
if __name__=='__main__': main()
