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
        if '--face' not in args and hasattr(cfg,'shell') and (not cfg.shell.get('grown') or cfg.shell['grown'].get('hang')): import shell; (__import__('bob') if cfg.shell.get('cut') else shell).build(model,reg)
        elif '--face' not in args and hasattr(cfg,'hair'):
            try: import haircut
            except ImportError: haircut=None
            haircut and haircut.build(model,reg)
        if '--face' not in args and (getattr(cfg,'jawline',None) or {}).get('tone'): import jawline; jawline.tone(model,reg)      # last: jaw, neck and hair have their final shape
        if '--face' not in args and getattr(cfg,'front34',None): import front34; front34.build(model,reg)      # the hair in front of her right ear, whole from head_34
        if '--face' not in args and getattr(cfg,'touch',None): import touch; touch.run(model,reg)
        import eyeball; eyeball.build(model,reg)      
    if not any(a in args for a in ('--head','--face')):
        import costume
        costume.build(model,reg)
        if getattr(cfg,'polish',None):
            import polish; polish.run(model,reg)      # nose, jaw, light and shade, the lock in front of the ear: after the clothes, because they still touch the neck
            import numpy as np; model.eye_skin=[(q,np.pad(k,(0,len(q['pos'])-len(k)))) for q,k in model.eye_skin]      # the new points of nose and jaw are no skin beside the lids
            if 'strands' in cfg.polish: import strand; strand.build(model,reg,cfg.polish['strands'])
        if getattr(cfg,'left',None): import left; left.run(model,reg,cfg.left)      # what shows when she turns to her left
    model.finish(cfg.root/('work' if preview else 'model'),cfg.name)
    if not any(a in args for a in ('--head','--face')):
        import sound
        try: sound.check(model,cfg)
        except SystemExit:      # a model with a fault does not leave the lab: go.sh then keeps the last good one
            for e in('.npz','.parts.npz','.low.npz','.png'): (cfg.root/('work' if preview else 'model')/(cfg.name+e)).unlink(missing_ok=True)
            raise
if __name__=='__main__': main()
