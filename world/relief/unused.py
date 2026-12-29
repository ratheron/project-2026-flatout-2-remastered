"""Pictures a layout loads although nothing that stands there uses them (neither scenery nor a placed loose thing). usage: unused.py layout ..."""
import sys; from paths import WORLD as S; import lay,track,collections; from fo2.w32 import read_w32; from pathlib import Path
def unused(L):
    a,t,l=lay.split(L); w=read_w32(S/a/t/l/'geometry/track_geom.w32'); low=lambda x:x.lower().rsplit('.',1)[0]; mt=lambda si:[low(x) for x in w.materials[w.surfaces[si].material].textures if x]
    fixed=set(); props=set(); models=set()
    for si in w.static_surfaces: fixed.update(mt(si))
    for x in w.trees:
        for si in x.surfaces: fixed.update(mt(si))
    placed=collections.Counter(m for p in w.props for m in p.models)
    for i,m in enumerate(w.models):
        for si in m.surfaces: (props if placed[i] else models).update(mt(si))
    every={low(x) for m in w.materials for x in m.textures if x}; return every,fixed,props,models
if __name__=='__main__':
    for L in sys.argv[1:]:
        e,f,p,m=unused(L); print(L,len(e),'pictures; fixed',len(f),'loose',len(p),'| only models that are not placed:',sorted(m-f-p),'| in no surface:',sorted(e-f-p-m))
