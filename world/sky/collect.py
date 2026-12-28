"""finished pictures -> final/<path with ~>.png. An original that exists several times under other names gets the same new picture everywhere."""
import hashlib, os, shutil, sys, collections, numpy as np
from pathlib import Path
from PIL import Image
from sheet1 import dds, W
O=W/"orig/data"; F=W/"final"; F.mkdir(exist_ok=True); H=collections.defaultdict(list); h=lambda f: hashlib.md5(f.read_bytes()[128:]).hexdigest()
for f in list((O/"global/skybox").glob("*.dds"))+list((O/"tracks").glob("*/textures/*background*.dds"))+list((O/"tracks").glob("*/textures/*.dds")):
    r=f.relative_to(O).with_suffix("").as_posix(); k=h(f)
    if r not in H[k]: H[k].append(r)
def put(src,rel):
    n=0
    for r in H.get(h(O/f"{rel}.dds"),[rel]):
        t=F/(r.replace("/","~")+".png")
        if not t.exists() or t.stat().st_mtime<src.stat().st_mtime:
            if t.exists(): t.unlink()
            os.link(src,t); n+=1
    return n
new=0
for f in (W/"sky").glob("*.png"):
    t=f.stem.rsplit("_",1)[0]
    if (W/"sky"/f"{t}_u.png").exists(): new+=put(f,f"global/skybox/{f.stem}")
for f in (W/"backdrop2").glob("*.png"):      # the second round (backdrop4) counts where there is one
    a,t=f.stem.split("-",1); g=W/"backdrop4"/f.name; new+=put(g if g.exists() else f,f"tracks/{a}/textures/{t}")
for f in (W/"clouds").glob("*_clouds_top.png"):
    for g in (f,f.with_name(f.name.replace("_top","_bottom"))):
        t=F/f"global~atmosphere~{g.name}"; im=Image.open(g)
        if np.asarray(im.getchannel("A")).max()==0: im=im.resize((im.width//4,im.height//4))      # nothing in it: stays at the original's size
        if not t.exists(): im.save(t,compress_level=1); new+=1
for f in (W/"small").glob("*.png") if len(sys.argv)>1 and "small" in sys.argv else []:
    a,t=f.stem.split("-",1); new+=put(f,f"tracks/{a}/textures/{t}")
print(new,"new of",len(list(F.glob("*.png"))),"final pictures:",*collections.Counter(p.name.split("~")[0]+"/"+p.name.split("~")[1] for p in F.glob("*.png")).items())
