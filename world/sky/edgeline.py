"""Is there a line along the face edges that the installed skies do not have? (new - reference) averaged along pieces of the edge, against the same difference further in. edgeline.py <sky>..."""
import sys, os, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"]=""
from PIL import Image
from scipy import ndimage as nd
from sheet1 import dds, W
L=np.array([.299,.587,.114]); A=lambda im: np.asarray(im.convert("RGB")).astype(np.float32)@L; tot={}
def half(a,n):
    while a.shape[1]>n: a=a.reshape(a.shape[0]//2,2,a.shape[1]//2,2).mean((1,3))
    return a if a.shape[1]==n else nd.zoom(a,n//a.shape[1],order=1,grid_mode=True,mode="nearest")
def line(d): r=[]; n=d.shape[0]; return max(np.abs((lambda p: p[:14]-p[40:120].mean())(d[i*n//8:(i+1)*n//8].mean(0))).max() for i in range(8))
for t in sys.argv[1:]:
    o=[]; ref={k:half(A(dds(W/f"orig/data/global/skybox/{t}_{k}.dds")),2048) for k in "lfrb"}
    for name,p in (("installed","cur"),("first new","sky3"),("now","dds")):
        R=[]
        for k in "lfrb":
            f={"cur":W/f"cur/data/global/skybox/{t}_{k}.dds","sky3":W/f"sky3/{t}_{k}.png","dds":W/f"dds/global~skybox~{t}_{k}.dds"}[p]
            if not f.exists(): continue
            d=half(A(dds(f) if f.suffix==".dds" else Image.open(f)),2048)-ref[k]; R+=[line(d),line(d[:,::-1])]
        if R: o.append(f"{name} {np.mean(R):.2f} (worst {max(R):.2f})"); tot.setdefault(name,[]).append(np.mean(R))
    print(t," | ".join(o),flush=True)
print("all",{k:round(float(np.mean(v)),2) for k,v in tot.items()})
