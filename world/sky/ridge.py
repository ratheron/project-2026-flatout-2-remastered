"""Thin straight lines the generator leaves in smooth sky: borders of its tiles and of the faces, about one level bright, seen because they run straight over hundreds of pixels.
Everything narrow in the difference to the original that stays the same over a long straight piece goes out (clouds do not run exactly upright or level for so long); a band beside every edge is tied to the original.
ridge.py look|fix <sky>...   (fix always starts from the untreated picture in sky3/)"""
import sys, os, shutil, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"]=""
from PIL import Image
from scipy import ndimage as nd
from sheet1 import dds, W
A=lambda im: np.asarray(im.convert("RGB")).astype(np.float32); L=np.array([.299,.587,.114]); BAND=160; SOFT=70; g1=lambda a,s,ax: nd.gaussian_filter1d(a,s,axis=ax,mode="nearest",truncate=3)
def up(o,s): return np.dstack([nd.zoom(nd.gaussian_filter(o[...,c],.8,mode="nearest"),s,order=1,grid_mode=True,mode="nearest") for c in range(3)])
def lines(d,ax):      # upright lines: ax=0
    m=np.stack([g1(np.clip(d[...,c],-5,5),80,ax) for c in range(3)],-1); return m-g1(m,16,1-ax)
def strip(d):
    m=np.stack([g1(np.clip(d[...,c],-6,6),SOFT,0) for c in range(3)],-1); f=np.clip((BAND-np.arange(d.shape[1]))/(BAND*.6),0,1); return m*f[None,:,None]
def edges(d,k):
    r=np.zeros_like(d); r[:,:BAND]+=strip(d[:,:BAND]); r[:,::-1][:,:BAND]+=strip(d[:,::-1][:,:BAND]); r[:BAND]+=strip((d-r)[:BAND].transpose(1,0,2)).transpose(1,0,2)
    if k=="u": r[::-1][:BAND]+=strip((d-r)[::-1][:BAND].transpose(1,0,2)).transpose(1,0,2)
    return r
def level(o,s):      # level lines only where the original itself is smooth from row to row: the haze at the horizon keeps its sharper look
    g=np.abs(np.gradient(nd.gaussian_filter(o@L,(1,6)),axis=0)); return np.kron(np.clip(1.6-g*1.2,0,1),np.ones((s,s),np.float32))[...,None]
def measure(d): v=np.abs(lines(d,0)@L); h=np.abs(lines(d,1)@L); return [float(np.quantile(v,.999)),float(v.max()),float(np.quantile(h,.999)),float(h.max())]
if __name__=="__main__":
    for t in sys.argv[2:]:
        M=[]
        for k in "lfrbu":
            f=W/f"sky/{t}_{k}.png"; b=W/f"sky3/{t}_{k}.png"; o=A(dds(W/f"orig/data/global/skybox/{t}_{k}.dds")); b.parent.mkdir(exist_ok=True)
            if sys.argv[1]=="fix" and not b.exists(): shutil.copy2(f,b)
            x=A(Image.open(b if sys.argv[1]=="fix" else f)); s=x.shape[1]//o.shape[1]; u=up(o,s); d=x-u; m0=measure(d)
            if sys.argv[1]=="fix":
                w=level(o,s); y=x.copy()
                for _ in range(2): y-=lines(y-u,0); y-=lines(y-u,1)*w
                y-=edges(y-u,k); m1=measure(y-u); M.append((m0,m1)); g=np.random.default_rng(1).random(y.shape[:2])[...,None]; tmp=f.with_suffix(".tmp"); Image.fromarray(np.clip(np.floor(y+g),0,255).astype(np.uint8)).save(tmp,format="PNG",compress_level=1); os.replace(tmp,f)
            else: M.append((m0,))
        print(t,"upright 99.9 %, highest; level 99.9 %, highest:"," -> ".join(str(np.round(np.mean([m[i] for m in M],0),2)) for i in range(len(M[0]))),flush=True)
