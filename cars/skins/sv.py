"""SeedVR2 x4 for car textures, in tiles of 512 with 32 px around. usage: sv.py tiles|join <outdir> <tag> name [name ...]   (names of files in ~/fo2work/cars26/src; "x@2" = the picture is halved first, then x8)"""
import sys, json, numpy as np
from pathlib import Path
from PIL import Image
R=Path.home()/"fo2work/cars26"; S=R/"src"; P,T=32,512
def load(n):
    f,_,d=n.partition("@"); a=np.asarray(Image.open(next(p for p in (R/"pre"/(f+".png"),S/(f+".png")) if p.exists())).convert("RGBA"))[...,:3]   # pre/: clean paint without the DXT blocks (prep.py)
    if d: a=np.asarray(Image.fromarray(a).resize((a.shape[1]//int(d),a.shape[0]//int(d)),Image.LANCZOS))
    return a
def boxes(h,w): return [(y,x,min(T,h),min(T,w)) for y in range(0,h,T) for x in range(0,w,T)]
def tiles(od,tag,N):
    G={}
    for n in N:
        if (od/(n+".png")).exists(): continue
        a=load(n); h,w=a.shape[:2]; q=np.pad(a,((P,P),(P,P),(0,0)),mode="reflect")
        for y,x,th,tw in boxes(h,w): G.setdefault(min(th,tw)+2*P,[]).append((f"{n}__{y}_{x}",q[y:y+th+2*P,x:x+tw+2*P]))
    for s,l in G.items():
        d=od/f"tiles_{tag}_{s*4}"; d.mkdir(parents=True,exist_ok=True)
        for n,t in l:
            if not (d/(n+".png")).exists(): Image.fromarray(t).save(d/(n+".png"))
    print({k:len(v) for k,v in G.items()})
def join(od,tag,N):
    O={f.stem:f for f in [*od.glob("tiles_*_out/*.png"),*od.glob(f"tiles_{tag}_*_out/*.png")]}      # the tiles of this batch win over older ones
    for n in N:
        if (od/(n+".png")).exists(): continue
        a=load(n); h,w=a.shape[:2]; s=4; Q=P*s; acc=np.zeros((h*s+2*Q,w*s+2*Q,3),np.float32); ws=np.zeros(acc.shape[:2]+(1,),np.float32); R_=16*s
        for y,x,th,tw in boxes(h,w):
            im=Image.open(O[f"{n}__{y}_{x}"]).convert("RGB"); want=((tw+2*P)*s,(th+2*P)*s); b=np.asarray(im if im.size==want else im.resize(want,Image.LANCZOS)).astype(np.float32); q=Q-R_//2; b=b[q:-q,q:-q]
            r=lambda k: np.minimum(1,np.minimum(np.arange(k)+.5,k-np.arange(k)-.5)/R_); m=(r(b.shape[0])[:,None]*r(b.shape[1])[None])[...,None].astype(np.float32); y0,x0=y*s+q,x*s+q; acc[y0:y0+b.shape[0],x0:x0+b.shape[1]]+=b*m; ws[y0:y0+b.shape[0],x0:x0+b.shape[1]]+=m
        o=(acc/np.maximum(ws,1e-6))[Q:-Q,Q:-Q]; Image.fromarray((o+.5).clip(0,255).astype(np.uint8)).save(od/(n+".png"),compress_level=1); print("joined",n,o.shape,flush=True)
if __name__=="__main__": od=R/sys.argv[2]; od.mkdir(parents=True,exist_ok=True); {"tiles":tiles,"join":join}[sys.argv[1]](od,sys.argv[3],sys.argv[4:])
