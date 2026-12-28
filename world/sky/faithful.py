"""Ties the finished panoramas closer to the original, on the CPU: brightness of everything wider than about <lum> original texels and colour of everything
wider than <chr> texels are the original's again. Fields listed in KEEP (lettering) are the original's own, only enlarged.
faithful.py try <area/name> <x> <y> <w> <h> | all [lum chr]"""
import sys, os, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
os.environ["CUDA_VISIBLE_DEVICES"]=""; torch.set_num_threads(8)
from sheet1 import dds, W
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
KEEP={"canal/canal_background_day":[(1262,1482,1562,1546)],"canal/canal_background_sunset":[(1262,1482,1562,1546)]}
def blur(x,s):
    r=int(3*s+.5); t=torch.arange(-r,r+1).float(); k=torch.exp(-t*t/(2*s*s)); k/=k.sum(); c=x.shape[1]; x=F.conv2d(F.pad(x,(r,r,0,0),mode="circular"),k.view(1,1,1,-1).repeat(c,1,1,1),groups=c); return F.conv2d(F.pad(x,(0,0,r,r),mode="replicate"),k.view(1,1,-1,1).repeat(c,1,1,1),groups=c)
T=lambda a: torch.from_numpy(a.copy()).float().permute(2,0,1)[None]/255; L=torch.tensor([.299,.587,.114]).view(1,3,1,1)
def strips(a): h=a.shape[0]//4; return np.concatenate([a[i*h:(i+1)*h] for i in range(4)],1)
def back(a): w=a.shape[1]//4; return np.concatenate([a[:,i*w:(i+1)*w] for i in range(4)],0)
def work(n,lum,chro):
    a,t=n.split("/"); o=strips(np.asarray(dds(W/f"orig/data/tracks/{a}/textures/{t}.dds"))); new=strips(np.asarray(Image.open(W/f"backdrop/{a}-{t}.png"))); k=new.shape[0]//o.shape[0]
    src=T(bleed(o[...,:3],np.where(o[...,3]>=128,255,0).astype(np.uint8))); up=F.interpolate(F.pad(src,(4,4,0,0),mode="circular"),scale_factor=k,mode="bicubic",align_corners=False)[...,4*k:-4*k].clamp(0,1); x=T(new[...,:3]); s=4096//(o.shape[1]//4)*0+k*(o.shape[1]//4)/1024      # radius in texels of a 1024 px strip
    d=up-x; y=(d*L).sum(1,keepdim=True); c=d-y; r=x+blur(y,lum*s)+blur(c,chro*s); r=r.clamp(0,1)
    r=(r[0].permute(1,2,0).numpy()*255+.5).astype(np.uint8); u=(up[0].permute(1,2,0).numpy()*255+.5).astype(np.uint8); r=back(np.dstack([r,new[...,3]])); u=back(u)
    for x0,y0,x1,y1 in KEEP.get(n,[]):
        m=np.zeros(r.shape[:2],np.float32); m[y0:y1,x0:x1]=1; m=blur(torch.from_numpy(m)[None,None],4.)[0,0].numpy()[...,None]; r[...,:3]=(r[...,:3]*(1-m)+u*m+.5).astype(np.uint8)
    r[...,:3]=bleed(r[...,:3],np.where(r[...,3]>8,255,0).astype(np.uint8)); return r,u
if __name__=="__main__":
    if sys.argv[1]=="try":
        n=sys.argv[2]; x,y,w,h=map(int,sys.argv[3:7]); a,t=n.split("/"); c=lambda i: Image.fromarray(i[y:y+h,x:x+w,:3]); P=[]; old=np.asarray(Image.open(W/f"backdrop/{a}-{t}.png"))
        for l,q in((1.5,1.),(1.,.8)): r,u=work(n,l,q); P.append(c(r))
        S=Image.new("RGB",(w*2+6,h*2+6)); S.paste(c(u),(0,0)); S.paste(c(old),(w+6,0)); S.paste(P[0],(0,h+6)); S.paste(P[1],(w+6,h+6)); S.save(W/f"try-{t}.jpg",quality=90)
    else:
        l,q=map(float,sys.argv[2:4]) if len(sys.argv)>3 else (1.5,1.); O=W/"backdrop2"; O.mkdir(exist_ok=True)
        for f in sorted((W/"backdrop").glob("*.png")): a,t=f.stem.split("-",1); r,_=work(f"{a}/{t}",l,q); Image.fromarray(r).save(O/f.name,compress_level=1); print(f.stem,flush=True)
