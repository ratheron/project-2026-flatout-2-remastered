"""The panoramas behind the tracks (*_background_*): four strips of 90 degrees below each other, together one closed ring.
Painted as one ring at 4x with the method of the ground textures, colours of large areas and the outline (alpha) stay the original's.
backdrop.py test <area/name>:<x>,... <strength>/<cn>,... | run <area/name> ...   -> backdrop/<area>-<name>.png (RGBA, 4x)"""
import sys, json, time, hashlib, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
import skygen as K
from sheet1 import dds, W
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
G=K.G; S=4; P=json.loads((Path(__file__).parent/"backdrops.json").read_text()); K.NEG="blurry, smooth, out of focus, painting, cartoon, text, watermark, frame, border, cgi render, low quality, jpeg artifacts, people, cars"
T=lambda a: torch.from_numpy(a.copy()).cuda().float()/255
def ring(n):
    a,t=n.split("/"); im=np.asarray(dds(W/f"orig/data/tracks/{a}/textures/{t}.dds")); al=im[...,3]; rgb=bleed(im[...,:3],np.where(al>=128,255,0).astype(np.uint8)); h=im.shape[0]//4; s=lambda x: np.concatenate([x[i*h:(i+1)*h] for i in range(4)],1); return s(rgb),s(al)
def sharp(al):      # soft edge of the outline at 4x, same covered area, edge about one texel of the new size
    u=F.interpolate(F.pad(T(al)[None,None],(8,8,0,0),mode="circular"),scale_factor=S,mode="bicubic",align_corners=False)[...,8*S:-8*S].clamp(0,1); u=G.blur(u,1.6); lo,hi=0.,1.
    for _ in range(25):
        t=(lo+hi)/2; v=((u-t)*3.2+.5).clamp(0,1)
        if v.mean()>T(al).mean(): lo=t
        else: hi=t
    return v
def paint(p,cn,D,n,st,c,x=None,seed=1):
    rgb,al=ring(n); w=x is None; rgb=rgb if w else rgb[:,x:x+512]; s=K.smooth_src(T(rgb).permute(2,0,1)[None],.5); s=F.pad(s,(0,0,32,32),mode="reflect")
    return K.paint(p,cn,s,D[P[n]["prompt"]],st,c,cfg=6.,seed=seed,wrapx=w,lock=2.5)[:,:,32*S:-32*S]
u8=lambda v: (v.clamp(0,1)*255+.5).byte().cpu().numpy()
if __name__=="__main__":
    if sys.argv[1]=="test":
        J=[(a.split(":")[0],int(a.split(":")[1])) for a in sys.argv[2].split(",")]; Q=[tuple(map(float,a.split("/"))) for a in sys.argv[3].split(",")]; p,cn,D=K.load([P[n]["prompt"] for n,_ in J]); O=W/"test"; O.mkdir(exist_ok=True)
        for n,x in J:
            rgb,al=ring(n); k=n.split("/")[1]; Image.fromarray(rgb[:,x:x+512]).resize((2048,rgb.shape[0]*4),Image.BICUBIC).save(O/f"{k}_orig.png")
            for st,c in Q: t0=time.time(); Image.fromarray(u8(paint(p,cn,D,n,st,c,x)[0].permute(1,2,0))).save(O/f"{k}_{st}_{c}.png"); print(n,st,c,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
    else:
        N=sys.argv[2:] or list(P); O=W/"backdrop"; O.mkdir(exist_ok=True); N=[n for n in N if not (O/f"{n.replace('/','-')}.png").exists()]
        if N:
            p,cn,D=K.load(sorted({P[n]["prompt"] for n in N}))
            for n in N:
                t0=time.time(); rgb,al=ring(n); S=K.S=4096//(rgb.shape[1]//4); o=paint(p,cn,D,n,P[n].get("strength",.75),P[n].get("cn",.5)); a=sharp(al); w=o.shape[3]//4; o=u8(o[0].permute(1,2,0)); a=u8(a[0,0]); r=np.dstack([o,a]); r=np.concatenate([r[:,i*w:(i+1)*w] for i in range(4)],0)
                r[...,:3]=bleed(r[...,:3],np.where(r[...,3]>8,255,0).astype(np.uint8)); Image.fromarray(r).save(O/f"{n.replace('/','-')}.png",compress_level=1); print(n,r.shape,f"alpha mean {al.mean():.1f} -> {a.mean():.1f}, {time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
