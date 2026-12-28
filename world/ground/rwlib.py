"""Tools for the textures that were sent back: careful second passes, single spots redone, regions mixed."""
import json, sys, time, numpy as np, torch
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
import gen_sdxl as G
A=Path.home()/"fo2work/gen/all"; L={e["hash"]:e for e in json.loads((A/"items.json").read_text())}; O=A/"rework"; O.mkdir(exist_ok=True); T=O/"tmp"; T.mkdir(exist_ok=True)
NEG0=G.NEG; NEGT="blurry, smooth, out of focus, painting, low quality, jpeg artifacts, misspelled text, gibberish letters, deformed"
M=[]
def pipe():
    if not M: M.extend(G.load())
    return M
def src(h): a=np.asarray(Image.open(L[h]["src"]).convert("RGBA")); return a[...,:3].copy(),a[...,3].copy()
def own(kind,h): return np.asarray(Image.open(A/kind/f"{h}.png").convert("RGB")).copy()
def size(a,w,h=None,f=Image.LANCZOS): h=h or w; im=Image.fromarray(a); return a if im.size==(w,h) else np.asarray(im.resize((w,h),f))
def redo(img,prompt,strength=.45,cn=.8,cfg=5.,k=1,lock=6.,wrap=True,neg=NEG0,seed=1,cond_blur=0,tail=", extremely detailed, sharp focus"):
    """img2img over a picture that is already big; k = work at k times its size and shrink again"""
    p,c=pipe(); G.NEG=neg; h,w=img.shape[:2]; im=np.ascontiguousarray(img); o=G.generate(p,c,im,prompt+tail,strength,cn,cfg,scale=k,wrap=wrap,lock=lock,seed=seed,cond_blur=cond_blur); return size(o,w,h)
def soft(shape,box,feather):
    """1 inside box (fractions x,y,w,h), fading out over `feather` px towards the outside"""
    H,W=shape[:2]; x,y,w,h=box; m=np.zeros((H,W),np.float32); m[max(0,int(y*H)):int((y+h)*H),max(0,int(x*W)):int((x+w)*W)]=1; f=feather/2.; return gaussian_filter(m,f)[...,None] if f else m[...,None]
def mix(a,b,m): return (a.astype(np.float32)*(1-m)+b.astype(np.float32)*m+.5).clip(0,255).astype(np.uint8)
def spot(base,start,box,prompt,strength=.6,cn=.6,cfg=6.,work=1024,margin=.35,feather=None,neg=NEG0,seed=1,lock=16.,cond_blur=0,tone=True):
    """redo one spot: box (fractions) of `start` (same size as base) is enlarged to `work` px, painted again and faded into base"""
    H,W=base.shape[:2]; x,y,w,h=box; x0,y0,x1,y1=[int(round(v)) for v in ((x-margin*w)*W,(y-margin*h)*H,(x+w+margin*w)*W,(y+h+margin*h)*H)]; x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,W),min(y1,H)
    c=start[y0:y1,x0:x1]; f=work/max(c.shape[:2]); ww,hh=[max(8,int(round(v*f/8))*8) for v in (c.shape[1],c.shape[0])]; big=size(c,ww,hh,Image.BICUBIC); o=redo(big,prompt,strength,cn,cfg,1,lock,False,neg,seed,cond_blur); o=size(o,x1-x0,y1-y0)
    m=np.zeros((H,W),np.float32); m[int(y*H):int((y+h)*H),int(x*W):int((x+w)*W)]=1; fe=feather if feather is not None else max(2,min(w*W,h*H)*margin*.35); m=gaussian_filter(m,fe/2)[y0:y1,x0:x1,None]
    r=base.copy(); q=o.astype(np.float32); b=base[y0:y1,x0:x1].astype(np.float32); r[y0:y1,x0:x1]=(b*(1-m)+q*m+.5).clip(0,255).astype(np.uint8); return r
def keep(h,a,v="a",alpha=None):
    im=Image.fromarray(a if alpha is None else np.dstack([a,alpha])); im.save(O/f"{h}_{v}.png",compress_level=1); print(L[h]["name"],L[h]["area"],v,im.size,flush=True)
def crops(out,rows,n=560):
    """rows: [(label, [pictures], box)] -> one sheet"""
    from PIL import ImageDraw
    k=max(len(r[1]) for r in rows); S=Image.new("RGB",(k*(n+8),len(rows)*(n+20)),(20,20,20)); d=ImageDraw.Draw(S)
    for i,(t,P,b) in enumerate(rows):
        for j,p in enumerate(P):
            H,W=p.shape[:2]; x,y,w,h=b; im=Image.fromarray(p[int(y*H):int((y+h)*H),int(x*W):int((x+w)*W)]); f=n/max(im.size); S.paste(im.resize((max(1,int(im.width*f)),max(1,int(im.height*f))),Image.LANCZOS if f<1 else Image.BICUBIC),(j*(n+8),i*(n+20)+18))
        d.text((4,i*(n+20)+3),t,fill=(255,230,120))
    S.save(out,quality=90)
def quiet(seed,scale=1.,lo=.012,hi=.035):
    """1 where the readable version is calm (no letters, no edges), 0 around writing and drawings"""
    from scipy.ndimage import gaussian_filter as g, maximum_filter
    y=(seed.astype(np.float32)*[.299,.587,.114]).sum(2)/255; u=seed.astype(np.float32)/255; c=np.stack([g(u[...,i],3*scale)-g(u[...,i],9*scale) for i in range(3)],-1); e=np.abs(c).max(-1); e=maximum_filter(e,int(7*scale)); e=g(e,3*scale); return (1-((e-lo)/(hi-lo)).clip(0,1))[...,None]
def surface(ref,sdx,seed,amount=1.,**k):
    """the SDXL surface on the readable version: everything in calm places, nothing on the letters"""
    m=quiet(seed,seed.shape[0]/2048,**k)*amount; return mix(ref,sdx,m)
def ycc(a): return np.asarray(Image.fromarray(a).convert("YCbCr")).astype(np.float32)
def calm_colour(a,ref,lim=7.,s=3.):
    """colours may not wander more than `lim` from the readable version (no green or orange ghosts), brightness stays"""
    x,r=ycc(a),ycc(ref); g=lambda c: gaussian_filter(c,s)
    for i in (1,2):
        d=x[...,i]-g(r[...,i]); x[...,i]=np.where(np.abs(x[...,i]-r[...,i])>lim, g(r[...,i])+np.clip(d,-lim,lim), x[...,i])
    return np.asarray(Image.fromarray(x.clip(0,255).astype(np.uint8),"YCbCr").convert("RGB"))
def grey_shadow(a,box):
    """takes the purple out of the dark shadows inside box"""
    H,W=a.shape[:2]; x,y,w,h=box; r=a.copy(); s=r[int(y*H):int((y+h)*H),int(x*W):int((x+w)*W)].astype(np.float32); l=(s*[.299,.587,.114]).sum(2,keepdims=True); p=((np.minimum(s[...,0:1],s[...,2:3])-s[...,1:2]-3)/12).clip(0,1); r[int(y*H):int((y+h)*H),int(x*W):int((x+w)*W)]=(s*(1-p)+(l*[1.,1.02,.98]+6)*p).clip(0,255).astype(np.uint8); return r
