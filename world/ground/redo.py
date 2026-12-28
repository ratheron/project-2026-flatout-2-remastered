"""Trees and branches again: painted on white like a cut-out photo, then keyed, so the outline gets the new leaves too.
usage: redo.py gen | key | sheet     results in all/redo/<hash>_<variant>.png (RGBA)"""
import json, sys, time, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
import gen_sdxl as G
A=Path.home()/"fo2work/gen/all"; O=A/"redo"; O.mkdir(exist_ok=True); L={e["hash"]:e for e in json.loads((A/"items.json").read_text())}
J={"A2C29EA3D563":("branch","photo of autumn oak tree crowns and branches with thousands of tiny green, yellow and red leaves, thin dark twigs, seen from far away, isolated on a plain white background"),
   "5FD399906386":("trees","photo of whole maple trees in autumn seen from far away, dense crowns of thousands of tiny green, yellow and orange leaves, thin branches, brown trunks, isolated on a plain white background"),
   "532A41DD3180":("firs","photo of tall norway spruce trees seen from far away, dense dark green drooping branches with fine short needles, straight brown trunks, forest edge, isolated on a plain white background")}
NEG=G.NEG+", close-up, macro, big leaves, long grass, curls, swirls, tangled strings, fur, snow, white outlines"
def src(h): a=np.asarray(Image.open(L[h]["src"]).convert("RGBA")).astype(np.float32); return a[...,:3],a[...,3:]/255
def white(h): c,a=src(h); return (c*a+255*(1-a)+.5).clip(0,255).astype(np.uint8)
def gb(x,s): t=torch.from_numpy(np.ascontiguousarray(x)).cuda().float().permute(2,0,1)[None]; return G.blur(t,s)[0].permute(1,2,0).cpu().numpy()
def key(h,im):  # im: float HxWx3 on white -> RGBA. The old outline only says what is surely in and surely out; colours come out without the white behind them
    c,a=src(h); H,W=im.shape[:2]; k=W/c.shape[1]
    up=lambda x: np.stack([np.asarray(Image.fromarray(x[...,i].astype(np.float32),"F").resize((W,H),Image.BICUBIC)) for i in range(x.shape[-1])],-1)
    ua=up(a).clip(0,1); wide=gb(ua,1.0*k); wt=a**3; old=(gb(c*wt,2.)+c*wt*.5)/np.maximum(gb(wt,2.)+wt*.5,1e-3); far=gb(c*wt,8.)/np.maximum(gb(wt,8.),1e-3); m=(gb(wt,2.)/.05).clip(0,1)
    fg=up((old*m+far*(1-m)).clip(0,190)); d=255-fg   # colour the leaves had around here
    raw=(((255-im)*d).sum(-1,keepdims=True)/np.maximum((d*d).sum(-1,keepdims=True),1)).clip(0,1)
    low=im.min(-1,keepdims=True); notwhite=((205-low)/50).clip(0,1); sure=((wide-.9)/.08).clip(0,1)*notwhite
    col=((im-255*(1-np.maximum(raw,.2)))/np.maximum(raw,.2)).clip(0,255); y=lambda x:(x*np.array([.299,.587,.114])).sum(-1,keepdims=True)
    lim=np.maximum(y(fg)*2.2+25,1); col=col*np.minimum(1,lim/np.maximum(y(col),1)); al=((raw-.5)*2+.5).clip(0,1); al=np.maximum(al,sure)*((wide-.06)/.12).clip(0,1)*((gb(ua,3.*k)-.04)/.05).clip(0,1)   # the last one drops the specks far from any leaf
    A8=(al[...,0]*255+.5).astype(np.uint8); solid=np.where(A8>110,255,0).astype(np.uint8); col=bleed((col+.5).clip(0,255).astype(np.uint8),solid)
    print(h,"coverage old %.3f new %.3f  colour old %s new %s"%(ua.mean(),al.mean(),((c*a).sum((0,1))/a.sum()).round(),((col*al).sum((0,1))/al.sum()).round()),flush=True); return np.dstack([col,A8])
if sys.argv[1]=="gen":
    G.NEG=NEG; p,cn=G.load(); only=sys.argv[2:] 
    V={"a4":lambda r,q:G.generate(p,cn,r,q,.75,.5,6.,scale=4),
       "b8":lambda r,q:G.generate(p,cn,r,q,.75,.5,6.,scale=8),
       "c8":lambda r,q:G.generate(p,cn,G.generate(p,cn,r,q,.6,.6,5.,scale=2),q,.6,.5,6.,scale=4,lock=1.0),
       "d8":lambda r,q:G.generate(p,cn,r,q,.9,.4,5.,scale=8,cond_blur=.7)}
    for h,(n,q) in J.items():
        for v,f in V.items():
            if only and v not in only: continue
            t=time.time(); o=Image.fromarray(f(white(h),q+", extremely detailed, sharp focus")); o=o if o.width==2048 else o.resize((2048,2048),Image.LANCZOS); o.save(O/f"{h}_{v}_w.png"); print(n,v,f"{time.time()-t:.0f}s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
if sys.argv[1]=="white": 
    d=A/"redo/seedin"; d.mkdir(exist_ok=True)
    for h in J: w=white(h); P=32; n=w.shape[0]; i=np.arange(-P,n+P)%n; Image.fromarray(w[i][:,i]).save(d/f"{h}.png")
if sys.argv[1]=="key":
    s=O/"seedout"
    for f in sorted(s.glob("*.png")) if s.exists() else []:
        im=Image.open(f).convert("RGB"); im=im if im.size==(2304,2304) else im.resize((2304,2304),Image.LANCZOS); im.crop((128,128,2176,2176)).save(O/f"{f.stem}_s4_w.png")
    for f in sorted(O.glob("*_w.png")):
        h=f.name.split("_")[0]; Image.fromarray(key(h,np.asarray(Image.open(f).convert("RGB")).astype(np.float32)),"RGBA").save(O/f.name.replace("_w.png",".png"),compress_level=1)
