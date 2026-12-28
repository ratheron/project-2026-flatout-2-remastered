# usage: all_run.py sdxl|tiles|join [from to]      (every step skips what exists, most visible textures first)
import json, re, sys, time, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
A=Path.home()/"fo2work/gen/all"; L=json.loads((A/"items.json").read_text()); step=sys.argv[1]; P,T=32,512
lo,hi=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (0,len(L)); L=L[lo:hi]
def load(e):
    a=np.asarray(Image.open(e["src"]).convert("RGBA")); rgb=a[...,:3]
    return bleed(rgb,a[...,3]).copy() if e["cut"] else rgb.copy()
def plan(e,rgb):  # scale to generate at: the target size, but at least 1024 on the short side (small ones are shrunk again)
    h,w=rgb.shape[:2]; s=max(e["w"]//w,1); 
    while min(h,w)*s<1024 and s<8: s*=2
    return min(s,8)
def save(o,e,d):
    im=Image.fromarray(o); im=im if im.size==(e["w"],e["h"]) else im.resize((e["w"],e["h"]),Image.LANCZOS); t=A/d/(e["hash"]+".tmp"); im.save(t,format="PNG",compress_level=1); t.replace(A/d/(e["hash"]+".png"))
if step=="sdxl":
    from gen_sdxl import load as lp, generate
    D=json.loads((A/"prompts.json").read_text()); (A/"sdxl").mkdir(exist_ok=True); p,cn=lp(); t0=time.time(); n=0
    for e in L:
        if (A/"sdxl"/(e["hash"]+".png")).exists(): continue
        d=dict(D[e["hash"]]); rgb=load(e); s=plan(e,rgb)
        if d["kind"] not in ("asphalt","concrete_road","dirt_ground","grass_ground"): d["prompt"]=re.sub(r",? *(as )?seen (straight |directly )?from above","",d["prompt"])
        try: o=generate(p,cn,rgb,d["prompt"]+", extremely detailed, sharp focus"+(", monochrome" if d["gray"] else ""),.75,.5,6.,wrap=True,scale=s)
        except Exception as x: print("FAILED",e["name"],repr(x)[:200],flush=True); torch.cuda.empty_cache(); continue
        save(o,e,"sdxl"); n+=1
        if n%10==0: print(f"sdxl {n} {e['name']} x{s} {(time.time()-t0)/n:.1f}s each",flush=True)
if step=="tiles":  # SeedVR2 input: tiles of up to 512 with 32 px of wrapped surroundings, sorted into folders by output size, 80 per folder
    G={}
    for e in L:
        if (A/"seedvr2"/(e["hash"]+".png")).exists(): continue
        rgb=load(e); h,w=rgb.shape[:2]; s=min(plan(e,rgb),4)
        for y in range(0,h,T):
            for x in range(0,w,T):
                th,tw=min(T,h),min(T,w); t=rgb[np.arange(y-P,y+th+P)%h][:,np.arange(x-P,x+tw+P)%w]; G.setdefault((min(t.shape[:2])*s),[]).append((f"{e['hash']}_{y}_{x}_{s}",t))
    for r,l in G.items():
        for i in range(0,len(l),80):
            f=A/"tiles"/f"{lo:04d}-{i//80:03d}_{r}"
            if f.with_name(f.name+"_out").exists() and len(list(f.with_name(f.name+"_out").glob("*.png")))>=len(l[i:i+80]): continue
            f.mkdir(parents=True,exist_ok=True); [Image.fromarray(t).save(f/f"{n}.png") for n,t in l[i:i+80]]
    print({k:len(v) for k,v in G.items()})
if step=="join":
    import torch.nn.functional as F
    from gen_sdxl import blur
    (A/"seedvr2").mkdir(exist_ok=True); O={f.stem:f for f in (A/"tiles").glob("*_out/*.png")}; D=json.loads((A/"prompts.json").read_text()); miss=0
    for e in L:
        if (A/"seedvr2"/(e["hash"]+".png")).exists(): continue
        rgb=load(e); h,w=rgb.shape[:2]; s=min(plan(e,rgb),4); W,H=w*s,h*s; acc=np.zeros((H,W,3),np.float32); ws=np.zeros((H,W,1),np.float32); th,tw=min(T,h),min(T,w); ok=True; R=16*s
        for y in range(0,h,T):
            for x in range(0,w,T):
                f=O.get(f"{e['hash']}_{y}_{x}_{s}")
                if f is None: ok=False; break
                want=((tw+2*P)*s,(th+2*P)*s); im=Image.open(f).convert("RGB"); b=np.asarray(im if im.size==want else im.resize(want,Image.LANCZOS)).astype(np.float32)
                q=P*s-R//2; b=b[q:-q,q:-q]; r=lambda n: np.minimum(1,np.minimum(np.arange(n)+.5,n-np.arange(n)-.5)/R); m=(r(b.shape[0])[:,None]*r(b.shape[1])[None])[...,None].astype(np.float32)
                yy=(np.arange(b.shape[0])+y*s-R//2)%H; xx=(np.arange(b.shape[1])+x*s-R//2)%W
                np.add.at(acc,(yy[:,None],xx[None]),b*m); np.add.at(ws,(yy[:,None],xx[None]),m)
            if not ok: break
        if not ok: miss+=1; continue
        X=torch.from_numpy(acc/ws).cuda().permute(2,0,1)[None]/255; S=torch.from_numpy(rgb).cuda().float().permute(2,0,1)[None]/255; U=F.interpolate(F.pad(S,(8,)*4,mode="circular"),scale_factor=s,mode="bicubic")[...,8*s:-8*s,8*s:-8*s].clamp(0,1)
        if D[e["hash"]]["gray"]: X=X.mean(1,keepdim=True).repeat(1,3,1,1)
        X=X-blur(X,2.*s)+blur(U,2.*s); save((X[0].clamp(0,1).permute(1,2,0)*255+.5).byte().cpu().numpy(),e,"seedvr2")
    print("joined",len(list((A/"seedvr2").glob("*.png"))),"missing",miss)
