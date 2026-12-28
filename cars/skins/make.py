"""raw model pictures -> finished liveries (RGBA, 4096), for both models. usage: make.py clean-name...   (the damaged one is made together with its clean one)
seedvr2: the SeedVR2 picture.   sdxl: SDXL painted over the SeedVR2 picture; where it must not improvise the SeedVR2 picture shows (writing, clean calm paint, places where SDXL leaves the original).
both:    colours of the original (everything broader than 2.5 of its pixels), damaged = clean outside the damage, shine mask from the earlier 4x alpha with the same damage border."""
import json, os, sys, cv2, numpy as np
from pathlib import Path
from multiprocessing import Pool
from PIL import Image
R=Path.home()/"fo2work/cars26"; S=R/"src"; SV,SX,OUT=(os.environ.get(k,v) for k,v in (("SV","sv"),("SX","sx"),("OUT","done"))); LOOK=json.loads((R/"look.json").read_text()) if (R/"look.json").exists() else {}; cv2.setNumThreads(2)
Y=np.array([.299,.587,.114],np.float32)
def rd(p,ch=3): a=np.asarray(Image.open(p).convert("RGBA")); return a[...,:3].astype(np.float32) if ch==3 else a.astype(np.float32)
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s,borderType=cv2.BORDER_REFLECT)
def up(a,s,f=cv2.INTER_CUBIC): return cv2.resize(a,s,interpolation=f)
def step(x,a,b): t=((x-a)/(b-a)).clip(0,1); return t*t*(3-2*t)
def lock(n,s,k,sig=2.5): z=(n.shape[1],n.shape[0]); return n+up(G(s,sig),z)-G(n,sig*k)
GR=json.loads((R/"groups.json").read_text()) if (R/"groups.json").exists() else []; LEAD={n:g[0] for g in GR for n in g}   # all colours of one artwork share the boxes of the first
def info(n): return LOOK.get(LEAD.get(n,n)) or LOOK.get(n) or {}
def boxes(name,W,H):   # writing, as a soft mask in the size of the original; wider than found, as the finder is a line off now and then
    m=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1,_ in info(name).get("text",[]):
        w,h=(x1-x0)*W,(y1-y0)*H; t=min(w,h)
        if t>46*W/1024: continue      # big numbers bear a new surface, small writing does not
        gx,gy=(3+1.1*t+(.12*w if w>h else 0),3+1.1*t+(.12*h if h>w else 0)); m[max(0,int(y0*H-gy)):int(y1*H+gy)+1,max(0,int(x0*W-gx)):int(x1*W+gx)+1]=1
    return G(m,1.5)
def gate(src,sv,sx,text,k,lim):
    """1 = SDXL shows, 0 = SeedVR2 shows"""
    h,w=src.shape[:2]; hp=src-G(src,1.2); busy=G(np.abs(hp).max(-1),5.); life=step(busy,.7,2.2)                      # calm clean paint has no structure of its own: none is invented
    dn=lambda a: cv2.resize(lock(a,src,k),(w,h),interpolation=cv2.INTER_AREA); q=lambda a: G(np.sqrt((G(dn(a)-src,1.)**2).sum(-1)),2.); d=cv2.dilate(q(sx)-q(sv),np.ones((9,9),np.uint8)); true=1-step(G(d,1.5),*lim)      # SDXL left the original (lost arrow in a lamp, moved edge)
    u=sv/255; d=np.abs(G(u,3*k/4)-G(u,9*k/4)).max(-1); d=cv2.dilate(d,np.ones((int(7*k/4),)*2,np.uint8)); calm=1-step(G(d,3*k/4),.012,.035)                          # inside writing: only between the letters
    z=(sv.shape[1],sv.shape[0]); t=up(text,z); return (up(life*true,z,cv2.INTER_LINEAR)*(1-t*(1-calm))).clip(0,1)
def esr(name,z):   # the earlier 4x shine mask, sharp; brought back to the original's values
    s=rd(S/(name+".png"),4)[...,3]; f=R/"alpha"/(name+".png")
    a=np.asarray(Image.open(f).convert("L")).astype(np.float32) if f.exists() else up(s,z); a=a if a.shape[::-1]==z else up(a,z); return lock(a[...,None].repeat(1,2) if 0 else a,s,z[0]/s.shape[1],2.)
def one(name):
    out=[]; cond=info(name).get('condition','worn'); two=(S/(name+"_damaged.png")).exists(); N=[name]+([name+"_damaged"] if two else []); src={n:rd(S/(n+".png"),4) for n in N}; ref={n:src[n][...,:3] for n in N}
    for n in N:
        f=R/"pre"/(n+".png")
        if f.exists(): p=rd(f); ref[n]=p+G(ref[n]-p,6.)
    z=None      # ref: clean liveries without the compression blocks (prep.py)
    mask=None
    if two:   # where the damaged picture differs from the clean one
        d=np.abs(src[N[1]]-src[name]).max(-1); mask=step(cv2.dilate(G(d,1.),np.ones((5,5),np.uint8)),5.,12.); mask=G(mask,1.5)
    sv={n:rd(R/SV/(n+".png")) for n in N}; H,W=sv[name].shape[:2]; k=W/src[name].shape[1]; z=(W,H); M=None if mask is None else up(mask,z,cv2.INTER_LINEAR)[...,None]
    A={n:esr(n,z) for n in N}
    if two: A[N[1]]=A[N[1]]*M[...,0]+A[name]*(1-M[...,0])
    LIM=lambda n: (9.,16.) if n.startswith('shared-lights') else (2.2,4.) if cond=='clean' and '_damaged' not in n else (5.,9.); tx=boxes(name,src[name].shape[1],src[name].shape[0])
    for model in ("seedvr2","sdxl"):
        P={}
        for n in N:
            if model=="sdxl":
                f=R/SX/(n+".png")
                if not f.exists(): return name,"no sdxl"
                x=rd(f); g=gate(ref[n],sv[n],x,tx,k,LIM(n))[...,None]; p=sv[n]*(1-g)+x*g; out.append(f"{n} sdxl share {g.mean():.2f}")
            else: p=sv[n]
            P[n]=lock(p,ref[n],k)
        if two: P[N[1]]=P[N[1]]*M+P[name]*(1-M)
        for n in N:
            od=R/OUT/model; od.mkdir(parents=True,exist_ok=True); q=np.dstack([P[n],A[n]]); q=(q+.5).clip(0,255).astype(np.uint8); Image.fromarray(q).save(od/(n+".tmp"),format="PNG",compress_level=1); (od/(n+".tmp")).replace(od/(n+".png"))
            sm=cv2.resize(P[n],src[n].shape[1::-1],interpolation=cv2.INTER_AREA); (dx,dy),_=cv2.phaseCorrelate((sm@Y).astype(np.float64),(src[n][...,:3]@Y).astype(np.float64)); out.append(f"{n} {model}: colour off {np.abs(sm.mean((0,1))-src[n][...,:3].mean((0,1))).max():.2f}, shift {dx:+.2f} {dy:+.2f} px")
    if two: out.append(f"damaged area {mask.mean():.2f}")
    return name,"; ".join(out)
if __name__=="__main__":
    with Pool(min(6,len(sys.argv)-1)) as p:
        for r in p.imap_unordered(one,sys.argv[1:]): print(*r,flush=True)
