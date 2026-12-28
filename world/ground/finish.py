"""picks -> all/final/<hash>.png (RGBA, ready to encode). usage: finish.py [hash ...]
colour: the picked picture, average brightness of the original, grey detail maps stay grey
alpha:  cut-outs keep a sharp edge with the original's coverage; shine masks get fine structure from the new surface"""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
A=Path.home()/"fo2work/gen/all"; F=A/"final"; F.mkdir(exist_ok=True); I=json.loads((A/"final.json").read_text()); L={e["hash"]:e for e in json.loads((A/"items.json").read_text())}
def bleed(rgb,a):      # colour under invisible pixels = nearest visible colour (as fo2.upscale.bleed)
    k=a>=1
    if k.all() or not k.any(): return rgb
    c=rgb.astype(np.float32)*k[...,None]; w=k.astype(np.float32); lv=[(c,w)]
    while min(c.shape[:2])>1:
        p,q=c.shape[0]%2,c.shape[1]%2
        if p or q: c=np.pad(c,((0,p),(0,q),(0,0)),mode="edge"); w=np.pad(w,((0,p),(0,q)),mode="edge")
        c=c.reshape(c.shape[0]//2,2,c.shape[1]//2,2,3).sum((1,3)); w=w.reshape(w.shape[0]//2,2,w.shape[1]//2,2).sum((1,3)); lv.append((c,w))
    f=lv[-1][0]/np.maximum(lv[-1][1],1e-6)[...,None]
    for c,w in reversed(lv[:-1]): u=np.repeat(np.repeat(f,2,0),2,1)[:c.shape[0],:c.shape[1]]; f=np.where((w>0)[...,None],c/np.maximum(w,1e-6)[...,None],u)
    return np.where(k[...,None],rgb,f.round().clip(0,255).astype(np.uint8))
lum=lambda a: a[...,:3].astype(np.float32)@np.array([.299,.587,.114],np.float32)
def one(i):
    h=i["hash"]; e=L[h]; W,H=i["w"],i["h"]; im=Image.open(A/i["from_"]); s=np.asarray(Image.open(e["src"]).convert("RGBA")); s0,sa=s[...,:3],s[...,3].astype(np.float32); own=im.mode=="RGBA"; note=[]
    c=im.convert("RGB") if not own else Image.fromarray(np.asarray(im)[...,:3]); c=np.asarray(c if c.size==(W,H) else c.resize((W,H),Image.LANCZOS)); vis=(sa>0) if e["cut"] else np.ones_like(sa,bool)
    ch=np.abs(s0.astype(np.float32)-s0.mean(-1,keepdims=True))[vis].mean() if vis.any() else 9
    if ch<1.5:
        y=lum(c); m=s0.reshape(-1,3).astype(np.float32).mean(0)-lum(s0).mean(); d=np.abs(c.astype(np.float32)-c.mean(-1,keepdims=True)).mean(); c=(y[...,None]+m+.5).clip(0,255).astype(np.uint8); note.append(f"grey {d:.1f}")
    if not e["cut"]:
        q=lum(s0).mean()-lum(c).mean()
        if abs(q)>1.: note.append(f"brightness {q:+.1f}")
        if abs(q)>1. and not i["from_"].startswith("rework") or (abs(q)>1. and e["name"].startswith(("sdm_","dm_"))): c=(c.astype(np.float32)+q).clip(0,255).astype(np.uint8)
    k=W/s0.shape[1]; up=lambda a,f=Image.BICUBIC: np.asarray(Image.fromarray(a.astype(np.float32),"F").resize((W,H),f))
    if own: a=np.asarray(im)[...,3].astype(np.float32); a=a if a.shape==(H,W) else up(a); note.append("own alpha")
    elif sa.std()<.6: a=up(sa)
    elif e["cut"]:
        mx=sa.max(); mid=((sa>mx*.12)&(sa<mx*.88)).mean()/max((sa>mx*.12).mean(),1e-6); b=up(sa)/mx; o=Path(e["src"].replace("/in/","/out/")); ok=False
        if o.exists():
            z=Image.open(o)
            if z.mode=="RGBA":
                z=z.getchannel("A"); z=z if z.size==(W,H) else z.resize((W,H),Image.BICUBIC); r=np.asarray(z.resize(sa.shape[::-1],Image.BOX)).astype(np.float32); ok=np.corrcoef(r.ravel(),sa.ravel())[0,1]>.95 and abs(r.mean()-sa.mean())<4
                if ok: a=np.asarray(z).astype(np.float32); note.append("cut: earlier edge")
        if not ok and mid<.45 and k>1:
            g=min(k,3.)*.9; lo,hi=-.2,1.2
            for _ in range(30):
                t=(lo+hi)/2; n=((b-t)*g+.5).clip(0,1)
                if n.mean()>b.clip(0,1).mean(): lo=t
                else: hi=t
            a=n*mx; note.append("cut: sharpened")
        elif not ok: a=b*mx; note.append("soft cover")
    else:
        y0=lum(s0); hp0=y0-gaussian_filter(y0,1.6,mode="wrap"); ha=sa-gaussian_filter(sa,1.6,mode="wrap"); r=np.corrcoef(hp0.ravel(),ha.ravel())[0,1] if hp0.std()>.3 and ha.std()>.3 else 0
        if abs(r)>.35 and k>1:
            y=lum(c); f=y-gaussian_filter(y,1.6*k,mode="wrap"); lo=up(gaussian_filter(sa,1.3,mode="wrap")); loc=np.sqrt(up(gaussian_filter(ha**2,5,mode="wrap")).clip(0)); g=np.sqrt(gaussian_filter(f**2,5*k,mode="wrap"))+1.; a=lo+np.sign(r)*f/g*loc*min(1,abs(r)+.25); a=a+(sa.mean()-a.clip(0,255).mean()); note.append(f"shine from surface r={r:.2f}")
        else: a=up(sa); note.append(f"shine as before r={r:.2f}")
    a=(a+.5).clip(0,255).astype(np.uint8)
    if e["cut"]: c=bleed(c,a)
    Image.merge("RGBA",(*Image.fromarray(c).split(),Image.fromarray(a))).save(F/f"{h}.png",compress_level=1); return h,e["name"],e["area"],"; ".join(note),float(sa.mean()),float(a.mean()),float(lum(s0).mean()),float(lum(c).mean())
if __name__=="__main__":
    J=[i for i in I if len(sys.argv)<2 or i["hash"] in sys.argv[1:]]
    with Pool(10) as p: R=p.map(one,J,chunksize=2)
    json.dump(R,open(A/"final_report.json","w"))
    from collections import Counter; print(len(R),Counter(t.split(" r=")[0].split(" +")[0].split(" -")[0] if "grey" not in t else "grey" for r in R for t in (r[3].split("; ") if r[3] else [])))
    print("alpha mean off:",[(r[1],r[2],round(r[4],1),round(r[5],1),r[3]) for r in R if abs(r[4]-r[5])>4]); print("brightness off:",[(r[1],r[2],round(r[6]),round(r[7])) for r in R if abs(r[6]-r[7])>4 and not L[r[0]]["cut"]]); print("DONE")
