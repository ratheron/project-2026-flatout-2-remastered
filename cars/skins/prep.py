"""Takes the 4x4 block pattern of the DXT compression out of clean liveries before SeedVR2 sees them (it would keep every little square). Worn and rusty ones stay as they are: there it costs detail.
usage: prep.py name...  -> pre/<name>.png for the ones look.py calls clean (all of them with -f in front)"""
import json, sys, cv2, numpy as np
from pathlib import Path
from PIL import Image
R=Path.home()/"fo2work/cars26"; L=json.loads((R/"look.json").read_text()); GR=json.loads((R/"groups.json").read_text()) if (R/"groups.json").exists() else []; LEAD={n:g[0] for g in GR for n in g}; (R/"pre").mkdir(exist_ok=True)
force="-f" in sys.argv; warp=lambda a,dx,dy: cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),a.shape[1::-1],borderMode=cv2.BORDER_REFLECT)
for n in sys.argv[1:]:
    o=R/"pre"/(n+".png")
    if n=="-f" or o.exists() or not (force or ("_damaged" not in n and (L.get(LEAD.get(n,n)) or L.get(n) or {}).get("condition")=="clean")): continue
    a=np.asarray(Image.open(R/"src"/(n+".png")).convert("RGBA")); y=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2YCrCb).astype(np.float32); g=cv2.GaussianBlur(y[...,0],(0,0),.6); num=np.zeros_like(y[...,1:]); den=np.zeros_like(g)
    for dy in range(-5,6):      # the colour of every pixel from neighbours of the same brightness and a similar colour
        for dx in range(-5,6): q=warp(y,dx,dy); w=np.exp(-(dx*dx+dy*dy)/12.5-((warp(g,dx,dy)-g)/9)**2-((q[...,1:]-y[...,1:])**2).sum(-1)/900); num+=q[...,1:]*w[...,None]; den+=w
    y[...,1:]=num/den[...,None]
    # coloured fringes: a pixel on an edge between two colours gets a mix of these two, not the third colour the compression gave it
    lo,hi=(f(g,np.ones((7,7),np.uint8)) for f in (cv2.erode,cv2.dilate)); r=hi-lo; ends=[]
    for e in (lo,hi):
        num=np.zeros_like(y[...,1:]); den=np.full_like(g,1e-6)
        for dy in range(-3,4):
            for dx in range(-3,4): w=np.exp(-((warp(g,dx,dy)-e)/(.08*r+1.5))**2); num+=warp(y,dx,dy)[...,1:]*w[...,None]; den+=w
        ends.append(num/den[...,None])
    t=((y[...,0]-lo)/np.maximum(r,1)).clip(0,1); line=ends[0]+(ends[1]-ends[0])*t[...,None]; st=lambda x,a,b: ((x-a)/(b-a)).clip(0,1); k=st(r,35,70)*st(t,.02,.08)*st(1-t,.02,.08)*st(np.sqrt(((line-y[...,1:])**2).sum(-1)),4,10)
    # ... unless its colour is one the car really has, i.e. one that also fills flat areas somewhere
    c=(y[...,1:]/6).round().astype(int).clip(0,42); rg=cv2.dilate(y[...,0],np.ones((3,3),np.uint8))-cv2.erode(y[...,0],np.ones((3,3),np.uint8)); f=rg<26; H=np.zeros((43,43),np.float32); np.add.at(H,(c[f][:,0],c[f][:,1]),1); H=cv2.GaussianBlur(H,(3,3),.7); k*=1-st(H[c[...,0],c[...,1]],8,45)
    y[...,1:]+=(line-y[...,1:])*cv2.GaussianBlur(k,(3,3),.6)[...,None]
    b=cv2.fastNlMeansDenoisingColored(cv2.cvtColor(y.clip(0,255).astype(np.uint8),cv2.COLOR_YCrCb2BGR),None,3,4,5,15)
    Image.fromarray(np.dstack([cv2.cvtColor(b,cv2.COLOR_BGR2RGB),a[...,3]])).save(o); print("pre",n,flush=True)
