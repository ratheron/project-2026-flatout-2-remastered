"""joint.py [area/name ...]: the four strips of a panorama meet at 90 degrees (the game shows u from CUT to 1-CUT). Brightness and colour steps at the joints (the game's own pictures have them too)
are spread over WIDE pixels on both sides. Works on the finished picture in backdrop4/ (taken over from backdrop2/ if only the first pass exists)."""
import sys, os, numpy as np
from PIL import Image
from scipy import ndimage as nd
from sheet1 import W
CUT=.00195; WIDE=260
def step(a,j,c,H):
    k=(j+1)%4; l,r=a[j*H:(j+1)*H],a[k*H:(k+1)*H]; w=a.shape[1]; return l[:,w-c-8:w-c],r[:,c:c+8]
def fix(f,g):
    a=np.asarray(Image.open(f).convert("RGBA")).astype(np.float32).copy(); H=a.shape[0]//4; w=a.shape[1]; c=round(w*CUT); out=[]; add=np.zeros(a.shape[:2]+(3,),np.float32)
    for j in range(4):
        L,R=step(a,j,c,H); ok=(L[...,3].min(1)>240)&(R[...,3].min(1)>240); s=[]
        for sg in (7,60):      # fine along the height near the joint, coarse further away
            q=nd.gaussian_filter1d(ok.astype(np.float32),sg)+1e-3; s.append(nd.gaussian_filter1d((np.median(R[...,:3],1)-np.median(L[...,:3],1))*ok[:,None],sg,axis=0)/q[:,None]*np.minimum(1,q*4)[:,None])
        lim=lambda v: np.clip(v,-45,45); d0,d1=lim(s[0]),lim(s[1]); k=(j+1)%4; x=np.arange(w); 
        for strip,dist,sig in ((j,np.maximum(0,(w-c)-x),.5),(k,np.maximum(0,x-c),-.5)):
            near=np.clip(1-dist/40,0,1)**2; far=.5+.5*np.cos(np.pi*np.clip(dist/WIDE,0,1)); add[strip*H:(strip+1)*H]+=sig*(d1[:,None]*far[None,:,None]+(d0-d1)[:,None]*near[None,:,None])
        out.append(float(np.abs(s[0][ok]).mean()) if ok.any() else 0)
    a[...,:3]=np.clip(a[...,:3]+add,0,255); after=[]
    for j in range(4):
        L,R=step(a,j,c,H); ok=(L[...,3].min(1)>240)&(R[...,3].min(1)>240); after.append(float(np.abs(nd.gaussian_filter1d(np.median(R[...,:3],1)-np.median(L[...,:3],1),7,axis=0)[ok]).mean()) if ok.any() else 0)
    Image.fromarray((a+.5).astype(np.uint8)).save(g.with_suffix(".tmp"),format="PNG",compress_level=1); os.replace(g.with_suffix(".tmp"),g); return out,after
for n in sys.argv[1:] or sorted({p.stem for d in ("backdrop2","backdrop4") for p in (W/d).glob("*.png")}):
    n=n.replace("/","-"); g=W/f"backdrop4/{n}.png"; f=g if g.exists() else W/f"backdrop2/{n}.png"; o,a=fix(f,g); print(n,"step",*(f"{x:.1f}->{y:.1f}" for x,y in zip(o,a)),flush=True)
