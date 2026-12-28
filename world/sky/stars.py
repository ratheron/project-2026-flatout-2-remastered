"""Night skies: the generator blurs stars away and invents a few. Every star of the original comes back at its place, with its colour and its amount of light, as a fine point.
stars.py count [sky ...] | run <sky> ... -> sky/<name>_<face>.png (the untreated picture is kept in sky1/)"""
import sys, os, shutil, json, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"]=""
from PIL import Image
from scipy import ndimage as nd
from sheet1 import dds, W
L=np.array([.299,.587,.114]); SG=1.5
def find(o):
    """stars of a face: positions (texel, fractions allowed), light per channel, and the face without them"""
    med=np.dstack([nd.median_filter(o[...,c],7,mode="nearest") for c in range(3)]); r=o-med; l=r@L; noise=1.4826*nd.median_filter(np.abs(l),31,mode="nearest"); t=np.maximum(4.5,4*noise); bg=med@L
    pk=(l>t)&(l==nd.maximum_filter(l,3,mode="nearest"))&(bg<80)&(nd.maximum_filter(bg,9)-nd.minimum_filter(bg,9)<12); ring=nd.uniform_filter(l,7,mode="nearest"); pk&=l>3*np.maximum(ring,.4)      # a point, not the edge of a cloud
    lab,n=nd.label((l>np.maximum(3,.4*t))&(bg<80),np.ones((3,3))); line=np.zeros(l.shape,bool)      # shooting stars: thin and long, they stay lines
    for i,s in enumerate(nd.find_objects(lab)):
        c=lab[s]==i+1; e=np.hypot(*c.shape)
        if e>=9 and c.sum()<4*e: line[s]|=c
    pk&=~nd.binary_dilation(line,iterations=2); P=[]; mask=nd.binary_dilation(line,iterations=2); h,w=l.shape
    for y,x in zip(*np.where(pk)):
        a=slice(max(0,y-1),y+2); b=slice(max(0,x-1),x+2); p=np.clip(l[a,b],0,None); yy,xx=np.mgrid[a.start:min(h,a.stop),b.start:min(w,b.stop)]; s=p.sum(); P.append(((yy*p).sum()/s,(xx*p).sum()/s,np.clip(r[a,b],0,None).sum((0,1)))); mask[max(0,y-2):y+3,max(0,x-2):x+3]=True
    return P,np.where(mask[...,None],med,o),mask,np.where(nd.binary_dilation(line)[...,None],np.clip(r,0,None),0)
def treat(o,x):
    k=x.shape[1]//o.shape[1]; P,clean,mask,trail=find(o); up=np.dstack([nd.zoom(clean[...,c],k,order=1,mode="nearest",grid_mode=True) for c in range(3)])
    med=np.dstack([nd.median_filter(x[...,c],9,mode="nearest") for c in range(3)]); d=(x-med)@L; inv=nd.binary_dilation(d>5,np.ones((3,3)),iterations=2); dark=(up@L)<110; x=np.where((inv&dark)[...,None],med,x)      # invented points
    m=nd.gaussian_filter(np.kron(nd.binary_dilation(mask,iterations=2).astype(float),np.ones((k,k))),k)[...,None]; x=x+m*nd.gaussian_filter(up-x,(k*1.5,k*1.5,0),mode="nearest")      # pale blobs where stars were
    if trail.any(): x=x+1.25*np.dstack([np.clip(nd.zoom(trail[...,c],k,order=3,mode="nearest",grid_mode=True),0,None) for c in range(3)])
    h,w=x.shape[:2]; R=6
    for cy,cx,f in P:
        y=(cy+.5)*k-.5; q=(cx+.5)*k-.5; ya,yb=max(0,int(y)-R),min(h,int(y)+R+2); xa,xb=max(0,int(q)-R),min(w,int(q)+R+2); yy,xx=np.mgrid[ya:yb,xa:xb]; g=np.exp(-((yy-y)**2+(xx-q)**2)/(2*SG*SG))*k*k/(2*np.pi*SG*SG); x[ya:yb,xa:xb]+=g[...,None]*f
    return x,len(P),int((inv&dark).sum())
if __name__=="__main__":
    O=W/"orig/data/global/skybox"; A=lambda im: np.asarray(im.convert("RGB")).astype(float)
    if sys.argv[1]=="count":
        for t in sys.argv[2:] or json.loads((W/"skies.json").read_text()): print(t,{k:len(find(A(dds(O/f"{t}_{k}.dds")))[0]) for k in "lfrbu"},flush=True)
    else:
        (W/"sky1").mkdir(exist_ok=True)
        for t in sys.argv[2:]:
            for k in "lfrbu":
                f=W/f"sky/{t}_{k}.png"; b=W/f"sky1/{t}_{k}.png"
                if not b.exists(): shutil.copy2(f,b)
                x,n,i=treat(A(dds(O/f"{t}_{k}.dds")),A(Image.open(b))); tmp=f.with_suffix(".tmp"); Image.fromarray((np.clip(x,0,255)+.5).astype(np.uint8)).save(tmp,format="PNG",compress_level=1); os.replace(tmp,f); print(t,k,n,"stars back,",i,"pixels of invented points removed",flush=True)
