"""Outline of the panoramas with houses, rebuilt from the original's alpha instead of smoothed: roofs flat, walls upright, gentle slopes stay slopes,
half covered single columns become thin masts, loose islands go. Where the original has an overhang (trees, palms) the smooth outline stays.
outline.py [show] -> writes the new alpha into backdrop2/<area>-<name>.png (the first version is kept as backdrop1/...)"""
import sys, os, shutil, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"]=""
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from sheet1 import dds, W
sys.path.insert(0,os.path.expanduser("~/repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
N=[n for n in sys.argv[1:] if "/" in n] or ["city/city_background","city/city_background_night","city/city_background_sunset","derby/derby_background_sunset","stunt/stunt_background_night","canal/canal_background_day","canal/canal_background_sunset"]
ring=lambda a: (lambda h: np.concatenate([a[i*h:(i+1)*h] for i in range(4)],1))(a.shape[0]//4)
back=lambda a: (lambda w: np.concatenate([a[:,i*w:(i+1)*w] for i in range(4)],0))(a.shape[1]//4)
Q=4                                     # fine columns per new pixel
def profile(al,k):
    """height of the skyline (in texels from the top, fractions allowed) for every fine column"""
    h,w=al.shape; F=k*Q; lab,n=nd.label(np.pad(al>=40,((0,0),(8,8)),mode="wrap"),np.ones((3,3))); size=nd.sum(np.ones_like(lab),lab,range(n+1)); size[0]=0; keep=(lab==size.argmax())[:,8:-8]
    gone=((al>=40)&~keep).sum(); a=np.where(keep,al,0).astype(float)/255; any_=np.where((a>.15).any(0),(a>.15).argmax(0),h); sol=np.where((a>.93).any(0),(a>.93).argmax(0),h); H=np.zeros(w); top=np.zeros(w); frac=np.zeros(w)
    for x in range(w):
        p=a[any_[x]:sol[x],x]
        if len(p)<=2: H[x]=sol[x]-p.sum()
        else: H[x]=sol[x]; top[x]=any_[x]+(1-min(1,p[0]/max(p[1:].mean(),.01))); frac[x]=p.mean()
    E=np.where(frac>0,top,H); f=np.repeat(H,F)
    for x in range(w):                                          # gentle slopes: straight between the middles of two columns
        l,r=(x-1)%w,(x+1)%w; c=np.arange(F)/F+.5/F-.5
        dl=H[l]-H[x] if abs(H[l]-H[x])<1.3 and not frac[l] else 0.; dr=H[r]-H[x] if abs(H[r]-H[x])<1.3 and not frac[r] else 0.
        flat=abs(dl)<.08 or abs(dr)<.08
        if not frac[x] and not (flat and max(abs(dl),abs(dr))>.7): f[x*F:(x+1)*F]=H[x]+np.where(c<0,-c*dl,c*dr)
        spike=min(H[l],H[r])-H[x]
        if not frac[x] and spike>=3 and not frac[l] and not frac[r]: z=np.full(F,min(H[l],H[r])); m=F//4; z[m:F-m]=H[x]; f[x*F:(x+1)*F]=z      # a mast one texel wide: half as wide
        if frac[x]:
            m=max(Q,int(round(frac[x]*F))); z=np.full(F,H[x]); tl,tr=E[l]<=top[x]+1.2 and not frac[l],E[r]<=top[x]+1.2 and not frac[r]
            if tl: z[:m]=top[x]
            elif tr: z[F-m:]=top[x]
            else: s=(F-m)//2; z[s:s+m]=top[x]
            f[x*F:(x+1)*F]=z
    return f,gone,keep
def build(al,smooth):
    k=smooth.shape[0]//al.shape[0]; f,gone,keep=profile(al,k); H=smooth.shape[0]; y=np.arange(H)[:,None]; cov=np.clip(y+1-f[None]*k,0,1).reshape(H,-1,Q).mean(2)
    m=(al>=128)&keep; top=np.where(m.any(0),m.argmax(0),al.shape[0]); rows=np.arange(al.shape[0])[:,None]; hole=(rows>top+1)&(al<128); near=hole.copy()      # open places below the skyline
    lab,n=nd.label(hole); big=np.isin(lab,np.where(nd.sum(hole,lab,range(n+1))>=3)[0]) if n else hole; soft=nd.binary_dilation(big,np.ones((3,3)),iterations=2)
    s=np.kron(soft.astype(float),np.ones((k,k))); s=nd.gaussian_filter(s,k*.4,mode=("nearest","wrap")); isl=np.kron(nd.binary_dilation((al>=40)&~keep,np.ones((3,3)),iterations=1).astype(float),np.ones((k,k))); sm=smooth/255*(1-isl)
    return (np.clip(cov*(1-s)+sm*s,0,1)*255+.5).astype(np.uint8),gone,big.sum()
if __name__=="__main__":
    B=W/"backdrop1"; B.mkdir(exist_ok=True); P=[]
    for n in N:
        a,t=n.split("/"); g=W/f"backdrop2/{a}-{t}.png"; o=dds(W/f"orig/data/tracks/{a}/textures/{t}.dds")
        if not g.exists(): print("not there",n); continue
        if not (B/g.name).exists(): shutil.copy2(g,B/g.name)
        im=np.asarray(Image.open(B/g.name)).copy(); al=ring(np.asarray(o))[...,3]; r=ring(im); new,gone,holes=build(al,r[...,3]); q=np.dstack([r[...,:3],new]); q=back(q); q[...,:3]=bleed(q[...,:3],np.where(back(np.minimum(r[...,3],new))>128,255,0).astype(np.uint8)); tmp=g.with_suffix(".tmp.png"); Image.fromarray(q).save(tmp,compress_level=1); os.replace(tmp,g)
        print(f"{n}: covered {al.mean()/2.55:.2f} -> {new.mean()/2.55:.2f} %, island texels removed {gone}, open texels kept smooth {holes}",flush=True)
        if "show" in sys.argv and n in ("city/city_background","canal/canal_background_day"):
            over=lambda i: Image.fromarray((i[...,:3]*(i[...,3:]/255.)+np.array([150,190,225])*(1-i[...,3:]/255.)).astype(np.uint8)); oo=over(ring(np.asarray(o))); k=im.shape[0]//o.height; nn=ring(q); w=dict(city=[(1300,1180-1024),(9800,30)],canal=[(1000,60),(1900,150)])[a]
            for x,y in w:
                if a=="city" and x==1300: x+=4096
                b=(x,y,x+940,y+330); P.append([oo.resize((oo.width*k,oo.height*k),Image.BILINEAR).crop(b),over(r).crop(b),over(nn).crop(b)])
    if P:
        S=Image.new("RGB",(3*946,len(P)*336)); [S.paste(c,(j*946,i*336)) for i,p in enumerate(P) for j,c in enumerate(p)]; S.save(W/"outline.png")
