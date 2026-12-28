"""Things the generator put into an empty piece of sky (a bird, a plane, a white dot): where the original is smooth and the new picture differs clearly, the original's sky comes back.
specks.py look|fix <sky> ...   (fix keeps the untreated picture in sky1/)"""
import sys, os, shutil, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"]=""
from PIL import Image
from scipy import ndimage as nd
from sheet1 import dds, W
L=np.array([.299,.587,.114]); A=lambda im: np.asarray(im.convert("RGB")).astype(np.float32); T=[]
for t in sys.argv[2:]:
    for k in "lfrbu":
        f=W/f"sky/{t}_{k}.png"; o=A(dds(W/f"orig/data/global/skybox/{t}_{k}.dds")); x=A(Image.open(f)); s=x.shape[1]//o.shape[1]; lo=o@L
        rough=nd.maximum_filter(nd.gaussian_filter(lo,.7),7)-nd.minimum_filter(nd.gaussian_filter(lo,.7),7); up=nd.zoom(nd.gaussian_filter(lo,.6),s,order=1,grid_mode=True,mode="nearest"); d=np.abs(nd.gaussian_filter(x@L,1.2)-up); rg=np.kron(rough,np.ones((s,s))); seed=((d>13)&(rg<9))|((d>30)&(rg<16)); grow,_=nd.label(d>5); hit=np.isin(grow,np.unique(grow[seed])[np.unique(grow[seed])>0])&nd.binary_dilation(seed,np.ones((3,3)),iterations=60)      # the whole trail, not only its bright middle
        lab,n=nd.label(nd.binary_dilation(hit,iterations=3)); 
        if not n: continue
        P=[(int(m),*[int(v) for v in c]) for m,c in zip(nd.maximum(d,lab,range(1,n+1)),nd.center_of_mass(lab>0,lab,range(1,n+1)))]; P.sort(reverse=True); print(t,k,n,"specks, strongest (levels, y, x):",P[:4],flush=True); T+=[(p[0],t,k,p[1],p[2]) for p in P[:2]]
        if sys.argv[1]=="fix":
            b=W/f"sky1/{t}_{k}.png"; b.parent.mkdir(exist_ok=True)
            if not b.exists(): shutil.copy2(f,b)
            m=nd.gaussian_filter(nd.binary_dilation(hit,iterations=14).astype(np.float32),5)[...,None]; m=np.clip(m*1.6,0,1); u=np.dstack([nd.zoom(o[...,c],s,order=1,grid_mode=True,mode="nearest") for c in range(3)]); r=x*(1-m)+u*m; tmp=f.with_suffix(".tmp"); Image.fromarray((np.clip(r,0,255)+.5).astype(np.uint8)).save(tmp,format="PNG",compress_level=1); os.replace(tmp,f)
T.sort(reverse=True); T=T[:12]
if T and sys.argv[1]=="look":
    S=Image.new("RGB",(4*406,((len(T)+1)//2)*206))
    for i,(v,t,k,y,x) in enumerate(T):
        n=Image.open(W/f"sky/{t}_{k}.png").convert("RGB"); o=dds(W/f"orig/data/global/skybox/{t}_{k}.dds").convert("RGB"); s=n.width//o.width; b=(x-100,y-50,x+100,y+50); X=i%2*812; Y=i//2*206; S.paste(o.resize(n.size,Image.BILINEAR).crop(b).resize((400,200)),(X,Y)); S.paste(n.crop(b).resize((400,200)),(X+406,Y))
    S.save(W/"specks.png")
