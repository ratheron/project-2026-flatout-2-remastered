"""B2: one region of the picture painted alone, held by the 2006 original. Regions are in reg.json: {name:{box:[x0,y0,x1,y1] of 5120x2160, size: longest side painted, p: prompt, st: strength, hold, end, bl: blur of the hold in painted px, line: scale of the edge hold, cl: radius of the colour lock in 5120 px}}
usage: reg.py <guide 5120x2160> <tag> <region,region*> <seeds> [key=value ...]  -> out/b2/<tag>_<region>_s<seed>.png"""
import sys, json; from mg import *
from PIL import ImageFilter
O=W/"out/b2"; O.mkdir(parents=True,exist_ok=True); R=json.load(open(W/"scripts/reg.json")); v=rd(sys.argv[1]); tag=sys.argv[2]; ex={k:float(x) for k,x in (a.split("=") for a in sys.argv[5:])}
L=[k for q in sys.argv[3].split(",") for k in R if k==q or (q.endswith("*") and k.startswith(q[:-1]))]; N=NEG+", crooked, bent lines, melted, extra wheels, license plate, people, clean new car"
def canny(x,lo=.05,hi=.14):
    try:
        import cv2; e=cv2.Canny((gauss(Y(x),1.4)[0,0].cpu().numpy()*255).astype(np.uint8),int(lo*900),int(hi*900),L2gradient=True)/255.
    except ImportError:
        from scipy.ndimage import sobel, label; y=gauss(Y(x),1.6)[0,0].cpu().numpy(); gx,gy=sobel(y,1)/4,sobel(y,0)/4; m=np.hypot(gx,gy); a=np.round(np.arctan2(gy,gx)/(np.pi/4)).astype(int)%4; p=np.pad(m,1); D=[(0,1),(1,1),(1,0),(1,-1)]; k=np.zeros(m.shape,bool); H,W_=m.shape
        for i,(dy,dx) in enumerate(D): u=p[1+dy:1+dy+H,1+dx:1+dx+W_]; q=p[1-dy:1-dy+H,1-dx:1-dx+W_]; k|=(a==i)&(m>=u)&(m>=q)
        w=k&(m>lo/2); l,n=label(w,np.ones((3,3))); ok=np.unique(l[k&(m>hi/2)]); e=(np.isin(l,ok[ok>0])).astype(np.float32)
    return torch.from_numpy(np.asarray(e,np.float32)).cuda()[None,None].repeat(1,3,1,1)
def chroma(o,g,r,k):      # local colours of the guide, brightness detail of the painting
    yo,yg=Y(o),Y(g); co,cg=(o-yo)/(yo+.06),(g-yg)/(yg+.06); c=co-gauss(co,r)+gauss(cg,r); c=co*(1-k)+c*k; return (yo+c*(yo+.06)).clamp(0,1)
g=Gen([R[k]["p"] for k in L],N)
for k in L:
    r={**dict(size=1408,st=.5,hold=.7,end=.85,bl=2.,line=0.,le=.6,cl=14.,ck=.85,ll=60.,lk=.6,cfg=5.,sharp=0.),**R[k],**ex}; b=r["box"]; h,w=b[3]-b[1],b[2]-b[0]; q=r["size"]/max(h,w); H,Wd=(int(round(z*q/64))*64 for z in (h,w)); c=size(v[:,:,b[1]:b[3],b[0]:b[2]],H,Wd)
    for s in map(int,sys.argv[4].split(",")):
        f=O/f"{tag}_{k}_s{s}.png"
        if f.exists(): continue
        t=time.time(); cd={TILE:(gauss(c,r["bl"]),r["hold"],r["end"])}
        if r["line"]>0: cd[LINE]=(canny(c),r["line"],r["le"])
        o=g.paint(c,cd,[r["p"]],[],r["st"],seed=s,steps=32,cfg=r["cfg"]); yl=r["ll"]*q; o=(o+r["lk"]*(gauss(Y(c),yl)-gauss(Y(o),yl))).clamp(0,1); o=chroma(o,c,r["cl"]*q,r["ck"]); wr(o,f); print(f.name,tuple(o.shape[-2:]),f"{time.time()-t:.0f}s",flush=True)
