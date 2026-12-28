"""From a picked global picture (1920x810) to 5120x2160 in steps; every step paints real detail for its size.
usage: refine.py <picture> <global png> <name> <car strength> <mid strength> <full strength> [seed]"""
import sys; from mg import *; from scenes import S
n,gl,name=sys.argv[1:4]; sa,sb,sc_=map(float,sys.argv[4:7]); seed=int(sys.argv[7]) if len(sys.argv)>7 else 1; O=W/"out"/n; K=S[n]; src=K.get("src",n); T=K["texts"]; g=Gen(T); FH,FW=2160,5120
x=rd(W/f"src/{src}.png"); flat=dehdr(size(x,1080,2560),r=64,**K.get("dehdr",{}))
def areas(h,w): return [polys(a,h,w) for a in K["areas"]]
def pad8(v,m=64):      # mirrored rows/columns up to a multiple of m
    h,w=v.shape[-2:]; H=-(-(h+48)//m)*m; Wd=-(-(w+48)//m)*m; t,l=(H-h)//2,(Wd-w)//2; return F.pad(v,(l,Wd-w-l,t,H-h-t),mode="reflect"),(t,l,h,w)
def cut(v,k): t,l,h,w=k; return v[...,t:t+h,l:l+w]
def step(v,strength,tile,bl,tl,te,sm=None,sd=seed,cfg=5.):
    h,w=v.shape[-2:]; q,k=pad8(v); R=[pad8(r)[0] for r in areas(h,w)]; return cut(g.paint(q,{TILE:(gauss(q,bl),tl,te)},T,R,strength,seed=sd,tile=tile,cfg=cfg,smap=pad8(sm)[0] if sm is not None else None),k)
sharpen=lambda v: (v+.6*(v-gauss(v,1.6))).clamp(0,1)
t0=time.time(); v=rd(gl)
def decal(v):      # lettering that belongs to the original (the number): from the source, in the light of the new picture
    h,w=v.shape[-2:]
    for a in K.get("decal",[]):
        m=polys([a],h,w,1.5); g_=torch.Generator('cuda').manual_seed(5); wear=sum(k*size(torch.randn(1,1,max(4,int(h/q)),max(8,int(w/q)),generator=g_,device='cuda')*.25+.5,h,w) for q,k in ((h/90,.5),(h/220,.3),(h/420,.2))); m=m*(1-.75*((wear-.555)/.035).clamp(0,1)); f=size(flat,h,w); r=w/2000*40; f=(f-gauss(f,r)+gauss(v,r)).clamp(0,1) if K.get("decal_light",True) else f; v=v*(1-m)+f*m
    return v
def smap(h,w,low):
    m=torch.ones(1,1,h,w,device="cuda")
    for a in K.get("decal",[]): m=m*(1-(1-low)*polys([a],h,w,3))
    for a in K.get("calm",[]): m=m*(1-.5*polys([a],h,w,8))      # stands and tower: little freedom, else signs and odd people appear
    return m
v=decal(v)
for i,(x0,y0,x1,y1) in enumerate(K.get("crops",[])):      # the cars once more, larger, in one piece
    if sa<=0: break
    k=FW/2000; b=[int(round(c*k/8))*8 for c in (x0,y0,x1,y1)]; h,w=b[3]-b[1],b[2]-b[0]; s=1536/w; H=int(round(h*s/64))*64; big=size(v,FH,FW); c=size(big[:,:,b[1]:b[3],b[0]:b[2]],H,1536); R=[size(r[:,:,b[1]:b[3],b[0]:b[2]],H,1536) for r in areas(FH,FW)]
    sm=size(smap(FH,FW,.55)[:,:,b[1]:b[3],b[0]:b[2]],H,1536); o=g.paint(c,{TILE:(gauss(c,1.5),.6,.8)},T,R,sa,seed=seed+10+i,smap=sm); wr(o,O/f"{name}_crop{i}.png")
    e=torch.zeros(1,1,h,w,device="cuda"); e[:,:,60:-60,60:-60]=1; e=gauss(e,30); d=big.clone(); d[:,:,b[1]:b[3],b[0]:b[2]]=big[:,:,b[1]:b[3],b[0]:b[2]]*(1-e)+size(o,h,w)*e; v=d
v=size(v,1296,3072); v=step(sharpen(v),sb,128,.6,.55,.7,smap(1296,3072,.35)); wr(v,O/f"{name}_mid.png",compress_level=1); print("mid",f"{time.time()-t0:.0f}s",flush=True)
v=size(v,FH,FW); v=step(sharpen(v),sc_,128,.6,.55,.7,smap(FH,FW,.35),sd=seed+1); wr(v,O/f"{name}_full.png",compress_level=1); print("full",f"{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
