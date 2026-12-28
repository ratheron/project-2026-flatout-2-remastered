"""clean.py <placed> <out>: crowd, cars and wheels put together; the old flying parts taken out (their place is filled from around, with the grain of the picture before they were placed)"""
import sys, subprocess; from mg import *
O=W/"out/fix"; T=W/"out/generic6_bg"; v=rd(sys.argv[1]); src=(W/"scripts/fix.py").read_text(); ns={}; i=src.index("# key: box"); exec("from mg import *\nPH=WH=CR=CA=DE=''\n"+src[src.index("E_=lambda"):src.index("\ndef crop")],ns); B=ns["B"]
crop=lambda v,b: v[:,:,b[1]:b[3],b[0]:b[2]]
def fill(x,hole,S=(3,8,20,50)):
    free=1-hole; bg=torch.zeros_like(x); w=torch.zeros_like(free)
    for q in S: n=gauss(free,q); t=(n*5).clamp(0,1)*(1-w); bg=bg+t*gauss(x*free,q)/n.clamp(min=1e-4); w=w+t
    return bg/w.clamp(min=1e-3)
sc=(F.max_pool2d(rd(T/"T2_scat_mask_old.png")[:,:1],15,1,7)>.05).float(); mask=lambda k: polys([[(x-B[k][0][0],y-B[k][0][1]) for x,y in p] for p in B[k][3]],B[k][0][3]-B[k][0][1],B[k][0][2]-B[k][0][0],B[k][4],ref=B[k][0][2]-B[k][0][0])
def lay(k,f):
    global v; b=B[k][0]; g=crop(v,b).clone(); o=rd(O/f); h=crop(sc,b); g2=g*(1-h)+fill(g,h)*h if k[0]=="c" and k!="car" else g; o=lock(o,g2,B[k][6]); m=mask(k); v[:,:,b[1]:b[3],b[0]:b[2]]=g*(1-m)+o*m
lay("car","P2_car_s1.png"); lay("wA","P2_wA_s1.png"); lay("wB","P2_wB_s2.png"); lay("wC","P2_wC_s1.png")
_m=mask
def mask(k):      # no trace of the box edge
    x0,y0,x1,y1=B[k][0]; m=_m(k); h,w=y1-y0,x1-x0; e=lambda n,lo,hi: torch.minimum(((torch.arange(n,device="cuda")+.5)/18).clamp(0,1) if lo else torch.ones(n,device="cuda"),((n-torch.arange(n,device="cuda")-.5)/18).clamp(0,1) if hi else torch.ones(n,device="cuda")); return m*e(h,y0>0,y1<2160).view(1,1,-1,1)*e(w,x0>0,x1<5120).view(1,1,1,-1)
crowd=torch.zeros_like(sc)
for k in ("cL","cM","cN","cO"): b=B[k][0]; m=crop(crowd,b); m[:]=torch.maximum(m,mask(k))
d=rd(T/"T2_rep.png"); fine=d-gauss(d,9.); yy=torch.arange(2160,device="cuda").view(1,1,-1,1)/2160; det=((yy*2160-1180)/60).clamp(0,1); part=.35+.65*det
hole=gauss(sc*1.,1.2).clamp(0,1); v=v*(1-hole)+(fill(v,sc)+fine.clamp(-.10,.10)*part).clamp(0,1)*hole
lay("cL","P3_cL_s2.png"); lay("cM","P3_cM_s3.png"); lay("cN","P3_cN_s3.png"); lay("cO","P3_cO_s3.png"); wr(v,sys.argv[2],compress_level=1); print("clean",sys.argv[2])
