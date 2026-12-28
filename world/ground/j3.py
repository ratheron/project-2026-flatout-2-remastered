from j2 import *

def lowcol(a,s): return np.stack([gaussian_filter(a[...,i].astype(np.float32),s,mode="wrap") for i in range(3)],-1)
def adv_desert(h="7B93DFDA930B",g="A53A14F073A4"):
    n=np.asarray(Image.open(O/f"{g}_a.png")).copy(); n=size(n,1024); a,b=src(h)[0],src(g)[0]; cor=np.corrcoef(lum(a).ravel(),lum(b).ravel())[0,1]; print("same picture?",round(cor,3))
    A1=up(lowcol(a,1.5),1024); B1=up(lowcol(b,1.5),1024); f=n.astype(np.float32); k=((A1+12)/(B1+12)).clip(.5,2.2); keep(h,(f*k).clip(0,255).astype(np.uint8))
def nosdx(h,boxes):
    s,x,r=own("seedvr2",h),own("sdxl",h),np.asarray(Image.open(T/f"ref_{h}.png")).copy(); m=quiet(s,1.,lo=.02,hi=.06)
    for b in boxes: m=m*(1-soft(s.shape,b,24))
    keep(h,calm_colour(mix(r,x,m),s))
def sign2(h,pal,edges,box=None):
    """edges: [(box or None, rounding)]"""
    W=2048; s=size(own("seedvr2",h),W).astype(np.float32); s=np.stack([gaussian_filter(s[...,i],1.5) for i in range(3)],-1); o=None
    for b,e in edges:
        f,_=flat(s,pal,e,22.); o=f if o is None else o*(1-soft(s.shape,b,4))+f*soft(s.shape,b,4)
    o=(o+grain(PAINT,W,W,4.6)).clip(0,255).astype(np.uint8)
    if box: r=redo(size(own("seedvr2",h),W),"photo of a rusty scratched grey metal plate with a big red painted cross",.6,.6,6.,1,12.); o=mix(o,r,soft(o.shape,box,2))
    keep(h,o)
CK=[((x,-.1,.058,1.2),1.2) for x in (.038,.441,.505,.915)]
JOBS3=[("7B93DFDA930B",adv_desert),("ECE08A22A30F",lambda: nosdx("ECE08A22A30F",[(-.1,.86,1.2,.3)])),("40B4328FCB4D",lambda: nosdx("40B4328FCB4D",[(.42,.1,.1,.17),(.5,.72,.6,.4)])),
 ("78E62A579B7D",lambda: sign2("78E62A579B7D",[(213,117,57),(190,220,212),(48,52,70)],[(None,4.)]+CK)),("41FDD0164110",lambda: sign2("41FDD0164110",[(46,152,200),(190,220,212),(48,58,78)],[(None,4.)]+CK)),("9A28BA97E654",lambda: sign2("9A28BA97E654",[(162,166,168),(200,62,34),(255,246,40),(44,44,56)],[(None,5.5)],(.672,.757,.34,.25)))]
if __name__=="__main__":
    for h,f in JOBS3:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h); traceback.print_exc()
    print("J3 DONE")
