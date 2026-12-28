import j7
from j7 import *
def panels():
    """the measured panels drawn as pressed sheet metal: (dark, light) line maps at 2048"""
    W=2048; yy,xx=(np.mgrid[:W,:W]+.5); s=W/1400; O_=((18,302),(347,664),(701,1002),(1047,1354)); I_=((35,285),(366,646),(720,984),(1067,1327)); D=np.zeros((W,W),np.float32); Lg=np.zeros_like(D)
    def seg(x0,y0,x1,y1,dk=1.,wd=1.5):
        x0,y0,x1,y1=[v*s for v in (x0,y0,x1,y1)]; a,b=slice(max(int(min(y0,y1))-14,0),int(max(y0,y1))+15),slice(max(int(min(x0,x1))-14,0),int(max(x0,x1))+15); X,Y=xx[a,b],yy[a,b]; dx,dy=x1-x0,y1-y0; q=dx*dx+dy*dy
        def dist(ox,oy): u=(((X-x0-ox)*dx+(Y-y0-oy)*dy)/q).clip(0,1); return np.hypot(X-x0-ox-u*dx,Y-y0-oy-u*dy)
        n=np.array([abs(dy),abs(dx)])/np.sqrt(q)*2.7; r=dist(0,0); D[a,b]=np.maximum(D[a,b],dk*(((wd+.5-r)).clip(0,1)*.85+.30*np.exp(-(r/5.)**2))); Lg[a,b]=np.maximum(Lg[a,b],dk*((1.6-dist(*n)).clip(0,1)))
    def rect(x0,y0,x1,y1,dk): seg(x0,y0,x1,y0,dk); seg(x0,y1,x1,y1,dk); seg(x0,y0,x0,y1,dk); seg(x1,y0,x1,y1,dk)
    for (a,b),(c,d) in zip(O_,I_):
        rect(40,a,1360,b,1.); rect(56,c,1343,d,.6)
        for x,k in ((404,.8),(705,1.),(1035,.8)): seg(x,c,x,d,k)
        for p in ((40,a,56,c),(1360,a,1343,c),(40,b,56,d),(1360,b,1343,d)): seg(*p,.6)
    rect(9,9,1391,1391,.8); return D,Lg*(1-D)
def boards3(h):
    b=np.asarray(Image.open(T/f"flat_{h}.png").convert("RGB")).astype(np.float32); bk=h=="9A28BA97E654"; col=np.array({"78E62A579B7D":(213,117,57),"41FDD0164110":(46,152,200),"9A28BA97E654":(162,166,168)}[h],np.float32)
    s=np.stack([gaussian_filter(b[...,i],1.) for i in range(3)],-1); d=np.sqrt(((s-col)**2).sum(-1)); m=gaussian_filter((d<62).astype(np.float32),1.)[...,None]
    if bk: m=m*(1-soft(b.shape,(.672,.757,.34,.25),1))
    D,Lg=panels(); R=rivets(); y=lum(np.asarray(Image.open(T/"board_surf.png"))); y=y-g_(y,60); y=np.tile((y/y.std()).clip(-3,2.5),(2,2)); dirt=gaussian_filter(D,12); dirt/=dirt.max(); rng=np.random.default_rng(3); c=g_(rng.standard_normal((2048,2048)),30); c=(.6+.4*c/c.std()).clip(0,1.6)
    kd,kl,kr,ks,kg=(.36,.20,.12,.062,.16) if bk else (.26,.15,.09,.020,.08); rel=(1-kd*D)*(1+kl*Lg)+kr*R+ks*y-kg*dirt*c
    keep(h,(b*(1-m)+b*rel[...,None]*m).clip(0,255).astype(np.uint8))
def cone5(h="A8D5F2472137"):
    b=np.asarray(Image.open(T/f"flat_{h}.png").convert("RGB")).astype(np.float32); W=512; rng=np.random.default_rng(21); yy,xx=np.mgrid[:W,:W]+.5
    z=lambda sy,sx: (lambda v:v/v.std())(gaussian_filter(rng.standard_normal((W,W)),(sy,sx),mode="wrap")); n=z(34,46)+.75*z(12,22)+.45*z(5,11)+.22*z(2,5); n/=n.std(); low=np.exp(-((yy/W-1.02)/.20)**2); sm=((n-.15+.7*low)/2.1).clip(0,1)**1.15
    sc=np.zeros((W,W),np.float32)
    for i in range(22):
        x,y,a,l,w=rng.uniform(0,W),rng.uniform(0,W),rng.normal(.1,.4)+(np.pi/2 if rng.random()<.25 else 0),rng.uniform(14,60),rng.uniform(.8,2.6); dx=(xx-x+W/2)%W-W/2; dy=(yy-y+W/2)%W-W/2; u=dx*np.cos(a)+dy*np.sin(a); v=-dx*np.sin(a)+dy*np.cos(a)+rng.uniform(-.006,.006)*u*u; sc=np.maximum(sc,np.exp(-(v/w)**2)*(1-(u/l)**2).clip(0,1)**.6*rng.uniform(.3,1.))
    k=(.50*sm+.34*sc)[...,None].clip(0,.62); col=np.array([88,74,58.]); keep(h,(b*(1-k)+(b*.30+col*.70)*k).clip(0,255).astype(np.uint8))
JOBS9=[(h,lambda h=h: boards3(h)) for h in ("78E62A579B7D","41FDD0164110","9A28BA97E654")]+[("A8D5F2472137",cone5)]
if __name__=="__main__":
    for h,f in JOBS9:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc()
    print("J9 DONE")
