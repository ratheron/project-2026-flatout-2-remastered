import j7
from j7 import *
def seams2():
    """same sheet, but every groove is one straight line with its measured profile"""
    P,n=np.load(T/"plate.npy"); w=(n>0).astype(np.float32); N=512; q=lambda v:int(round(v/1400*N)); W=2048; k=W/N
    def prof(a,b,ax): s=(a*b).sum(ax)/np.maximum(b.sum(ax),1); s=np.where(b.sum(ax)>12,s,0); s=s-gaussian_filter1d_(s[:,None],9,0)[:,0]; return np.where(np.abs(s)>.17,s,0)
    U=lambda p: np.asarray(Image.fromarray(p[None].astype(np.float32),"F").resize((W,1),Image.BICUBIC))[0]
    yy,xx=(np.mgrid[:W,:W]+.5)/W*1400; ins=lambda v,a,b,s=2.: ((v-a)/s+.5).clip(0,1)*((b-v)/s+.5).clip(0,1); out=np.zeros((W,W),np.float32)
    mid=slice(q(60),q(1340)); h=prof(P[:,mid],w[:,mid],1); print("grooves across",[(int(i/N*1400),round(float(h[i]),2)) for i in np.nonzero(np.abs(h)>.35)[0]])
    ROW=((20,292),(347,664),(703,1000),(1047,1356)); out+=U(h)[:,None]*np.where((yy<14)|(yy>1388),1.,ins(xx,37,1363))
    for a,b in ROW:
        s=slice(q(a+30),q(b-30)); v=prof(P[s].T,w[s].T,1); print("row",a,[(int(i/N*1400),round(float(v[i]),2)) for i in np.nonzero(np.abs(v)>.45)[0]]); V=U(v)
        inner=((xx>300)&(xx<1100)); out+=V[None]*np.where(inner,ins(yy,a+12,b-12),ins(yy,a,b))*(~((xx<33)|(xx>1367)))*(((xx<62)|(xx>1338))|((np.abs(xx-404)<11)|(np.abs(xx-705)<8)|(np.abs(xx-1035)<11)))
    s=np.ones(N,bool); v=prof(P.T,w.T,1); out+=U(v)[None]*((xx<33)|(xx>1367))
    for cx,cy,sx,sy in [(18,y,1,s) for a,b in ROW for y,s in ((a,1),(b,-1))]:      # mitred corners of the frame
        for x0,d in ((37,-1),(1363,1)):
            u=(xx-x0)*d; t=(yy-cy)*-sy; r=np.abs(u-t)/1.414; g=((u>0)&(u<16)); out+=-.9*np.exp(-(r/1.3)**2)*g
    return gaussian_filter(out,.8)
j7.seams=seams2
def boards2(h): boards(h)
def cone4(h="A8D5F2472137"):
    b=np.asarray(Image.open(T/f"flat_{h}.png").convert("RGB")).astype(np.float32); f=T/"dirt.png"
    if not f.exists(): Image.fromarray(free("photo of a flat white plastic sheet that is dirty from the road, grey dust smudges, dried mud splashes, dark rubber scuff marks, evenly lit, abstract surface texture",1024,1024,(205,202,196),5,neg=NEG0+", object, text, line, screw, wood, wall")).save(f)
    t=lum(np.asarray(Image.open(f))); t=t-g_(t,170); d=((-t/t.std()-.25)/2.6).clip(0,1); d=np.asarray(Image.fromarray(d.astype(np.float32),"F").resize((512,512),Image.BOX)); print("dirt mean",d.mean()); k=(.62*d)[...,None]; col=np.array([84,72,58.]); keep(h,(b*(1-k)+(b*.3+col*.7)*k).clip(0,255).astype(np.uint8))
def gate4(h="1FAFE5227D0C"):
    s=Path(j7.__file__).read_text().split("def gate3(h=\"1FAFE5227D0C\"):")[1].split("\ndef light3")[0].replace("(86,168,30)","(58,122,26)").replace("(120,205,22)","(92,150,20)").replace("(214,92,14)","(186,72,12)").replace("(214,14,8)","(196,16,10)"); ns=dict(vars(j7)); exec("def g(h='1FAFE5227D0C'):"+s,ns); ns["g"](h)
def light4(h="CA09834A9C7C"):
    b=O/f"{h}_b.png"
    if b.exists(): Image.open(b).save(O/f"{h}_a.png"); b.unlink(); print("light: kept the cleaner one")
JOBS8=[(h,lambda h=h: boards2(h)) for h in ("78E62A579B7D","41FDD0164110","9A28BA97E654")]+[("A8D5F2472137",cone4),("1FAFE5227D0C",gate4),("CA09834A9C7C",light4)]
if __name__=="__main__":
    for h,f in JOBS8:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc()
    print("J8 DONE")
