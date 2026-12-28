from j5 import *
import j2
g_=lambda x,q: gaussian_filter(x,q,mode="wrap")
def stones(H,W,k=3.2):
    """painted asphalt grain, zero mean, unit spread, seamless; three pictures mixed so nothing repeats visibly"""
    f=T/f"stones_{H}x{W}.npy"
    if f.exists(): return np.load(f)
    acc=np.zeros((H,W),np.float32); wt=np.zeros((H,W),np.float32); rng=np.random.default_rng(4)
    for s in (1,7,8,9,11):
        p=T/f"stone_{s}.png"
        if not p.exists(): Image.fromarray(free("macro photo seen straight from above of white road marking paint on asphalt, every small stone of the asphalt coated in thick white paint, bumpy fine grain, small dark pits between the stones, even light",1024,1024,(200,200,196),s,neg=NEG0+", object, text, line, stripe, road, car, screw")).save(p)
        t=lum(np.asarray(Image.open(p))); n=m=256; t=np.asarray(Image.fromarray(t.astype(np.float32),"F").resize((n,m),Image.LANCZOS)); t=t-g_(t,9); t/=t.std(); t=np.tile(t,(H//m,W//n)); t=np.roll(t,rng.integers(0,n,2),(0,1))
        w=g_(rng.standard_normal((H,W)),38); w=np.exp(5*w/w.std()); acc+=t*w; wt+=w
    o=acc/wt; o=(o/o.std()).clip(-3,2.2); o=((o-o.mean())/o.std()).astype(np.float32); np.save(f,o); return o
def lines3(h):
    e=L[h]; a0=np.asarray(Image.open(A/"fixed"/f"{h}.png"))[...,3].astype(np.float32); H0,W0=a0.shape; W,H=W0*2,H0*2; full=np.asarray(Image.open(Path.home()/"fo2work/gen/lines"/f"{h}_rgb.png").convert("RGB")); base=lowcol(size(full,W,H,Image.BICUBIC),7); z=stones(H,W); fine=np.random.default_rng(8).standard_normal((H,W)).astype(np.float32); fine=g_(fine,.8); fine/=fine.std()
    rel=1+.085*z.clip(-2.6,1.6)+.018*fine; o=base*rel[...,None]
    al=(up(a0[...,None],W,H)[...,0]/a0.max()).clip(0,1); x=g_(al,2.2); soft_=((a0>a0.max()*.15)&(a0<a0.max()*.85)).mean()>.12
    n=((x-.5)*(2.2 if soft_ else 3.6)+.5+.20*z.clip(-2,1.5)*(1-np.abs(2*x-1))**.5).clip(0,1)      # the edge breaks along the stones
    worn=g_(np.random.default_rng(9).standard_normal((H,W)),26); worn=((worn/worn.std()-1.1)/1.).clip(0,1); n*=1-(.75*worn+.12)*((-z-1.0)/.9).clip(0,1)      # paint gone from the pits in worn places
    n*=min(1.1,al.mean()/max(n.mean(),1e-3)); keep(h,o.clip(0,255).astype(np.uint8),"a",(n.clip(0,1)*a0.max()+.5).astype(np.uint8)); print("   ",e["area"],"soft" if soft_ else "hard","alpha",round(float(al.mean()),3),round(float(n.clip(0,1).mean()),3),flush=True)
def hp(f,q=60,std=1.):
    t=np.asarray(Image.open(f).convert("RGB")).astype(np.float32); t=t-lowcol(t,q); return t/lum(t).std()*std
def rail2(h="C493FCF1CB8C"):
    c,_=src(h); m=c.reshape(-1,3).mean(0); t=hp(T/"t6_s1.png",40,lum(c).std()*.95); y=lum(t)[...,None]; keep(h,size((m+y+(t-y)*.3).clip(0,255).astype(np.uint8),512))
def lamp2(h="9FFE17210BEF"):
    c,_=src(h); W,H=1024,512; yy,xx=np.mgrid[:H,:W].astype(np.float32); wall=np.array([34,38,52.])+lum(hp(T/"t6_w1.png",40,4.5))[:H,:W,None]; x0,y0,y1=34,70,268
    rr=lambda x,y,a,b,r: np.hypot((r-(xx-x)).clip(0),(np.maximum(y+r-yy,yy-(b-r))).clip(0))-r if a is None else 0
    body_d=np.minimum(np.minimum(yy-y0,y1-yy),xx-x0); m=((body_d+.5)/1.5).clip(0,1)[...,None]; v=(yy-y0)/(y1-y0)
    out=((body_d+16)/12).clip(0,1)*(1-m[...,0]); o=wall*(1-.55*out[...,None])      # soft shadow around the fitting
    frame=np.array([150,153,156.])*(1.12-.45*v)[...,None]; inn=np.minimum(np.minimum(yy-y0-12,y1-12-yy),xx-x0-50); mi=((inn+.5)/1.5).clip(0,1)[...,None]
    tube=np.exp(-((v-.33)/.085)**2)+np.exp(-((v-.67)/.085)**2); glow=.72+.28*np.exp(-((v-.5)/.42)**4); body=(196*glow+62*tube)[...,None]*np.array([1.,1.,.97]); rib=np.cos(xx*2*np.pi/16)*3.0; body+=rib[...,None]*(1-.6*tube.clip(0,1))[...,None]; edge=np.exp(-inn.clip(0)/5)[...,None]; body*=1-.35*edge
    f=frame*(1-mi)+body*mi; bev=((yy-y0<3)|(xx-x0<3)); f+=np.where((bev&(mi[...,0]<.5))[...,None],38.,0)
    for sy in (.22,.78):      # two screws in the end cap
        r=np.hypot(xx-(x0+24),yy-(y0+sy*(y1-y0))); k=((7.5-r)/1.5+.5).clip(0,1)[...,None]; f=f*(1-k)+(np.array([92,94,96.])+(-(yy-(y0+sy*(y1-y0)))*4)[...,None])*k; f=np.where(((np.abs((yy-(y0+sy*(y1-y0)))-(xx-x0-24))<1.6)&(r<6.5))[...,None],45.,f)
    o=o*(1-m)+f*m; keep(h,size(o.clip(0,255).astype(np.uint8),512,256))
def light2(h="CA09834A9C7C"):
    s=size(own("seedvr2",h),1024,1024,Image.BICUBIC); f=np.stack([gaussian_filter(s[...,i].astype(np.float32),3.2) for i in range(3)],-1); yy,xx=np.mgrid[:1024,:1024]/1024.; C=((.445,.5615),(.6605,.5615),(.873,.5615)); N=NEG0+", machinery, engine, bolts, wires, gears, text"
    hous=redo(f.astype(np.uint8),"photo of a yellow painted metal traffic light housing, smooth glossy paint, crisp edges, black round lamp visors, few small scratches",.5,.75,5.,1,14.,neg=N); s0=soft((1024,1024,3),(0,0,1,1),1)
    for v,cols in (("a",((24,150,84),(232,150,22),(205,28,26))),("b",((40,74,56),(96,74,34),(104,28,34)))):
        o=hous.astype(np.float32)
        for (cx,cy),k in zip(C,cols):
            dx,dy=(xx-cx)*1024,(yy-cy)*1024; r=np.hypot(dx,dy); R=78.; m=((R-r)/2+.5).clip(0,1)[...,None]; ring=(((R+7)-r)/2+.5).clip(0,1)[...,None]; o=o*(1-ring)+np.array([24,24,26.])*(1+.5*(-dy/R).clip(-1,1))[...,None]*ring
            u=np.sqrt((1-(r/R)**2).clip(0)); lens=1+.10*(np.cos(dx*2*np.pi/17+(np.floor(dy/13)%2)*np.pi)*np.cos(dy*2*np.pi/26))*(r<R-6); sh=(.42+.72*u)*lens*(1-.18*(dy/R)); col=np.array(k,np.float32)*sh[...,None]
            hl=np.exp(-(((dx+22)/20)**2+((dy+34)/9)**2))*(70 if v=="a" else 60)+np.exp(-(((dx-26)/9)**2+((dy-34)/6)**2))*18; o=o*(1-m)+(col+hl[...,None])*m
        keep(h,size(o.clip(0,255).astype(np.uint8),512),v)
def roof2(h="C74331269C3F"):
    x=own("sdxl",h); s=own("seedvr2",h); y0=.527; m=s[int(.6*1024):int(.97*1024)].reshape(-1,3).astype(np.float32).mean(0); t=np.asarray(Image.open(T/"concrete.png")).astype(np.float32); t=t-lowcol(t,90); y=lum(t); q=y.std(); lim=y.clip(-.9*q,1.3*q); t=(t-y[...,None])*.6+lim[...,None]; t=t-t.reshape(-1,3).mean(0); t=t/lum(t).std()*5.5+m; keep(h,mix(x,t.clip(0,255).astype(np.uint8),1-soft(x.shape,(-.1,-.2,1.2,.2+y0),2)))
def plant2(h="6A0BAC32BB71"):
    f=O/f"{h}_a.png"; n=np.asarray(Image.open(f)).copy(); c=n[:,78:340,:3].astype(np.float32); y=lum(c); red=((c[...,0]-c[...,1]-4)/12).clip(0,1)[...,None]; d=y[...,None]*np.array([.92,.95,.55]); n[:,78:340,:3]=(c*(1-red)+d*red+.5).clip(0,255).astype(np.uint8); keep(h,n[...,:3],"a",n[...,3])
def berries(h="AC93548D498C"):
    for v in "ab":
        n=np.asarray(Image.open(O/f"{h}_{v}.png")).copy(); W=n.shape[1]; q=n[:W//2,W//2:,:3].astype(np.float32); r,gg,b=q[...,0],q[...,1],q[...,2]; w=(((r-b)-45)/45).clip(0,1)*(((gg-b)-22)/28).clip(0,1); t=np.stack([r*.92,r*.27,r*.34],-1); q=q*(1-w[...,None])+t*w[...,None]; n[:W//2,W//2:,:3]=(q+.5).clip(0,255).astype(np.uint8); keep(h,n[...,:3],v,n[...,3])
def whb3(h):
    _r=np.roll; b=own("sdxl",h); import j4
    s=Path(j4.__file__).read_text().split("def whb2(h):")[1].split("\ndef pipes2")[0].replace("b[y0:y1,x0+int(dx*W):x1+int(dx*W)]","np.take(b[y0:y1],np.arange(x0,x1)+int(dx*W),1,mode='wrap')")
    s=s.replace("(.655,.062,.085,.085,-.14),(.825,.062,.085,.085,.09)","(.655,.072,.085,.075,-.14),(.825,.072,.085,.075,.09)"); ns=dict(globals()); exec("def whb2(h):"+s,ns); ns["whb2"](h)
JOBS6=[(h,lambda h=h: whb3(h)) for h in ("CE8C60BC4EB0","45AB5F41D99F")]+[(h,lambda h=h: lines3(h)) for h in ("C82F6C936A4C","24FA34E2C0B4","69FD8EEDC02A","21FB1B700AC2","9B57171148C4","5510A7C7C75A","66060BE5328C","64EECDF83B26")]+[("C493FCF1CB8C",rail2),("9FFE17210BEF",lamp2),("CA09834A9C7C",light2),("C74331269C3F",roof2),("6A0BAC32BB71",plant2),("AC93548D498C",berries)]
if __name__=="__main__":
    for h,f in JOBS6:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc()
    print("J6 DONE")
