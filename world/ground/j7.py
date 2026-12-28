from j6 import *
from scipy.ndimage import uniform_filter1d
def seams():
    """the metal sheet behind the numbers: only its straight grooves, taken from all three boards, 2048 px, unit ~ original contrast"""
    P,n=np.load(T/"plate.npy"); w=(n>0).astype(np.float32); out=np.zeros_like(P)
    for ax in (1,0):
        for L_ in (61,):
            a=uniform_filter1d(P*w,L_,axis=ax,mode="nearest"); b=uniform_filter1d(w,L_,axis=ax,mode="nearest"); r=np.where(b>.12,a/np.maximum(b,.12),0); r=r-gaussian_filter1d_(r,7,1-ax); t=.24; r=np.sign(r)*(np.abs(r)-t).clip(0); out+=r
    q=up(out[...,None],2048)[...,0]; return gaussian_filter(q,1.1)
def gaussian_filter1d_(a,s,ax):
    from scipy.ndimage import gaussian_filter1d; return gaussian_filter1d(a,s,axis=ax,mode="nearest")
def rivets(W=2048):
    o=np.zeros((W,W),np.float32); yy,xx=np.mgrid[:W,:W].astype(np.float32); st=W/64
    for fy in (.1825,.2825,.9355): 
        cy=fy*W; dy=yy-cy; dx=(xx-st/2)%st-st/2; r=np.hypot(dx,dy); m=((6.2-r)/1.3+.5).clip(0,1); dome=(-dx-dy)/6.2*1.1; sh=np.exp(-((dx-3)**2+(dy-4)**2)/30.)*(1-m); o+=m*dome-1.5*sh*(r<16)
    e=((xx>.045*W)&(xx<.955*W)).astype(np.float32); return o*e
SURF="photo of a painted flat steel sheet panel, old matte paint, faint streaks of dirt, light scratches, small chips, evenly lit, abstract surface texture"
def boards(h):
    old=T/f"flat_{h}.png"
    if not old.exists(): Image.open(O/f"{h}_a.png").save(old)
    b=np.asarray(Image.open(old).convert("RGB")).astype(np.float32); bk=h=="9A28BA97E654"; col=np.array({"78E62A579B7D":(213,117,57),"41FDD0164110":(46,152,200),"9A28BA97E654":(162,166,168)}[h],np.float32)
    s=np.stack([gaussian_filter(b[...,i],1.) for i in range(3)],-1); d=np.sqrt(((s-col)**2).sum(-1)); m=gaussian_filter((d<62).astype(np.float32),1.)[...,None]
    if bk: m=m*(1-soft(b.shape,(.672,.757,.34,.25),1))
    P=seams(); R=rivets(); f=T/"board_surf.png"
    if not f.exists(): Image.fromarray(free(SURF,1024,1024,(150,150,150),3,neg=NEG0+", object, text, line, car, screw, rust holes, window, door")).save(f)
    t=np.asarray(Image.open(f)); y=lum(t); y=y-g_(y,60); y=(y/y.std()).clip(-3,2.5); y=np.tile(y,(2,2)); y=np.asarray(y,np.float32)
    dirt=gaussian_filter(np.abs(P),9); dirt=dirt/np.percentile(dirt,99.5); k,ks,kd=((.125,.062,.13) if bk else (.105,.022,.08)); rel=1+k*P.clip(-3,3)+(.10 if bk else .08)*R+ks*y-kd*dirt.clip(0,1)
    keep(h,(b*(1-m)+b*rel[...,None]*m).clip(0,255).astype(np.uint8))
def cone3(h="A8D5F2472137"):
    old=T/f"flat_{h}.png"
    if not old.exists(): Image.open(O/f"{h}_a.png").save(old)
    b=np.asarray(Image.open(old).convert("RGB")).astype(np.float32); W=512; rng=np.random.default_rng(12); yy,xx=(np.mgrid[:W,:W]+.5)/W
    n=sum(a*(lambda z:z/z.std())(g_(rng.standard_normal((W,W)),s)) for s,a in ((44,1.),(18,.6),(7,.35))); n/=n.std(); low=np.exp(-((yy-1.0)/.22)**2); smear=((n-.35+.9*low)/1.6).clip(0,1); smear=gaussian_filter(smear,2.)
    sc=np.zeros((W,W),np.float32); px,py=xx*W,yy*W
    for i in range(16):
        x,y,a,l,w=rng.uniform(0,W),rng.uniform(0,W),rng.normal(0,.35)+(np.pi/2 if rng.random()<.3 else 0),rng.uniform(12,46),rng.uniform(.8,2.2); dx=(px-x+W/2)%W-W/2; dy=(py-y+W/2)%W-W/2; u=dx*np.cos(a)+dy*np.sin(a); v=-dx*np.sin(a)+dy*np.cos(a)+.004*u*u; sc=np.maximum(sc,np.exp(-(v/w)**2)*(1-(u/l)**2).clip(0,1)**.5*rng.uniform(.3,.8))
    d=np.array([92,80,66.]); k=(.34*smear+.30*sc)[...,None].clip(0,.6); keep(h,(b*(1-k)+(b*.35+d*.65)*k).clip(0,255).astype(np.uint8))
def lens(o,cx,cy,r,col,ring,Z,cell):
    """round signal glass with an even honeycomb"""
    H,W=o.shape[:2]; yy,xx=(np.mgrid[:H,:W]+.5)/Z; x,y=xx-cx,yy-cy; R=np.hypot(x,y); a=lambda q,s=1.: ((q-R)*Z/s/1.2+.5).clip(0,1)[...,None]
    o=o*(1-a(ring))+np.array([10,10,10.])*(1+1.6*(-y/ring).clip(0,1))[...,None]*a(ring); q=cell; g1=np.stack([(x+q/2)%q-q/2,(y+q*.866)%(q*1.732)-q*.866],-1); g2=np.stack([x%q-q/2,y%(q*1.732)-q*.866],-1); s=np.where(((g1**2).sum(-1)<(g2**2).sum(-1))[...,None],g1,g2); c=np.hypot(s[...,0],s[...,1])/(q*.577)
    k=(1.28-.62*c**2+.22*(-(s[...,0]+s[...,1])/q))*(.62+.48*np.sqrt((1-(R/r)**2).clip(0))); L_=np.array(col,np.float32)*k[...,None]; hl=np.exp(-(((x+.33*r)/(.30*r))**2+((y+.45*r)/(.16*r))**2)); L_=L_+hl[...,None]*np.array([95,95,85.]); return o*(1-a(r))+L_*a(r)
def gate3(h="1FAFE5227D0C"):
    old=T/f"flat_{h}.png"
    if not old.exists(): Image.open(O/f"{h}_a.png").save(old)
    b=np.asarray(Image.open(old).convert("RGB")); K=2; o=np.asarray(Image.fromarray(b).resize((2048,2048),Image.LANCZOS)).astype(np.float32); Z=8.; yy,xx=(np.mgrid[:2048,:2048]+.5)/Z
    for (x0,y0,x1,y1),c,(cx,cy),lc in (((206.2,61.2,230.6,82.2),(214,92,14),(217.6,71.2),(214,14,8)),((232.2,5.2,256.5,26.2),(86,168,30),(243.8,15.),(120,205,22))):
        d=np.hypot((np.abs(xx-(x0+x1)/2)-(x1-x0)/2+3.5).clip(0),(np.abs(yy-(y0+y1)/2)-(y1-y0)/2+3.5).clip(0))-3.5; m=(-d*Z/1.3+.5).clip(0,1)[...,None]; v=((yy-y0)/(y1-y0)).clip(0,1); sh=(1.12-.95*v**1.6)*(1-.55*np.exp(-(d.clip(None,0)/-1.1)**2*1.)); body=np.array(c,np.float32)*sh.clip(.05,1.3)[...,None]
        n=np.zeros_like(o); full=soft(o.shape,((x0-1.6)/256,(y0-(.0 if y0>50 else 1.6))/256,(x1-x0+3.2)/256,(y1-y0+2)/256),2); o=o*(1-full)+np.array([4,5,4.])*full; o=o*(1-m)+body*m; o=lens(o,cx,cy,8.2,lc,9.5,Z,2.15)
    keep(h,size(o.clip(0,255).astype(np.uint8),1024))
def light3(h="CA09834A9C7C"):
    c,_=src(h); W=1024; Z=W/64; f=c.astype(np.float32); y=lum(f); yel=((f[...,0]-f[...,2]>70)&(y>135)).astype(np.float32); hole=1-yel; 
    from scipy.ndimage import binary_dilation; ok=1-binary_dilation(hole>.5,iterations=1).astype(np.float32); num=np.stack([gaussian_filter(f[...,i]*ok,2.6) for i in range(3)],-1); den=gaussian_filter(ok,2.6)[...,None]; num2=np.stack([gaussian_filter(f[...,i]*ok,9) for i in range(3)],-1); den2=gaussian_filter(ok,9)[...,None]; base=(num+.03*num2/np.maximum(den2,1e-3))/(den+.03); o=up(base,W)
    p=T/"yellow.png"
    if not p.exists(): Image.fromarray(free("photo of a flat yellow painted steel sheet, old glossy enamel paint, fine scratches, small paint chips, faint grey dirt streaks, evenly lit, abstract surface texture",1024,1024,(222,162,52),2,neg=NEG0+", object, text, line, car, screw, rust holes, machine, bolts")).save(p)
    t=np.asarray(Image.open(p)).astype(np.float32); t=t-lowcol(t,45); t=t/lum(t).std(); o=o+t.clip(-4.5,3)*7.5; yy,xx=(np.mgrid[:W,:W]+.5)/Z
    A_=lambda d,s=1.4: (-d*Z/s+.5).clip(0,1)[...,None]
    def seg(x0,y0,x1,y1,w): dx,dy=x1-x0,y1-y0; u=(((xx-x0)*dx+(yy-y0)*dy)/(dx*dx+dy*dy)).clip(0,1); return np.hypot(xx-x0-u*dx,yy-y0-u*dy)-w/2
    def box(x0,y0,x1,y1,r=.4): return np.hypot((np.abs(xx-(x0+x1)/2)-(x1-x0)/2+r).clip(0),(np.abs(yy-(y0+y1)/2)-(y1-y0)/2+r).clip(0))+np.minimum(np.maximum(np.abs(xx-(x0+x1)/2)-(x1-x0)/2+r,np.abs(yy-(y0+y1)/2)-(y1-y0)/2+r),0)-r
    def put(o,d,col,op=1.,s=1.4): m=A_(d,s)*op; return o*(1-m)+np.array(col,np.float32)*m
    def groove(o,x0,y0,x1,y1,w=.34): hz=abs(x1-x0)>abs(y1-y0); k=.30; o=o*(1-.35*np.exp(-(seg(x0,y0,x1,y1,.1).clip(0)/.55)**2))[...,None]; o=o+A_(seg(x0+(0 if hz else k),y0+(k if hz else 0),x1+(0 if hz else k),y1+(k if hz else 0),.22))*46; return put(o,seg(x0,y0,x1,y1,w),(66,52,40),.92)
    # sun visors: domes seen from above, dark front edge
    for xa,xb,pk in ((9.3,29.6,18.5),(35.6,56.8,46.5)):
        u=((xx-xa)/(xb-xa)).clip(0,1); inn=((xx>xa)&(xx<xb)); front=11.7-3.35*(np.sin(np.pi*u).clip(0)**.62); back=10.8-10.2*(np.sin(np.pi*u).clip(0)**.75); v=((yy-back)/(front-back+1e-3)); dome=(inn&(v>0)&(v<1)).astype(np.float32); dome=gaussian_filter(dome,1.2); shade=(1.04-.42*v.clip(0,1)**1.4-.10*np.cos((u-.4)*2*np.pi).clip(0)); o=o*(1-dome[...,None])+o*shade[...,None]*np.array([.98,.95,.86])*dome[...,None]
        d=np.where(inn,np.abs(yy-front),9.); o=put(o,d-.36,(58,52,50),.95); o=o*(1-.40*(np.exp(-(((yy-front-.9))/.8)**2)*(inn&(yy>front)))[...,None])
    o=groove(o,16,12.6,64,12.6); o=groove(o,0,21.4,20.7,21.4); o=groove(o,20.7,21.4,20.7,42.6); o=groove(o,0,42.9,64,42.9,.4)
    o=o*(1-.18*np.exp(-((xx-5.4)/.5)**2)*((yy>1)&(yy<13)))[...,None]; o=put(o,seg(5.4,1.4,5.4,12.4,.45),(84,70,46),.9)
    # knob and clamp at the top left
    r=np.hypot(xx-7.6,yy-16.2); o=put(o,r-2.05,(70,62,48)); o=put(o,r-1.55,(104,100,84)); hx=np.max([np.abs((xx-7.6)*np.cos(a)+(yy-16.2)*np.sin(a)) for a in (0,np.pi/3,2*np.pi/3)],0); o=put(o,hx-.95,(44,48,46)); o=put(o,seg(6.6,19.6,12.6,19.6,.5),(74,64,50),.9)
    cyl=box(11.9,11.8,15.1,19.1,.35); g=np.sqrt((1-((xx-13.5)/1.75)**2).clip(0,1)); m=A_(cyl); bands=(((yy>12)&(yy<13.7))|((yy>15.9)&(yy<17.2))); cc=np.where(bands[...,None],np.array([34,34,56.]),np.array([104,88,68.]))*(.55+.75*g)[...,None]; o=o*(1-m)+cc*m
    # recessed panel below
    P=box(3.2,44.6,61.2,61.9,.7); ins=A_(P); k=np.exp(-((yy-44.6).clip(0)/1.6)**2)*.30+np.exp(-((xx-3.2).clip(0)/1.3)**2)*.26; o=o*(1-ins)+o*(1-k[...,None])*ins; lip=np.exp(-(P/.30)**2)[...,None]; o=o*(1-.45*lip); o=put(o,seg(62.1,45.2,62.1,61.6,.62),(48,38,38),.95); o=o+A_(seg(3.4,62.35,61.4,62.35,.22))*44; o=groove(o,0,63.2,64,63.2,.45)
    rv=[(1.1+i*2.6,22.9) for i in range(8)]+[(1.1+i*2.6,41.2) for i in range(8)]+[(19.3,25.4+i*2.6) for i in range(6)]
    for x,yv in rv: r=np.hypot(xx-x,yy-yv); mm=((.40-r)*Z/1.3+.5).clip(0,1)[...,None]; o=o*(1-.35*np.exp(-(((xx-x-.18)**2+(yy-yv-.22)**2)/.20)))[...,None]; o=o*(1-mm)+(np.array([196,146,58.])*(1.05-((xx-x)+(yy-yv))/.40*.40)[...,None])*mm
    # lamp unit
    C=((28.5,35.9),(42.3,35.9),(55.9,35.9)); d=np.min([np.hypot(xx-cx,yy-cy)-7.45 for cx,cy in C]+[box(28.5,31.2,55.9,40.6,.3)],0); o=o*(1-.45*np.exp(-(d.clip(0)/.9)**2))[...,None]; body=np.array([72,66,70.])*(1.18-.035*(yy-28.5))[...,None]; sp=t[...,:1].clip(-3,3)*2.2; o=o*(1-A_(d))+(body+sp)*A_(d); o=o+26*np.exp(-((d+.35)/.22)**2)[...,None]*(yy<35)[...,None]
    for (cx,cy),col in zip(C,((40,74,56),(96,74,34),(104,28,34))):
        r=np.hypot(xx-cx,yy-cy); o=put(o,r-6.35,(20,18,18)); o=o+(30*np.exp(-((r-6.35)/.18)**2)*((yy>cy)))[...,None]; dx,dy=(xx-cx)*Z,(yy-cy)*Z; Rr=5.35*Z; rr=r*Z; u=np.sqrt((1-(rr/Rr)**2).clip(0)); ln=1+.10*(np.cos(dx*2*np.pi/17+(np.floor(dy/13)%2)*np.pi)*np.cos(dy*2*np.pi/26))*(rr<Rr-6); sh=(.42+.72*u)*ln*(1-.18*(dy/Rr)); colr=np.array(col,np.float32)*sh[...,None]; hl=np.exp(-(((dx+22)/20)**2+((dy+34)/9)**2))*60+np.exp(-(((dx-26)/9)**2+((dy-34)/6)**2))*18; m=A_(r-5.35,2.); o=o*(1-m)+(colr+hl[...,None])*m
        vis=np.exp(-(((yy-(cy-6.0))/1.6)**2))*(r<6.3); o=o*(1-.5*vis)[...,None]
    o=o.clip(0,255).astype(np.uint8); Image.fromarray(o).save(T/"light3.png"); keep(h,size(o,512),"a")
    q=redo(o,"photo of yellow painted steel parts of an old traffic light, worn enamel paint, fine scratches, three dark unlit round glass lenses in a black housing, crisp edges, evenly lit",.38,.8,5.,1,18.,neg=NEG0+", machinery, engine, wires, gears, text, letters"); keep(h,size(q,512),"b")
JOBS7=[(h,lambda h=h: boards(h)) for h in H3] if "H3" in globals() else [(h,lambda h=h: boards(h)) for h in ("78E62A579B7D","41FDD0164110","9A28BA97E654")]
JOBS7+=[("A8D5F2472137",cone3),("1FAFE5227D0C",gate3),("CA09834A9C7C",light3)]
if __name__=="__main__":
    for h,f in JOBS7:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc()
    print("J7 DONE")
