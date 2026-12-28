from j3 import *
import j3
def rrect(W,H,x,y,w,h,r,s=1.5):
    yy,xx=np.mgrid[:H,:W]+.5; cx,cy=(x+w/2)*W,(y+h/2)*H; qx,qy=np.abs(xx-cx)-w*W/2+r,np.abs(yy-cy)-h*H/2+r; d=np.hypot(qx.clip(0),qy.clip(0))+np.minimum(np.maximum(qx,qy),0)-r; return (-d/s+.5).clip(0,1).astype(np.float32)[...,None]
def lines2(h):
    e=L[h]; f=Image.open(A/"fixed"/f"{h}.png"); a0=np.asarray(f)[...,3].astype(np.float32); W,H=f.width*2,f.height*2; full=np.asarray(Image.open(Path.home()/"fo2work/gen/lines"/f"{h}_rgb.png").convert("RGB")); s=size(full,W,H,Image.BICUBIC); lo=lowcol(s,24)
    ym=((1-lo[...,2]/np.maximum(lo[...,0],1))-.1)/.1; ym=gaussian_filter(ym.clip(0,1),3)[...,None]; out=np.zeros((H,W,3),np.float32)
    for col,m,sd in (("yellow",ym,3),("white",1-ym,4)):
        if m.max()<.5: continue
        g=lum(s)[...,None]; base=(230,190,70) if col=="yellow" else (212,212,208); t=np.array(base,np.float32)*(g/np.maximum(g.mean(),1)).clip(.75,1.2) if 0 else np.where(m>.5,s.astype(np.float32),np.array([s[(m[...,0]>.5)].reshape(-1,3).mean(0)])); t=t.clip(0,255).astype(np.uint8); tall=np.concatenate([t]*max(1,1024//H)+([t[::-1]] if H<1024 and 1024//H==1 else []))
        o=redo(tall,f"close-up photo of {col} road marking paint on asphalt seen straight from above, solid painted surface with fine rough grain, light tire scuffs, a few small chips and one or two hairline cracks",.72,.4,5.,1,16.,neg=NEG0+", dried mud, cracked earth, flowers, stones, gravel, leaves",seed=sd)[:H].astype(np.float32)
        out+=o*m
    b=lowcol(out,16); out=b+(out-b)*.85; y=lum(out); hp=y-gaussian_filter(y,14,mode="wrap"); z=hp/hp.std(); chip=((-z-2.4)/1.2).clip(0,1); al=(up(a0[...,None],W,H)[...,0]/a0.max()).clip(0,1); mid=((a0>a0.max()*.15)&(a0<a0.max()*.85)).mean()<.12
    g=lambda x,q: gaussian_filter(x,q,mode="wrap"); r1=g(np.random.default_rng(5).standard_normal((H,W)),2.,); r1/=r1.std(); r2=g(np.random.default_rng(6).standard_normal((H,W)),6.); r2/=r2.std()
    if mid: x=g(al,3.)+.06*r1+.05*r2+.03*z.clip(-2,2); n=((x-.5)*3.4+.5).clip(0,1)
    else: n=(g(al,1.5)*(1+.10*z.clip(-2,1.5)*(1-al))).clip(0,1)
    n*=1-.7*chip; n*=min(1.08,al.mean()/max(n.mean(),1e-3)); keep(h,out.clip(0,255).astype(np.uint8),"a",(n.clip(0,1)*a0.max()+.5).astype(np.uint8)); print("   ",e["area"],"hard" if mid else "soft","mean alpha",round(al.mean(),3),"->",round(n.mean(),3),flush=True)
def stairs2(h):
    K=8; c,a=src(h); Hh,fill=holes(a,K); W=1024; ref="BD42D7F0B4D6"; s=size(own("sdxl",ref),W,W,Image.BICUBIC).astype(np.float32)
    if h!=ref:
        x,y=up(lowcol(c,.9),W),up(lowcol(src(ref)[0],.9),W); s=s*((x+14)/(y+14)).clip(.35,2.6)
    sm=np.stack([gaussian_filter(s[...,i],(7,1.4)) for i in range(3)],-1); m=np.zeros((W,W),np.float32); m[int(.335*W):]=1; m=gaussian_filter(m,4)[...,None]; s=s*(1-m)+sm*m      # treads: brushed along their length, no blotches
    g=grain("photo of a flat brushed galvanized steel sheet, fine vertical brushed lines, faint scratches",1024,1024,1.); s=s*(1+.045*g)
    b=up(gaussian_filter(fill,.45)[...,None],W)[...,0].clip(0,255); al=b*(1-Hh); y=gaussian_filter(Hh,1.6); sh=np.roll(y,(2,2),(0,1))-np.roll(y,(-2,-2),(0,1)); rim=gaussian_filter(Hh,3.)*(1-Hh); l=lum(s)[...,None]
    keep(h,(s*(1-.3*rim[...,None])+(sh[...,None]*(18+l*.35))).clip(0,255).astype(np.uint8),"a",(al+.5).clip(0,255).astype(np.uint8))
def whb2(h):
    b,s=own("sdxl",h),own("seedvr2",h); W=2048; B=((.655,.062,.085,.085,-.14),(.825,.062,.085,.085,.09),(.638,.415,.075,.085,-.12))
    for i,(x,y,w,g,dx) in enumerate(B):
        q=(x-.03,y-.03,w+.06,g+.06); s=grey_shadow(s,q); x0,y0,x1,y1=[int(v*W) for v in (q[0],q[1],q[0]+q[2],q[1]+q[3])]; box=(slice(y0,y1),slice(x0,x1)); wall=b.copy(); cl=b[y0:y1,x0+int(dx*W):x1+int(dx*W)].astype(np.float32); here=lowcol(s[box],30); wall[box]=(cl-lowcol(cl.astype(np.uint8),30)+here).clip(0,255).astype(np.uint8) if 0 else cl.clip(0,255).astype(np.uint8)
        b=mix(b,wall,soft(b.shape,(x-.012,y-.006,w+.024,g+.012 if i<2 else g+.004),10))
        t=s[box].astype(np.float32); med=np.median(t.reshape(-1,3),0); d=np.abs(np.stack([gaussian_filter(t[...,k],2.) for k in range(3)],-1)-med).max(-1); m=(d>(26 if i<2 else 30)); inner=np.zeros_like(m); inner[int(.03*W):-int(.03*W),int(.03*W):-int(.03*W)]=1; m&=inner
        from scipy.ndimage import binary_closing,binary_opening,binary_dilation; m=binary_closing(m,iterations=8); lb,n=label(m); 
        if n: sz=np.bincount(lb.ravel()); sz[0]=0; m=np.isin(lb,[k for k in range(1,n+1) if sz[k]>.04*sz.max()])
        if i==2: m[int((.422-q[1])*W):int((.452-q[1])*W),int((.6465-q[0])*W):int((.672-q[0])*W)]=1; m[int((.4935-q[1])*W):]=0
        m=gaussian_filter(binary_dilation(m,iterations=3).astype(np.float32),2.5)[...,None]; n=b.copy(); n[box]=(b[box]*(1-m)+s[box]*m+.5).clip(0,255).astype(np.uint8)
        p="photo of two small round white outdoor floodlight lamps on short metal arms, mounted on a rough concrete wall, side view, long hard shadow on the wall" if i<2 else "photo of a small grey metal security light box on a black wall bracket, side view, hard dark shadow on a rough concrete wall"
        b=spot(n,n,(x-.008,y-.004,w+.016,g+(.008 if i<2 else 0)),p,.45,.75,5.5,768,.35)
    keep(h,b)
def pipes2(h="2FC117C62574"):
    b,s=own("sdxl",h),own("seedvr2",h); st=np.stack([gaussian_filter(s[...,i].astype(np.float32),4) for i in range(3)],-1).astype(np.uint8); r=redo(st,"photo of a galvanized steel pipe with pipe clamps, spangled zinc surface, light scratches, dull grey metal, crisp edges",.78,.55,5.5,1,18.); b=mix(b,calm_colour(r,s,4.,6.),soft(b.shape,(-.1,.502,1.2,.245),14)); n=mix(b,s,soft(b.shape,(.163,.538,.056,.058),6)); keep(h,spot(n,n,(.16,.533,.062,.066),"close-up photo of one round slotted brass screw head, clean straight slot, in a galvanized steel pipe clamp",.5,.7,6.,768,.4))
def fan2(h="BABE22B7E1D0"):
    b,s=own("sdxl",h),own("seedvr2",h); W=2048; yy,xx=(np.mgrid[:W,:W]+.5)/W; r=np.hypot(xx-.4905,yy-.3785); md=np.stack([median_filter(s[...,i],9) for i in range(3)],-1); s2=mix(s,md,.85*np.ones((W,W,1),np.float32)); hub=gaussian_filter((r<.0272).astype(np.float32),2)[...,None]; flat_=np.stack([gaussian_filter(s[...,i].astype(np.float32),12) for i in range(3)],-1); disc=flat_*(1.05-.12*(r/.027)**2)[...,None]; s2=mix(s2,disc.clip(0,255).astype(np.uint8),hub)
    for q,v in ((.0050,70),(.0036,175),(.0014,60)): s2=mix(s2,np.full_like(s2,v),gaussian_filter((r<q).astype(np.float32),1.)[...,None])
    keep(h,spot(b,s2,(.428,.313,.13,.135),"photo of a square galvanized steel wall exhaust fan, smooth round motor hub with a bolt in the middle, dark plastic fan blades, thin round metal rim, four screws in the corners, light dust",.6,.7,6.,1024,.25))
def cargo2(h="4DA167B325BC"):
    s=own("seedvr2",h); n=np.asarray(Image.open(T/f"ref_{h}.png")).copy(); x=own("sdxl",h); n=mix(n,x,quiet(s,.5,lo=.02,hi=.06)*.45*(1-soft(s.shape,(.27,.2,.24,.1),6))*(1-soft(s.shape,(0,.2,.28,.24),6)))
    n=mix(n,s,soft(s.shape,(.268,.262,.026,.062),4)); W=1024; n=n.astype(np.float32); a=rrect(W,W,.311,.2965,.05,.0215,8,3.); n=n*(1-.28*a); a=rrect(W,W,.3165,.3015,.039,.0105,4.5); bar=np.array([30.,29,27]); n=n*(1-a)+bar*a; hi=rrect(W,W,.3185,.3022,.035,.0024,1.2); n=n*(1-.55*hi)+np.array([120.,118,112])*.55*hi; n=n.clip(0,255).astype(np.uint8)
    n=spot(n,n,(.306,.29,.06,.034),"close-up photo of a simple black plastic car door handle set in a recess of a glossy yellow truck door",.42,.8,5.5,768,.6); n=spot(n,n,(.665,.885,.09,.07),"close-up photo of a chrome latch handle and hinge on a yellow cargo truck door",.5,.7,6.,768,.4); keep(h,calm_colour(n,s,8.,3.) if 0 else n)
def gate2(h="1FAFE5227D0C"):
    n=np.asarray(Image.open(O/f"{h}_a.png")).copy(); keep(h,grey_shadow(n,(.80,.325,.1,.03)))
JOBS=[(h,lambda h=h: lines2(h)) for h in ("C82F6C936A4C","24FA34E2C0B4","69FD8EEDC02A","21FB1B700AC2","9B57171148C4","5510A7C7C75A","66060BE5328C","64EECDF83B26")]+[(h,lambda h=h: stairs2(h)) for h in ("616FF981C810","AC2537B6C51C","BD42D7F0B4D6")]+[(h,lambda h=h: whb2(h)) for h in ("CE8C60BC4EB0","45AB5F41D99F")]+[("2FC117C62574",pipes2),("BABE22B7E1D0",fan2),("4DA167B325BC",cargo2),("1FAFE5227D0C",gate2)]
if __name__=="__main__":
    for h,f in JOBS:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc()
    print("J4 DONE")
