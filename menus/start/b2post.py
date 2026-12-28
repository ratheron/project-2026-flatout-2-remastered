"""B2: exact things after painting. usage: b2post.py marks <in> <O2x.png> <out>   = one orange line, no coloured specks, remains of the small lettering traced from the 2006 picture
                                         b2post.py sparks <in> <out> [seed]  = thin spark trails with a bright core, single glowing points, their light on the ground and the car"""
import sys, numpy as np; from PIL import Image, ImageDraw; from scipy.ndimage import gaussian_filter as gf, zoom, median_filter
Image.MAX_IMAGE_PIXELS=None; L=np.array([.299,.587,.114],np.float32); rd=lambda f: np.asarray(Image.open(f).convert("RGB")).astype(np.float32)/255; H,W=2160,5120; n=np.random.default_rng(5)
def pm(P,b,s): m=Image.new("L",(b[2]-b[0],b[3]-b[1])); ImageDraw.Draw(m).polygon([(x-b[0],y-b[1]) for x,y in P],fill=255); return gf(np.asarray(m).astype(np.float32)/255,s)
def arch(i,out):            # dark wheel arch between the end of the sill and the tyre
    o=rd(i); b=(3850,1340,4120,1760); m=pm([(3956,1470),(3986,1418),(4030,1390),(4040,1402),(4004,1452),(3984,1520),(3984,1580),(3978,1604),(3966,1606),(3952,1592)],b,3.)[...,None]; o[b[1]:b[3],b[0]:b[2]]=o[b[1]:b[3],b[0]:b[2]]*(1-m)+np.array([.085,.062,.045],np.float32)*m; Image.fromarray((o*255+.5).clip(0,255).astype(np.uint8)).save(out,compress_level=1)
def marks(i,s,out):
    o=rd(i); O=rd(s)
    from scipy.ndimage import map_coordinates as mc      # orange line: left of the old seam the same colour as right of it (sampled between the pixels, so no steps)
    x=np.arange(1500,dtype=np.float32); yl=838+.0105*(x-1120); u=np.arange(-8,34,.5,dtype=np.float32); Yc=yl[None]+u[:,None]; Xc=np.broadcast_to(x[None],Yc.shape); S=np.dstack([mc(o[:1000,:1500,k],[Yc,Xc],order=1) for k in range(3)]); ref=S[:,1150:1290].mean(1); own=np.dstack([gf(S[...,k],(1.5,90),mode="nearest") for k in range(3)]); R=np.clip((ref[:,None]+.01)/(own+.01),.35,2.); R=np.dstack([gf(R[...,k],(1.5,40),mode="nearest") for k in range(3)])
    yy,xx=np.mgrid[815:885,0:1500].astype(np.float32); U=(yy-(838+.0105*(xx-1120))+8)*2; F=np.dstack([mc(R[...,k],[np.clip(U,0,len(u)-1),xx],order=1) for k in range(3)]); w=(np.clip((1150-xx)/40,0,1)*np.clip(U/10,0,1)*np.clip((len(u)-1-U)/10,0,1))[...,None]; o[815:885,:1500]=np.clip(o[815:885,:1500]*(1+(F-1)*w),0,1)
    A=o[1400:,:1400]; a_=np.dstack([gf(A[:,960:1060,k].mean(1),30) for k in range(3)])[0]; b_=np.dstack([gf(A[:,1150:1250,k].mean(1),30) for k in range(3)])[0]; x4=np.arange(1400,dtype=np.float32); wl=np.where(x4<1105,np.clip((x4-420)/600,0,1),0.); wl=gf(wl*wl*(3-2*wl),16)[None,:,None]; tp=np.clip(np.arange(760)/80,0,1)[:,None,None]; o[1400:,:1400]=np.clip(A*(1+(np.clip(b_/a_,.6,1.5)[:,None]-1)*wl*tp),0,1)      # road: same light on both sides of the old seam
    RAM=[(2566,1440),(2660,1346),(2800,1284),(3060,1262),(3230,1186),(3500,1152),(3760,1152),(4160,1286),(4410,1330),(4430,1480),(4262,1640),(4100,1712),(3985,1610),(3270,1650),(3130,1785),(2965,1700),(2690,1614)]; b=(2440,1040,4560,1900); m=pm(RAM,b,14.)[...,None]; c=o[b[1]:b[3],b[0]:b[2]]; o[b[1]:b[3],b[0]:b[2]]=c*(1-m)+np.clip(c**.86*1.03,0,1)*m      # the ramming car is as light as in 2006
    b=(3860,1480,4100,1720); yy,xx=np.mgrid[b[1]:b[3],b[0]:b[2]].astype(np.float32); m=np.clip((yy-1535)/70,0,1)*np.exp(-((xx-3970)/34)**2)*np.clip((1690-yy)/60,0,1)*.78; c=o[b[1]:b[3],b[0]:b[2]]; d_=np.array([.37,.295,.20],np.float32)*(1+.05*gf(n.normal(0,1,m.shape),9)*22)[...,None]; o[b[1]:b[3],b[0]:b[2]]=c*(1-m[...,None])+np.clip(d_,0,1)*m[...,None]      # dust in front of the lower end of the wheel arch
    c=o[:640]; y=c@L; m=gf(np.clip((y-.55)/.12,0,1)*np.clip((c[...,2]/np.maximum(c[...,0],.05)-.86)/.06,0,1),1.2)[...,None]; o[:640]=c*(1-m)+np.clip(c*1.11,0,1)*m      # panes
    low=np.s_[655:]; q=o[low]; m=((q[...,2]-q[...,0]>.13)&(q@L>.12)).astype(np.float32); m=np.clip(gf(m,1.5)*4,0,1)[...,None]; med=np.dstack([median_filter(q[...,k],15) for k in range(3)]); big=gf(m[...,0],14)[...,None]>.25; o[low]=np.where(big,q,q*(1-m)+med*m)
    def paint(P,dark,col,gain,th,wear,al):
        b=(min(p[0] for p in P)-12,min(p[1] for p in P)-12,max(p[0] for p in P)+12,max(p[1] for p in P)+12); y=gf(O[b[1]:b[3],b[0]:b[2]]@L,1.3); w=pm(P,b,2.); d=(gf(y,26)-y if dark else y-gf(y,26)); d=d-gf(d,1.2)*.0; a=np.clip((d-th)*gain,0,1)*w; f=gf(n.normal(0,1,a.shape),2.2); f/=f.std(); g=gf(n.normal(0,1,a.shape),5); g/=g.std(); a=a*np.clip(wear+.35*f+.35*g,.0,1)*al; c=o[b[1]:b[3],b[0]:b[2]]; t=c/np.maximum(np.dstack([gf(c[...,k],10) for k in range(3)]),.03); a=a[...,None]; o[b[1]:b[3],b[0]:b[2]]=c*(1-a)+np.clip(np.array(col,np.float32)*np.clip(t,.6,1.4),0,1)*a
    paint([(1930,998),(1992,1004),(2010,1006),(2006,1030),(1996,1050),(1934,1034)],False,(.78,.72,.58),15,.025,.95,.9)
    paint([(1732,1308),(1850,1336),(1846,1378),(1728,1366)],False,(.78,.70,.55),16,.015,.95,.92); paint([(1862,1338),(1958,1356),(1950,1402),(1868,1392)],False,(.76,.68,.53),16,.015,.92,.88)
    paint([(3404,1442),(3602,1432),(3606,1494),(3404,1506)],True,(.17,.13,.10),18,.012,.62,.5)
    Image.fromarray((o*255+.5).clip(0,255).astype(np.uint8)).save(out,compress_level=1)
def sparks(i,out,seed=3):
    o=rd(i); r=np.random.default_rng(seed); Y0,X0,X1=1100,2300,5120; h,w=1860-Y0,X1-X0; K=2; core=np.zeros((h,w),np.float32); im=Image.fromarray(np.zeros((h*K,w*K),np.float32)); d=ImageDraw.Draw(im); pts=[]
    def trail(x,y,a,l,wd,b,g,bend=0.):      # a: direction in degrees (0 = right, + = down), g: sag, painted as short pieces that fade in and out
        N=max(10,int(l/6)); t=np.linspace(0,1,N); a=np.deg2rad(a); px=x+l*t*np.cos(a); py=y+l*t*np.sin(a)+g*t*t+bend*np.sin(t*np.pi); f=np.clip(t/.06,0,1)*(1-t)**.8
        for k in range(N-1): d.line([((px[k]-X0)*K,(py[k]-Y0)*K),((px[k+1]-X0)*K,(py[k+1]-Y0)*K)],fill=float(b*f[k]),width=max(1,round(wd*K*(.45+.55*f[k]))))
        return px[-1],py[-1]
    for _ in range(170):        # behind the sill, blown back to the right
        x=r.uniform(3235,3560); l=float(np.clip(r.lognormal(5.6,.75),50,1500)); a=r.normal(-1.2,2.6); e=trail(x,r.normal(1664-.035*(x-3235),6),a,l,r.choice([1.,1.4,2.,3.],p=[.45,.3,.18,.07]),r.uniform(.35,1.6),l*r.uniform(-.01,.05)); pts.append(e)
    for _ in range(26): x=r.uniform(3250,3420); trail(x,r.normal(1668,4),r.uniform(-4.5,1.6),r.uniform(700,1700),r.uniform(1.6,3.4),r.uniform(1.2,2.4),r.uniform(0,22))
    for _ in range(95):         # under the nose: forwards, short
        x=r.uniform(2690,2960); e=trail(x,1668+.09*(x-2690)+r.normal(0,6),180+r.normal(-1,7),float(np.clip(r.lognormal(4.7,.6),30,420)),r.choice([1.,1.5,2.4],p=[.5,.35,.15]),r.uniform(.4,1.8),r.uniform(0,16)); pts.append(e)
    for _ in range(34):         # from the point of impact, over the ground between the cars
        e=trail(r.normal(2585,16),r.normal(1470,30),r.uniform(60,215),float(np.clip(r.lognormal(4.5,.5),30,260)),r.choice([1.,1.5]),r.uniform(.4,1.3),r.uniform(5,40)); pts.append(e)
    c=np.asarray(im.resize((w,h),Image.BOX)).copy(); D=ImageDraw.Draw(im2:=Image.fromarray(np.zeros((h*K,w*K),np.float32)))
    for (x,y) in pts+[(r.normal(3900,420),r.normal(1640,34)) for _ in range(60)]+[(r.normal(2660,110),r.normal(1668,34)) for _ in range(16)]:
        if r.random()<.55: s=r.choice([.7,1.,1.5,2.1],p=[.45,.3,.18,.07])*K; X,Y=(x-X0+r.normal(0,5))*K,(y-Y0+r.normal(0,5))*K; D.ellipse([X-s,Y-s,X+s,Y+s],fill=float(r.uniform(.8,3.)))
    c+=np.asarray(im2.resize((w,h),Image.BOX))
    def P(q,s): return pm(q,(X0,Y0,X1,Y0+h),s)
    hide=P([(2600,1440),(2700,1614),(2760,1622),(2880,1668),(2965,1694),(3040,1772),(3130,1784),(3232,1738),(3262,1656),(3290,1648),(3700,1618),(3930,1602),(3930,1300),(2700,1300)],1.2); wheel=P([(3985,1400),(4260,1400),(4262,1600),(4215,1690),(4120,1722),(4040,1690),(3985,1600)],2.); c*=1-hide; c*=1-.45*wheel
    core=gf(c,.55); halo=gf(c,3.5); em=np.dstack([core*1.25+halo*.30,core*1.02+halo*.17,core*.62+halo*.05])      # white-yellow core, narrow orange edge, no broad glow
    yy,xx=np.mgrid[Y0:Y0+h,X0:X1].astype(np.float32); gd=np.clip((yy-1640)/26,0,1)*(1-hide)
    lit=(.95*np.exp(-((xx-2700)/210)**2-((yy-1690)/42)**2)+.75*np.exp(-((xx-3560)/420)**2-((yy-1688)/38)**2))*gd*(1-.8*wheel)
    side=hide*(.75*np.exp(-((xx-3560)/330)**2-((yy-(1610-.05*(xx-3560)))/20)**2)+.8*np.exp(-((xx-2790)/130)**2-((yy-1640)/34)**2)+.35*np.exp(-((xx-3240)/26)**2-((yy-1650)/60)**2))      # reflection on the sill, the underside of the nose, the tyre
    q=o[Y0:Y0+h,X0:X1]; warm=np.array([1.,.74,.40],np.float32); q=q*(1+((lit+side)[...,None]*warm*1.25)); q=1-np.exp(-(-np.log(1-np.clip(q,0,.985))+em)); o[Y0:Y0+h,X0:X1]=q
    Image.fromarray((o*255+.5).clip(0,255).astype(np.uint8)).save(out,compress_level=1)
{"marks":marks,"arch":arch,"sparks":lambda i,out,s="3": sparks(i,out,int(s))}[sys.argv[1]](*sys.argv[2:])
