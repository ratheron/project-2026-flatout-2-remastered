"""Puts the three rendered wheels into the scene (CPU): place.py <scene 5120x2160> <out> <folder of the wheel renders> [T2_sv]
The large-area light of the old wheel stays partly; what lay in front of a wheel stays in front; what is left of the old wheel is filled from around it."""
import sys, numpy as np; from pathlib import Path; from PIL import Image, ImageDraw, ImageFilter
Image.MAX_IMAGE_PIXELS=None; L=np.array([.299,.587,.114]); S=np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(np.float64)/255; D=Path(sys.argv[3])
def gf(a,s):
    if a.ndim==3: return np.dstack([gf(a[...,i],s) for i in range(a.shape[2])])
    r=int(3*s+.5); k=np.exp(-np.arange(-r,r+1)**2/(2*s*s)); k/=k.sum(); a=np.apply_along_axis(lambda v: np.convolve(np.pad(v,r,mode="reflect"),k,"valid"),0,a); return np.apply_along_axis(lambda v: np.convolve(np.pad(v,r,mode="reflect"),k,"valid"),1,a)
def poly(P,o,s=.8,n=320): m=Image.new("L",(n*4,n*4),0); ImageDraw.Draw(m).polygon([((x-o[0])*4,(y-o[1])*4) for x,y in P],fill=255); return gf(np.asarray(m.resize((n,n),Image.BOX)).astype(float)/255,s)
ell=lambda cx,cy,rx,ry,al=0.: [(cx+rx*np.cos(t)*np.cos(al)-ry*np.sin(t)*np.sin(al),cy+rx*np.cos(t)*np.sin(al)+ry*np.sin(t)*np.cos(al)) for t in np.linspace(0,2*np.pi,90)]
# box corner; what the old wheel covered; what stays in front; share of the old light; gain, warm
W={"A":((2280,870),[],[],.55,1.12),
"B":((2380,1210),[[(2443,1290),(2500,1280),(2570,1294),(2608,1340),(2614,1400),(2598,1450),(2556,1488),(2480,1493),(2440,1484),(2476,1430),(2458,1392),(2446,1380)]],[[(2380,1210),(2436,1210),(2443,1290),(2452,1312),(2446,1345),(2444,1384),(2458,1392),(2470,1416),(2479,1436),(2462,1456),(2440,1484),(2380,1530)]],.45,1.0),
"C":((3060,1350),[],[[(3060,1670),(3060,1604),(3165,1608),(3185,1613),(3200,1610),(3215,1614),(3240,1611),(3262,1613),(3280,1606),(3300,1609),(3380,1600),(3380,1670)]],.50,1.12)}
for n,(o,old,front,keep,gain) in W.items():
    f=D/f"w{n}.png"
    if not f.exists(): continue
    r=np.asarray(Image.open(f).convert("RGBA")).astype(np.float64)/255; r=np.dstack([r[...,:3]*r[...,3:],r[...,3]]); q=r.shape[0]//320; r=np.dstack([np.asarray(Image.fromarray(r[...,i].astype(np.float32)).resize((320,320),Image.LANCZOS)) for i in range(4)]); al=np.clip(r[...,3],0,1); c=np.clip(r[...,:3]/np.maximum(al,.02)[...,None],0,1); x,y=o; g=S[y:y+320,x:x+320].copy()
    fr=np.clip(sum(poly(P,o) for P in front),0,1) if front else np.zeros((320,320)); om=np.clip(sum(poly(P,o,2.) for P in old),0,1)*(1-fr) if old else np.zeros((320,320))
    # fill the old wheel from outside: repeated blur of the surroundings only (pull, coarse to fine)
    free=np.clip(1-om*1.02,0,1)*(1 if n!="B" else 1); bg=np.zeros_like(g); w=np.zeros((320,320))
    for s in (3,7,16,36): a=gf(g*free[...,None],s); b=gf(free,s); t=np.clip(b*6,0,1)*(1-w); bg+=t[...,None]*a/np.maximum(b,1e-4)[...,None]; w+=t
    bg/=np.maximum(w,1e-3)[...,None]; u=g*(1-om[...,None])+bg*om[...,None]
    # light: middle sizes of the old wheel, shared
    m=al*(1-fr); yo=gf((g@L)*m,16)/np.maximum(gf(m,16),.05); yn=gf((c@L)*m,16)/np.maximum(gf(m,16),.05); k=np.clip(yo/np.maximum(yn,.02),.35,2.2)**keep; ye=(c@L)[...,None]; sa=np.clip((np.abs(c-ye).max(2)-.02)/.05,0,1)[...,None]; c=ye+(c-ye)*(1-.35*sa); yy,xx=np.mgrid[0:320,0:320]; st=lambda v,a,b: (lambda t:t*t*(3-2*t))(np.clip((v-a)/(b-a),0,1)); sh={"A":1-.50*(1-st(xx+y*0+.35*(320-yy)*0,24,92)),"B":1-.35*st(yy,190,270),"C":(1-.45*(1-st(xx,52,110)))*(1-.40*(1-st(yy+.25*(xx-180),44,84)))}[n]; k=k*sh; c=c*k[...,None]*gain*np.array([1.05,.995,.94]); c=np.clip(c+.25*c*(1-c)*(2*c-.7)*2,0,1)      # warm like the scene, a little more contrast (hard sun)
    S[y:y+320,x:x+320]=u*(1-m[...,None])+c*m[...,None]; print(n,"light old/new %.2f %.2f"%((g@L*m).sum()/m.sum(),(c@L*m).sum()/m.sum()))
Image.fromarray((np.clip(S,0,1)*255+.5).astype(np.uint8)).save(sys.argv[2],compress_level=1)
