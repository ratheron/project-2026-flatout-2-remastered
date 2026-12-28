"""Short dense lawn for the three grass grounds whose blades had become long or had turned into pebbles. Draws every blade (seamless, all directions), gives the drawing
 the light, dark and contrast patches of the original, small levels like the original with less single-texel grain.   lawn.py <variant> key=value ...   -> plants/<variant>/data/..."""
import sys,struct,math,numpy as np,torch; from pathlib import Path; from scipy.ndimage import gaussian_filter as gf0, zoom, median_filter as mf, minimum_filter as minf, maximum_filter as maxf; from mips import levels; from tuft import enc; from PIL import Image
H=Path.home()/'fo2work/world26'; O=H/'orig'; T=H/'fdet/ground'; D=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
gf=lambda a,s: gf0(a,(s,s)+(0,)*(a.ndim-2),mode='wrap'); Y=np.array([.299,.587,.114],np.float32)
def up(a,f): return zoom(a,(f,f)+(1,)*(a.ndim-2),order=1,mode='grid-wrap',grid_mode=True)
def blades(n,tex,seed,dens,lo,hi,wid,root=None,light=None,lift=.35):
    """n x n picture (tex pixels per texel of the original); returns tone 0..1+, height, covered. Drawn twice as large. lo..hi: length in texels, wid: width in texels, root: where blades may stand"""
    S=2*n; k=2*tex; g=torch.Generator(D).manual_seed(seed); R=lambda *s: torch.rand(*s,generator=g,device=D); area=(lo+hi)/2*wid*.75; N=int(dens*(n/tex)**2/area); key=torch.zeros(S*S,dtype=torch.int64,device=D)
    rt=None if root is None else torch.from_numpy(root.astype(np.float32)).to(D); L=int(hi*k*1.15)+2; W=int(math.ceil(wid*k))+1; u=torch.linspace(0,1,L,device=D)[None,:,None]; v=torch.linspace(-1,1,W,device=D)[None,None,:]
    for b in range(0,N,20000):
        m=min(20000,N-b); x,y=R(m)*S,R(m)*S
        if rt is not None: j=(y*rt.shape[0]/S).long().clamp(0,rt.shape[0]-1); i=(x*rt.shape[1]/S).long().clamp(0,rt.shape[1]-1); w=R(m)<rt[j,i]; x,y=x[w],y[w]; m=len(x)
        if not m: continue
        th=R(m)*2*math.pi; ln=(lo+(hi-lo)*R(m)**1.3)*k; cu=(R(m)-.5)*1.3; wd=wid*k/2*(.7+.6*R(m)); z0=R(m)*.45; z1=z0+.25+.3*R(m); tone=.72+.42*R(m); fold=(R(m)-.5)*.34
        if light is not None: xm=x+ln/2*torch.cos(th); ym=y+ln/2*torch.sin(th); li=light[(ym/k).long()%light.shape[0],(xm/k).long()%light.shape[1]]; tone=tone*li; z0=z0+lift*(li-1); z1=z1+lift*(li-1)
        a=th[:,None,None]+cu[:,None,None]*(u-.5); t=u*ln[:,None,None]; px=x[:,None,None]+t*torch.cos(a); py=y[:,None,None]+t*torch.sin(a); prof=(1-u)**.55*(.35+.65*(u*6).clamp(0,1)); q=v*wd[:,None,None]*prof
        X=(px-q*torch.sin(a)).floor().long()%S; Yy=(py+q*torch.cos(a)).floor().long()%S; z=(z0[:,None,None]+(z1-z0)[:,None,None]*u).expand(m,L,W); c=(tone[:,None,None]*(.5+.62*u**.8)*(1+fold[:,None,None]*torch.sign(v))*(1-.16*(v.abs()<.2))).expand(m,L,W)
        key.scatter_reduce_(0,(Yy*S+X).reshape(-1),(((z+2)*1e6).long()*4096+(c*2000).long().clamp(1,4095)).reshape(-1),'amax')
    key=key.reshape(S,S); z=(key//4096).float()/1e6-2; z[key==0]=0; c=(key%4096).float()/2000; hit=(key>0).float(); f=lambda a: torch.nn.functional.avg_pool2d(a[None,None],2)[0,0].cpu().numpy(); z,cz,h=f(z),f(c*hit),f(hit); return cz,z,h
def lawn(n,tex,seed,p,root=None,light=None):
    c,z,h=blades(n,tex,seed,p['dens'],p['lo'],p['hi'],p['wid'],root,light,p['lift']); far=gf(z,.55*tex); ao=np.exp(-p['ao']*np.clip(far-z,0,1)); sh=np.roll(z,(int(.22*tex),int(.16*tex)),(0,1)); ao*=np.exp(-p['sh']*np.clip(sh-z-.04,0,1)); return (c+(1-h)*.16)*ao,h
def loc(y,s,r): d=y-gf(y,s); return np.sqrt(gf(d*d,r)+1e-3)
def carry(X,Ot,s,p,cont):
    """X: drawing (one channel), Ot: original top level rgb: its light at size s (texels), its patches of strong and weak contrast"""
    f=X.shape[0]//Ot.shape[0]; b=gf(X,s*f)+1e-3; r=X/b; co=up(cont,f); r=np.maximum(r,.02)**(p['hi']*co); r/=gf(r,s*f*1.5)+1e-3; I=up(gf(Ot,s),f)*r[...,None]; return I
P0=dict(dens=6.,lo=2.6,hi=6.5,wid=.85,ao=2.6,sh=1.8,s1=3.,s2=2.,lift=.4,gain=1.,ls=.7,low=.6,seed=5); 
def one(t,name,variant,o):
    p=dict(P0,**o); p['hi']=p.pop('h',.9); LEN=p.pop('len',6.5); rel=Path(f'data/tracks/{t}/textures/{name}.dds'); raw=(O/rel).read_bytes(); td=(T/rel).read_bytes(); _,A=levels(O/rel); _,B=levels(T/rel); n=A[0].shape[0]; o0=A[0][...,:3]; y=o0@Y
    side=name=='sdm_side_grass'; q=dict(p,hi=LEN); mask=None
    if side:                                            # grass left of the rim; at the rim only where the original is dark and rough (tufts)
        l=gf(y,3.); x=np.arange(n)[None,:].repeat(n,0); edge=338+0*x; w=np.clip((edge-x)/10+.5,0,1); tuft_=np.clip((174-gf(y,1.8))/9,0,1)*(x>300)*(x<402); tuft_=gf(maxf(tuft_,5,mode='wrap'),1.); mask=np.maximum(w,tuft_); mask=np.clip(gf(mask,.8),0,1)
    oc=o0; bgs=None
    if side:                                            # light for the blades only from the grass, not from the sand beside it; cracks that the original does not have are closed up to its own darkness
        mk=np.clip(mask*1.0,0,1)*(gf(y,1.2)<186)+1e-3; oc=np.stack([np.where(mk>.6,o0[...,c],gf(o0[...,c]*mk,4.)/gf(mk,4.)) for c in range(3)],-1); dark=gf(minf(gf(y,.4),5,mode='wrap'),1.); dark=np.where(np.arange(n)[None,:]<430,dark,0)
        bgs=[np.dstack([np.maximum(B[k][...,:3],up(dark,B[k].shape[0]//n)[...,None]*(.86+.14*B[k][...,:3]/255)),B[k][...,3]]) for k in range(2)]
    lt=np.clip((gf(y,p['ls'])+8)/(gf(y,6.)+8),.35,1.8)**p['gain']; X4,h=lawn(4*n,4,p['seed'],q,mask,torch.from_numpy(lt.astype(np.float32)).to(D)); med=np.median(loc(y,1.2,5.)); cont=np.clip(loc(y,1.2,5.)/med,.45,1.7)**.8
    d2=lambda a: a.reshape(a.shape[0]//2,2,a.shape[1]//2,2,*a.shape[2:]).mean((1,3)); out=[]; H2=h
    for k,(X,s) in enumerate(((X4,p['s1']),(d2(X4),p['s2']))):
        g=1. if k==0 else p.get('h2',1.25); I=carry(X,oc,s,dict(p,hi=p['hi']*g),cont); f=X.shape[0]//n; Hm=h if k==0 else d2(h)
        a0=A[0][...,3]; r=X/(gf(X,s*f)+1e-3); al=np.clip(up(gf(a0,.7),f)*np.clip(r,.2,2.2),0,255)
        if side: bg=bgs[k]; m=np.clip(Hm*1.25,0,1)*np.maximum(up(np.clip(gf(mask,1.),0,1),f)**.35,0); m=np.maximum(m,np.clip(up(mask,f)*3-2,0,1)); m[:,-8*f//1:]=0; I=I*m[...,None]+bg[...,:3]*(1-m[...,None]); al=al*m+bg[...,3]*(1-m)
        for _ in range(3):
            tgt=o0.mean((0,1)) if not side else (o0*np.clip(mask,0,1)[...,None]).sum((0,1))/mask.sum(); M=np.ones(I.shape[:2]) if not side else up(mask,f); cur=(I.clip(0,255)*M[...,None]).sum((0,1))/M.sum(); I=I*(1+(tgt/cur-1)*M[...,None])
        out.append(np.dstack([I.clip(0,255),al]).astype(np.float32))
    parts=[enc(I) for I in out]; off=128; at=[]
    for I in B: z=max(1,(I.shape[0]+3)//4)*max(1,(I.shape[1]+3)//4)*16; at.append((off,z)); off+=z
    qo=128
    for k,J in enumerate(A):
        z=max(1,(J.shape[0]+3)//4)*max(1,(J.shape[1]+3)//4)*16; own=raw[qo:qo+z]; qo+=z; x=p['low']*(1,.7)[k] if k<2 else 0.; C=J.copy()
        if x: C[...,:3]=J[...,:3]*(1-x)+np.stack([mf(J[...,c],3,mode='wrap') for c in range(3)],-1)*x
        if side:                                        # right of the rim today's own small levels
            fb=n//J.shape[0]; m=mask.reshape(J.shape[0],fb,J.shape[1],fb).mean((1,3)) if J.shape[0]>1 else np.full(J.shape[:2],mask.mean()); C=C*m[...,None]+B[k+2][...,:]*(1-m[...,None]); parts.append(enc(C.astype(np.float32)))
        else: parts.append(enc(C.astype(np.float32)) if x else own)
    b=td[:128]+b''.join(parts); assert len(b)==len(td),(len(b),len(td)); d=H/'fdet/plants'/variant/rel; d.parent.mkdir(parents=True,exist_ok=True); d.write_bytes(b); print(t,name,variant,'mean',out[0][...,1].mean().round(1),'orig',y.mean().round(1),'covered',round(float(h.mean()),3))
if __name__=='__main__':
    v=sys.argv[1]; o={k:float(x) for k,x in (a.split('=') for a in sys.argv[2:] if '=' in a)}; o={k:(int(x) if k=='seed' else x) for k,x in o.items()}; only=[a for a in sys.argv[2:] if '=' not in a]
    for t,n in (('stunt','sdm_terrain_grass'),('arena','sdm_terrain_grass'),('nascar','sdm_side_grass')):
        if not only or t in only: one(t,n,v,o)
