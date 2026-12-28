"""More triangles for the body (own model of a character, used with the plugin): the fitted body is divided, rounded, and gets the
folds, seams, pockets and muscles of the pictures as real relief. The relief comes from the surface normals of the pictures
(lab_maps.py: cache/maps/<name>_body_<view>_normal.npy), read with the same mapping as the colours, so both agree."""
from surface import *
from skin import fblur,read
from simplify import simplify
CACHE=Path(__file__).resolve().parent/'cache'

def heights(cfg,o,view,large=34.,most=(-8.,6.)):
    """height map in mm: slopes without the shape of the body itself (blurred with `large` mm), integrated"""
    f=CACHE/'maps'/f'{cfg.name}_body_{view}_normal.npy'
    if not f.exists(): return None
    n=np.load(f).astype(np.float64); m=o.reg.body[view].mask; m=np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MinFilter(5)))>0; s=o.s[view]; nz=np.maximum(n[...,2],.25); gx=np.where(m,-n[...,0]/nz,0).clip(-1.6,1.6); gy=np.where(m,n[...,1]/nz,0).clip(-1.6,1.6)      # per pixel to the right and down
    k=large*s; w=np.maximum(fblur(m.astype(float),k),1e-3); gx=np.where(m,gx-fblur(gx,k)/w,0); gy=np.where(m,gy-fblur(gy,k)/w,0); h_,w_=m.shape; H,W=h_+200,w_+200
    fx=2*np.pi*np.fft.rfftfreq(W)[None]; fy=2*np.pi*np.fft.fftfreq(H)[:,None]; lam=1/(large*1.1*s); X=np.fft.rfft2(gx,(H,W)); Y=np.fft.rfft2(gy,(H,W)); z=np.fft.irfft2((-1j*np.sin(fx)*X-1j*np.sin(fy)*Y)/(2*(1-np.cos(fx))+2*(1-np.cos(fy))+lam**2),(H,W))[:h_,:w_]/s
    z=np.where(m,z,0); z-=fblur(z,k*1.5)/np.maximum(fblur(m.astype(float),k*1.5),1e-3)*m; lo,hi=most; z=np.where(z<0,lo*np.tanh(z/lo),hi*np.tanh(z/hi)); print(f'relief {view}: {np.percentile(z[m],[2,98]).round(1)} mm'); return fblur(z,.8)

def under(cfg,view,z):
    """no relief of the collar on the cloth below it"""
    if z is None or not hasattr(cfg,'collar3d'): return z
    import collar; m=collar.zones(cfg,None)[view]
    if getattr(cfg,'calm_rim',False): return z*(1-fblur(np.asarray(Image.fromarray((m*255).astype('uint8')).filter(ImageFilter.MaxFilter(41))).astype(np.float32)/255,9))      # fades out slowly, no step
    return z*(1-fblur(m,4))

class Field:
    """reads like a picture, gives the height (three times)"""
    def __init__(self,z,bend=None): self.z=np.zeros((8,8)) if z is None else z; self.bend=bend
    def __call__(self,x,y): x=np.asarray(x)+np.interp(y,*np.array(self.bend,float).T) if self.bend else x; return np.repeat(read(self.z[...,None].astype(np.float32),x,y).reshape(-1,1),3,1)

def divide(P,N,A,T,flat):
    """every triangle into four; new points on the round surface (Phong tessellation), `flat` points stay on straight edges"""
    e=np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,inv=np.unique(e,axis=0,return_inverse=True); inv=inv.reshape(-1,3)+len(P); a,b=u.T; m=(P[a]+P[b])/2; q=lambda i: m-((m-P[i])*N[i]).sum(1,keepdims=True)*N[i]; d=((q(a)+q(b))/2-m)*.75; L=np.linalg.norm(P[a]-P[b],axis=1,keepdims=True); l=np.linalg.norm(d,axis=1,keepdims=True); d*=np.minimum(1,.14*L/np.maximum(l,1e-9)); d[flat[a]&flat[b]]=0
    x,y,z=inv.T; i,j,k=T.T; return np.r_[P,m+d],np.r_[N,unit(N[a]+N[b])],np.r_[A,(A[a]+A[b])/2],np.concatenate([np.stack(q_,1) for q_ in((i,x,z),(x,j,y),(z,y,k),(x,y,z))]),np.r_[flat,flat[a]&flat[b]]

def refine(cfg,reg,o,b,parts,hands,shaders,budget,rounds=2):
    """parts: list of (name, points, triangles, uv, weights, normals, attributes); returns the same with relief. shaders: name -> height reader"""
    key=lambda p: [tuple(v) for v in np.round(p,3)+0.]
    na=parts[0][6].shape[1]; H=set(key(hands)); names=[p[0] for p in parts]; i=0; P=[];N=[];A=[];T=[];kind=[]
    for k,(n,p,t,uv,w,nn,at) in enumerate(parts): P.append(p); N.append(nn); A.append(np.column_stack([uv,w,at])); T.append(t+i); kind.append(np.full(len(t),k)); i+=len(p)
    P,N,A,T,kind=(np.concatenate(v) for v in(P,N,A,T,kind)); flat=np.array([v in H for v in key(P)])
    for _ in range(rounds): P,N,A,T,flat=divide(P,N,A,T,flat); kind=np.tile(kind,4)
    own=np.zeros(len(P),int); own[T]=kind[:,None]; h=np.zeros(len(P)); nw=A.shape[1]-2-na
    for k,n in enumerate(names): s=own==k; h[s]=shaders[n](P[s],N[s],A[s,2+nw:])[:,0]
    x,y,z=np.abs(N).T; w=np.maximum(smooth(z,.18,.55),smooth(x,.75,.95)*(own==0))*smooth(cfg.world['wrist']-np.abs(P[:,0]),2,45); C0=cfg.collar[0]; w*=np.where(np.abs(P[:,0])<130,1-.75*smooth(P[:,1],C0-25,C0+5),1.)*smooth(P[:,1],cfg.world['sole']+4,cfg.world['sole']+25); 
    # the neck comes out of the top along a clean line: no relief there
    L=cfg.landmarks; f,k=reg.world(np.array([L['neckFront'],L['neckBack']],float)); hw=abs(L['neckSide'][0]*np.asarray(cfg.scale)[0]); r=np.hypot(P[:,0]/hw,(P[:,2]-(f[2]+k[2])/2)/max((f[2]-k[2])/2,1)); w*=np.where(P[:,1]>f[1]-60,smooth(r,1.15,1.7),1.); 
    if getattr(cfg,'calm_rim',False) and 'yoke' in b:      # none where the smooth piece around the neck begins: otherwise zip and seams jump there
        Y_=b['yoke'][0][:-1,-1]; nz=cfg.world.get('neckz',0.); aa=np.arctan2(Y_[:,0],Y_[:,2]-nz); i_=np.argsort(aa); ap=np.arctan2(P[:,0],P[:,2]-nz); at=lambda v: np.interp(ap,aa[i_],v[i_],period=2*np.pi); w*=np.where(P[:,1]>cfg.collar[0]-110,smooth(np.maximum(np.hypot(P[:,0],P[:,2]-nz)-at(np.hypot(Y_[:,0],Y_[:,2]-nz)),at(Y_[:,1])-P[:,1]),2,26),1.)
    h*=w*getattr(cfg,'relief',1.)
    # points at the same place (seams) move together
    _,k=np.unique(P.round(3),axis=0,return_inverse=True); k=k.ravel(); c=np.bincount(k); h=(np.bincount(k,h)/c)[k]; Q=P+N*h[:,None]; NN=normals(Q,T); f=smooth(cfg.world['wrist']-np.abs(P[:,0]),0,20); NN=unit(mix(N,NN,f)); full=len(T)
    if budget and full>budget:
        t=simplify(Q,A[:,:2],A[:,2:2+nw],T,budget,.35+np.minimum(np.abs(h),4)/4+.8*(own==0)*(P[:,1]>cfg.world['hem']),.12)
        tag=own[t[:,0]]; T,kind=t,tag
    print('body:',i,'points divided to',len(P),'relief',np.percentile(h,[1,99]).round(1),'mm,',full,'->',len(T),'triangles'); out=[]
    for k,n in enumerate(names): t=T[kind==k]; use,inv=np.unique(t,return_inverse=True); out.append((n,Q[use],inv.reshape(-1,3),A[use,:2],A[use,2:2+nw],NN[use],N[use],A[use,2+nw:]))
    return out
from PIL import Image,ImageFilter
