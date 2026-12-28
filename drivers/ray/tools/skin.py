"""Skin of the head: every picture is laid onto the face chart of the atlas, freed from the hair, and the pictures are blended
in frequency bands (tones over a wide zone, details over a narrow one). The 3/4 picture is registered with the face points of
all pictures. At the hairline the picture itself stays under the edge of the hair, so the edge of the hair layer is not seen."""
from PIL import Image,ImageFilter
import json
from surface import *
from project import fragments,inpaint
CACHE=Path(__file__).resolve().parent/'cache'

def matte(n,v):
    """fine hair matte 0..1 (tools/lab_maps.py), else the coarse mask"""
    f=CACHE/f'maps/{n}_{v}_matte.png'
    if not f.exists(): f=CACHE/f'masks/{n}_{v}_hair.png'
    return np.asarray(Image.open(f).convert('L')).astype(np.float32)/255

def classes(n,v): return np.array(Image.open(CACHE/f'masks/{n}_{v}_class.png'))

def painted(c,v):
    """rows of a picture where the hair at its edge lies on the skin and is painted on it (0..1 per row)"""
    k=getattr(c,'shell',{}).get('paint',0); r=np.arange(1254.)
    if not k: return r*0
    import temple; tm=temple.opts(c) if v=='front' else None
    if tm: return 1-smooth(r,*tm['rows'])
    eye=c.landmarks['outerEye'][1]; return 1-smooth(r,eye-60,eye-15) if v in('front','34') else np.ones(1254)

def inner(c,v):
    """hair matte for the hair layer: where the edge is painted on the skin the layer begins further in"""
    m=matte(c.name,v); k=getattr(c,'shell',{}).get('paint',0)
    if not k: return m
    cl=classes(c.name,v); s=((cl==2)|(cl==3))&(m<.35); s=shrink(s.astype(np.float32),5); near=soft(grow(s,2*int(k)+5),3); return m*(1-near*painted(c,v)[:,None])

def soft_line(e):
    """rows with gaps and jumps -> smooth line; 0 = nothing there"""
    k=e>0; return e if k.sum()<10 else np.convolve(np.pad(np.array([np.median(e[max(i-9,0):i+10][k[max(i-9,0):i+10]]) if k[max(i-9,0):i+10].any() else 0 for i in range(len(e))]),6,mode='edge'),np.ones(13)/13,'valid')*(np.convolve(k,np.ones(13),'same')>6)

def grow(m,k): return np.array(Image.fromarray((np.clip(m,0,1)*255).astype('uint8')).filter(ImageFilter.MaxFilter(k))).astype(np.float32)/255
def shrink(m,k): return np.array(Image.fromarray((np.clip(m,0,1)*255).astype('uint8')).filter(ImageFilter.MinFilter(k))).astype(np.float32)/255
def soft(m,s): return np.array(Image.fromarray((np.clip(m,0,1)*255).astype('uint8')).filter(ImageFilter.GaussianBlur(s))).astype(np.float32)/255

def fblur(a,s):
    """gaussian blur of a float image: three box blurs with running sums"""
    r=max(int(round(np.sqrt(s*s+.25)-.5)),1); a=a.astype(np.float64)
    for ax in(0,1):
        for _ in range(3): b=np.moveaxis(a,ax,0); b=np.pad(b,((r+1,r),)+((0,0),)*(b.ndim-1),mode='edge'); b=np.cumsum(b,0); a=np.moveaxis((b[2*r+1:]-b[:-2*r-1])/(2*r+1),0,ax)
    return a.astype(np.float32)

def profile(reg,d,t):
    """the middle line of the face lies in every row on the outline of the side picture (the landmarks alone left kinks and up to 3 mm between them). Only the depth changes"""
    c=reg.c; L=c.landmarks; X=c.profile; Y=np.arange(L['forehead'][1]+20,L['chin'][1]+30,4.); r=curve(Y,c.nose_rows); e=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2); a,b=d[e[:,0]],d[e[:,1]]; have=np.full(len(Y),np.nan); hm=matte(c.name,'left')
    for i,y in enumerate(Y):
        k=((a[:,1]-y)*(b[:,1]-y)<=0)&(np.abs(a[:,0])<130)&(np.abs(a[:,1]-b[:,1])>1e-6)&(a[:,2]>600); f=(y-a[k,1])/(b[k,1]-a[k,1]); have[i]=(a[k,2]+f*(b[k,2]-a[k,2])).max() if k.any() else np.nan
    want=np.interp(r,np.arange(len(X)),X)-1; bare=read(hm,want-12,r)<.05; D=np.where(bare&np.isfinite(have),want-have,np.nan); ok=np.isfinite(D); lip=L['lipSeam'][1]; D=np.where(ok,D.clip(-14,14),0)*np.where(np.abs(Y-lip)<9,.5,1); q=np.pad(D,2,mode='edge'); D=(q[:-4]+2*q[1:-3]+3*q[2:-2]+2*q[3:-1]+q[4:])/9
    D=D*(1-smooth(Y,L['chin'][1]+4,L['chin'][1]+26)); g=lambda k: L[k][1]; w=np.interp(d[:,1],[g('foreheadMid'),g('glabella'),g('radix'),g('tip'),g('subnasal'),g('cupid'),g('chin')],[125,75,24,24,34,55,60])
    out=d.copy(); out[:,2]+=np.interp(d[:,1],Y,D,left=0,right=0)*np.exp(-(d[:,0]/w)**2)*smooth(d[:,2],600,760); ax_=np.abs(d[:,0]); out[:,2]+=7*np.exp(-((d[:,1]-lip)/6)**2)*(d[:,2]>800)*smooth(ax_,8,28)*(1-smooth(ax_,85,130)); print('profile: rows',Y[::6].round(),'moved by',D[::6].round(1),'pixels of the side picture'); return out

def neck_wide(reg,d,t):
    """skin behind the jaw, below the ear: as wide as the neck in head_front (jaw.picture), else there is a notch between jaw and neck. neck_wide=((rows), (depth in mm, faded in))"""
    import jaw
    c=reg.c; (y0,y1),deep=c.neck_wide; _,_,rows,w=jaw.picture(reg); e=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2); a,b=d[e[:,0]],d[e[:,1]]; Y=np.arange(y0-10,d[:,1].max(),6.); X=np.full(len(Y),np.nan); back=(a[:,2]<640)&(b[:,2]<640)
    for i,y in enumerate(Y): k=back&((a[:,1]-y)*(b[:,1]-y)<0); X[i]=(np.abs(a[k,0])+(np.abs(b[k,0])-np.abs(a[k,0]))*(y-a[k,1])/(b[k,1]-a[k,1])).max() if k.any() else np.nan
    ok=np.isfinite(X); F=np.interp(d[:,1],Y[ok],(np.interp(Y,rows,w)/X)[ok]).clip(.92,1.2); q=d.copy(); q[:,0]*=1+(F-1)*smooth(d[:,1],y0,y1)*(1-smooth(d[:,2],606,680))*smooth(reg.world(d)[:,2],*deep); print('below the ears: half width was',np.round(X[ok][::3]),'px, in the picture',np.round(np.interp(Y,rows,w)[ok][::3])); return q

def neck_root(reg,d):
    """neck_in=((degrees from the front),(mm),(rows)): where the head meets the neck, further in between side and nape, else it stands out over the neck in the 3/4 view"""
    c=reg.c; A,V,(y0,y1)=c.neck_in; p=reg.world(d); nz=c.world.get('neckz',0.); r=np.hypot(p[:,0],p[:,2]-nz)+1e-6; m=np.interp(np.degrees(np.arctan2(np.abs(p[:,0]),p[:,2]-nz)),A,V)*smooth(d[:,1],y0,y1)*(1-smooth(d[:,2],606,680)); s=np.asarray(c.scale); q=d.copy(); q[:,0]-=p[:,0]/r*m/s[0]; q[:,2]-=(p[:,2]-nz)/r*m/s[2]; return q

def neck_side(reg,q):
    """mm by which the side of the neck behind its widest place lies further forward, so that it turns towards the nape earlier: that is the outline behind the jaw in the 3/4 views. The width from the front and the nape from the side stay.
    neck_side=((degrees from the front around the middle of the neck),(share),(rows of the portrait),(mm))"""
    A,V,R,M=reg.c.neck_side; s=q.shape; q=q.reshape(-1,3); p=reg.world(q); a=np.degrees(np.arctan2(np.abs(p[:,0]),p[:,2]-reg.c.world.get('neckz',0.))); return (np.interp(a,A,V)*np.interp(q[:,1],R,M)).reshape(s[:-1])

def read(a,x,y):
    h,w=a.shape[:2]; x=np.clip(x,0,w-1.01); y=np.clip(y,0,h-1.01); i,j=x.astype(int),y.astype(int); u,v=x-i,y-j
    if a.ndim==3: u,v=u[...,None],v[...,None]
    return ((a[j,i]*(1-u)+a[j,i+1]*u)*(1-v)+(a[j+1,i]*(1-u)+a[j+1,i+1]*u)*v)

class Spline:
    """smooth 3-D field through scattered values"""
    def __init__(self,p,v,smoothing): 
        self.p=p; n=len(p); K=self.k(p); A=np.column_stack([p,np.ones(n)]); M=np.block([[K+np.eye(n)*smoothing,A],[A.T,np.zeros((4,4))]]); self.w=np.linalg.solve(M,np.vstack([v,np.zeros((4,v.shape[1]))]))
    def k(self,q): return -np.linalg.norm(q[:,None]-self.p,axis=-1)
    def __call__(self,q):
        out=np.empty((len(q),self.w.shape[1]))
        for i in range(0,len(q),40000): s=q[i:i+40000]; out[i:i+40000]=np.column_stack([self.k(s),s,np.ones(len(s))])@self.w
        return out

def centred(c,F,relief):
    """points of head_front -> x from the middle of the model and depth. The face does not stand in the middle of that picture when the head is turned a little (front_axis); the paint knows that (front_x), so the points have to follow it too"""
    from portrait import front_x
    x=F[:,0]-c.skull_axis; y=F[:,1]; z=relief((x+400)/2,y/2)
    for _ in range(6): x=F[:,0]-(front_x(c,x,y,np.minimum(z,1100))-x); z=relief((x+400)/2,y/2)
    return x,z

def oblique(reg,relief):
    """model point (near side: x<=0) -> pixel of head_34: affine camera through all face points seen in both pictures, the rest as a smooth field"""
    c=reg.c; L=json.load(open(CACHE/'lm.json')); F,Q=(np.array(L[f'{c.name}_{v}'])[:468,:2] for v in('front','34')); y=F[:,1]; q=lambda m,p: read(m,p[:,0],p[:,1]); x,z=centred(c,F,relief)
    ok=(x<25)&(z>500)&(q(matte(c.name,'front'),F)<.15)&(q(matte(c.name,'34'),Q)<.15); A=np.column_stack([x,y,z,np.ones(len(x))])[ok]; B=Q[ok]; w=np.ones(len(A))
    for _ in range(30): M=np.linalg.lstsq(A*w[:,None],B*w[:,None],rcond=None)[0]; e=np.linalg.norm(A@M-B,axis=1); w=1/np.sqrt(np.maximum(e,3))
    good=e<4*np.median(e)+6; S=Spline(A[good,:3],(B-A@M)[good],250.); r=np.linalg.norm(A[good]@M+S(A[good,:3])-B[good],axis=1); print(f'3/4 picture: {good.sum()} points, camera {np.median(e):.1f} px, after the field {np.median(r):.1f} px, angle {np.degrees(np.arctan2(M[2,0],M[0,0])):.0f}'); lim=float(np.abs((B-A@M)[good]).max())
    def f(x,y,z):
        p=np.column_stack([-np.abs(x),y,z])
        if len(p)>200000:   # the field is smooth: from a coarse grid of the three axes
            lo,hi=p.min(0),p.max(0); K=22; G=np.stack(np.meshgrid(*[np.linspace(lo[i],hi[i],K) for i in range(3)],indexing='ij'),-1).reshape(-1,3); V=S(G).reshape(K,K,K,2); q=(p-lo)/np.maximum(hi-lo,1e-6)*(K-1.001); i=q.astype(int); f=q-i; R=0
            for a in(0,1):
                for b in(0,1):
                    for c_ in(0,1): R=R+V[i[:,0]+a,i[:,1]+b,i[:,2]+c_]*((f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if c_ else 1-f[:,2]))[:,None]
        else: R=S(p)
        return np.column_stack([p,np.ones(len(p))])@M+R.clip(-lim,lim)
    f.M=M; return f

class LowView:
    """the picture from 40 degrees below (head_low.png): registered with the face points, gives the skin under the jaw and of the neck"""
    def __init__(self,reg,relief):
        c=self.c=reg.c; n=c.name; J=json.load(open(CACHE/'lm.json')); F,Q=(np.array(J[f'{n}_{v}'])[:468,:2] for v in('front','low')); P=np.array(Image.open(c.root/'head_low.png').convert('RGB')).astype(np.float32); y=F[:,1]; x,z=centred(c,F,relief); q=lambda m,p: read(m,p[:,0],p[:,1])
        ok=(z>520)&(q(matte(n,'front'),F)<.15)&(q(matte(n,'low'),Q)<.15); A=np.column_stack([x,y,z,np.ones(len(x))]); w=ok*1.
        for _ in range(30): M=np.linalg.lstsq(A*w[:,None],Q*w[:,None],rcond=None)[0]; e=np.linalg.norm(A@M-Q,axis=1); w=ok/np.sqrt(np.maximum(e,3))
        good=ok&(e<4*np.median(e[ok])+6); self.M=M; self.S=Spline(A[good,:3],(Q-A@M)[good],250.); self.lim=float(np.percentile(np.abs((Q-A@M)[good]),97)); self.most=(y.max()+15,c.landmarks['jawCorner'][2]); self.k=1.
        cl=classes(n,'low'); skin=((cl==2)|(cl==3))&(matte(n,'low')<.06); skin=shrink(skin.astype(np.float32),15); self.seen=skin; bg=np.abs(P-P[0,0]).max(-1)<14
        a=np.median(q(fblur(np.asarray(reg.head['front'].data),6),F[good&(y>c.landmarks['tip'][1])]),0); b=np.median(q(fblur(P,6),Q[good&(y>c.landmarks['tip'][1])]),0); self.gain=a/b; self.full=inpaint(P*self.gain,(skin>.5).astype(np.float32)); self.low=fblur(self.full,14)
        # neck: as wide as in the picture
        chin=Q[152,1]; self.axis=float(np.median(Q[[1,152,10],0])); self.rows=[]
        for v in range(int(chin)+90,min(int(chin)+420,P.shape[0]-60),12):
            r=((cl[v]==2)|(cl[v]==3))&(matte(n,'low')[v]<.3); r=np.nonzero(r)[0]
            if len(r)>150: self.rows.append((v,(r.max()-r.min())/2,(bg[v,max(r.min()-14,0)]&bg[v,min(r.max()+14,P.shape[1]-1)])))
        print(f'low picture: {good.sum()} points, camera {np.median(e[good]):.1f} px, angle {np.degrees(np.arctan2(-M[2,1],M[1,1])):.0f}, tone {np.round(self.gain,2)}')
    def fit(self,D):
        """D: points of the neck"""
        self.k=1.; uv=self(D); K=[w/np.abs(uv[k,0]-self.axis).max() for v,w,free in self.rows if free and (k:=np.abs(uv[:,1]-v)<14).any()]
        if len(K)>3: self.k=float(np.clip(np.median(K),.8,1.2))
        print('neck in the low picture: wider by',round(self.k,2),'from',len(K),'rows')
    def __call__(self,D):
        q=np.column_stack([D[:,0],np.minimum(D[:,1],self.most[0]),np.maximum(D[:,2],self.most[1])]); r=np.column_stack([D,np.ones(len(D))])@self.M+(self.S(q) if len(q)<60000 else self.grid(q)).clip(-self.lim,self.lim); f=smooth(D[:,1],self.most[0]-40,self.most[0]+90); r[:,0]=self.axis+(r[:,0]-self.axis)*(1+(self.k-1)*f); return r
    def grid(self,p):
        lo,hi=p.min(0),p.max(0); K=20; G=np.stack(np.meshgrid(*[np.linspace(lo[i],hi[i],K) for i in range(3)],indexing='ij'),-1).reshape(-1,3); V=self.S(G).reshape(K,K,K,2); q=(p-lo)/np.maximum(hi-lo,1e-6)*(K-1.001); i=q.astype(int); f=q-i; R=0
        for a in(0,1):
            for b in(0,1):
                for d in(0,1): R=R+V[i[:,0]+a,i[:,1]+b,i[:,2]+d]*((f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if d else 1-f[:,2]))[:,None]
        return R

def lowview(reg,relief=None):
    if not hasattr(reg,'low_'): reg.low_=LowView(reg,relief) if (reg.c.root/'head_low.png').exists() and (CACHE/f'maps/{reg.c.name}_low_matte.png').exists() else None
    return reg.low_

def pyramid(a,w,levels):
    """image with weights -> bands of the normalized image"""
    G=[a]; 
    for _ in range(levels): G.append(half(G[-1]))
    return [G[i]-double(G[i+1],G[i].shape) for i in range(levels)]+[G[-1]]

def half(a):
    h,w=a.shape[:2]; a=np.pad(a,((0,h%2),(0,w%2))+((0,0),)*(a.ndim-2),mode='edge'); k=np.array([1,3,3,1])/8.; p=np.pad(a,((1,1),(0,0))+((0,0),)*(a.ndim-2),mode='edge'); a=sum(k[i]*p[i:len(p)-3+i:2] for i in range(4)); p=np.pad(a,((0,0),(1,1))+((0,0),)*(a.ndim-2),mode='edge'); return sum(k[i]*p[:,i:p.shape[1]-3+i:2] for i in range(4))
def double(a,shape):
    f=lambda c: np.asarray(Image.fromarray(c.astype(np.float32)).resize((a.shape[1]*2,a.shape[0]*2),Image.Resampling.BICUBIC)); b=np.stack([f(a[...,i]) for i in range(a.shape[2])],-1) if a.ndim==3 else f(a); return b[:shape[0],:shape[1]]

def blend(views,levels=7):
    """[(colour, weight)] -> multi-band blend"""
    W=np.stack([w for _,w in views]); W=W/np.maximum(W.sum(0),1e-6); best=W.argmax(0); out=None; P=[pyramid(c,None,levels) for c,_ in views]; w=[(best==i).astype(np.float32)*.6+W[i]*.4 for i in range(len(views))]; band=None
    for l in range(levels+1):
        s=np.maximum(sum(w),1e-6); b=sum(P[i][l]*(w[i]/s)[...,None] for i in range(len(views))); band=[b] if band is None else band+[b]; w=[half(x) for x in w]
    out=band[-1]
    for b in band[-2::-1]: out=double(out,b.shape)+b
    return out

def earline(c):
    """outline of the ear in the side picture around its middle: radius for every angle (0 = towards the face, 90 = up); where no hair borders on it an ellipse"""
    if hasattr(c,'earline_'): return c.earline_
    import ear as own
    if own.get(c): c.earline_=own.earline(c); return c.earline_
    (x0,y0),(x1,y1)=c.ear_['top'],c.ear_['lobe']; ax=np.array([x1-x0,y1-y0],float); L=np.linalg.norm(ax); ax/=L; mid=np.array([(x0+x1)/2-6,(y0+y1)/2]); B=np.radians(np.arange(-180,180,5.)); q=np.stack([np.cos(B),-np.sin(B)],-1); u=q@ax; v=q@np.array([ax[1],-ax[0]]); E=1/np.sqrt((u/(L/2+4))**2+(v/(L*.31))**2); R=E*1.06; free=np.ones(len(B),bool)
    if hasattr(c,'shell'):
        m=soft(matte(c.name,'left'),1.5); t=np.arange(.55,1.6,.01)
        for i,b in enumerate(B):
            if np.radians(-105)<b<np.radians(55): continue      # towards cheek and neck: skin borders on skin
            r=t*E[i]; h=read(m,mid[0]+r*np.cos(b),mid[1]+c_y(c,mid[1])-r*np.sin(b))>.5; h=h&np.roll(h,-3)&np.roll(h,-6)
            if h.any(): R[i]=r[np.nonzero(h)[0][0]]; free[i]=False
    W=np.stack([np.roll(R,k) for k in range(-3,4)]); R=np.median(W,0); R=(np.roll(R,1)+2*R+np.roll(R,-1))/4; c.earline_=(mid,L,B,R); return c.earline_

def earshape(c,z,y):
    """distance from the middle of the ear in the side picture: 1 = its outline"""
    mid,L,B,R=earline(c); q=np.stack([z-mid[0],y-mid[1]],-1); a=np.arctan2(-q[...,1],q[...,0]); return np.linalg.norm(q,axis=-1)/np.interp(a,np.r_[B,np.pi],np.r_[R,R[0]]),q[...,0],L

def earfit(reg,d,tri):
    """the ear of the mesh gets the outline of the one in the side picture (behind and above)"""
    c=reg.c
    if not hasattr(c,'ear_') or not hasattr(c,'shell'): return d
    mid,L,B,R=earline(c); l=[curve(np.abs(d[:,i]) if i==0 else d[:,i],c.like[k]) for i,k in enumerate('xyz')]; ear=(l[1]>470)&(l[1]<765)&(l[2]>370)&(l[2]<620); q=np.stack([d[:,2],d[:,1]],-1)-mid; r=np.linalg.norm(q,axis=1); a=np.arctan2(-q[:,1],q[:,0]); f,_,_=earshape(c,d[:,2],d[:,1]); rim=ear&(l[0]>288); K=[]
    for b in B:
        near=rim&(np.abs(np.angle(np.exp(1j*(a-b))))<np.radians(12)); K.append(f[near].max() if near.sum()>1 else np.nan)
    K=np.array(K); side=(B<np.radians(-105))|(B>np.radians(50)); k=np.where(side&np.isfinite(K),np.clip(1.01/np.where(np.isfinite(K),K,1),.6,1.2),1.); ks=np.convolve(np.r_[k[-3:],k,k[:3]],np.array([1,2,3,4,3,2,1])/16,'valid'); g=np.interp(a,np.r_[B,np.pi],np.r_[ks,ks[0]]); w=ear*smooth(l[0],258,280)*smooth(f,.15,.8); g=1+(g-1)*w; out=d.copy(); out[:,2]=mid[0]+q[:,0]*g; out[:,1]=mid[1]+q[:,1]*g; print('ear against the side picture:',np.round(k[side][::3],2)); return out

def c_y(c,y): return curve(y,c.side_y)-y

def earzone(c,z,y): return smooth(-earshape(c,z,y)[0],-1.1,-1.03)

def paint(model,reg,p,n,uv,t,relief,box):
    """colours of the face chart"""
    c=reg.c; h=reg.head; l_,t_,r_,b_=box; W,H=r_-l_,b_-t_; shell=hasattr(c,'shell'); D=reg.portrait(p); A=np.zeros((H,W,6),np.float32); M=np.zeros((H,W),bool); data=np.column_stack([D,n])
    for x,y,tri,s,w in fragments(uv-[l_,t_],t): k=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,q=tri[k].T; s=s[k][:,None]; w=w[k][:,None]; A[y[k],x[k]]=data[a]*(1-s-w)+data[b]*s+data[q]*w; M[y[k],x[k]]=True
    # texels outside of the chart: continued, so that the bands have no hole there
    X=A[M]; x,y,z=X[:,:3].T; N=unit(X[:,3:6]); nx,ny,nz=N.T; a=np.abs(x); q=lambda v,k: curve(v,c.like[k]) if hasattr(c,'like') else v; lx,ly,lz=q(a,'x'),q(y,'y'),q(z,'z'); Y=y
    hd=getattr(c,'hair',None) or getattr(c,'dome',None)
    if hd:
        Y0,Z0=hd['centre']; hr=np.hypot(x,z-Z0); R=np.hypot(hr,Y0-y); e=np.arctan2(Y0-y,hr); e0=np.radians(hd.get('arc',30)); hi=hd.get('crown',.955); f=np.sin(e0)+(hi-np.sin(e0))*(e-e0)/(np.pi/2-e0); Y=np.where(e>e0,Y0-R*f,y) if not hasattr(c,'dome') else np.maximum(y,Y0-R*hi)
    from portrait import front_x
    if hasattr(c,'seam_read'): Y=Y+c.seam_read[2]*np.exp(-((Y-c.seam_read[0])/c.seam_read[1])**2)*(z>690)*(a<215)      # the painted line between the lips comes to the one of the model
    xf,yf=x,Y; edge=np.zeros(len(x))
    if hasattr(c,'chin_read'):      # (px, band): the thin dark line of the beard lies on the very edge of the chin in the front picture: read a little further out there, so that it lies on the chin and not behind its edge
        import jaw; cy_,goal_,_,_=jaw.picture(reg); e_=np.hypot(x,Y-cy_)+1e-6; an_=np.arctan2(Y-cy_,a); R_=np.interp(an_,jaw.A,goal_); own_=np.where(x<0,np.interp(an_,jaw.A,reg.jaw_sides[0]),np.interp(an_,jaw.A,reg.jaw_sides[1])); edge=smooth(e_,R_-c.chin_read[1],R_-3)*smooth(np.degrees(an_),50,68)*(z>700); f_=np.where(edge>0,np.minimum(e_+c.chin_read[0]*edge,R_-c.chin_read[2])*(1+(own_-1)*np.minimum(1,2*edge)),e_)/e_; xf,yf=x*f_,cy_+(Y-cy_)*f_
    import temple; xf=xf+temple.turned(c,x,Y)*(z>450)
    ob=oblique(reg,relief); u34=ob(x,Y,z); ear=smooth(lx,248,283)*smooth(ly,480,515)*smooth(ly,752,695)*smooth(lz,603,545)
    import ear as own; er=own.get(c); rim=np.zeros(len(x)); ear=ear*0 if er else ear        # the ears are models of their own: here only the head behind them
    beside=np.ones(len(x)) if not er else smooth(er.ratio(z,curve(y,c.side_y)),1.08,1.2)*(1-smooth(-z,-er.mid[0]-15,-er.mid[0]+15)*smooth(-er.ratio(z,curve(y,c.side_y)),-1.75,-1.45))
    r=np.radians(38); V={'front':(front_x(c,xf,yf,z),yf,nz),'34':(u34[:,0],u34[:,1],np.abs(nx)*np.sin(r)+nz*np.cos(r)),'left':(z,curve(Y,c.side_y),np.abs(nx)),'back':(c.back_axis-x,curve(Y,c.rear_y),-nz)}
    flank=0.
    if hasattr(c,'nose_rows'):      # sides of nose and lips from the side picture, at the rows and up to the outline that belong to them: the front picture only grazes them
        on=smooth(z,840,925)*(y<c.landmarks['chinTip'][1]); row=curve(Y,c.side_y); row=row+(curve(Y,c.nose_rows)-row)*on; V['left']=(np.where(on>0,np.minimum(z,np.interp(row,np.arange(1254),c.profile)-9),z),row,np.abs(nx)); T_=c.landmarks; flank=smooth(z,885,925)*(1-smooth(a,66,90))*smooth(Y,T_['bridge'][1]-40,T_['bridge'][1]+10)*(1-smooth(Y,T_['subnasal'][1]+4,T_['subnasal'][1]+22))*smooth(np.abs(nx),.7,.92)*smooth(ny,-.6,-.3)
    # which picture speaks where: the expression from the front, then cheek, side, back
    central=1-smooth(lx,125,200); turn=np.maximum(smooth(lx,169,244)*smooth(lz,830,670),smooth(lz,713,620)); pw={'front':(np.maximum(nz,0)**2+.02)*(1+3*central)*(1-.999*np.maximum(turn*(1-central),ear)),'34':np.maximum(V['34'][2],0)**6*1.3*(1-central)*smooth(lz,560,700)*(1-ear)*(ly>440),'left':np.maximum(np.abs(nx),0)**2*smooth(lx,120,215)*(1+20*ear)+.001,'back':smooth(lz,446,258)*smooth(lx,330,225)*3*(1-ear)}
    if hasattr(c,'nose_rows'): pw['front']=pw['front']*(1-.97*flank); pw['left']=pw['left']+6*flank
    if hasattr(c,'mole'): pw['34']=pw['34']*(.001+.999*np.where(x<0,smooth(np.hypot(x-c.mole[0],y-c.mole[1]),24,48),1))
    if er: pw['34']=pw['34']*beside; pw['front']=pw['front']*(.0005+.9995*beside); pw['back']=pw['back']*(.02+.98*beside)
    import rear; rv=rear.get(reg,model.face); L_z=c.landmarks['tragus'][2]
    grown=shell and c.shell.get('grown'); up=0; hairy=1.
    if hasattr(reg,'rise_') and len(reg.rise_)==len(p):      # where the hair was taken back to the skin (mane.carve) there is no hair behind the ear any more
        R_=np.zeros((H,W),np.float32); q_=smooth(reg.rise_,6,24)
        for fx,fy,tri,s,w in fragments(uv-[l_,t_],t): k=(fx>=0)&(fx<W)&(fy>=0)&(fy<H); a_,b_1,q1=tri[k].T; R_[fy[k],fx[k]]=q_[a_]*(1-s[k]-w[k])+q_[b_1]*s[k]+q_[q1]*w[k]
        hairy=R_[M]
    if grown:       # by the direction the grown hair faces; the crown is seen edge-on by everybody: read a little further down
        Zc=c.shell['centre'][1]; up=smooth(ny,.72,.92)*(1-smooth(z,660,700)*smooth(y,c.landmarks['browPeak'][1]-20,c.landmarks['browPeak'][1]+20)*(a<230)); V['front']=(V['front'][0],Y+26*up,nz); V['back']=(V['back'][0],curve(Y+26*up,c.rear_y),-nz); pw['front']=pw['front']+3*up*smooth(z,Zc-60,Zc+40); pw['back']=np.maximum(3*smooth(-nz,.55,.9),3*up*smooth(-z,-Zc-20,-Zc+60)); pw['left']=pw['left']*(1-up); hf=smooth(x,20,60)*smooth(nz,.08,.3)*smooth(read(matte(c.name,'front'),x+c.skull_axis,Y),.15,.5)*(y<c.landmarks['tragus'][1])*(0 if grown.get('mirror') else 1); pw['left']=pw['left']*(1-.99*hf); pw['34']=pw['34']*(1-.99*hf); pw['front']=pw['front']+2*hf     # on the left, hair in the front picture comes first: the side picture shows the right side
        if grown.get('fold'):       # crown of an afro: from its rim inwards the pictures go on downwards, mirrored, instead of being stretched
            sh_=reg.mane[0].S; r1=sh_.top+130; xl_,xr_,zb_,zf_,_=sh_.at(np.array([r1])); sil=lambda v: (lambda m: np.convolve(np.pad(np.where(m.any(0),m.argmax(0),0).astype(float),20,mode='edge'),np.ones(41)/41,'valid'))(matte(c.name,v)>.5); fw=z>=Zc; A_=np.where(fw,zf_-Zc,Zc-zb_); inw=(1-np.hypot(x/((xr_-xl_)/2),(z-Zc)/A_)).clip(0)*A_*grown['fold']; inw=190-np.abs(inw-190)
            for v,u_ in(('front',V['front'][0]),('back',V['back'][0])): V[v]=(u_,np.maximum(V[v][1],np.interp(u_,np.arange(1254),sil(v))+grown.get('edge',30)+inw),V[v][2])
        if grown.get('mirror'):     # hair that faces the front beside the head: the front picture knows it, well inside of its outline and not at the hairline
            hf=hairy*smooth(nz,.25,.55)*smooth(read(shrink(matte(c.name,'front'),21),V['front'][0],V['front'][1]),.3,.8); pw['front']=pw['front']+2*hf
            for v in('left','34','back'): pw[v]=pw[v]*(1-.97*hf)
    tm=temple.opts(c); first=0.
    if tm: first,seen_=temple.choose(c,tm,pw,M,x,y,lx,nz,up,beside)       # temples: the front picture paints what the front camera sees
    if rv:
        on=smooth(a,15,80)*(1-up); on=on*smooth(y,X[:,1].min()+120,X[:,1].min()+220) if grown else on; V['rear']=(*rv(np.column_stack([x,Y,z])),rv.face(X[:,:3],N)); pw['rear']=3.*smooth(V['rear'][2],.84,.96)*on; pw['back']=pw['back']*(1-.95*smooth(V['rear'][2],.8,.92)*on)
        nr=(grown or {}).get('nape_rear')
        if nr: zone=smooth(y,nr[0],nr[1])*(1-smooth(y,nr[2],nr[3]))*smooth(-z,-L_z+20,-L_z+80)*smooth(a,15,60)*smooth(V['rear'][2],.3,.5)*hairy; pw['rear']=np.maximum(pw['rear'],2.5*zone); pw['left']=pw['left']*(1-.9*zone); pw['front']=pw['front']*(1-.97*zone)      # hair above the nape that faces down and sideways: only head_rear sees it
    bh=np.zeros(len(x))
    if grown and grown.get('behind_ear'):      # hair behind the ear, seen from the front: the front picture shows it beside the ear; what the ear hides there is the hair further out, mirrored at the edge of the ear
        import sheet; E_,O_=sheet.edges(c); L_=c.landmarks; r0,r1=int(L_['earTop'][1])-40,int(L_['lobe'][1])+45; pick=lambda T: np.where(x<0,np.interp(Y,np.arange(1254),T[0]),np.interp(Y,np.arange(1254),T[1])); Xe,Xo=pick(E_)+17,pick(O_)-14
        far=np.where(a<Xe,2*Xe-a,a); far=np.where(far>Xo,2*Xo-far,far).clip(0,None); far=np.maximum(far,np.minimum(Xe,Xo)); bh=smooth(nz,.1,.32)*smooth(-z,-L_['tragus'][2]+25,-L_['tragus'][2]+50)*smooth(Y,r0,r0+25)*(1-smooth(Y,r1-30,r1))*smooth(a-Xe,-60,-30)*(Xo>Xe+12)*(Xe>170)*hairy; V['front']=(np.where(bh>.05,c.skull_axis+np.sign(x)*far,V['front'][0]),V['front'][1],V['front'][2])
        if temple.opts(c):      # the same between the hairline and the ear, above it
            r_,x_,z_=temple.lines(c); u_=np.interp(Y,r_,z_)-z; b2=smooth(nz,.05,.2)*smooth(u_,2,14)*smooth(a-np.interp(Y,r_,x_),-6,2)*smooth(Y,392,416)*(1-smooth(Y,560,582))*(z>L_['tragus'][2]-60); far=np.where(b2>bh,np.where(a<Xe,np.minimum(2*Xe-a,np.maximum(Xo,Xe)),a),far); bh=np.maximum(bh,b2); V['front']=(np.where(bh>.05,c.skull_axis+np.sign(x)*far,V['front'][0]),V['front'][1],V['front'][2])
        for v in pw: pw[v]=pw[v]*(1-.97*bh)
        pw['front']=pw['front']+4*bh; print('behind the ears: front picture on',int((bh>.5).sum()),'px, ear reaches',E_[:,::1].max(1).round(),'hair',O_.max(1).round())
    once=getattr(c,'right_only',{}); left_=lambda v: inpaint(h[v].data,1-np.max([np.hypot(np.arange(h[v].w)[None]-a_,np.arange(h[v].h)[:,None]-b_)<r_ for a_,b_,r_ in once[v]],0).astype(np.float32))      # marks of the right side that the mirrored side pictures would repeat on the left
    g_dark=grown.get('dark',.3) if grown else .3; names={}; vals={}; pics=[]; seen={}; hs=np.zeros(len(x),np.float32); fs=np.zeros(len(x),np.float32); al=np.zeros(len(x),np.float32); aw=np.zeros(len(x),np.float32); orig=np.zeros((len(x),3),np.float32); least=np.ones(len(x),np.float32)
    for v,(uu,vv,face) in V.items():
        m=matte(c.name,v) if shell else np.zeros(h[v].mask.shape,np.float32); inside=shrink(h[v].mask.astype(np.float32),13); S=c.shell if shell else {}
        ok=inside*(1-np.clip(grow(m,S.get('clear',11 if 'beside' in S else 5))*4,0,1))
        if shell: cl=classes(c.name,v); ok*=1-grow((cl==4).astype(np.float32),S.get('cloth',21)); ok*=1-(cl==5)*(v!='left')
        if er and v=='left': Yg,Xg=np.mgrid[0:ok.shape[0],0:ok.shape[1]]; ok=ok*(er.ratio(Xg,Yg)>1.07)
        if v=='rear': ok=ok*0+rv.ok
        noear=None
        if grown and v in('back','front'):      # ears that stick out in front of the hair
            L_=c.landmarks; Yg,Xg=np.mgrid[0:ok.shape[0],0:ok.shape[1]]; row=(lambda q: curve(np.array([q]),c.rear_y)[0]) if v=='back' else (lambda q:q); mid=c.back_axis if v=='back' else c.skull_axis; e_=(np.isin(cl,(2,3,5))|(matte(c.name,v)<.5))&(np.abs(Xg-mid)>(.7 if v=='back' else 1.)*L_['tragus'][0])&(Yg>row(L_['earTop'][1])-25)&(Yg<row(L_['lobe'][1])+30); noear=1-soft(grow(e_.astype(np.float32),13),2)
            if v=='back': ok=ok*noear
        g=lambda q: read(q,uu,vv); pt=np.interp(vv,np.arange(1254),painted(c,v)); full=inside*(1-grow((cl==4).astype(np.float32),21)) if shell else inside
        if er and v=='left': full=full*(er.ratio(Xg,Yg)>1.07)
        if v=='rear': full=rv.ok
        if noear is not None and v=='back': full=full*noear
        col=np.zeros((H,W,3),np.float32); w=np.zeros((H,W),np.float32); o=g(ok)*(1-pt)+g(full)*pt; col[M]=read(h[v].data,uu,vv) if v not in once else np.where((x>(0 if v not in getattr(c,'hide',()) else -9e9))[:,None],read(left_(v),uu,vv),read(h[v].data,uu,vv)); w[M]=pw[v]*np.maximum(np.maximum(np.clip(o*1.3-.3,0,1),.5*rim if v=='left' else 0),bh*smooth(g(m),.4,.7) if v=='front' else 0)
        val=np.zeros((H,W),np.float32); val[M]=(o>.98)*(np.maximum(face,up*(v in('front','back')))>.12)*((beside>.5)|(v in('left','rear'))); val[M]=np.where((bh>.3)&(v=='front'),g(m)>.6,val[M]); col=inpaint(col,val); pics.append((col,w+1e-5*val)); names[v]=len(pics)-1; vals[v]=val
        if shell and v!='34': k=(pw[v]*(g(rv.ok) if v=='rear' else 1))**3*(1-smooth(x,20,60)*smooth(nz,.12,.35)*read(matte(c.name,'front'),V['front'][0],V['front'][1]) if v=='left' else 1)+1e-9; mm=g(inner(c,v)); seen[len(pics)-1]=g(m) if noear is None else np.minimum(g(m),g(noear)); f4=np.maximum(face,0)**4*(1+400*first*(v=='front'))*(g(rv.ok) if v=='rear' else 1)*(g(noear) if noear is not None else 1)+1e-6; hs+=seen[len(pics)-1]*f4; fs+=f4; al+=mm*k; aw+=k; orig+=read(h[v].data,uu,vv)*k[:,None]; least=np.where((face>.38)&(v!='back')&(ly>S.get('strict',300 if 'beside' in S else 9e9)),np.minimum(least,mm+.12),least)
    if tm and tm['tone']: i_,j_=names['front'],names['left']; pics[j_]=(temple.tone(tm,pics[i_][0],vals['front'],pics[j_][0],vals['left'],M,seen_),pics[j_][1])
    lw=lowview(reg,relief)
    if lw:
        # under the jaw: the picture from below
        k=(ny<-.1)&(ly>860); uv=lw(X[k,:3]); face=np.maximum(-ny[k]*np.sin(np.radians(40))+nz[k]*np.cos(np.radians(40)),0); w=np.zeros((H,W),np.float32); col=np.zeros((H,W,3),np.float32); j=np.zeros(len(x),np.float32); j[k]=30*(1-.985*smooth(edge[k],.12,.4)*smooth(nz[k],.0,.1))*smooth(-ny[k]-.45*edge[k],.3,.62)*smooth(ly[k],880,940)*face**2*(.05+read(lw.seen,uv[:,0],uv[:,1])); cc=np.zeros((len(x),3),np.float32); cc[k]=read(lw.full,uv[:,0],uv[:,1]); w[M]=j; col[M]=cc; v_=np.zeros((H,W),np.float32); v_[M]=k; pics.append((inpaint(col,v_),w))
    if hd and 'fold' in hd:
        # crown: seen from above, the hair of the back picture folded over at the whorl
        e_=np.degrees(e); zb=Z0-R*np.cos(np.radians(68)); vv=hd['fold']+np.abs(z-zb); col=np.zeros((H,W,3),np.float32); w=np.zeros((H,W),np.float32); col[M]=read(h['back'].data,c.back_axis-x,vv); w[M]=40*smooth(e_,58,70); pics.append((col,w))
    if shell and c.shell.get('grown'):      # where there is hair, only pictures that show hair there (not an ear in front of it)
        a_=hs/fs
        for i,mm in seen.items(): pics[i][1][M]*=1-.997*smooth(a_,.45,.75)*(1-smooth(mm,.15,.6))
        # undersides and other places nobody sees: from the surroundings
        best=np.max([np.maximum(f_[2],0)*(sm>.5) for f_,sm in ((V[n_],seen[i_]) for n_,i_ in names.items() if i_ in seen)]+[up*1.],0); dark=np.zeros((H,W),np.float32); dark[M]=(a_>.6)*(best<g_dark); blind=grow(dark,5)*M
    if getattr(c,'edge_fill',False): pics=[(q_,inpaint(np.repeat(w_[...,None],3,2),M.astype(np.float32))[...,0]) for q_,w_ in pics]      # outside of the chart the weights of its edge go on, else the first picture (front: skin) bleeds in there
    out=blend(pics); total=sum(w for _,w in pics)
    if shell and c.shell.get('grown'): fill_=inpaint(out,((blind<.5)&M).astype(np.float32)); out=mix(out,fill_,soft(blind,3))
    if np.ndim(bh) and (bh>.5).any(): q_=np.zeros((H,W),np.float32); q_[M]=smooth(bh,.35,.75)*smooth(read(matte(c.name,'front'),V['front'][0],V['front'][1]),.5,.8); out=mix(out,pics[names['front']][0],soft(q_,1.5)*M)      # blending in bands lets the tone of the skin beside it into the hair (a brown strip): there exactly the front picture
    # nowhere bare skin: from the surroundings
    hole=np.clip(total*60,0,1)*M; out=inpaint(out,(hole>.5).astype(np.float32))
    if grown and grown.get('under'):      # undersides of the hair, seen by no picture: curls of the back picture instead of a flat colour
        tri=lambda q_,L_: np.abs(np.mod(q_+L_,4*L_)-2*L_)-L_; co=np.zeros((H,W,3),np.float32); co[M]=read(h['back'].data,c.back_axis+tri(x,170),grown['under']+tri(z,120))*.85; co[M]=mix(read(h['back'].data,c.back_axis+tri(np.hypot(x-np.sign(x)*230,z-560)*np.sign(z-560),170),grown['under']+tri(y,120))*.85,co[M],smooth(np.abs(ny),.5,.62)); un=np.zeros((H,W),np.float32); un[M]=smooth(a_,.5,.75)*smooth(-ny,.2,.5)*(1-smooth(best,.4,.7)); lum=fblur(out,3).mean(-1); fine=fblur(np.repeat(np.abs(out-fblur(out,3)).mean(-1)[...,None],3,2),6)[...,0]; side=np.zeros((H,W),np.float32); side[M]=np.maximum(smooth(a,150,190),1-smooth(nz,-.2,.2)); un=np.maximum(un,np.maximum(hole<=.5,(1-smooth(fine,1.2,2.4))*side)*smooth(-lum,-62,-40)); un=np.maximum(un,blind)*smooth(-fblur(out,8).mean(-1),-80,-55); red_=np.zeros((H,W),np.float32); L_=c.landmarks; red_[M]=smooth(a_,.25,.5)*(1-smooth(z,L_['tragus'][2]-70,L_['tragus'][2]-35))*smooth(y,L_['earTop'][1]-110,L_['earTop'][1]-50)*(1-smooth(y,L_['lobe'][1]-20,L_['lobe'][1]+30));      # behind the ear the skin of the head would shine through
        lo_=fblur(out,5); un=np.maximum(un,red_*smooth(lo_[...,0]-lo_[...,2],10,20)); print('hair without a picture:',int((un>.5).sum()),'px'); out=mix(out,co,soft(un.astype(np.float32),3)*M)
    if grown and grown.get('behind_ear'):      # hair below and behind the ears is as dark as everywhere: what the side picture shows there is a mixture with the skin of the neck
        L_=c.landmarks; q_=fblur(out,3); q_=q_[...,0]-q_[...,2]; k_=np.zeros((H,W),np.float32); k_[M]=np.maximum(smooth(a_,.55,.8),smooth(bh,.4,.7))*smooth(Y,600,650)*smooth(a,135,170)*smooth(-z,-L_['tragus'][2]+30,-L_['tragus'][2]+60); l3_=fblur(out,3).mean(-1); far_=np.zeros((H,W),np.float32); far_[M]=smooth(Y,600,650)*(1-smooth(Y,800,815))*smooth(a,135,170)*smooth(-z,-L_['tragus'][2]+40,-L_['tragus'][2]+70); k_=np.maximum(k_,far_*(1-smooth(l3_,34,60))); k_=soft(k_*smooth(q_,6,18),2)[...,None]*M[...,None]; out=out*(1-k_)+k_*np.minimum(out,out.mean(-1,keepdims=True)*.55+np.array([2.,0,-1.]))
    if grown and grown.get('bright'): g_=np.ones((H,W),np.float32); g_[M]=1+(grown['bright']-1)*smooth(a_,.6,.9); out=out*g_[...,None]
    if shell:
        al=np.minimum(al/aw,least)*(1-rim); orig/=aw[:,None]; am=np.zeros((H,W),np.float32); am[M]=al; ob_=np.zeros((H,W,3),np.float32); ob_[M]=orig; near=soft(grow((am>.5).astype(np.float32),c.shell.get('root',25)),6); k=smooth(am,.03,.4)*near*(0 if c.shell.get('grown') else 1)
        # deep under the hair: its own colour, dark
        out=mix(out,ob_,k); solid=inpaint(ob_,((am>.8)&M).astype(np.float32)); model.hairline=(am,out.copy() if c.shell.get('paint') else mix(solid,ob_,smooth(am,.55,.85)),box)
    if getattr(c,'debug',0): np.savez_compressed('debug.npz',box=np.array(box),M=M,dom=np.stack([w_ for _,w_ in pics]).argmax(0).astype(np.uint8),n=len(pics),names=np.array(sorted(names,key=names.get)),un=un.astype(np.float32),blind=blind.astype(np.float32),a=a_,best=best,nz=nz,nx=nx,ny=ny)
    A8=model.atlas; yy,xx=np.nonzero(grow(M.astype(np.float32),15)>.5); A8.pixels[yy+t_,xx+l_,:3]=out[yy,xx].clip(0,255).astype('uint8'); yy,xx=np.nonzero(M); A8.pixels[yy+t_,xx+l_,:3]=out[M].clip(0,255).astype('uint8'); A8.mask[yy+t_,xx+l_]=True; return ob

OVAL=(234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454)

def rounding(reg,d,ob,most=11.):
    """the outline of the far cheek in the 3/4 picture: front and side outlines alone leave cheek and jaw boxy. d = portrait points, both sides get the same"""
    from costume import gauss,fill
    c=reg.c; cl=classes(c.name,'34'); skin=(cl==3)&(matte(c.name,'34')<.3); M=ob.M; both=hasattr(reg,'cam34')
    if both: import depth; M=depth.affine(reg); o_=c.depth34 if isinstance(c.depth34,dict) else {}; out_=o_.get('sides',20.)      # camera from all points: then the outline may ask for more as well as for less, and only the depth changes (the front view stays)
    else: out_=0.
    g=np.hypot(M[0,0],M[2,0]); e=np.array([M[0,0],M[2,0]])/g; d=d.copy(); eye=c.landmarks['outerEye'][1]; brow=c.landmarks['browPeak'][1]; chin=c.landmarks['chinTip'][1]; rows=np.arange(200,1200,6.); pic=np.full(len(rows),np.nan)
    for i,v in enumerate(rows):
        r=np.nonzero(skin[int(v)-1:int(v)+2].sum(0)>1)[0]; pic[i]=r.max() if len(r)>120 else np.nan
    first=None; start=d.copy(); tar=None
    for it in range(4):
        A=np.column_stack([np.abs(d[:,0]),d[:,1],d[:,2],np.ones(len(d))])@M; k=(np.abs(d[:,0])>45)&(d[:,2]>c.landmarks['cheek'][2]-120); u,v=A.T; hull=np.full(len(rows),np.nan)
        for i,q in enumerate(rows):
            s=k&(np.abs(v-q)<9); hull[i]=u[s].max() if s.any() else np.nan
        ok=np.isfinite(pic)&np.isfinite(hull); res=np.where(ok,pic-hull,np.nan)
        if first is None: first=res.copy(); use=ok&(res>-40)&(res<20)&(rows>eye)&(rows<chin+10); at=use&(rows>eye+20)&(rows<eye+110); off=float(np.nanmedian(first[at])) if at.any() and not both else 0.; tar=(gauss(fill(np.where(use,first,np.nan)),7)-.7*min(off,0)).clip(-most,out_) if use.any() else np.zeros(len(rows)); h0=gauss(fill(hull),1.5)
        hu=gauss(fill(hull),1.5); y=d[:,1]; on=smooth(y,eye+30,eye+110)*smooth(y,chin+5,chin-60); w=smooth(u-np.interp(v,rows,hu),-75,-4)*on*k; s=np.interp(v,rows,h0+tar-hu).clip(-most,out_)/g*w*.8
        if both: d[:,2]+=(s/max(e[1],.3)).clip(-2.2*most,2.2*out_)
        else: d[:,0]=np.sign(d[:,0])*np.maximum(np.abs(d[:,0])+s*e[0],8*(np.abs(d[:,0])>8)); d[:,2]+=s*e[1]
    z=(rows>eye+40)&(rows<chin)&use; print('far cheek against the 3/4 picture (px): before',np.round(first[z][::10]),'after',np.round((pic-hull)[z][::10])); return d

def finer(d,t,uv,sel,rounds=2,at=None,longest=0.):
    """split the edges between chosen points; neighbours are split along, so that no gaps appear"""
    for _ in range(rounds):
        e=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,inv=np.unique(e,axis=0,return_inverse=True); inv=inv.reshape(-1,3); on=sel[u].all(1); on=on&(np.linalg.norm(at[u[:,0]]-at[u[:,1]],axis=1)>longest) if at is not None else on; new=np.full(len(u),-1); new[on]=len(d)+np.arange(on.sum()); a,b=u[on].T; d=np.r_[d,(d[a]+d[b])/2]; uv=np.r_[uv,(uv[a]+uv[b])/2]; sel=np.r_[sel,np.ones(on.sum(),bool)]; out=[]
        for (i,j,k),(x,y,z) in zip(t,new[inv]):
            n=(x>=0)+0+(y>=0)+(z>=0)
            if n==0: out.append((i,j,k)); continue
            if n==3: out+=[(i,x,z),(x,j,y),(z,y,k),(x,y,z)]; continue
            while not (x>=0 and (n==1 or y>=0)): i,j,k,x,y,z=j,k,i,y,z,x
            out+=[(i,x,k),(x,j,k)] if n==1 else [(x,j,y),(i,x,y),(i,y,k)]
        t=np.array(out)
    return d,t,uv

def domefit(reg,d):
    """shaved head: the skull follows the outlines of the front and the side picture"""
    from auto import figure
    c=reg.c; Y0,Z0=c.dome['centre']; A=np.arange(-20,201); t=np.arange(60,720,1.)
    def polar(v,x0,row):
        m=figure(c.root/f'head_{v}.png'); out=[]
        for a in np.radians(A): x=x0+t*np.cos(a); y0=Y0-t*np.sin(a); y=row(y0); ok=(y0>=c.side_y[0][0])&(x>=0)&(x<m.shape[1])&(y>=0)&(y<m.shape[0]); h=np.zeros(len(t),bool); h[ok]=m[y[ok].astype(int),x[ok].astype(int)]; out.append(t[h].max() if h.any() else 60)
        r=np.array(out,float); k=np.ones(9)/9; return np.convolve(np.pad(r,4,mode='edge'),k,'valid')
    F=polar('front',c.skull_axis,lambda y:y); S=polar('left',Z0,lambda y: curve(y,c.side_y)); F=(F+F[::-1])/2     # ears are far below 20 degrees
    x,y,z=d[:,0],d[:,1],d[:,2]-Z0; h=np.hypot(x,z)+1e-6; e=np.degrees(np.arctan2(Y0-y,h)); r=np.hypot(h,Y0-y); f=np.interp(e,A,F); s=np.where(z>0,np.interp(e,A,S),np.interp(180-e,A,S)); q=2+.2*(1-smooth(e,35,75)); ux=np.where(h>1,np.abs(x)/h,0.); uz=np.where(h>1,np.abs(z)/h,1.); R=((ux/f)**q+(uz/s)**q)**(-1/q); ly=curve(y,c.like['y']) if hasattr(c,'like') else y; lz=curve(d[:,2],c.like['z']) if hasattr(c,'like') else d[:,2]; w=np.maximum(smooth(-ly,-430,-300)*smooth(e,12,30),smooth(-lz,-470,-400)*smooth(e,-17,-3)); k=1+(R/r-1).clip(-.2,.3)*w; print('skull against the outlines (px): 95% within',np.percentile(np.abs((R-r)[w>.5]),95).round()); return np.column_stack([x*k,Y0-(Y0-y)*k,Z0+z*k])

def neck_colour(reg):
    """bare neck of the front picture: skin below the jaw line, the rest (cloth, chain, hair) filled in"""
    c=reg.c; n=c.name; L=np.array(json.load(open(CACHE/'lm.json'))[f'{n}_front']); P=reg.head['front']; cl=classes(n,'front'); ax=c.skull_axis; jaw=L[list(OVAL),:2]; jaw=jaw[np.argsort(jaw[:,0])]; X=np.arange(P.w); jr=np.interp(X,jaw[:,0],jaw[:,1]); Y=np.arange(P.h)[:,None]
    good=((cl==2)|(cl==3))&(matte(n,'front')<.06)&(Y>jr+9)&P.mask; good=shrink(good.astype(np.float32),13)>.5; chin=L[152,1]; w0=np.abs(jaw[:,0]-ax).max()*.62; mid=good[:,int(ax-w0*.5):int(ax+w0*.5)].mean(1); rr=np.nonzero(mid>.6)[0]; bot=float(rr.max()) if len(rr) else chin+60
    sel=good[int(chin)+10:int(bot)+1]; i0=int(ax); reach=lambda r: min(np.nonzero(~r[i0:])[0][0] if (~r[i0:]).any() else 999,np.nonzero(~r[:i0][::-1])[0][0] if (~r[:i0]).any() else 999); q=[reach(r) for r in sel if r[i0-10:i0+10].all()]; half_=float(np.clip(np.percentile(q,30),.35*w0,1.2*w0)) if len(q)>4 else .6*w0
    plate=inpaint(P.data,good.astype(np.float32)); low=fblur(plate,14); reg.neck_=(ax,half_,jr,chin,bot,plate,low); print(f'neck: rows {chin:.0f}..{bot:.0f}, half width {half_:.0f}')

def nape(reg):
    """bare skin of the nape in the back picture: (plate, low, weight) or None"""
    if not hasattr(reg,'nape_'):
        c=reg.c; P=reg.head['back']; cl=classes(c.name,'back'); g=((cl==2)|(cl==3)|((cl==1)&hasattr(c,'dome')))&P.mask&(np.arange(P.h)[:,None]>curve(np.array([c.landmarks['chinTip'][1]-330.]),c.rear_y)[0]); g=shrink(g.astype(np.float32),11); reg.nape_=(P.data,fblur(inpaint(P.data,(g>.5).astype(np.float32)),14),soft(g,5)) if (g>.5).sum()>9000 else None; print('nape:',int((g>.5).sum()),'px')
    return reg.nape_

def neck_shade(reg,a,f,ring,p=None,first=None):
    """tones: the visible neck stretched around; pores and folds: at their true size, mirrored towards the nape"""
    if not hasattr(reg,'neck_'): neck_colour(reg)
    ax,R,jr,chin,bot,plate,low=reg.neck_; X=np.arange(len(jr)); row=lambda x,m: (np.interp(x,X,jr)+m)+(bot-8-np.interp(x,X,jr)-m)*np.clip(f/1.25,0,1)
    x1=ax+.9*R*np.sin(a*.42); t=np.abs(np.mod(a+1.05,4.2)-2.1)-1.05; x2=ax-.93*R*np.sin(t); y1,y2=row(x1,30),row(x2,16); sy=.5*smooth(np.abs(a),1.7,3.0); xm=2*ax-x1; c=read(low,x1,y1); c=mix(c,read(low,xm,row(xm,30)),sy); ref=read(low,x1,np.interp(x1,X,jr)+30); d=(read(plate,x2,y2)-read(low,x2,y2))*.9
    # shadow under the jaw: strongest in front, gone at the nape
    ao=1-.2*smooth(f,0,.12)*np.exp(-((f-.12)/.16)**2)*(.45+.55*np.cos(a).clip(0,1)); old=(c+(ring-ref)*np.exp(-(f/.62)**2)[:,None])*ao[:,None]+d*(1-.6*smooth(np.abs(a),2.95,3.14))[:,None]; lw=lowview(reg); np_=nape(reg) if p is not None else None
    if np_:
        uv=lambda q: (reg.c.back_axis-q[:,0],curve(q[:,1],reg.c.rear_y)); u0=uv(p); u1=uv(first); k0=read(np_[2],*u1); new=read(np_[0],*u0)+(ring-read(np_[1],*u1))*(k0*np.exp(-(f/.3)**2))[:,None]; w=smooth(-np.cos(a),.25,.75)*read(np_[2],*u0); old=mix(old,new,w)
    if lw is None or p is None: return old
    uv=lw(p); q0=lw(first); new=read(lw.full,uv[:,0],uv[:,1])+(ring-read(lw.low,q0[:,0],q0[:,1]))*np.exp(-(f/.4)**2)[:,None]; w=smooth(np.cos(a),.12,.6)*(.15+.85*read(lw.seen,uv[:,0],uv[:,1])); return mix(old,new,w)


def neck_paint(model,reg,p,n,uv,t,attr,ring,box):
    """neck: like the head from all pictures that show skin there, every one brought to the tone of the head first. attr = (angle, 0 at the jaw .. 1 at the collar), ring(angle) = colour of the head along the seam"""
    import ear as own,rear
    c=reg.c; h=reg.head; model.plate_=h['back'].data,c.back_axis; l_,t_,r_,b_=box; W,H=r_-l_,b_-t_; data=np.column_stack([reg.portrait(p),n,attr]); A=np.zeros((H,W,8),np.float32); M=np.zeros((H,W),bool)
    for x,y,tri,s,w in fragments(uv-[l_,t_],t): k=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,q=tri[k].T; s=s[k][:,None]; w=w[k][:,None]; A[y[k],x[k]]=data[a]*(1-s-w)+data[b]*s+data[q]*w; M[y[k],x[k]]=True
    X=A[M]; x,y,z=X[:,:3].T; N=unit(X[:,3:6]); nx,ny,nz=N.T; a,f=np.mod(X[:,6]+np.pi,2*np.pi)-np.pi,X[:,7]; near=np.abs(x); er=own.get(c); R=ring(a); V=[]; Rs=R; hairy=0*a
    if getattr(c,'nape_skin',False):      # at the nape the head ends in stubble: the tone of the neck comes from the skin beside it, the stubble fades out within some mm
        aa=np.linspace(-np.pi,np.pi,181)[:-1]; RR=ring(aa); lu=RR.sum(1); ref_=np.median(lu[(np.abs(aa)>1.1)&(np.abs(aa)<1.9)]); dark=(lu<.86*ref_)&(np.abs(aa)>1.9); dark=np.convolve(np.r_[dark[-4:],dark,dark[:4]],np.ones(9),'valid')>0; Rs=np.column_stack([np.interp(a,aa[~dark],RR[~dark,k],period=2*np.pi) for k in range(3)]); hairy=np.interp(a,aa,np.convolve(np.r_[dark[-3:],dark,dark[:3]],np.ones(7)/7,'valid'),period=2*np.pi); print('nape: stubble at',int(dark.sum()*2),'degrees, there',RR[dark].mean(0).round() if dark.any() else '','skin beside it',Rs[hairy>.5].mean(0).round() if dark.any() else '')
    def skin(v,hair=False,k=11):
        m=matte(c.name,v); cl=classes(c.name,v); g=((cl==2)|(cl==3))&(m<.06); g|=(m>(.06 if getattr(c,'nape_skin',False) else .4)) if hair else False
        if v=='left' and er: Yg,Xg=np.mgrid[0:g.shape[0],0:g.shape[1]]; g=g&(er.ratio(Xg,Yg)>1.12)
        return shrink((g&h[v].mask).astype(np.float32),k)
    if not hasattr(reg,'neck_'): neck_colour(reg)
    ax,_,jr,chin,bot,plate,_=reg.neck_; L=np.arange(len(jr)); fm=skin('front'); fm=fm*(np.arange(len(fm))[:,None]>jr[None]+14); V.append(('front',plate,fm,x+c.skull_axis,y,np.maximum(nz,0)**2))
    lw=lowview(reg)
    if lw: u=lw(X[:,:3]); V.append(('low',lw.full,lw.seen,u[:,0],u[:,1],3*smooth(nz,.1,.6)*np.maximum(-ny*np.sin(np.radians(40))+nz*np.cos(np.radians(40)),0)))
    V.append(('left',h['left'].data,skin('left'),z,curve(y,c.side_y),np.abs(nx)**3*1.5)); V.append(('back',h['back'].data,skin('back',True),c.back_axis-x,curve(y,c.rear_y),3*smooth(-nz,*getattr(c,'neck_back',(.6,.9)))))
    rv=rear.get(reg)
    if rv: u=rv(X[:,:3]); V.append(('rear',rv.plate.data,skin('rear',True)*rv.ok,u[0],u[1],3*smooth(rv.face(X[:,:3],N),.75,.95)*smooth(near,10,60)))
    pics=[]; note=[]; match=float(getattr(c,'neck_match',1.)); shade_=float(getattr(c,'neck_shadow',.3)); shade_=(shade_+(.3-shade_)*smooth(np.abs(a),.9,1.4))[:,None]      # neck_match: 1 = every picture of the neck is brought to the tone of the head at the seam (the dark underside of the jaw), 0 = colours as in the pictures; neck_shadow = how far down the shadow of the jaw reaches
    for v,P,m,uu,vv,w in V:
        inn=(uu>1)&(uu<P.shape[1]-2)&(vv>1)&(vv<P.shape[0]-2); g=read(soft(m,3.),uu,vv)*inn; ok=g>.97; w=w*np.clip(g*1.4-.4,0,1); nf=getattr(c,'neck_front',None); w=w*(1+(nf[0]-1)*smooth(f,nf[1],nf[2])) if nf and v=='front' else w; low=fblur(inpaint(P,(m>.5).astype(np.float32)),10); hair=v in('back','rear'); hm=read(matte(c.name,v),uu,vv)>.1 if hair else np.zeros(len(uu),bool)
        s=ok&(w>.05)&~hm&(f<.45); q=np.exp(-(f/.2)**2)*w; off=((Rs-read(low,uu,vv))*(q*s)[:,None]).sum(0)/max((q*s).sum(),1e-6) if s.sum()>300 else np.zeros(3)
        off=off*(match if v in('front','low') else 1.); most_=getattr(c,'neck_off',None); off=off*min(1,most_/max(np.abs(off).max(),1e-6)) if most_ and v!='front' else off
        if s.sum()<=300 and v!='front': w=w*0
        col=np.zeros((H,W,3),np.float32); wt=np.zeros((H,W),np.float32); val=np.zeros((H,W),np.float32); col[M]=read(P,uu,vv)+off*(1-.85*smooth(f,nf[1],nf[2]) if nf else np.ones(len(f)))[:,None]*(1-(smooth(read(matte(c.name,v),uu,vv),.05,.6) if hair and hasattr(c,'nape_skin') else hm))[:,None]; wt[M]=w; val[M]=ok; note.append(f'{v} {(w>.05).mean():.0%} {off.round().astype(int)}'); pics.append((inpaint(col,val),wt+1e-6*val))
    out=blend(pics,6); total=sum(w for _,w in pics); print('neck from',', '.join(note)); known=np.zeros((H,W),np.float32); known[M]=np.clip(total[M]*30,0,1); fill_=inpaint(out,(known>.5).astype(np.float32)); out=mix(out,fill_,soft(1-known,3)*(known<.999))
    # where no picture shows skin the pores are missing: those of the front, mirrored
    q=np.zeros((H,W),np.float32); q[M]=1-known[M]; gx=np.zeros((H,W,3),np.float32); x2=ax+np.mod(near*1.1,150)*np.sign(x+1e-6)*.9; y2=np.interp(x2,L,jr)+40+np.abs(np.mod(f*260,2*max(bot-chin-60,30))-max(bot-chin-60,30)); gx[M]=(read(plate,x2,y2)-read(fblur(plate,9),x2,y2))*.9; out=out+gx*soft(q,4)[...,None]
    # the seam to the head: what is left of the difference, fading downwards
    less=(1-.9*smooth(-np.cos(a),.35,.65))[:,None] if getattr(c,'nape_skin',False) else np.ones((len(a),1)); dim=lambda v: np.where(v>0,v*less,v)      # stubble at the nape is dark: the difference to the skin there must not light up the skin below it; the picture shows the stubble itself
    for k_ in range(getattr(c,'seam_rounds',1)-1):       # the difference is averaged over some degrees: in several steps nothing of it stays
        o=out[M]; lowo=fblur(inpaint(out,M.astype(np.float32)),5)[M]; e=f<.03; i=np.clip(((a[e]+np.pi)/(2*np.pi)*120).astype(int),0,119); d=np.stack([np.bincount(i,(Rs[e]-lowo[e])[:,k],120)/np.maximum(np.bincount(i,minlength=120),1) for k in range(3)],1); d=np.stack([np.convolve(np.pad(d[:,k],1,mode='wrap'),[.25,.5,.25],'valid') for k in range(3)],1); out[M]=o+dim(np.column_stack([np.interp(a,(np.arange(120)+.5)/120*2*np.pi-np.pi,d[:,k],period=2*np.pi) for k in range(3)]))*np.exp(-(f[:,None]/shade_)**2)
    o=out[M]; lowo=fblur(inpaint(out,M.astype(np.float32)),7)[M]; e=f<.035; bins=np.linspace(-np.pi,np.pi,61); i=np.clip(np.digitize(a[e],bins)-1,0,59); d=np.stack([np.bincount(i,(Rs[e]-lowo[e])[:,k],60)/np.maximum(np.bincount(i,minlength=60),1) for k in range(3)],1); g=np.array([1,2,3,2,1])/9; d=np.stack([np.convolve(np.pad(d[:,k],2,mode='wrap'),g,'valid') for k in range(3)],1); mid=(bins[1:]+bins[:-1])/2; D=np.column_stack([np.interp(a,mid,d[:,k],period=2*np.pi) for k in range(3)]); print('neck: seam to the head differed by',np.abs(d).mean(0).round(1)); o=o+dim(D)*np.exp(-(f[:,None]/shade_)**2)+(R-Rs)*(hairy*np.exp(-(f/getattr(c,'nape_fade',.07))**2))[:,None]*less
    if hasattr(c,'nape_tone'): o=o*mix(np.ones(3),np.asarray(c.nape_tone,float),smooth(-np.cos(a),.35,.9)*smooth(f,0,.06))      # colour of the nape against what the pictures give
    if hasattr(c,'neck_gain'): o=o*(1+(c.neck_gain-1)*smooth(f,0,.3))[:,None]      # brightness of the neck against what the pictures give, faded in below the seam
    out[M]=o
    k=(f>.7)&(f<1.05)&(np.cos(a)>.75); model.neck_tone=np.median(o[k],0) if k.sum()>500 else None
    A8=model.atlas; yy,xx=np.nonzero(grow(M.astype(np.float32),9)>.5); full=inpaint(out,M.astype(np.float32)); A8.pixels[yy+t_,xx+l_,:3]=full[yy,xx].clip(0,255).astype('uint8'); A8.mask[yy+t_,xx+l_]=True; yy,xx=np.nonzero(M); A8.pixels[yy+t_,xx+l_,:3]=out[M].clip(0,255).astype('uint8')
