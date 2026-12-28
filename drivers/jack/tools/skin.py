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
    import temple; eye=c.landmarks['outerEye'][1]; tm=temple.opts(c) if v=='front' else None
    if tm: return 1-smooth(r,max(tm['rows'][0],eye-60),max(tm['rows'][1],eye-15))      # the front picture also paints the hair below the brows
    return 1-smooth(r,eye-60,eye-15) if v in('front','34') else np.ones(1254)

def inner(c,v):
    """hair matte for the hair layer: where the edge is painted on the skin the layer begins further in"""
    m=matte(c.name,v); k=getattr(c,'shell',{}).get('paint',0)
    if not k: return m
    cl=classes(c.name,v); s=((cl==2)|(cl==3))&(m<.35); s=shrink(s.astype(np.float32),5); near=soft(grow(s,2*int(k)+5),3); return m*(1-near*painted(c,v)[:,None])

def grow(m,k): return np.array(Image.fromarray((np.clip(m,0,1)*255).astype('uint8')).filter(ImageFilter.MaxFilter(k))).astype(np.float32)/255
def shrink(m,k): return np.array(Image.fromarray((np.clip(m,0,1)*255).astype('uint8')).filter(ImageFilter.MinFilter(k))).astype(np.float32)/255
def soft(m,s): return np.array(Image.fromarray((np.clip(m,0,1)*255).astype('uint8')).filter(ImageFilter.GaussianBlur(s))).astype(np.float32)/255

def fblur(a,s):
    """gaussian blur of a float image: three box blurs with running sums"""
    r=max(int(round(np.sqrt(s*s+.25)-.5)),1); a=a.astype(np.float64)
    for ax in(0,1):
        for _ in range(3): b=np.moveaxis(a,ax,0); b=np.pad(b,((r+1,r),)+((0,0),)*(b.ndim-1),mode='edge'); b=np.cumsum(b,0); a=np.moveaxis((b[2*r+1:]-b[:-2*r-1])/(2*r+1),0,ax)
    return a.astype(np.float32)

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
    ob=oblique(reg,relief); u34=ob(x,Y,z); ear=smooth(lx,248,283)*smooth(ly,480,515)*smooth(ly,752,695)*smooth(lz,603,545)
    import ear as own; er=own.get(c); rim=np.zeros(len(x)); ear=ear*0 if er else ear        # the ears are models of their own: here only the head behind them
    beside=np.ones(len(x)) if not er else smooth(er.ratio(z,curve(y,c.side_y)),1.08,1.2)*(1-smooth(-z,-er.mid[0]-15,-er.mid[0]+15)*smooth(-er.ratio(z,curve(y,c.side_y)),-1.75,-1.45))
    r=np.radians(38); V={'front':(front_x(c,x,Y,z),Y,nz),'34':(u34[:,0],u34[:,1],np.abs(nx)*np.sin(r)+nz*np.cos(r)),'left':(z,curve(Y,c.side_y),np.abs(nx)),'back':(c.back_axis-x,curve(Y,c.rear_y),-nz)}
    if er and getattr(c,'ear_under',False):     # behind the ear, where the side picture shows the ear itself: the picture around it, mirrored at its outline
        r_=er.ratio(z,V['left'][1]); k=(r_<1.15)&(a>120); f_=np.where(k,(1.15+(1.15-r_)*.6)/np.maximum(r_,.05),1.); V['left']=(er.mid[0]+(z-er.mid[0])*f_,er.mid[1]+(V['left'][1]-er.mid[1])*f_,V['left'][2])
    # which picture speaks where: the expression from the front, then cheek, side, back
    central=1-smooth(lx,125,200); turn=np.maximum(smooth(lx,169,244)*smooth(lz,830,670),smooth(lz,713,620)); pw={'front':(np.maximum(nz,0)**2+.02)*(1+3*central)*(1-.999*np.maximum(turn*(1-central),ear)),'34':np.maximum(V['34'][2],0)**6*1.3*(1-central)*smooth(lz,560,700)*(1-ear)*(ly>440),'left':np.maximum(np.abs(nx),0)**2*smooth(lx,120,215)*(1+20*ear)+.001,'back':smooth(lz,446,258)*smooth(lx,330,225)*3*(1-ear)}
    if er: pw['34']=pw['34']*beside; pw['front']=pw['front']*(.0005+.9995*beside); pw['back']=pw['back']*(.02+.98*beside)
    ns=getattr(c,'nose_side',None)
    if ns:      # flanks and wings of the nose: from the front they are seen at a slant only; the 3/4 and the side picture show them. nose_side=(from, to): how far the surface turns away from the front (width / depth of its direction); third value: px by which the wing of the model lies further forward than in the side picture
        slant=np.abs(nx)/np.maximum(nz,.05); f_=smooth(slant,*ns[:2])*(1-smooth(lx,74,100))*smooth(ly,610,680)*(1-smooth(ly,786,806))*(nz>-.35); pw['front']=pw['front']*(1-.985*f_); pw['34']=pw['34']+1.2*f_*np.maximum(V['34'][2],0)**6; pw['left']=pw['left']+4*f_*np.abs(nx)**3
        if len(ns)>2: g_=smooth(ly,690,725)*(1-smooth(lx,74,100))*smooth(-lz,-972,-925)*smooth(lz,820,880)*(1-smooth(ly,786,806)); V['left']=(V['left'][0]-ns[2]*g_,*V['left'][1:])
    import rear; rv=rear.get(reg,model.face)
    grown=shell and c.shell.get('grown'); up=0
    if grown:       # by the direction the grown hair faces; the crown is seen edge-on by everybody: read a little further down
        Zc=c.shell['centre'][1]; up=smooth(ny,.72,.92)*(1-smooth(y,120,180)*smooth(z,Zc+60,Zc+140) if grown.get('fit') else 1); over=grown.get('over'); upf=up*(1-smooth(np.abs(nx)/np.maximum(np.hypot(nx,nz),1e-3),.5,.75)*(1-smooth(ny,*over))) if over else up; V['front']=(V['front'][0],Y+26*up,nz); V['back']=(V['back'][0],curve(Y+26*up,c.rear_y),-nz); pw['front']=pw['front']+3*upf*smooth(z,Zc-60,Zc+40); pw['back']=np.maximum(3*smooth(-nz,.55,.9),3*upf*smooth(-z,-Zc-20,-Zc+60)); pw['left']=np.maximum(pw['left'],.8*(up-upf))*(1-upf); V['left']=(V['left'][0],curve(Y+14*(up-upf),c.side_y),V['left'][2]); fr=grown.get('front',(.08,.3)); fy=grown.get('front_row',c.landmarks['tragus'][1]+.01)
        if grown.get('crown'):      # the crown: the pictures go on folded over the top, so the strands keep their size: crown=(where the front picture turns back, where the back picture does, lowest row)
            zf,zb,most=grown['crown'][:3]; fo_=grown['crown'][3] if len(grown['crown'])>3 else 1.; zf_=zf-150*(a/300)**2
            tf=fo_*np.maximum(zf_-z,0); tb=fo_*np.maximum(z-zb-100*(a/300)**2,0); g_=lambda t: np.where(t>0,np.minimum(Y+26*up+t,np.maximum(Y+26*up,most)),Y+26*up); V['front']=(V['front'][0],g_(tf),nz); V['back']=(V['back'][0],curve(g_(tb),c.rear_y),-nz)
            if grown.get('flat'):       # flat=(share, px): where the top gets flat the rows of the picture go on at this share of their size, up to so many px below the outline of the hair, then back down
                V['front']=(V['front'][0],onward(c,D,n,t,x,z,Y,'front',*grown['flat'],most),nz); V['back']=(V['back'][0],onward(c,D,n,t,x,z,Y,'back',*grown['flat'],most),-nz)
        hf=smooth(x,20,60)*smooth(nz,*fr)*smooth(read(matte(c.name,'front'),x+c.skull_axis,Y),.15,.5)*((y<c.landmarks['tragus'][1]) if 'front_row' not in grown else smooth(-y,-fy,40-fy)); pw['left']=pw['left']*(1-.99*hf); pw['34']=pw['34']*(1-.99*hf); pw['front']=pw['front']+2*hf     # on the left, hair in the front picture comes first: the side picture shows the right side
    import temple; tm=temple.opts(c); first=0.
    if tm: first,seen_=temple.choose(c,tm,pw,M,x,y,lx,nz,up,beside)       # temples: the front picture paints what the front camera sees
    if rv:
        on=smooth(a,15,80)*(1-up); on=on*smooth(y,X[:,1].min()+120,X[:,1].min()+220) if grown else on; V['rear']=(*rv(np.column_stack([x,Y,z])),rv.face(X[:,:3],N)); pw['rear']=3.*smooth(V['rear'][2],.84,.96)*on; pw['back']=pw['back']*(1-.95*smooth(V['rear'][2],.8,.92)*on)
    if grown and grown.get('hair34'):       # hair and hairline above the temple of the near side: front and side picture both see it at a slant and disagree (double strands, a hole of skin). hair34=(from, to) cosine to the camera of head_34
        even=lambda q,k: (lambda G: (fblur(G,k)/np.maximum(fblur(M.astype(np.float32),k),1e-3))[M])((lambda G: (G.__setitem__(M,q),G)[1])(np.zeros((H,W),np.float32)))      # direction of the head, not of the single tuft: every change of the picture costs a doubled strand
        n_=[even(k,12.) for k in(nx,ny,nz)]; f_=smooth((np.abs(n_[0])*np.sin(r)+n_[2]*np.cos(r))/np.maximum(np.hypot(n_[0],n_[2]),1e-3),*grown['hair34'])*smooth(-x+24*np.sin(ly/17.)+13*np.sin(ly/7.3+1),70,165)*(1-smooth(ly,395,455))*(1-smooth(n_[1],.62,.82))
        for v in pw: pw[v]=pw[v]*(1-.997*f_)
        pw['34']=pw['34']+8*f_
    g_dark=.3; names={}; vals={}; pics=[]; seen={}; hs=np.zeros(len(x),np.float32); fs=np.zeros(len(x),np.float32); al=np.zeros(len(x),np.float32); aw=np.zeros(len(x),np.float32); orig=np.zeros((len(x),3),np.float32); least=np.ones(len(x),np.float32)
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
        col=np.zeros((H,W,3),np.float32); w=np.zeros((H,W),np.float32); o=g(ok)*(1-pt)+g(full)*pt; col[M]=read(clean(c,h[v],v) if grown and grown.get('clean') and v!='34' else h[v].data,uu,vv); w[M]=pw[v]*np.maximum(np.clip(o*1.3-.3,0,1),.5*rim if v=='left' else 0)
        val=np.zeros((H,W),np.float32); val[M]=(o>.98)*(np.maximum(face,up*(v in('front','back')))>.12)*((beside>.5)|(v in('left','rear'))); col=inpaint(col,val); pics.append((col,w+1e-5*val)); names[v]=len(pics)-1; vals[v]=val
        if shell and v!='34': k=(pw[v]*(g(rv.ok) if v=='rear' else 1))**3*(1-smooth(x,20,60)*smooth(nz,.12,.35)*read(matte(c.name,'front'),V['front'][0],V['front'][1]) if v=='left' else 1)+1e-9; mm=g(inner(c,v)); seen[len(pics)-1]=g(m) if noear is None else np.minimum(g(m),g(noear)); f4=np.maximum(face,0)**4*(1+400*first*(v=='front'))*(g(rv.ok) if v=='rear' else 1)*(g(noear) if noear is not None else 1)+1e-6; hs+=seen[len(pics)-1]*f4; fs+=f4; al+=mm*k; aw+=k; orig+=read(h[v].data,uu,vv)*k[:,None]; least=np.where((face>.38)&(v!='back')&(ly>S.get('strict',300 if 'beside' in S else 9e9)),np.minimum(least,mm+.12),least)
    fold=np.zeros((H,W),np.float32); bare_=late_=None
    if er and grown and grown.get('ear_fold'):      # behind the ear no picture sees the head: hair and skin around the ear mirrored inwards at its edge
        f_=er.ratio(z,curve(Y,c.side_y)); er_=(curve(Y,c.side_y)-er.free[:,1].min())/np.ptp(er.free[:,1]); s_=grown.get('ear_from',0.)*(1-smooth(er_,.05,.25))      # ear_from: above the ear so much further out, there the picture shows the black gap at the ear
        k_=np.clip(2.36+s_-f_,1.16+s_,2.+s_)/np.maximum(f_,.3); rs_=smooth(er.mid[0]+15-z,0,30); fold[M]=(1-smooth(f_,1.12,1.19))*rs_+(1-smooth(f_,1.1,1.15))*(1-rs_); col=np.zeros((H,W,3),np.float32); col[M]=read(h['left'].data,er.mid[0]+(z-er.mid[0])*k_,er.mid[1]+(curve(Y,c.side_y)-er.mid[1])*k_); 
        if grown.get('ear_skin'):       # ear_skin=(row, soft) of the ear, 0 = top, 1 = lobe: from there down the head behind the ear is bare
            er_=er_+.03*(np.sin(z*1.15)+np.sin(z*.43+1)); cl_=classes(c.name,'left'); bare=inpaint(h['left'].data,(((cl_==2)|(cl_==3))&(matte(c.name,'left')<.05)&(er.ratio(*np.meshgrid(np.arange(cl_.shape[1]),np.arange(cl_.shape[0])))>1.1)).astype(np.float32)); e0,e1=grown['ear_skin']; k_=smooth(er_,e0,e0+e1)*rs_
            under_=read(bare,er.mid[0]+(z-er.mid[0])*np.clip(1.25/np.maximum(f_,.3),1,None),curve(Y,c.side_y)); bare_=(under_,smooth(er_,e0,e0+e1)*rs_*fold[M])      # goes in after blend(): inside of one picture blend() turned the hair beside the light skin black
            if grown.get('ear_edge'):       # ear_edge=((row of the ear, column of head_left),...): there the hair under the ear ends, slanting from the top of the root of the ear backwards, as head_rear shows it
                h_=curve(Y,c.side_y); u_=(h_-er.free[:,1].min())/np.ptp(er.free[:,1]); k_=smooth(z-np.interp(u_,*np.array(grown['ear_edge'],float).T)+5*np.sin((h_+.8*z)*.55)*np.sin((h_+.8*z)*.21+1)+3*np.sin((h_+.8*z)*1.3+2),-9,13)
                if rv: q_=V['rear']; far_=smooth(q_[2],.35,.55)*fold[M]*read(rv.ok,q_[0],q_[1])*(1-smooth(z-np.interp(u_,*np.array(grown['ear_edge'],float).T),12,34)); late_=((under_,k_*fold[M]),(read(h['rear'].data,q_[0],q_[1]),far_)); print('hairline behind the ears from head_rear:',int((far_>.5).sum()),'texels')
        pics=[(a_,b_*(1-fold)) for a_,b_ in pics]; pics.append((inpaint(col,(fold>.01).astype(np.float32)),fold*2))
    if tm and tm['tone']: i_,j_=names['front'],names['left']; pics[j_]=(temple.tone(tm,pics[i_][0],vals['front'],pics[j_][0],vals['left'],M,seen_),pics[j_][1])
    lw=lowview(reg,relief)
    if lw:
        # under the jaw: the picture from below
        k=(ny<-.1)&(ly>860); uv=lw(X[k,:3]); face=np.maximum(-ny[k]*np.sin(np.radians(40))+nz[k]*np.cos(np.radians(40)),0); w=np.zeros((H,W),np.float32); col=np.zeros((H,W,3),np.float32); j=np.zeros(len(x),np.float32); j[k]=30*smooth(-ny[k],.3,.62)*smooth(ly[k],880,940)*face**2*(.05+read(lw.seen,uv[:,0],uv[:,1])); cc=np.zeros((len(x),3),np.float32); cc[k]=read(lw.full,uv[:,0],uv[:,1]); w[M]=j; col[M]=cc; v_=np.zeros((H,W),np.float32); v_[M]=k; pics.append((inpaint(col,v_),w))
    if hd and 'fold' in hd:
        # crown: seen from above, the hair of the back picture folded over at the whorl
        e_=np.degrees(e); zb=Z0-R*np.cos(np.radians(68)); vv=hd['fold']+np.abs(z-zb); col=np.zeros((H,W,3),np.float32); w=np.zeros((H,W),np.float32); col[M]=read(h['back'].data,c.back_axis-x,vv); w[M]=40*smooth(e_,58,70); pics.append((col,w))
    if shell and c.shell.get('grown'):      # where there is hair, only pictures that show hair there (not an ear in front of it)
        a_=hs/fs
        for i,mm in seen.items(): pics[i][1][M]*=1-.997*smooth(a_,.45,.75)*(1-smooth(mm,.15,.6))
        # undersides and other places nobody sees: from the surroundings
        best=np.max([np.maximum(f_[2],0)*(sm>.5) for f_,sm in ((V[n_],seen[i_]) for n_,i_ in names.items() if i_ in seen)]+[up*1.],0); dark=np.zeros((H,W),np.float32); dark[M]=(a_>.6)*(best<g_dark); blind=grow(dark,5)*M*(fold<.5)
    out=blend(pics); total=sum(w for _,w in pics)
    if shell and c.shell.get('grown'): fill_=inpaint(out,((blind<.5)&M).astype(np.float32)); out=mix(out,fill_,soft(blind,3))
    if late_:       # only put on when ears and hair tips are finished (portrait.fit): both measure the painted head
        q_=out[M]
        for a_ in late_: q_=mix(q_,*a_)
        yy,xx=np.nonzero(M); k_=fold[M]>0; model.late_=(yy[k_]+t_,xx[k_]+l_,q_[k_].clip(0,255).astype('uint8'))
    if bare_: out[M]=mix(out[M],*bare_)
    if grown and grown.get('specks'):      # grey-white flecks wider than a strand, remains of the background between the tufts
        q_=np.zeros((H,W),np.float32); q_[M]=ly<232; e_=(out.min(-1)>176)&(out.max(-1)-out.min(-1)<50)&(q_>.5); e_=np.asarray(Image.fromarray(e_.astype('uint8')*255).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(13))); e_=(e_>0).astype(np.float32); print('flecks:',int(e_.sum()),'px'); out=mix(out,inpaint(out,(e_<.5)*M.astype(np.float32)),soft(e_,2)) if e_.any() else out
    # nowhere bare skin: from the surroundings
    hole=np.clip(total*60,0,1)*M; out=inpaint(out,(hole>.5).astype(np.float32))
    if shell:
        al=np.minimum(al/aw,least)*(1-rim); orig/=aw[:,None]; am=np.zeros((H,W),np.float32); am[M]=al; ob_=np.zeros((H,W,3),np.float32); ob_[M]=orig; near=soft(grow((am>.5).astype(np.float32),c.shell.get('root',25)),6); k=smooth(am,.03,.4)*near*(0 if c.shell.get('grown') else 1)
        # deep under the hair: its own colour, dark
        out=mix(out,ob_,k); solid=inpaint(ob_,((am>.8)&M).astype(np.float32)); model.hairline=(am,out.copy() if c.shell.get('paint') else mix(solid,ob_,smooth(am,.55,.85)),box)
    A8=model.atlas; yy,xx=np.nonzero(grow(M.astype(np.float32),15)>.5); A8.pixels[yy+t_,xx+l_,:3]=out[yy,xx].clip(0,255).astype('uint8'); yy,xx=np.nonzero(M); A8.pixels[yy+t_,xx+l_,:3]=out[M].clip(0,255).astype('uint8'); A8.mask[yy+t_,xx+l_]=True; return ob

def onward(c,D,n,t,x,z,Y,v,share,below,most):
    """rows of the front or back picture for the top of the hair. Seen from there the flat top is a line: read straight it would be stretched to stripes. D, n, t = the finished head"""
    use=np.zeros(len(D),bool); use[np.unique(t)]=True; use&=(D[:,1]<c.landmarks['foreheadMid'][1])&(n[:,1]>.05); q=D[use]; ny=n[use,1]; sg=1 if v=='front' else -1; X=np.arange(-300,301,25.); Z=np.arange(150,960,10.); G=np.zeros((len(X),len(Z)))
    for i,b in enumerate(X):
        k=np.abs(np.abs(q[:,0])-abs(b))<22; w_=np.exp(-((q[k,2][:,None]-Z[None])/14)**2)+1e-9; G[i]=(smooth(ny[k],.5,.9)[:,None]*w_).sum(0)/w_.sum(0) if k.any() else 0
    C=np.cumsum((G[:,::-1] if sg>0 else G)*10.,1); C=C[:,::-1] if sg>0 else C; i=((x+300)/25).clip(0,len(X)-1.001); j=((z-150)/10).clip(0,len(Z)-1.001); a,b=i.astype(int),j.astype(int); f,g=i-a,j-b; d=(C[a,b]*(1-f)+C[a+1,b]*f)*(1-g)+(C[a,b+1]*(1-f)+C[a+1,b+1]*f)*g
    m=matte(c.name,v)>.7; top=np.array([np.nonzero(r)[0].min() if r.any() else 400. for r in m.T]); top=np.convolve(np.pad(np.minimum(top,400),10,mode='edge'),np.ones(21)/21,'valid')+below; col=(x+c.skull_axis) if v=='front' else c.back_axis-x; T_=np.interp(col,np.arange(len(top)),top); r=(Y if v=='front' else curve(Y,c.rear_y))-share*d; r=T_+np.abs(r-T_); return np.minimum(r,np.maximum(Y,most))

def clean(c,P,v):
    """picture whose hair next to the background has only the colour of solid strands"""
    if not hasattr(P,'clean_'):
        m=matte(c.name,v); bg=grow((~P.mask).astype(np.float32),c.shell['grown']['clean']); k=soft(bg*(m>.03)*(classes(c.name,v)!=3),3); P.clean_=mix(P.data,inpaint(P.data,(m>.88).astype(np.float32)),k)
    return P.clean_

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
    c=reg.c; h=reg.head; l_,t_,r_,b_=box; W,H=r_-l_,b_-t_; data=np.column_stack([reg.portrait(p),n,attr]); A=np.zeros((H,W,8),np.float32); M=np.zeros((H,W),bool)
    for x,y,tri,s,w in fragments(uv-[l_,t_],t): k=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,q=tri[k].T; s=s[k][:,None]; w=w[k][:,None]; A[y[k],x[k]]=data[a]*(1-s-w)+data[b]*s+data[q]*w; M[y[k],x[k]]=True
    X=A[M]; x,y,z=X[:,:3].T; N=unit(X[:,3:6]); nx,ny,nz=N.T; a,f=np.mod(X[:,6]+np.pi,2*np.pi)-np.pi,X[:,7]; near=np.abs(x); er=own.get(c); R=ring(a); V=[]
    def skin(v,hair=False,k=11):
        m=matte(c.name,v); cl=classes(c.name,v); g=((cl==2)|(cl==3))&(m<.06); g|=(m>.4) if hair else False
        if v=='left' and er: Yg,Xg=np.mgrid[0:g.shape[0],0:g.shape[1]]; g=g&(er.ratio(Xg,Yg)>1.12)
        return shrink((g&h[v].mask).astype(np.float32),k)
    if not hasattr(reg,'neck_'): neck_colour(reg)
    ax,_,jr,chin,bot,plate,_=reg.neck_; L=np.arange(len(jr)); fm=skin('front'); fm=fm*(np.arange(len(fm))[:,None]>jr[None]+14); V.append(('front',plate,fm,x+c.skull_axis,y,np.maximum(nz,0)**2*(1+(getattr(c,'neck_front',1.)-1)*smooth(nz,.42,.85))))
    lw=lowview(reg)
    if lw: u=lw(X[:,:3]); V.append(('low',lw.full,lw.seen,u[:,0],u[:,1],3*smooth(nz,.1,.6)*np.maximum(-ny*np.sin(np.radians(40))+nz*np.cos(np.radians(40)),0)))
    V.append(('left',h['left'].data,skin('left'),z,curve(y,c.side_y),np.abs(nx)**3*1.5)); V.append(('back',h['back'].data,skin('back',True),c.back_axis-x,curve(y,c.rear_y),3*smooth(-nz,.6,.9)))
    rv=rear.get(reg)
    if rv: u=rv(X[:,:3]); V.append(('rear',rv.plate.data,skin('rear',True)*rv.ok,u[0],u[1],3*smooth(rv.face(X[:,:3],N),.75,.95)*smooth(near,10,60)))
    if getattr(c,'neck_shadow',0):      # shadow of the collar at the edges of the neck: not from there
        def lit(P,m): L=P[...,:3].mean(-1); q=m>.5; med=np.median(L[q]) if q.any() else 0; g=(L<c.neck_shadow*med)&(np.abs(np.arange(P.shape[1])-c.skull_axis)>110)[None]; g=np.asarray(Image.fromarray(g.astype('uint8')*255).filter(ImageFilter.MinFilter(11)).filter(ImageFilter.MaxFilter(11)))>0; return m*(1-soft((np.asarray(Image.fromarray((g&(m>.02)).astype('uint8')*255).filter(ImageFilter.MaxFilter(25)))>0).astype(np.float32),3.))
        V=[(v,P,lit(P,m) if v in('front','low') else m,uu,vv,w) for v,P,m,uu,vv,w in V]
    pics=[]; note=[]
    for v,P,m,uu,vv,w in V:
        inn=(uu>1)&(uu<P.shape[1]-2)&(vv>1)&(vv<P.shape[0]-2); g=read(soft(m,3.),uu,vv)*inn; ok=g>.97; w=w*np.clip(g*1.4-.4,0,1); low=fblur(inpaint(P,(m>.5).astype(np.float32)),10); hair=v in('back','rear'); hm=read(matte(c.name,v),uu,vv)>.1 if hair else np.zeros(len(uu),bool)
        s=ok&(w>.05)&~hm&(f<.45); q=np.exp(-(f/.2)**2)*w; off=((R-read(low,uu,vv))*(q*s)[:,None]).sum(0)/max((q*s).sum(),1e-6) if s.sum()>300 else np.zeros(3)
        off=off*float(getattr(c,'neck_match',1.))      # neck_match: 1 = brought to the tone of the dark underside of the jaw, 0 = colours of the pictures
        if s.sum()<=300 and v!='front': w=w*0
        col=np.zeros((H,W,3),np.float32); wt=np.zeros((H,W),np.float32); val=np.zeros((H,W),np.float32); col[M]=read(P,uu,vv)+off*(1-hm)[:,None]; wt[M]=w; val[M]=ok; note.append(f'{v} {(w>.05).mean():.0%} {off.round().astype(int)}'); pics.append((inpaint(col,val),wt+1e-6*val))
    out=blend(pics,6); total=sum(w for _,w in pics); print('neck from',', '.join(note)); known=np.zeros((H,W),np.float32); known[M]=np.clip(total[M]*30,0,1); fill_=inpaint(out,(known>.5).astype(np.float32)); out=mix(out,fill_,soft(1-known,3)*(known<.999))
    # where no picture shows skin the pores are missing: those of the front, mirrored
    q=np.zeros((H,W),np.float32); q[M]=1-known[M]; gx=np.zeros((H,W,3),np.float32); x2=ax+np.mod(near*1.1,150)*np.sign(x+1e-6)*.9; y2=np.interp(x2,L,jr)+40+np.abs(np.mod(f*260,2*max(bot-chin-60,30))-max(bot-chin-60,30)); gx[M]=(read(plate,x2,y2)-read(fblur(plate,9),x2,y2))*.9; gx=gx.clip(-14,14) if getattr(c,'neck_ring',False) else gx; out=out+gx*soft(q,4)[...,None]
    # the seam to the head: what is left of the difference, fading downwards
    o=out[M]; lowo=fblur(inpaint(out,M.astype(np.float32)),7)[M]; e=f<.035; bins=np.linspace(-np.pi,np.pi,61); i=np.clip(np.digitize(a[e],bins)-1,0,59); d=np.stack([np.bincount(i,(R[e]-lowo[e])[:,k],60)/np.maximum(np.bincount(i,minlength=60),1) for k in range(3)],1); g=np.array([1,2,3,2,1])/9; mid=(bins[1:]+bins[:-1])/2; hb=getattr(reg,'ring_hair_',None)
    if hb is not None: ok_=np.array([np.abs(np.angle(np.exp(1j*(hb-m_)))).min()>.13 if len(hb) else True for m_ in mid]); d=np.column_stack([np.interp(mid,mid[ok_],d[ok_,k],period=2*np.pi) for k in range(3)]); g=np.array([0,1,2,1,0])/4      # not from the places where hair lies on the seam
    d=np.stack([np.convolve(np.pad(d[:,k],2,mode='wrap'),g,'valid') for k in range(3)],1); D=np.column_stack([np.interp(a,mid,d[:,k],period=2*np.pi) for k in range(3)]); print('neck: seam to the head differed by',np.abs(d).mean(0).round(1)); o=o+D*np.exp(-(f/getattr(c,'neck_fade',.3 if hb is None else .4))**2)[:,None]; out[M]=o
    k=(f>.7)&(f<1.05)&(np.cos(a)>.75); model.neck_tone=np.median(o[k],0) if k.sum()>500 else None
    A8=model.atlas; yy,xx=np.nonzero(grow(M.astype(np.float32),9)>.5); full=inpaint(out,M.astype(np.float32)); A8.pixels[yy+t_,xx+l_,:3]=full[yy,xx].clip(0,255).astype('uint8'); A8.mask[yy+t_,xx+l_]=True; yy,xx=np.nonzero(M); A8.pixels[yy+t_,xx+l_,:3]=out[M].clip(0,255).astype('uint8')
