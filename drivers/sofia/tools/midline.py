"""The middle line of the face, forehead - nose - lips - chin - throat - collar, exactly on the outline of head_left (all characters).

head_front gives no depth and the landmarks give it at a dozen points only: between them the profile runs straight (sharp ridge of the nose, steps under it, polygons at the lips), and
the skin under the chin runs diagonally from the chin to the collar. Here the outline of the finished head (parts Portrait and Neck) is traced from the side like the outline of the
picture, both lines are matched point by point, and the model is moved by the difference. Heights stay those of the model (head_front, nose_up, face_up): only the shape is taken over.
Sideways the change fades out, so the front view stays and the 34 view changes by the same fraction of a millimetre.

Hook: portrait.py, last line of fit():   if getattr(cfg,'midline',None): import midline; midline.hook(model,reg)
driver.py: midline=1 or midline=dict(wide=((where, full, gone), ...), fine=3., heights=0., brow=1, lips=1, end=None, size=1.)
  size    how much larger head_left is taken than head_front: (mm per px that outline.py prints) / (scale in the build log), if the two heads differ in size
  wide    where the change is full and where it is gone, mm from the middle; places: forehead glabella radix bridge tip subnasal lips lipBase chin under throat
  fine    longest edge of a triangle near the middle line in mm (rounds the outline); 0 = no new triangles
  heights share of the difference in height that is taken over as well (0 = front view stays exactly)
"""
import json
from surface import *
CACHE=Path(__file__).resolve().parent/'cache'
WIDE=dict(forehead=(16,48),glabella=(9,26),radix=(5,14),bridge=(4,13),tip=(6,19),subnasal=(5,17),lips=(11,32),lipBase=(12,32),chin=(12,38),under=(14,46),throat=(16,52))
STEP=8,((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))      # (column, row) clockwise from the right, as seen in the picture

def trace(m,row,stop,most=20000):
    """right-hand outline of a mask from its outermost pixel in `row` downwards, until stop(column,row)"""
    m=np.pad(m,1); D=STEP[1]; x,y=int(np.nonzero(m[row+1])[0].max()),row+1; b=0; out=[]
    for _ in range(most):
        out.append((x-1,y-1))
        if len(out)>30 and stop(x-1,y-1): break
        for k in range(1,9):
            i=(b+k)%8
            if m[y+D[i][1],x+D[i][0]]:
                px,py=x+D[(i-1)%8][0],y+D[(i-1)%8][1]; x,y=x+D[i][0],y+D[i][1]; b=D.index((px-x,py-y)); break
        else: break
    return np.array(out,float)

def even(p,step=.5,soft=.6):
    """line with points every `step` mm, smoothed over `soft` mm; doubling back (hairs, lashes) is cut off"""
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; t=np.arange(0,s[-1],step/4); q=np.column_stack([np.interp(t,s,p[:,i]) for i in(0,1)]); k=np.arange(-40,41)*step/4; g=np.exp(-k**2/2/soft**2); g/=g.sum()
    q=np.column_stack([np.convolve(np.r_[2*q[0,i]-q[40:0:-1,i],q[:,i],2*q[-1,i]-q[-2:-42:-1,i]],g,'valid') for i in(0,1)]); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; t=np.arange(0,s[-1],step); return np.column_stack([np.interp(t,s,q[:,i]) for i in(0,1)])

def picture(c,brow=True):
    """outline of head_left in mm (depth, height), from the hairline to the collar. Height: rows of the picture at their true size, level with the eyes of the model"""
    from PIL import Image
    im=np.asarray(Image.open(Path(c.root)/'head_left.png').convert('RGB')).astype(int); fig=~outside(np.abs(im-im[4,4]).max(-1)<=30); cl=np.asarray(Image.open(CACHE/f'masks/{c.name}_left_class.png')); L=c.landmarks; er=L['outerEye'][1]; el=float(curve(er,c.side_y)); last=lambda r: int(np.nonzero(fig[r])[0].max())
    r=int(el); face=np.isin(cl,(2,3,5))
    while r>60 and face[r-1,last(r-1)-6:last(r-1)-1].any(): r-=1
    r=min(r+14,int(el)-40); end=lambda x,y: (cl[max(y-2,0):y+3,max(x-5,0):x+1]==4).any() or y>1245
    p=trace(fig,r,end); s=abs(float(c.scale[0])); y0=float(c.origin[1])+s*(el-er); mm=np.column_stack([float(c.origin[2])+s*p[:,0],y0-s*p[:,1]])
    if brow:        # hairs of the brows stand out in front of the skin: straight through below them
        dark=im.sum(-1)<330; k=(p[:,1]>el-130)&(p[:,1]<el+5); bad=k&np.array([dark[int(b),max(int(a)-9,0):int(a)-1].mean()>.3 for a,b in p]); bad=np.convolve(bad,np.ones(25),'same')>0; bad&=k
        if bad.any() and not bad.all(): i=np.arange(len(p)); mm=np.column_stack([np.interp(i,i[~bad],mm[~bad,j]) for j in(0,1)]); print(f'outline of head_left: {bad.sum()} px of brow left out')
    return even(mm,soft=.7),(y0,s)

def outline(P,T,top,bottom,back,res=6.):
    """the same line of the model: P in mm, T triangles"""
    from PIL import Image,ImageDraw
    y1=top+12; z0=back; w,h=int((P[:,2].max()-z0+4)*res),int((y1-bottom+30)*res); im=Image.new('L',(w,h)); D=ImageDraw.Draw(im); q=np.column_stack([(P[:,2]-z0)*res,(y1-P[:,1])*res]); t=T[(P[T,2].max(1)>z0)&(P[T,1].min(1)<y1)&(P[T,1].max(1)>bottom-30)]
    for a in q[t].reshape(-1,6): D.polygon(a.tolist(),fill=1,outline=1)
    m=np.asarray(im)>0; row=int((y1-top)*res); p=trace(m,row,lambda x,y: y>=int((y1-bottom)*res) or x<3); return np.column_stack([z0+p[:,0]/res,y1-p[:,1]/res])

def match(A,B,turn=14.):
    """dynamic time warping: for every point of A the mean of the points of B that belong to it (place and direction)"""
    d=lambda p: unit(np.gradient(p,axis=0)); a,b=d(A),d(B); C=((A[:,None]-B[None])**2).sum(-1)+turn*(1-a@b.T); n,m=C.shape; S=np.full((n+1,m+1),np.inf); S[0,0]=0; F=np.zeros((n,m),np.int8)
    for k in range(n+m-1):      # along the diagonals
        i=np.arange(max(0,k-m+1),min(n,k+1)); j=k-i; q=np.stack([S[i,j],S[i,j+1]+.25,S[i+1,j]+.25]); f=q.argmin(0); F[i,j]=f; S[i+1,j+1]=C[i,j]+q[f,np.arange(len(i))]
    i,j=n-1,m-1; s=np.zeros((n,2)); c=np.zeros(n)
    while i>=0 and j>=0:
        s[i]+=B[j]; c[i]+=1; f=F[i,j]; i,j=i-(f!=2),j-(f!=1)
    return s/np.maximum(c,1)[:,None]

def places(c,y_of):
    """height of the named places in the model"""
    L=c.landmarks; r=dict(forehead=L['forehead'][1],glabella=L['glabella'][1],radix=L['radix'][1],bridge=L['bridge'][1],tip=L['tip'][1],subnasal=L['subnasal'][1],lips=(L['cupid'][1]+L['lipSeam'][1])/2,lipBase=L['lipBase'][1],chin=L['chin'][1],under=L['chinTip'][1]+6); r['throat']=r['under']+50; return {k:y_of(v) for k,v in r.items()}

def flat(p,t,sel,keep,strength=.06):
    """thin plate through the old points: new points in the middle of an edge come out onto the curve"""
    _,first,key=np.unique(p.round(4),axis=0,return_index=True,return_inverse=True); key=key.ravel(); T=key[t]; q=p[first].copy(); on=np.zeros(len(q),bool); on[key[sel]]=True; old=np.zeros(len(q),bool); old[key[keep]]=True
    T=T[on[T].any(1)]; use=np.unique(T); m=np.full(len(q),-1); m[use]=np.arange(len(use)); E=np.unique(np.sort(m[T][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); n=len(use); A=np.zeros((n,n)); A[E[:,0],E[:,1]]=A[E[:,1],E[:,0]]=1; A=A/np.maximum(A.sum(1),1)[:,None]; Lp=np.eye(n)-A
    inner=on[use]; R=Lp[inner]; w=np.where(~inner,1e3,np.where(old[use],strength*20,strength*.02)); x=np.linalg.solve(R.T@R+np.diag(w),w[:,None]*q[use]); nn=normals(p,t)[first][use]; d=x-q[use]; d=nn*(d*nn).sum(1)[:,None]; q[use]+=d*inner[:,None]; return q[key]

def fit(P,T,N,X,c,o,fixed,box=None):
    """P points in mm, T triangles, X further values of the points (split along), fixed: points that must not be split (seams to other parts) -> new P, T, X, N, report"""
    s=abs(float(c.scale[0])); B,(y0,_)=picture(c,o.get('brow',1)); up=lambda r: float(c.origin[1])-s*r; W={**WIDE,**dict((k,(a,b)) for k,a,b in o.get('wide',()))}; back=float(np.min(B[:,0]))-25; top,bottom=float(B[0,1]),float(B[-1,1]); chin=up(c.landmarks['chinTip'][1])
    if o.get('end'): bottom=max(bottom,o['end'])
    line=lambda P_,T_: even(outline(P_,T_,top,bottom,back)); rep=[]; A=line(P,T)
    k_=o.get('size',1.); k_=tuple(k_) if isinstance(k_,(tuple,list)) else (k_,k_)      # (height, depth): the front picture may ask for other heights than the side picture has for the same depth
    if k_!=(1.,1.):      # the head in head_left is smaller than the one in head_front: then the relief has to grow with the heights, or nose and throat come out too flat
        ye=up(c.landmarks['outerEye'][1]); f_=lambda p: p[:int(np.argmin(np.where(p[:,0]>p[:,0].max()-45,p[:,1],9e9)))+1]; B=np.column_stack([B[:,0]*k_[1],ye+(B[:,1]-ye)*k_[0]]); n_=len(f_(B)); B[n_:,0]=B[n_-1,0]+(B[n_:,0]-B[n_-1,0])*k_[0]/k_[1]; b_=f_(B); b_=b_-[b_[:,0].max()-A[:,0].max(),0]; m_=match(b_,f_(A)); w_=np.arange(len(b_))>20; B[:,0]-=(B[:,0].max()-A[:,0].max())-float(np.median((m_-b_)[w_,0])); back=float(np.min(B[:,0]))-25; top,bottom=float(B[0,1]),float(B[-1,1]); A=line(P,T); rep.append(f'head_left taken {k_[0]:.3f} times as high and {k_[1]:.3f} times as deep')
    # heights: how much higher the picture shows nose, lips and chin than the model, evened out
    # the chin keeps the height it has from the front (lift)
    face=lambda p: p[:int(np.argmin(np.where(p[:,0]>p[:,0].max()-45,p[:,1],9e9)))+1]      # as far as the lowest point of the chin
    a,b=face(A),face(B); M=match(a,b); dy=M[:,1]-a[:,1]; g=np.exp(-((np.arange(len(a))[:,None]-np.arange(len(a))[None])*.5)**2/2/9.**2); dy=(g@dy)/g.sum(1); share=o.get('heights',0.); ys=np.r_[a[:,1]+dy]; order=np.argsort(ys); lift=lambda y: np.interp(y,ys[order],dy[order])*(1-share*smooth(y,chin+5,chin+22)); B0=B.copy(); B=np.column_stack([B[:,0],B[:,1]-lift(B[:,1])]); pl=places(c,up); tipz=a[a[:,0].argmax()]; rep.append('heights, picture minus model (mm): '+', '.join(f'{k} {np.interp(v,a[::-1,1],dy[::-1]):+.1f}' for k,v in pl.items() if k in('radix','tip','subnasal','lips','chin')))
    names=[k for k in WIDE]; hy=np.array([pl[k]-0 for k in names]); lo=np.array([W[k][0] for k in names],float); hi=np.array([W[k][1] for k in names],float); order=np.argsort(hy); wide=lambda y: (np.interp(y,hy[order],lo[order]),np.interp(y,hy[order],hi[order]))
    near=lambda P_,A_: np.sqrt(((P_[:,None,1:]-np.column_stack([A_[:,1],A_[:,0]])[None])**2).sum(-1))
    def zone(P_,A_,r=26.):
        k=np.nonzero((np.abs(P_[:,0])<60)&(P_[:,2]>back)&(P_[:,1]<top+20)&(P_[:,1]>bottom-40))[0]; return k,near(P_[k],A_[::2])
    # still=(share at the nose, share at mouth and chin): heights that stay as painted from the front, only the depth changes there; below the chin everything moves
    sn,sm=o.get('still',(0.,0.)); still=lambda y: (sm+(sn-sm)*smooth(y,pl['subnasal']-4,pl['subnasal']+1))*smooth(y,chin+4,chin+12)
    if o.get('fine',3.):
        L=o.get('fine',3.); n0=len(P)
        for r_ in range(2):
            k,D=zone(P,A); sel=np.zeros(len(P),bool); l_,h_=wide(P[k,1]); sel[k]=(np.abs(P[k,0])<np.minimum(h_,13))&(D.min(1)<9)&(P[k,1]>chin-8)&(P[k,1]<pl['glabella']+4); sel&=~np.r_[fixed,np.zeros(len(P)-len(fixed),bool)]; nk=np.zeros(len(P),bool); nk[k]=(np.abs(P[k,0])<22)&(D.min(1)<9)&(P[k,1]<chin-8)&(P[k,1]>bottom-4); sel=sel|(nk&(X[:,-1]>.5)&~np.r_[fixed,np.zeros(len(P)-len(fixed),bool)]); n1=len(P); G=np.column_stack([P,N,X]); G,T,_=skin_finer(G,T,sel,np.column_stack([P[:,:2]*np.where(X[:,-1:]>.5,.6,1.),P[:,2]*np.where(X[:,-1]>.5,.6,1.)]),L); P,N,X=G[:,:3],unit(G[:,3:6]),G[:,6:]
            if len(P)==n1: break
        keep=np.arange(len(P))<n0; k,D=zone(P,A); sel=np.zeros(len(P),bool); l_,h_=wide(P[k,1]); sel[k]=(np.abs(P[k,0])<np.minimum(h_,15)+1)&(D.min(1)<10)&(((P[k,1]>chin-10)&(P[k,1]<pl['glabella']+6))|(X[k,-1]>.5)); sel[:len(fixed)]&=~fixed; P_=flat(P,T,sel,keep)-P; P=P+P_*np.column_stack([1-still(P[:,1]),1-still(P[:,1]),np.ones(len(P))]); rep.append(f'{len(P)-n0} points more near the middle line')
    fixed=np.r_[fixed,np.zeros(len(P)-len(fixed),bool)]; P0=P.copy(); first=None; LM=c.landmarks; J_=np.array(sorted((float(c.origin[2])+s*LM[k][2],s*abs(LM[k][0])) for k in('jawCorner','mandible','chinSide'))+[(float(c.origin[2])+s*LM['chinTip'][2]+2,s*40)])      # half width between the edges of the jaw, over the depth
    if getattr(c,'jaw_front',None): J_=jawedge(P,X[:,-1],pl,c); rep.append('edge of the jaw, depth and half width (mm): '+' '.join(f'{a:.0f}:{b:.0f}' for a,b in J_[::3]))
    for it in range(8):
        A=line(P,T); M=match(A,B); d=M-A; e=gap(A,B); first=e if first is None else first; g=np.exp(-((np.arange(len(A))[:,None]-np.arange(len(A))[None])*.5)**2/2/(2.4 if it<4 else 1.2)**2); d=(g@d)/g.sum(1)[:,None]
        d*=(smooth(np.arange(len(A))*.5,0,14))[:,None]; k,D=zone(P,A); w=np.exp(-(D**2-D.min(1,keepdims=True)**2)/2/2.**2); f=reach(A[::2],P[k],wide,J_); v=((w*f)@d[::2])/w.sum(1)[:,None]; f=(1-smooth(D.min(1),16,34))*smooth(P[k,1],bottom-26,bottom+2); P=P.copy(); P[k,2]+=.8*v[:,0]*f; P[k,1]+=.8*v[:,1]*f*(1-still(P[k,1]))
    if o.get('lips',1): P,r_=lips(P,T,pl); rep.append(r_)
    if getattr(c,'jaw_front',None):
        import jaw; zc=float(c.origin[2])+s*LM['chinTip'][2]; t_=T[(X[T,-1]<.5).all(1)]; R_=lambda p: jaw.radius(np.column_stack([p[:,0],pl['subnasal']-(p[:,1]+(zc-p[:,2])*np.tan(np.radians(jaw.opts(c)['tilt']))),p[:,2]]),t_,0.,zc-72); rep.append('edge of the jaw from the front, moved by this by angle 0..90 (mm): '+' '.join('%+.1f'%q for q in (R_(P)-R_(P0))[::6]))
    A=line(P,T); e=gap(A,B); rep.append('outline against head_left (mm): before mean %.2f, largest %.1f; after mean %.2f, largest %.1f'%(first.mean(),first.max(),e.mean(),e.max())); mv=np.linalg.norm(P-P0,axis=1); nn=normals(P,T); f=smooth(mv,.02,.3)[:,None]; f=np.maximum(f,(np.arange(len(P))>=len(fixed))[:,None]*1.); near_=np.zeros(len(P)); k,D=zone(P,A); l_,h_=wide(P[k,1]); near_[k]=(1-smooth(np.abs(P[k,0]),h_-4,h_+2))*(1-smooth(D.min(1),12,20))*smooth(P[k,1],chin-60,chin-20)*(1-smooth(P[k,1],pl['glabella'],pl['glabella']+15)); N=unit(mix(N,nn,np.maximum(f[:,0],near_)))
    return P,T,X,N,rep,(A,B,B0)

def reach(A,P,wide,J):
    """how much of the change at every point of the outline A reaches every point P: fading out sideways; under the chin only between the edges of the jaw, which are seen from the front"""
    low=int(np.argmin(np.where(A[:,0]>A[:,0].max()-45,A[:,1],9e9))); i=np.arange(len(A)); under=smooth(i,low-4,low+4); corner=low+int(np.argmax((A[low:,0]<A[low,0]-20)&(A[low:,1]<A[low,1]-4))) if low<len(A)-2 else low; neck=smooth(i,corner-3,corner+9); lo,hi=wide(A[:,1]); x=np.abs(P[:,0])[:,None]; e=.95*np.interp(P[:,2],J[:,0],J[:,1])[:,None]
    h=hi[None]*(1-under*(1-neck))+np.minimum(hi[None],e)*under*(1-neck); l=np.minimum(lo[None],.45*h); return 1-smooth(x,l,h)

def jawedge(P,part,pl,c):
    """half width between the edges of the jaw over the depth, measured at the model as jaw_front has left it (seen from the front like head_front)"""
    import jaw; from costume import gauss
    zc=float(c.origin[2])+abs(float(c.scale[0]))*c.landmarks['chinTip'][2]; x=np.abs(P[:,0]); v=pl['subnasal']-(P[:,1]+(zc-P[:,2])*np.tan(np.radians(jaw.opts(c)['tilt']))); a=np.degrees(np.arctan2(v,x)); r=np.hypot(x,v); k=np.nonzero((part<.5)&(v>0)&(P[:,2]>zc-75))[0]; q=[]
    for i in range(12,88,3):
        s=k[np.abs(a[k]-i)<4]
        if len(s): o=s[np.argsort(-r[s])[:5]]; q.append((np.median(P[o,2]),np.median(x[o])))
    q=np.array(q); q=q[np.argsort(q[:,0])]; x_=np.minimum.accumulate(q[:,1]); return np.column_stack([q[:,0],np.maximum(gauss(x_,1.),9.)])

def lips(P,T,pl):
    """no slit between the lips from the side: the hidden edge of the lower lip goes up behind the upper one"""
    k=np.nonzero((np.abs(P[:,0])<3)&(np.abs(P[:,1]-pl['lips'])<14)&(P[:,2]>P[:,2].max()-45))[0]; c_=np.bincount(T.ravel(),minlength=len(P)); m=k[c_[k].argmax()]
    if c_[m]<14: return P,'lips: no cavity found'
    r=np.setdiff1d(np.unique(T[(T==m).any(1)]),[m]); x=P[r,0]; q=np.nonzero(np.isin(T,r).sum(1)>=2)[0]; mid=np.array([np.median(P[r[np.abs(x-a)<4],1]) for a in x]); hi=arcs(P,T,m,r); hi=P[r,1]>mid if hi is None else hi; up,lo=r[hi],r[~hi]; order=np.argsort(P[up,0]); xu=P[up][order]; want=np.interp(P[lo,0],xu[:,0],xu[:,1])+.5; f=1-smooth(np.abs(P[lo,0]),np.abs(x).max()*.75,np.abs(x).max()*.97); d=np.maximum(want-P[lo,1],0)*f; P=P.copy(); P[lo,1]+=d; P,g=groove(P,T,m,up,lo); return P,f'lips: lower edge up to {d.max():.1f} mm higher behind the upper one, groove in front of it closed by up to {g:.1f} mm'

def arcs(P,T,m,r):
    """the edge around the cavity in its own order, cut at the two corners of the mouth: True for the upper lip"""
    t=T[(T==m).any(1)]; N={}
    for a in t: p,q=[int(v) for v in a if v!=m]; N.setdefault(p,[]).append(q); N.setdefault(q,[]).append(p)
    if any(len(v)!=2 for v in N.values()): return None
    w=[int(r[0])]; last=None
    while 1:
        n=[v for v in N[w[-1]] if v!=last]; last=w[-1]
        if not n or n[0]==w[0]: break
        w.append(n[0])
    if len(w)!=len(r): return None
    w=np.array(w); w=np.roll(w,-int(P[w,0].argmin())); e=int(P[w,0].argmax()); a,b=w[:e+1],w[e+1:]
    if not len(b): return None
    x=np.linspace(P[w,0].min()*.6,P[w,0].max()*.6,9); h=lambda k: np.interp(x,*P[k][np.argsort(P[k,0])][:,:2].T).mean(); return np.isin(r,a if h(a)>h(b) else b)

def groove(P,T,m,up,lo):
    """in front of the hidden edges the lips still leave a groove open to the side: the top of the lower lip goes up to the underside of the upper one, never lower than the edge that is seen from the front"""
    half=np.abs(P[np.r_[up,lo],0]).max()*.85; near=(np.abs(P[:,0])<half)&(np.abs(P[:,1]-P[lo,1].mean())<9)&(P[:,2]>P[np.r_[up,lo],2].min()-1); near[m]=False; t=T[near[T].all(1)]
    def side(seed):
        s=np.zeros(len(P),bool); s[seed]=True; s&=near
        while 1:
            n=s.sum(); s[t[s[t].any(1)]]=True
            if s.sum()==n: return s
    U,L=side(up),side(lo)
    if (U&L).any(): return P,0.
    A=P[t[U[t].all(1)]][:,:,[0,2,1]]; e1,e2=A[:,1]-A[:,0],A[:,2]-A[:,0]; D=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]; ok=np.abs(D)>1e-9; A,e1,e2,D=A[ok],e1[ok],e2[ok],D[ok]; Q=P.copy(); top=0.
    for i in np.nonzero(L)[0]:
        x,y,z=P[i]; w=np.array([x,z])-A[:,0,:2]; a=(w[:,0]*e2[:,1]-w[:,1]*e2[:,0])/D; b=(e1[:,0]*w[:,1]-e1[:,1]*w[:,0])/D; h=(a>-.02)&(b>-.02)&(a+b<1.02); c=np.nonzero(U&(np.abs(P[:,0]-x)<1.2))[0]
        if not h.any() or not len(c): continue
        under=(A[:,0,2]+a*e1[:,2]+b*e2[:,2])[h].min(); tip=c[P[c,1].argmin()]
        if z>P[tip,2]-.2: continue      # seen from the front: stays
        g=min(under+.25-y,1.3)
        if g>0: g*=1-smooth(abs(x),half*.7,half); Q[i,1]=y+g; top=max(top,g)
    return Q,top

def gap(A,B): return np.sqrt(((A[:,None]-B[None])**2).sum(-1)).min(1)

def skin_finer(G,T,sel,at,longest):
    import skin
    G2,T2,_=skin.finer(G,T,G[:,:1],sel,1,at,longest); return G2,T2,None

def hook(model,reg):
    c=reg.c; o=c.midline if isinstance(c.midline,dict) else {}; use=[(n,q) for n,q in model.parts if n in('Portrait','Neck')]; rest=[q['pos'] for n,q in model.parts if n not in('Portrait','Neck')]; off=0; P=[];T=[];N=[];X=[]; own=[]
    for i,(n,q) in enumerate(use): P.append(q['pos']*1000); T.append(q['tris']+off); N.append(q['normal']); X.append(np.column_stack([q['uv'],q['W'],np.full(len(q['pos']),float(i))])); own.append(np.full(len(q['pos']),i)); off+=len(q['pos'])
    P,T,N,X,own=map(np.concatenate,(P,T,N,X,own)); key=lambda p: set(map(tuple,np.asarray(p).round(3))); other=key(np.concatenate(rest)*1000) if rest else set(); neck=key(P[own==1]) if len(use)>1 else set(); face=key(P[own==0]); low_=P[own==1,1].min()+4 if len(use)>1 else 0.; fixed=np.array([tuple(q) in other or (w==0 and tuple(q) in neck) or (w==1 and (tuple(q) in face or q[1]<low_)) for q,w in zip(P.round(3),own)])
    P,T,X,N,rep,_=fit(P,T,N,X,c,o,fixed); [print('midline:',r) for r in rep]; belongs=np.rint(X[:,-1]).astype(int); assert (belongs[T]==belongs[T][:,:1]).all()
    for i,(n,q) in enumerate(use):
        k=np.nonzero(belongs==i)[0]; m=np.full(len(P),-1); m[k]=np.arange(len(k)); t=T[(belongs[T]==i).all(1)]; q.update(pos=P[k]/1000,tris=m[t],normal=N[k],uv=X[k,:2],W=X[k,2:-1])
