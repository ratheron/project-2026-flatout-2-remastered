"""The nose from the exact side: groove behind the wing, dark nostril, flank from head_left.png (all characters). Runs last, on the finished head.

Why the side looked wrong although the outline measured well: the outline knows the middle line only.
  1. The cheek right beside the nose stood too far forward (Frank 7 mm) and covered the back of the wing: from the side a third of the wing was missing, the nose ended in a dark pinched line.
  2. Flank, wing and nostril were painted from head_front, which grazes them: no nostril, no light on the wing, a few texels per mm.
  groove  only the DEPTH of the points changes, never their place in the front view: from the front nothing moves.
  skin    what is seen from the side gets a place of its own on the skin with head_left.png on it, laid on along the outline of the profile (and along pins); towards the ridge it fades into the skin that was there.
driver.py: nose_flank=dict(front=(x,y,w,h) a third place for the nostrils as seen from the front; lower=, outer= mm by which the floor of the nostril reads the front picture lower and further out, at=((x,y),(x,y)) two free places on the skin (his right, his left), size=(w,h),
    rim=mm above the underside where the dark of the nostril ends in the front picture (above it that row is read, no light sliver under the edge), relief=share of the new shape in the light (the picture already has the shade of the wing in it: 1 = a dark strip beside the wing from the front), keep=(from,to) how far a surface has to face the front to keep reading the front picture in place, without lower/outer (nostril as before from the front, dark from the side),     safe=(from,to): nothing changes for the front (surfaces that face it by more than that share, 1 = straight at it): colour, light (relief=0) and place (ball=0) stay; the groove lies beside the full width of the wing,
    back=mm from the tip to the back edge of the wing (read it off head_left), wide=half width of the nose at the wings in mm (head_front), pins=[((column,row) in the model,(column,row) in the picture),...] in px of the 1000 px tile of the
    comparison, e.g. both ends and the top of the nostril and the bottom of the wing; slant=(from,to), up=mm how far up the ridge, tone=.7, fine=(mm all around, mm at the edge of the wing))"""
from surface import *
from skin import read,fblur,finer
from project import inpaint

SHAPE=[(-1,.61),(1,.76),(2.5,.93),(4.5,1.),(7,1.),(10,.95),(14,.82),(18,.7),(23,.64)]      # mm above the underside, share of the largest width: outline of the wing from the front

def surface_z(p,t,x0,x1,y0,y1,k=.25):
    """depth of the foremost surface seen from the front, both sides folded together: grid (y,x) of k mm"""
    from project import fragments
    H,W=int((y1-y0)/k),int((x1-x0)/k); Z=np.full((H,W),-1e3); uv=np.column_stack([(np.abs(p[:,0])-x0)/k,(p[:,1]-y0)/k]); q=uv[t]; ok=(q[...,0].max(1)>-2)&(q[...,0].min(1)<W+2)&(q[...,1].max(1)>-2)&(q[...,1].min(1)<H+2); a=q[:,1]-q[:,0]; b=q[:,2]-q[:,0]; ok&=np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])>1e-4
    for x,y,tri,s,w in fragments(uv,t[ok]): i=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,c=tri[i].T; np.maximum.at(Z,(y[i],x[i]),p[a,2]*(1-s[i]-w[i])+p[b,2]*s[i]+p[c,2]*w[i])
    m=(Z>-900).astype(np.float32); f=inpaint(np.repeat(np.where(m>0,Z,0)[...,None],3,2).astype(np.float32),m)[...,0]; return lambda x,y: read(f,(np.abs(x)-x0)/k-.5,(y-y0)/k-.5)

def profile(model,reg):
    """the middle line of the model (mm: depth, height) and the points of head_left.png (px) that belong to it"""
    import midline as ml; c=reg.c; B,(y0,s)=ml.picture(c,True); P=[];T=[];o=0
    for n,q in model.parts:
        if n in('Portrait','Neck'): P.append(q['pos']*1000); T.append(q['tris']+o); o+=len(q['pos'])
    A=ml.even(ml.outline(np.concatenate(P),np.concatenate(T),float(B[0,1]),float(c.origin[1])-s*c.landmarks['chinTip'][1],float(B[:,0].min())-25)); low=lambda p: int(np.argmin(np.where(p[:,0]>p[:,0].max()-45,p[:,1],9e9)))+1; A,B=A[:low(A)],B[:low(B)]; M=ml.match(A,B)
    return A,np.column_stack([(M[:,0]-float(c.origin[2]))/s,(y0-M[:,1])/s]),s

def close(model,q,yt,zt):
    """Under the wing the surface went back like a shelf (3.6 mm deep on the playerwoman) and then down: a light fold from the side, two holes from below. Here it goes down and back in one slope from the edge of the wing to the lip. Points only change
    their depth, the light on them stays: from the front nothing changes, and the dark of the nostril in head_front lies on the slope, one soft oval from every direction. q=dict(slope=mm back per mm down, soft=mm by which the slope runs out into the lip)"""
    from project import fragments
    from scipy import ndimage as nd
    part=[q_ for n_,q_ in model.parts if n_=='Portrait'][-1]; P=np.array(part['pos'],float)*1000; N=np.array(part['normal'],float); T=np.asarray(part['tris']).astype(int); h,b=yt-P[:,1],zt-P[:,2]; r=24; X0,H0=15,3; W,H=2*X0*r,15*r
    k=(np.abs(P[T][:,:,0]).min(1)<X0+1)&(h[T].min(1)<12.5)&(h[T].max(1)>-3.5)&(b[T].max(1)<28); uv=np.column_stack([(P[:,0]+X0)*r,(h+H0)*r]); F=np.full((H,W),-1e9)
    for x,y,t,s_,v_ in fragments(uv,T[k]):
        i=(x>=0)&(y>=0)&(x<W)&(y<H); np.maximum.at(F,(y[i],x[i]),(P[t[:,0],2]*(1-s_-v_)+P[t[:,1],2]*s_+P[t[:,2],2]*v_)[i])
    G=np.zeros((H,W,2),np.float32); U_=np.asarray(part['uv'])*4096      # the place on the skin that the front sees at every spot
    for x,y,t,s_,v_ in fragments(uv,T[k]):
        i=(x>=0)&(y>=0)&(x<W)&(y<H); x,y,t,s_,v_=x[i],y[i],t[i],s_[i],v_[i]; i=P[t[:,0],2]*(1-s_-v_)+P[t[:,1],2]*s_+P[t[:,2],2]*v_>=F[y,x]-1e-6; G[y[i],x[i]]=(U_[t[:,0]]*(1-s_-v_)[:,None]+U_[t[:,1]]*s_[:,None]+U_[t[:,2]]*v_[:,None])[i]
    F[F<-1e8]=np.nan; row=lambda h_: int(round((h_+H0)*r)); lo,hi=row(3.5),row(8.5); J=F[lo:hi]-F[lo+1:hi+1]; J=np.where(np.isfinite(J),J,0); big=J>q.get('step',.45); i=np.where(big.any(0),len(J)-1-big[::-1].argmax(0),0); jump=J[i,np.arange(W)]+0.;      # the LAST step down: the flat underside of the tip in front of it is steep as well, but one sees it
    xs=(np.arange(W)+.5)/r-X0; ok=(jump>q.get('from_',.6))&(np.abs(xs)>2.)&(np.abs(xs)<q.get('to',11.5))
    hr=(lo+i+.5)/r-H0; zr=F[lo+i,np.arange(W)]; R_=[]      # edge of the wing: height and depth per column, on both sides
    for sg in(-1,1):
        j=np.nonzero(ok&(np.sign(xs)==sg))[0]
        if len(j)<10: continue
        hs,zs=(nd.gaussian_filter1d(nd.median_filter(v[j],9,mode='nearest'),3.,mode='nearest') for v in(hr,zr)); R_.append((xs[j],hs,zs)); print(f'nose: shelf under the wing closed, x {xs[j].min():.1f} .. {xs[j].max():.1f} mm, edge {hs.min():.1f} .. {hs.max():.1f} mm below the tip, up to {jump[j].max():.1f} mm deep')
    new=P[:,2].copy(); newh=h.copy(); moved=np.zeros(len(P),bool); allf=[]; near=np.nonzero((np.abs(P[:,0])<X0-1)&(h>1.)&(h<14)&(b<26)&(b>5))[0]
    for xr,hs,zs in R_:
        sg=np.sign(xr[0]); m=near[P[near,0]*sg>0]; x_=P[m,0]; d=np.hypot((x_[:,None]-xr[None])*2.,np.maximum(h[m][:,None]-hs[None],0)); tent=(zs[None]-q.get('slope',.9)*d); j=tent.argmax(1); tent=tent[np.arange(len(m)),j]; e=np.interp(x_*sg,(xr*sg)[np.argsort(xr*sg)],hs[np.argsort(xr*sg)]); ez=np.interp(x_*sg,(xr*sg)[np.argsort(xr*sg)],zs[np.argsort(xr*sg)]); in_=(x_*sg>(xr*sg).min()-.2)&(x_*sg<(xr*sg).max()+.2)
        f=F[((h[m]+H0)*r).astype(int).clip(0,H-1),((x_+X0)*r).astype(int).clip(0,W-1)]; z=P[m,2]
        fold=in_&(h[m]<e+.15)&(z<ez-.35)&(h[m]>e-q.get('up',3.))      # roof and wall above the edge: nobody sees them any more, they go to the edge
        tent=np.where(in_,np.minimum(tent,ez-.3*np.maximum(h[m]-e,0)),tent); low=(h[m]>e+.02)&~fold&(tent>z-2.); s=q.get('soft',.7); t2=.5*(tent+z+np.sqrt((tent-z)**2+s*s*smooth(h[m]-e,.3,1.6)**2)); t2=np.where(in_,np.minimum(t2,np.maximum(z,ez-.1*np.maximum(h[m]-e,0))),t2); t2=np.where(t2-z<.03,z,t2)
        side_=1-smooth(np.maximum((xr*sg).min()-x_*sg,x_*sg-(xr*sg).max()),0.,1.); t2=z+(np.maximum(t2,z)-z)*side_; new[m[low]]=t2[low]; new[m[fold]]=ez[fold]-.02; newh[m[fold]]=e[fold]+.02; moved[m]=low&(new[m]-z>.03)|fold
        if fold.any():      # with the light of the wall right below the edge
            allf.append(m[fold]); w=m[low]; dd=(P[m[fold]][:,None,0]-P[w][None,:,0])**2+(newh[m[fold]][:,None]-h[w][None])**2; N[m[fold]]=N[w[dd.argmin(1)]]
        print(f'nose: side {int(sg)}: {int((low&(new[m]-z>.03)).sum())} points of the wall moved forwards by up to {(new[m]-z)[low].max():.1f} mm, {int(fold.sum())} points of the fold laid on the edge')
    P[:,2]=new; P[:,1]=yt-newh
    if allf:      # what is left of the fold are slivers along the edge. They get points of their own with the skin the front saw right below the edge; their own showed as a hair-thin light line
        f_=np.zeros(len(P),bool); f_[np.concatenate(allf)]=True; thin=np.nonzero(f_[T].any(1))[0]; v_=T[thin].ravel(); xv=P[v_,0]; lowest=np.zeros(len(v_))
        for xr,hs,zs in R_: i=np.sign(xv)==np.sign(xr[0]); o_=np.argsort(xr); lowest[i]=np.interp(xv[i],xr[o_],hs[o_])+q.get('below',.25)
        at_=lambda x,h_: G[((h_+H0)*r).astype(int).clip(0,H-1),((x+X0)*r).astype(int).clip(0,W-1)]; own=f_[v_]|(newh[v_]<lowest); g_=np.where(own[:,None],at_(xv,np.maximum(newh[v_],lowest)),U_[v_]).reshape(-1,3,2); xm=xv.reshape(-1,3).mean(1); hm=np.maximum(newh[v_],lowest).reshape(-1,3).mean(1); far=np.ptp(g_,axis=1).max(1)>q.get('spread',20); g_[far]=at_(xm[far],hm[far])[:,None]+np.array([[0,0],[.6,0],[0,.6]])
        n0=len(P); P=np.concatenate([P,P[v_]]); N=np.concatenate([N,N[v_]]); part['uv']=np.concatenate([np.asarray(part['uv']),(g_.reshape(-1,2)/4096).astype(np.asarray(part['uv']).dtype)]); part['W']=np.concatenate([part['W'],np.asarray(part['W'])[v_]]); T=T.copy(); T[thin]=n0+np.arange(3*len(thin)).reshape(-1,3); part['tris']=T; print('nose: slivers of the fold with the skin the front saw there',len(thin),'of one colour',int(far.sum()))
    part['pos']=(P/1000).astype(np.asarray(part['pos']).dtype); part['normal']=N.astype(np.asarray(part['normal']).dtype); model.nose_moved=moved

def build(model,reg,out=None):
    c=reg.c; o=getattr(c,'nose_flank',None)
    if not o: return
    from project import fragments
    from skin import shrink
    i0=next(i for i,(n,_) in enumerate(model.parts) if n=='Portrait'); q=model.parts[i0][1]; p=q['pos']*1000; t=q['tris']; A,B,s=profile(model,reg); tip=int(A[:,0].argmax()); zt=A[tip,0]
    sub=tip+int(np.argmin(np.where((A[tip:,1]>A[tip,1]-24)&(A[tip:,0]>zt-24),A[tip:,1],9e9))); yb=o.get('under',float(A[sub,1]) if A[sub,1]>A[tip,1]-20 else A[tip,1]-13); wide=o['wide']; hw=lambda y: wide*np.interp(y-yb,*zip(*o.get('shape',SHAPE))); bk=o['back'] if isinstance(o['back'],(list,tuple)) else ((0,o['back']),(1,o['back'])); far_back=max(b for _,b in bk); gz=lambda y: zt-np.interp(y-yb,*zip(*bk)); gw=lambda y: np.where(y<yb+4.5,wide,hw(y)); zg=zt-far_back;      # back = one number, or ((mm above the underside, mm behind the tip), ...): the back edge of the wing row by row
    up=o.get('up',40.); far=lambda y: np.where(y<yb+6,wide,hw(y)); print(f'nose: tip {A[tip].round(1)}, underside {yb:.1f} mm, wing {wide:.1f} mm wide, back edge at depth {zg:.1f}')
    G=np.column_stack([p,q['normal'],q['uv'],q['W']]); fine=o.get('fine',(2.2,1.)); front=surface_z(p,t,0,wide+22,yb-14,yb+up+16)
    def near(d,e): x,y,z=G[:,:3].T; a=np.abs(x); return ((np.abs(a-hw(y)-.3)<d)|(np.abs(a-gw(y)-.6)<d)&bool(o.get('safe')))&(y>yb-4-e)&(y<yb+26+e)&(z>zg-12)&(z>front(x,y)-4)&np.isin(np.arange(len(G)),t)
    for d,l,k in((5.,fine[0],2),(1.6,fine[1],3)):
        for _ in range(k): G,t,_n=finer(G,t,G[:,:1],near(d,0),1,G[:,:3],l)
    p=G[:,:3].copy(); x,y,z=p.T; a=np.abs(x); on=z>front(x,y)-4
    # groove: the cheek beside the wing goes back to the depth where the picture shows the back edge of the wing
    R=np.maximum(front(hw(y)+1.,y)-gz(y),0)*smooth(y,yb+o.get('from_',(-1.5,1.5))[0],yb+o.get('from_',(-1.5,1.5))[1])*(1-smooth(y,yb+13,yb+25)); dz=-R*smooth(a,hw(y)-.8,hw(y)+1.1)*(1-smooth(a,hw(y)+1.5,hw(y)+o.get('reach',15.)))*on; safe=o.get('safe')
    if safe: R=np.maximum(front(gw(y)+1.,y)-gz(y),0)*smooth(y,yb-o.get('down',7.),yb+2.)*(1-smooth(y,yb+13,yb+25)); dz=-R*smooth(a,gw(y)-.4,gw(y)+1.6)*(1-smooth(a,gw(y)+2.,gw(y)+o.get('reach',15.)))*on      # beside the full width of the wing (Sofia): from the front no edge
    p[:,2]+=dz
    # the ball of the tip: its underside left and right of the middle was cut off straight (a V from the front) and leaned forward, so the front saw the dark of the nostril as a line; a little lower there it is round
    lo=np.array([np.where((np.abs(a-g)<.4)&(z>zt-19)&(y>yb-3)&(y<yb+14)&on,y,9e9).min() for g in np.arange(0,12,.5)]); lo=np.where(lo>1e8,yb+12,lo); dy=-o.get('ball',1.2)*smooth(a,1.5,4.5)*(1-smooth(a,6.,9.5))*smooth(z,zt-19,zt-13)*(1-smooth(y-np.interp(a,np.arange(0,12,.5),lo),1.,7.))*(z>zt-19)*on; p[:,1]+=dy; y=p[:,1]
    E=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); f=smooth(np.abs(dz)+np.abs(dy),.02,.3)
    for _ in range(2): g=np.zeros(len(p)); np.maximum.at(g,E[:,0],f[E[:,1]]); np.maximum.at(g,E[:,1],f[E[:,0]]); f=np.maximum(f,g)
    N=unit(mix(unit(G[:,3:6]),normals(p,t),f)); Nl=unit(mix(unit(G[:,3:6]),N,o.get('relief',1.))); P=dict(pos=p/1000,normal=Nl,uv=G[:,6:8].copy(),W=G[:,8:],tris=t); print(f'nose: groove {-dz.min():.1f} mm, triangles',len(q['tris']),'->',len(t))
    # what the side sees gets a place of its own
    M=N.copy(); M1=None
    for _ in range(3): s_=np.zeros_like(M); np.add.at(s_,E[:,0],M[E[:,1]]); np.add.at(s_,E[:,1],M[E[:,0]]); M_=unit(M+s_/np.maximum(np.bincount(E.ravel(),minlength=len(M)),1)[:,None]); M,M1=(M_,M_) if _<2 else (M,M_)
    y0,y1,z0,z1=yb-8.,yb+up,zt-far_back-8.,zt+1.; fl=o.get('slant',(.45,.95)); sl=np.abs(M[:,0])/np.maximum(M[:,2],.05); fn=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-9)
    (W,H)=o['size']; at=model.atlas; pic=inpaint(reg.head['left'].data,(shrink(reg.head['left'].mask.astype(np.float32),7)>.5).astype(np.float32)); T=t.copy(); add={k:[P[k]] for k in('pos','normal','uv','W')}; n0=len(p); old=at.pixels[...,:3].astype(np.float32); K=np.nonzero(A[:,1]>yb-14)[0][::2]
    px=lambda z_,y_: np.column_stack([(z_-float(c.origin[2]))/s,(float(c.origin[1])-y_)/s]); base=px(A[K,0],A[K,1])
    def follow(z_,y_):
        d=(z_[:,None]-A[K,0])**2+(y_[:,None]-A[K,1])**2; g=np.exp(-(d-d.min(1,keepdims=True))/2/5.**2); return px(z_,y_)+(g/g.sum(1,keepdims=True))@(B[K]-base)
    pins=o.get('pins'); C_=None
    if pins:       # (mm=1: pins=((depth,height) in mm of the model,(column,row) in px of head_left.png)) else tile px of the comparison -> mm of the model, px of the picture; what the outline misses there is added, fading out around the pins
        m_,b_=[np.array(v,float) for v in zip(*pins)]; mm=m_ if o.get('mm') else np.column_stack([(m_[:,0]-500)*.3486+3.,575.6+(500-m_[:,1])*.3486]); miss=b_*(1. if o.get('mm') else 1.254)-follow(*mm.T); rb=lambda u,v: np.exp(-((u[:,None]-v[None])**2).sum(-1)/2/o.get('soft',4.)**2); C_=np.linalg.solve(rb(mm,mm)+.05*np.eye(len(mm)),miss); print('nose: pins miss the outline by',miss.round(0).tolist())
    place=lambda z_,y_: follow(z_,y_)+(rb(np.column_stack([z_,y_]),mm)@C_ if pins else 0)
    # the skin that was there, as the front sees it (0.1 mm per px): below the rim of the nostril it is read a little lower, where the picture is dark
    k_=.1; x_,y_=wide+8.,yb-12.; HF,WF=int(30/k_),int(2*x_/k_); fr=np.nonzero((fn[:,2]>0)&(a[t].max(1)<x_)&(y[t].min(1)>y_)&(y[t].max(1)<y_+30)&(z[t].min(1)>z0-6))[0]; fu=np.column_stack([(x+x_)/k_,(y-y_)/k_]); DF=np.full((HF,WF),-1e9); OF=np.zeros((HF,WF,3),np.float32); hits=list(fragments(fu,t[fr]))
    for fx,fy,q_,s1,w1 in hits: np.maximum.at(DF,(fy,fx),z[q_[:,0]]*(1-s1-w1)+z[q_[:,1]]*s1+z[q_[:,2]]*w1)
    for fx,fy,q_,s1,w1 in hits:
        h=z[q_[:,0]]*(1-s1-w1)+z[q_[:,1]]*s1+z[q_[:,2]]*w1; i=h>DF[fy,fx]-.05; u_=G[q_[:,0],6:8]*(1-s1-w1)[:,None]+G[q_[:,1],6:8]*s1[:,None]+G[q_[:,2],6:8]*w1[:,None]; OF[fy[i],fx[i]]=read(old,u_[i,0]*4096-.5,u_[i,1]*4096-.5)
    OF=inpaint(OF,(DF>-1e8).astype(np.float32)); tones={}; DF_=inpaint(np.repeat(np.where(DF>-1e8,DF,0)[...,None],3,2).astype(np.float32),(DF>-1e8).astype(np.float32))
    def direct(P3): q_=reg.portrait(P3); from portrait import front_x; return read(np.asarray(reg.head['front'].data,np.float32),front_x(c,q_[:,0],q_[:,1],q_[:,2]),q_[:,1])
    gy_,gx_=np.nonzero(DF>-1e8); gy_,gx_=gy_[::7],gx_[::7]; Pg=np.column_stack([(gx_+.5)*k_-x_,(gy_+.5)*k_+y_,DF[gy_,gx_]]); g_=(np.abs(Pg[:,0])<9)&(Pg[:,1]>yb+10)&(Pg[:,1]<yb+17); tf=np.median(OF[gy_[g_],gx_[g_]],0)/np.median(direct(Pg[g_]),0); straight=lambda P3: direct(P3)*tf; print('nose: skin against the front picture',tf.round(3))
    R_=np.ones(len(p)); box=((a-far(y))[t].max(1)<9)&(y[t].min(1)>y0)&(y[t].max(1)<y1)&(z[t].min(1)>z0)&(z[t].max(1)<z1); R_[t[~box].ravel()]=0.; ATT=np.column_stack([P['uv']*4096,sl-.55*(1-smooth(y,yb-1.,yb+1.5)),R_,p,a-far(y),M1[:,1:]])
    def colour(d,tone):
        """per pixel, the same rule for both places: the skin that was there, the side picture where the surface faces sideways, the darker of both on the floor of the nostril"""
        X_,Y_,Z_=d[:,4:7].T; A_=np.abs(X_); O_=read(old,d[:,0]-.5,d[:,1]-.5); r=place(Z_,Y_); S_=read(pic,r[:,0],r[:,1])*tone; F=smooth(d[:,2],*fl)*smooth(d[:,3],0.,.8)*(1-smooth(d[:,7],4.,8.5))*(1-smooth(Y_,y1-14,y1-3))*smooth(Z_,z0+1,z0+5)
        if safe:      # what the front sees keeps its colour: the picture from the side only where a surface is turned away from the front or lies hidden behind another one; around the nostril the darker of the two
            kz=smooth(Y_,yb-4,yb-2)*np.maximum((1-smooth(Y_,yb+9,yb+12))*smooth(Z_,zt-25,zt-21)*(1-smooth(A_,hw(Y_)+.5,hw(Y_)+3.)),smooth(A_,hw(Y_)-1.5,hw(Y_)-.5)*(1-smooth(A_,hw(Y_)+3.,hw(Y_)+6.))*(1-smooth(Y_,yb+12,yb+16))); O_=mix(O_,straight(d[:,4:7]),kz)      # the front picture itself: the skin of the head has thin triangles at the rim of the nostril, they gave a comb of light and dark teeth
            vis=smooth(Z_-read(DF_,(X_+x_)/k_-.5,(Y_-y_)/k_-.5)[...,0],-1.2,-.3); edge_=smooth(A_,hw(Y_)-2.5,hw(Y_)-1.5)*(1-smooth(Y_,yb+12,yb+16)); seen=vis*np.maximum(smooth(d[:,9],*safe),edge_*smooth(d[:,9],.2,.38)); seen=np.maximum(seen,vis*smooth(Y_,yb+4,yb+6)*(1-smooth(Y_,yb+9.5,yb+13))*(1-smooth(A_,hw(Y_)-2.,hw(Y_)-.5))*smooth(Z_,zt-22,zt-19));      # above the nostril and at the edge of the wing two pictures of one place gave a thin light line
            nz_=smooth(Z_,zt-19,zt-16)*(1-smooth(Z_,zt-9,zt-6))*smooth(Y_,yb+1,yb+3)*(1-smooth(Y_,yb+7,yb+9)); F=F*(1-seen); F=F*(1-nz_+nz_*smooth(O_.mean(1)/np.maximum(S_.mean(1),4),.95,1.1)); lo_=(.9*O_.mean(1)/np.maximum(S_.mean(1),4)).clip(1.,2.5); S_=S_*(1+(lo_-1)*vis*(1-smooth(Y_,yb+12,yb+16)))[:,None]; C_1=mix(O_,S_,F*(1-(1-vis)*smooth(hw(Y_)-A_,0.,1.5)*(1-smooth(Y_,yb+12,yb+15)))*(1-smooth(hw(Y_)-A_,1.5,3.)*(1-smooth(Y_,yb+7,yb+10))*smooth(Z_,zt-22,zt-18)))      # below the rim of the wing nothing of the side picture: seen from the front and in 34 it was a dark hook beside the tip
            ins=(1-vis)*smooth(hw(Y_)-A_,2.,3.5)*smooth(Y_,yb+o.get('hole',(0.,1.5))[0],yb+o.get('hole',(0.,1.5))[1])*(1-smooth(Y_,yb+5.2,yb+6.4))*smooth(Z_,zt-23,zt-20)*(1-smooth(Z_,zt-o.get('hole_z',(9.,6.))[0],zt-o.get('hole_z',(9.,6.))[1])); tone_=np.broadcast_to(np.array(o.get('hole_tone',(74.,38.,30.)),np.float32),C_1.shape); C_1=mix(C_1,tone_,ins)
            return C_1      # what the front does not see there is the inside of the nostril: dark in 34 and from the side
        fl_=smooth(front(np.clip(A_,0,hw(Y_)-3.),np.full(len(A_),yb+9.))-Z_,1.2,3.)*(1-smooth(Y_,yb+8,yb+9))*smooth(Y_,yb-.5,yb+1.5)*(1-smooth(A_,hw(Y_)-3.5,hw(Y_)-1.5))*(1-smooth(Z_,zt-o.get('floor',(14.5,11.5))[0],zt-o.get('floor',(14.5,11.5))[1])); keep=1-smooth(d[:,9],*o['keep']) if o.get('keep') else 1.; l0_=np.clip(Y_-yb-o.get('rim',6.),0,2.8); low=l0_+(o.get('lower',2.)*smooth(Y_,yb+2,yb+5.5)-l0_)*keep; N_=read(OF,(X_+np.sign(X_)*keep*o.get('outer',2.4)*(1-smooth(A_,6.5,11.))*smooth(Y_,yb+1.5,yb+4)+x_)/k_-.5,(Y_-low-y_)/k_-.5); l_=N_.mean(1)/np.maximum(S_.mean(1),4); D_=mix(N_,S_,smooth(l_,.85,1.15)*(.5+.5*smooth(Z_,zt-o.get('floor_back',(20,17.5))[0],zt-o.get('floor_back',(20,17.5))[1]))); roof=smooth(-d[:,8],.35,.6)*(1-smooth(d[:,9],.05,.2))*smooth(Z_,zt-26,zt-23)*(1-smooth(Z_,zt-11,zt-8))*(1-smooth(A_,hw(Y_)-4,hw(Y_)-2.5))*(1-smooth(S_.mean(1),70,110)); F=np.maximum(F,roof); see_=1-smooth(d[:,9],*o.get('facing',(.02,.3)))*(1-smooth(A_,*o.get('middle',(6.5,9.))))*(1-smooth(Y_,yb+9,yb+13)); return mix(mix(O_,S_,F*see_),D_,fl_*see_)
    att=lambda tri,s1,w1,Q: Q[tri[:,0]]*(1-s1-w1)[:,None]+Q[tri[:,1]]*s1[:,None]+Q[tri[:,2]]*w1[:,None]
    def paint(X,Y,W,H,uv,tt,Q,tone):
        assert not at.mask[Y-2:Y+H+2,X-2:X+W+2].any(),'the place of the nose on the skin is taken'
        C=np.zeros((H,W,3),np.float32); V=np.zeros((H,W),np.float32)
        for fx,fy,tri,s1,w1 in fragments(uv,tt): C[fy-Y,fx-X]=colour(att(tri,s1,w1,Q),tone); V[fy-Y,fx-X]=1
        from scipy import ndimage as nd; iy_,ix_=nd.distance_transform_edt(V<.5,return_indices=True)[1]; C=C[iy_,ix_]      # beyond the edge the nearest colour: the soft fill was lighter and showed as a thin line above the nostril
        at.pixels[Y:Y+H,X:X+W,:3]=C.clip(0,255).astype('uint8'); at.pixels[Y:Y+H,X:X+W,3]=255; at.mask[Y:Y+H,X:X+W]=True
    def move(m,uvs):
        nonlocal n0
        j,k=np.unique(t[m],return_inverse=True); tt=k.reshape(-1,3); T[m]=n0+tt; n0+=len(j); [add[k_].append(P[k_][j]) for k_ in('pos','normal','W')]; add['uv'].append(uvs[j]/4096); return uvs[j],tt,ATT[j]
    rest=box&((fn[:,2]>.12)|(fn[:,2]>-.7)&(fn[:,1]<-.3)&(y[t].mean(1)>yb+4)&(a[t].mean(1)<hw(yb+6.)-3)&(z[t].mean(1)<zt-13))&(y[t].max(1)<yb+(14.5 if safe else 10)); near_=(y[t].mean(1)<yb+8)&(y[t].mean(1)>yb-3); vis_=(y[t].mean(1)<yb+(12 if safe else 8))&(y[t].mean(1)>yb-3)      # what the front sees and the side does not, or hardly, belongs to the front place
    for sg,(X,Y) in zip((-1,1),o['at']):
        uvs=np.column_stack([X+3+(p[:,2]-z0)/(z1-z0)*(W-6),Y+3+(y1-p[:,1])/(y1-y0)*(H-6)]); m=np.nonzero(box&(p[t][:,:,0]*sg>-1).all(1)&(fn[:,0]*sg>.3))[0]
        # only what is seen: nothing further out in front of it
        D=np.full((H,W),-1e9); F_=[(fx-X,fy-Y,q_[:,0]//3,sg*(x[t[m]].ravel()[q_]*np.stack([1-s1-w1,s1,w1],1)).sum(1)) for fx,fy,q_,s1,w1 in fragments(uvs[t[m]].reshape(-1,2),np.arange(3*len(m)).reshape(-1,3))]
        for u,v,i,h in F_: np.maximum.at(D,(v,u),h)
        see=np.zeros(len(m)); cnt=np.zeros(len(m))
        for u,v,i,h in F_: np.add.at(see,i,h>D[v,u]-.5); np.add.at(cnt,i,1)
        m=m[(see>=np.where(vis_[m]&(fn[m,2]>.12),.97,.15)*cnt)&((fn[m,0]*sg>.6)|(fn[m,2]<fn[m,0]*sg*1.4)|~near_[m])]; rest[m]=False; m=m[np.argsort(fn[m,2])]      # two triangles on one texel: what faces the front has the last word
        # tone: the side picture as bright as the skin that was there, on the whole
        c0=p[t[m]].mean(1); r=place(c0[:,2],c0[:,1]); w_=np.linalg.norm(np.cross(p[t[m,1]]-p[t[m,0]],p[t[m,2]]-p[t[m,0]]),axis=1)[:,None]*(c0[:,1:2]>yb+7); u_=P['uv'][t[m]].mean(1)*4096; tones[sg]=1+(((read(old,u_[:,0],u_[:,1])*w_).sum(0)/(read(pic,r[:,0],r[:,1])*w_).sum(0)).clip(.82,1.18)-1)*o.get('tone',.7)
        paint(X,Y,W,H,*move(m,uvs),tones[sg]); print('nose: side',sg,'own place for',len(m),'triangles, tone',tones[sg].round(2))
    if 'front' in o:       # what is left around the nostrils, seen from the front
        X,Y,W,H=o['front']; e_=wide+9.6; uvs=np.column_stack([X+2+(x+e_)/(2*e_)*(W-4),Y+2+(yb+(15. if safe else 10.5)-y)/(23.5 if safe else 19.)*(H-4)]); m=np.nonzero(rest)[0]; m=m[np.argsort(fn[m,2])]; paint(X,Y,W,H,*move(m,uvs),(tones[-1]+tones[1])/2); print('nose: front place for',len(m),'triangles')
    model.parts[i0]=('Portrait',dict(tris=T,**{k:np.concatenate(v) for k,v in add.items()}))
    if o.get('close'): close(model,o['close'],A[tip,1],zt)
    if o.get('reserve'): X,Y,W,H=o['reserve']; assert not at.mask[Y:Y+H,X:X+W].any(); at.mask[Y:Y+H,X:X+W]=True      # stays empty: what comes later (eyes, clothes) keeps its place on the skin
