"""The nose from the exact side: groove behind the wing, dark nostril, flank from head_left.png (all characters). Runs last, on the finished head.

Why the side looked wrong although the outline measured well: the outline knows the middle line only.
  1. The cheek right beside the nose stood too far forward (Frank 7 mm) and covered the back of the wing: from the side a third of the wing was missing, the nose ended in a dark pinched line.
  2. Flank, wing and nostril were painted from head_front, which grazes them: no nostril, no light on the wing, a few texels per mm.
  groove  only the DEPTH of the points changes, never their place in the front view: from the front nothing moves.
  skin    what is seen from the side gets a place of its own on the skin with head_left.png on it, laid on along the outline of the profile (and along pins); towards the ridge it fades into the skin that was there.
Sofia: her own scales of the side picture around the tip, tip=(column,row) in head_left; wing, base, nostril=(back end, top, front end) in px of head_left instead of pins; back=mm the wing reaches back from the tip on the model; high=mm per px of the picture in height;
    at= is found by itself (free, from nosefix); the rim of the nostril is looked for on the model (rim, from nosefix), it is not moved.
Sally: corner=(mm from the edge of the wing, from, to; mm above the underside, from, to): how softly the side picture ends at the lower corner of the wing; hole=0 leaves the nostril of head_left.png out (seen from the front and in 34 it lay above the painted one), hole_to=mm above the underside where the side picture begins there; deep=share of the depth of the groove.
driver.py: nose_flank=dict(front=(x,y,w,h) a third place for the nostrils as seen from the front; lower=, outer= mm by which the floor of the nostril reads the front picture lower and further out, at=((x,y),(x,y)) two free places on the skin (his right, his left), size=(w,h),
    back=mm from the tip to the back edge of the wing (read it off head_left), wide=half width of the nose at the wings in mm (head_front), pins=[((column,row) in the model,(column,row) in the picture),...] in px of the 1000 px tile of the
    comparison, e.g. both ends and the top of the nostril and the bottom of the wing; slant=(from,to), up=mm how far up the ridge, tone=.7, fine=(mm all around, mm at the edge of the wing))"""
from surface import *
from skin import read,fblur,finer
from project import inpaint,fragments

SHAPE=[(-1,.61),(1,.76),(2.5,.93),(4.5,1.),(7,1.),(10,.95),(14,.82),(18,.7),(23,.64)]      # mm above the underside, share of the largest width: outline of the wing from the front

KEEP=[(2280,1800,4070,2560),(24,1764,704,3310),(3200,3490,3960,4090),(3968,3968,4096,4096)]      # places the clothes and hands need

def depth(uv,t,h,W,H):
    """largest h per pixel, and for every triangle the share of its pixels that are seen"""
    D=np.full((H,W),-1e9); hit=[]
    for x,y,q,s,w in fragments(uv[t].reshape(-1,2),np.arange(3*len(t)).reshape(-1,3)):
        k=(x>=0)&(y>=0)&(x<W)&(y<H); x,y,q,s,w=x[k],y[k],q[k],s[k],w[k]; v=(h[t].ravel()[q]*np.stack([1-s-w,s,w],1)).sum(1); np.maximum.at(D,(y,x),v); hit.append((x,y,q[:,0]//3,v))
    see,cnt=np.zeros(len(t)),np.zeros(len(t))
    for x,y,i,v in hit: np.add.at(see,i,v>D[y,x]-.5); np.add.at(cnt,i,1)
    return D,see/np.maximum(cnt,1)

def rim(p,t,zt,yt,k=.1):
    """the lower edge of the wing as the side sees it, mean of both sides: (n,2) depth and height, from the back to the front, where the wing stands more than 1.5 mm in front of what lies below it"""
    out=[]
    for sg in(-1,1):
        uv=np.column_stack([(p[:,2]-zt+28)/k,(p[:,1]-yt+13)/k]); q=uv[t]; ok=(q[...,0].max(1)>0)&(q[...,0].min(1)<230)&(q[...,1].max(1)>0)&(q[...,1].min(1)<130); D,_=depth(uv,t[ok],sg*p[:,0],230,130); r=np.full(230,np.nan)
        for i in range(230):
            c=D[:,i]; j=np.nonzero((c[5:]-c[:-5]>1.5)&(c[:-5]>-1e8)&(c[5:]>5)&(c[:-5]<13))[0]
            if len(j): r[i]=yt-13+(j.max()+2.5)*k
        out.append(r)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); r=np.nanmean(out,0)
    i=np.nonzero(np.isfinite(r))[0]; return np.column_stack([zt-28+(i+.5)*k,r[i]])

def free(mask,W,H,n=2,C=8):
    """n free places of W x H on the skin that leave the rest as whole as possible: close to what is taken already"""
    m=mask.reshape(4096//C,C,4096//C,C).any((1,3)); r=m.copy()
    for a,b,c,d in KEEP: m[b//C:-(-d//C),a//C:-(-c//C)]=True
    out=[]; w,h=-(-W//C)+1,-(-H//C)+1
    for _ in range(n):
        I=np.pad(m.astype(int),((1,0),(1,0))).cumsum(0).cumsum(1); box=lambda I,g: I[h+2*g:,w+2*g:]-I[:-h-2*g,w+2*g:]-I[h+2*g:,:-w-2*g]+I[:-h-2*g,:-w-2*g]; full=box(I,0); J=np.pad(np.pad(m.astype(int),2,constant_values=1),((1,0),(1,0))).cumsum(0).cumsum(1); touch=box(J,2)
        v=np.where(full==0,touch,-1); y,x=np.unravel_index(v.argmax(),v.shape); assert v[y,x]>=0,'no free place on the skin for the nose'; out.append((int(x*C+4),int(y*C+4))); m[y:y+h,x:x+w]=True
    return out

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
    A=ml.even(ml.outline(np.concatenate(P),np.concatenate(T),float(B[0,1]),float(c.origin[1])-s*c.landmarks['chinTip'][1],float(B[:,0].min())-25)); low=lambda p: int(np.argmin(np.where(p[:,0]>p[:,0].max()-45,p[:,1],9e9)))+1; o=c.nose_flank; ti=o['tip']; kz=o['back']/(ti[0]-o['wing'][0]); ky=o['high']; a=A[A[:,0].argmax()]; A=A[(A[:,1]<a[1]+46)&(A[:,1]>a[1]-24)&(A[:,0]>a[0]-34)]; C=np.column_stack([(B[:,0]-float(c.origin[2]))/s,(y0-B[:,1])/s]); B=np.column_stack([a[0]-(ti[0]-C[:,0])*kz,a[1]-(C[:,1]-ti[1])*ky]); B=B[(B[:,1]<a[1]+52)&(B[:,1]>a[1]-30)&(B[:,0]>a[0]-40)]; M=ml.match(A,B); d_=M-A; print('nose: outline of the picture minus model (mm), mean %.2f, largest %.2f'%(np.hypot(*d_.T).mean(),np.hypot(*d_.T).max())); return A,np.column_stack([ti[0]-(a[0]-M[:,0])/kz,ti[1]+(a[1]-M[:,1])/ky]),(kz,ky,a)

def build(model,reg,out=None):
    c=reg.c; o=getattr(c,'nose_flank',None)
    if not o: return
    from project import fragments
    from skin import shrink
    i0=next(i for i,(n,_) in enumerate(model.parts) if n=='Portrait'); q=model.parts[i0][1]; p=q['pos']*1000; t=q['tris']; A,B,(kz,ky,a_)=profile(model,reg); tip=int(A[:,0].argmax()); zt=A[tip,0]
    sub=tip+int(np.argmin(np.where((A[tip:,1]>A[tip,1]-24)&(A[tip:,0]>zt-24),A[tip:,1],9e9))); yb=o.get('under',float(A[sub,1]) if A[sub,1]>A[tip,1]-20 else A[tip,1]-13); wide=o['wide']; hw=lambda y: wide*np.interp(y-yb,*zip(*o.get('shape',SHAPE))); zg=zt-o['back']; kq=o['back']/31.; up=o.get('up',40.); far=lambda y: np.where(y<yb+6,wide,hw(y)); print(f'nose: tip {A[tip].round(1)}, underside {yb:.1f} mm, wing {wide:.1f} mm wide, back edge at depth {zg:.1f}')
    G=np.column_stack([p,q['normal'],q['uv'],q['W']]); fine=o.get('fine',(2.2,1.)); front=surface_z(p,t,0,wide+22,yb-14,yb+up+16)
    def near(d,e): x,y,z=G[:,:3].T; a=np.abs(x); return (np.minimum(np.abs(a-hw(y)-.3),np.abs(a-np.where(y<yb+4.5,wide,hw(y))-.3))<d)&(y>yb-4-e)&(y<yb+26+e)&(z>zg-12)&(z>front(x,y)-4)&np.isin(np.arange(len(G)),t)
    for d,l,k in((5.,fine[0],2),(1.6,fine[1],3)):
        for _ in range(k): G,t,_n=finer(G,t,G[:,:1],near(d,0),1,G[:,:3],l)
    p=G[:,:3].copy(); x,y,z=p.T; a=np.abs(x); on=z>front(x,y)-4
    # groove: the cheek beside the wing goes back to the depth where the picture shows the back edge of the wing
    gw=np.where(y<yb+4.5,wide,hw(y)); R=o.get('deep',1.)*np.maximum(front(gw+1.,y)-zg,0)*smooth(y,yb-o.get('down',9.),yb+2.)*(1-smooth(y,yb+13,yb+25)); dz=-R*smooth(a,gw+o.get('from',-.6),gw+1.6)*(1-smooth(a,gw+2.,gw+o.get('reach',15.)))*on; p[:,2]+=dz      # below the wing it stays outside its full width and fades out slowly: a wall there gives spikes, seen from the front
    E=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); f=smooth(np.abs(dz),.02,.3)
    for _ in range(2): g=np.zeros(len(p)); np.maximum.at(g,E[:,0],f[E[:,1]]); np.maximum.at(g,E[:,1],f[E[:,0]]); f=np.maximum(f,g)
    N=unit(mix(unit(G[:,3:6]),normals(p,t),f)); P=dict(pos=p/1000,normal=N,uv=G[:,6:8].copy(),W=G[:,8:],tris=t); print(f'nose: groove {-dz.min():.1f} mm, triangles',len(q['tris']),'->',len(t))
    # what the side sees gets a place of its own
    M=N.copy()
    for _ in range(2): s_=np.zeros_like(M); np.add.at(s_,E[:,0],M[E[:,1]]); np.add.at(s_,E[:,1],M[E[:,0]]); M=unit(M+s_/np.maximum(np.bincount(E.ravel(),minlength=len(M)),1)[:,None])
    y0,y1,z0,z1=yb-8.,yb+up,zt-o['back']-8.,zt+1.; fl=o.get('slant',(.45,.95)); sl=np.abs(M[:,0])/np.maximum(M[:,2],.05); fn=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-9)
    (W,H)=o.get('size',(328,362)); at=model.atlas; places=o.get('at') or free(at.mask,W,H); pic=inpaint(reg.head['left'].data,(shrink(reg.head['left'].mask.astype(np.float32),7)>.5).astype(np.float32)); T=t.copy(); add={k:[P[k]] for k in('pos','normal','uv','W')}; n0=len(p); old=at.pixels[...,:3].astype(np.float32); K=np.nonzero(A[:,1]>yb-14)[0][::2]
    px=lambda z_,y_: np.column_stack([o['tip'][0]-(a_[0]-z_)/kz,o['tip'][1]+(a_[1]-y_)/ky]); base=px(A[K,0],A[K,1])
    def follow(z_,y_):
        d=(z_[:,None]-A[K,0])**2+(y_[:,None]-A[K,1])**2; g=np.exp(-(d-d.min(1,keepdims=True))/2/5.**2); return px(z_,y_)+(g/g.sum(1,keepdims=True))@(B[K]-base)
    pins=o.get('nostril'); C_=None
    if pins:       # tile px of the comparison -> mm of the model, px of the picture; what the outline misses there is added, fading out around the pins
        r=rim(p,t,zt,float(a_[1])); j=int(r[:,1].argmax()); lo=float(r[:j+1,1].min()); n_=np.array(pins,float); share=(o['base'][1]-n_[0,1])/(o['base'][1]-n_[1,1]); e=r[[int(np.abs(r[:j+1,1]-lo-share*(r[j,1]-lo)).argmin()),j,-1]]; print('nose: rim of the nostril on the model, from the tip',(e-a_).round(1).tolist(),'in the picture',np.column_stack([-(o['tip'][0]-n_[:,0])*kz,(o['tip'][1]-n_[:,1])*ky]).round(1).tolist())
        mm=np.vstack([[zg,a_[1]-(o['wing'][1]-o['tip'][1])*ky],[zt-(o['tip'][0]-o['base'][0])*kz,lo],*([e] if o.get('pin_nostril') else [])]); b_=np.array([o['wing'],o['base'],*(pins if o.get('pin_nostril') else [])],float); miss=b_-follow(*mm.T); rb=lambda u,v: np.exp(-((u[:,None]-v[None])**2).sum(-1)/2/o.get('soft',4.)**2); C_=np.linalg.solve(rb(mm,mm)+.05*np.eye(len(mm)),miss); print('nose: pins miss the outline by',miss.round(0).tolist())
    place=lambda z_,y_: follow(z_,y_)+(rb(np.column_stack([z_,y_]),mm)@C_ if pins else 0)
    # the skin that was there, as the front sees it (0.1 mm per px): below the rim of the nostril it is read a little lower, where the picture is dark
    k_=.1; x_,y_=wide+8.,yb-12.; HF,WF=int(30/k_)+2,int(2*x_/k_)+2; fr=np.nonzero((fn[:,2]>0)&(a[t].max(1)<x_)&(y[t].min(1)>y_)&(y[t].max(1)<y_+30)&(z[t].min(1)>z0-6))[0]; fu=np.column_stack([(x+x_)/k_,(y-y_)/k_]); DF=np.full((HF,WF),-1e9); OF=np.zeros((HF,WF,3),np.float32); hits=list(fragments(fu,t[fr]))
    for fx,fy,q_,s1,w1 in hits: np.maximum.at(DF,(fy,fx),z[q_[:,0]]*(1-s1-w1)+z[q_[:,1]]*s1+z[q_[:,2]]*w1)
    for fx,fy,q_,s1,w1 in hits:
        h=z[q_[:,0]]*(1-s1-w1)+z[q_[:,1]]*s1+z[q_[:,2]]*w1; i=h>DF[fy,fx]-.05; u_=G[q_[:,0],6:8]*(1-s1-w1)[:,None]+G[q_[:,1],6:8]*s1[:,None]+G[q_[:,2],6:8]*w1[:,None]; OF[fy[i],fx[i]]=read(old,u_[i,0]*4096-.5,u_[i,1]*4096-.5)
    OF=inpaint(OF,(DF>-1e8).astype(np.float32)); tones={}
    R_=np.ones(len(p)); bs=o.get('beside',(4.,8.5)); box=((a-far(y))[t].max(1)<bs[1]+.6)&(y[t].min(1)>y0)&(y[t].max(1)<y1)&(z[t].min(1)>z0)&(z[t].max(1)<z1); R_[t[~box].ravel()]=0.; ATT=np.column_stack([P['uv']*4096,sl-.55*(1-smooth(y,yb-1.,yb+1.5)),R_,p,a-far(y)])
    cr=o.get('corner',(-.8,.6,3.,6.)); ti_=o['tip'][0]; pin_=np.array(o['nostril'],float)
    def colour(d,tone):
        """per pixel, the same rule for both places: the skin that was there, the side picture where the surface faces sideways, the darker of both on the floor of the nostril"""
        X_,Y_,Z_=d[:,4:7].T; A_=np.abs(X_); O_=read(old,d[:,0]-.5,d[:,1]-.5); r=place(Z_,Y_); S_=read(pic,r[:,0],r[:,1])*tone; F=smooth(d[:,2],*fl)*smooth(d[:,3],0.,.8)*(1-smooth(d[:,7],*bs))*(1-smooth(d[:,7],*cr[:2])*(1-smooth(Y_-yb,*cr[2:])))*(1-smooth(Y_,y1-14,y1-3))*smooth(Z_,z0+1,z0+5)
        fl_=smooth(front(np.clip(A_,0,hw(Y_)-3.),np.full(len(A_),yb+9.))-Z_,1.2,3.)*(1-smooth(Y_,yb+8,yb+9))*smooth(Y_,yb-.5,yb+1.5)*(1-smooth(A_,hw(Y_)-3.5,hw(Y_)-1.5))*(1-smooth(Z_,zt-14.5*kq,zt-11.5*kq)); low=o.get('lower',2.)*smooth(Y_,yb+2,yb+5.5); N_=read(OF,(X_+np.sign(X_)*o.get('outer',2.4)*(1-smooth(A_,6.5,11.))*smooth(Y_,yb+1.5,yb+4)+x_)/k_-.5,(Y_-low-y_)/k_-.5); l_=N_.mean(1)/np.maximum(S_.mean(1),4); D_=mix(N_,S_,smooth(l_,.85,1.15)*(.5+.5*smooth(Z_,zt-20*kq,zt-17.5*kq))); nz_=smooth(Z_,zt-(ti_-pin_[0,0]+6)*kz,zt-(ti_-pin_[0,0])*kz)*(1-smooth(Z_,zt-(ti_-pin_[2,0]-4)*kz,zt-(ti_-pin_[2,0]-12)*kz))*(1-smooth(Y_,yb+7,yb+9)); dark=mix(O_,S_,smooth(O_.mean(1)/np.maximum(S_.mean(1),4),.95,1.1)*F)
        if not o.get('hole',1): nz_=smooth(Z_,zt-(ti_-pin_[0,0]+8)*kz,zt-(ti_-pin_[0,0]+1)*kz)*(1-smooth(Y_-yb,*o.get('hole_to',(8.6,11.5)))); dark=O_      # no second nostril: around it the skin stays as the front picture gave it
        return mix(mix(mix(O_,S_,F),dark,nz_),D_,fl_*o.get('floor',1.))      # around the nostril the darker of the two pictures
    att=lambda tri,s1,w1,Q: Q[tri[:,0]]*(1-s1-w1)[:,None]+Q[tri[:,1]]*s1[:,None]+Q[tri[:,2]]*w1[:,None]
    def paint(X,Y,W,H,uv,tt,Q,tone):
        assert not at.mask[Y-2:Y+H+2,X-2:X+W+2].any(),'the place of the nose on the skin is taken'
        C=np.zeros((H,W,3),np.float32); V=np.zeros((H,W),np.float32)
        for fx,fy,tri,s1,w1 in fragments(uv,tt): C[fy-Y,fx-X]=colour(att(tri,s1,w1,Q),tone); V[fy-Y,fx-X]=1
        at.pixels[Y:Y+H,X:X+W,:3]=inpaint(C,V).clip(0,255).astype('uint8'); at.pixels[Y:Y+H,X:X+W,3]=255; at.mask[Y:Y+H,X:X+W]=True
    def move(m,uvs):
        nonlocal n0
        j,k=np.unique(t[m],return_inverse=True); tt=k.reshape(-1,3); T[m]=n0+tt; n0+=len(j); [add[k_].append(P[k_][j]) for k_ in('pos','normal','W')]; add['uv'].append(uvs[j]/4096); return uvs[j],tt,ATT[j]
    rest=box&((fn[:,2]>.12)|(fn[:,2]>-.7)&(fn[:,1]<-.3)&(y[t].mean(1)>yb+4)&(a[t].mean(1)<hw(yb+6.)-3)&(z[t].mean(1)<zt-13))&(y[t].max(1)<yb+10); near_=(y[t].mean(1)<yb+8)&(y[t].mean(1)>yb-3)
    for sg,(X,Y) in zip((-1,1),places):
        uvs=np.column_stack([X+3+(p[:,2]-z0)/(z1-z0)*(W-6),Y+3+(y1-p[:,1])/(y1-y0)*(H-6)]); m=np.nonzero(box&(p[t][:,:,0]*sg>-1).all(1)&(fn[:,0]*sg>.3))[0]
        # only what is seen: nothing further out in front of it
        D=np.full((H,W),-1e9); F_=[(fx-X,fy-Y,q_[:,0]//3,sg*(x[t[m]].ravel()[q_]*np.stack([1-s1-w1,s1,w1],1)).sum(1)) for fx,fy,q_,s1,w1 in fragments(uvs[t[m]].reshape(-1,2),np.arange(3*len(m)).reshape(-1,3))]
        for u,v,i,h in F_: np.maximum.at(D,(v,u),h)
        see=np.zeros(len(m)); cnt=np.zeros(len(m))
        for u,v,i,h in F_: np.add.at(see,i,h>D[v,u]-.5); np.add.at(cnt,i,1)
        m=m[(see>=np.where(near_[m]&(fn[m,2]>.12),.97,.15)*cnt)&((fn[m,0]*sg>.6)|(fn[m,2]<fn[m,0]*sg*1.4)|~near_[m])]; rest[m]=False
        # tone: the side picture as bright as the skin that was there, on the whole
        c0=p[t[m]].mean(1); r=place(c0[:,2],c0[:,1]); w_=np.linalg.norm(np.cross(p[t[m,1]]-p[t[m,0]],p[t[m,2]]-p[t[m,0]]),axis=1)[:,None]*(c0[:,1:2]>yb+7); u_=P['uv'][t[m]].mean(1)*4096; tones[sg]=1+(((read(old,u_[:,0],u_[:,1])*w_).sum(0)/(read(pic,r[:,0],r[:,1])*w_).sum(0)).clip(.82,1.18)-1)*o.get('tone',.7)
        paint(X,Y,W,H,*move(m,uvs),tones[sg]); print('nose: side',sg,'own place for',len(m),'triangles, tone',tones[sg].round(2))
    if 'front' in o:       # what is left around the nostrils, seen from the front
        X,Y,W,H=o['front']; e_=wide+9.6; uvs=np.column_stack([X+2+(x+e_)/(2*e_)*(W-4),Y+2+(yb+10.5-y)/19.*(H-4)]); m=np.nonzero(rest)[0]; m=m[np.argsort(fn[m,2])]; paint(X,Y,W,H,*move(m,uvs),(tones[-1]+tones[1])/2); print('nose: front place for',len(m),'triangles')
    model.parts[i0]=('Portrait',dict(tris=T,**{k:np.concatenate(v) for k,v in add.items()}))
