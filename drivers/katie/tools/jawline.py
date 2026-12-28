"""The edge of the jaw from below the hair to the chin as ONE line in space, taken from head_front (half width by row) and head_left (height by depth) together; head_34 agrees with it to about 2 mm.

Before, only the outline from the front and the middle line were fitted: the lower face was as wide as in the picture, but square in every section (flat underside, corners too far out and too high),
so the jaw rose steeply in the side and 3/4 view, ended in a lump at its corner, and the chin hung down as a block of its own.
Runs in portrait.fit before the head is painted (the neck then starts from the new edge). driver.py: jawline=dict(front=((row, column left, column right), ...), side=((column, row), ...)) in px of the pictures (1254), measured by hand in the enlarged pictures.
  front   edge of cheek and jaw in head_front from nose height to the chin; side: edge of the jaw in head_left from the hair to the chin
Depth (z) of no point changes, the middle line of midline.py stays as it is."""
from surface import *

def section(P,T,z,lo,hi):
    """points of the surface at the depth z, |x| and height"""
    e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); a,b=P[e[:,0]],P[e[:,1]]; s=(a[:,2]-z)*(b[:,2]-z)<0; a,b=a[s],b[s]; f=((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]; q=(a+(b-a)*f)[:,:2]; q=np.column_stack([np.abs(q[:,0]),q[:,1]]); return q[(q[:,1]>lo)&(q[:,1]<hi)]

def sheet(P,T,ys,zs,on):
    """half width of the side of the face over height and depth (largest |x|, both sides evened), nan where there is none"""
    A=np.full((len(ys),len(zs)),np.nan); dy=ys[1]-ys[0]; dz=zs[1]-zs[0]; t=T[on[T].all(1)]; p=P[t]; p=p[(p[:,:,2].max(1)>zs[0]-dz)&(p[:,:,2].min(1)<zs[-1]+dz)&(p[:,:,1].max(1)>ys[0]-dy)&(p[:,:,1].min(1)<ys[-1]+dy)]; B={s:np.full(A.shape,-1.) for s in(-1,1)}
    for q in p:
        s=1 if q[:,0].mean()>0 else -1; u=(q[:,2]-zs[0])/dz; v=(q[:,1]-ys[0])/dy; i0,i1=max(int(np.ceil(v.min())),0),min(int(v.max()),len(ys)-1); j0,j1=max(int(np.ceil(u.min())),0),min(int(u.max()),len(zs)-1); d=(v[1]-v[2])*(u[0]-u[2])+(u[2]-u[1])*(v[0]-v[2])
        if i1<i0 or j1<j0 or abs(d)<1e-9: continue
        J,I=np.meshgrid(np.arange(j0,j1+1),np.arange(i0,i1+1)); l=((v[1]-v[2])*(J-u[2])+(u[2]-u[1])*(I-v[2]))/d; m=((v[2]-v[0])*(J-u[2])+(u[0]-u[2])*(I-v[2]))/d; k=(l>=-1e-6)&(m>=-1e-6)&(l+m<=1+1e-6); x=np.abs(l*q[0,0]+m*q[1,0]+(1-l-m)*q[2,0]); w=B[s][i0:i1+1,j0:j1+1]; w[k]=np.maximum(w[k],x[k])
    k=(B[-1]>0)&(B[1]>0); A[k]=(B[-1][k]+B[1][k])/2; return A

def plate(V,W,stiff):
    """thin plate over a grid through the values V with the weights W"""
    n,m=V.shape; N=n*m; idx=np.arange(N).reshape(n,m); H=np.zeros((N,N)); r=np.zeros(N)
    def add(ii,c,w):
        for a,ca in zip(ii,c):
            for b,cb in zip(ii,c): np.add.at(H,(a,b),w*ca*cb)
    one=lambda a: a.ravel(); add((one(idx[:-2]),one(idx[1:-1]),one(idx[2:])),(1,-2,1),stiff); add((one(idx[:,:-2]),one(idx[:,1:-1]),one(idx[:,2:])),(1,-2,1),stiff); add((one(idx[:-1,:-1]),one(idx[:-1,1:]),one(idx[1:,:-1]),one(idx[1:,1:])),(1,-1,-1,1),2*stiff)
    H[np.arange(N),np.arange(N)]+=W.ravel()+1e-9; r=(W*np.nan_to_num(V)).ravel(); return np.linalg.solve(H,r).reshape(n,m)

def bil(A,ys,zs,y,z):
    v=((y-ys[0])/(ys[1]-ys[0])).clip(0,len(ys)-1.001); u=((z-zs[0])/(zs[1]-zs[0])).clip(0,len(zs)-1.001); i,j=v.astype(int),u.astype(int); f,g=v-i,u-j; return (A[i,j]*(1-f)+A[i+1,j]*f)*(1-g)+(A[i,j+1]*(1-f)+A[i+1,j+1]*f)*g

def goal(c,o):
    """edge of the jaw: depth, half width, height in mm; and the half width of the front outline by height"""
    s=abs(float(c.scale[0])); y0,z0=float(c.origin[1]),float(c.origin[2]); F=np.array(o['front'],float); L=np.array(o['side'],float); inv=lambda v: np.interp(v,[float(q[1]) for q in c.side_y],[float(q[0]) for q in c.side_y]); r=inv(L[:,1]); w=(F[:,2]-F[:,1])/2; wide=lambda y: np.interp((y0-y)/s,F[:,0],w)*s; y=y0-s*r; z=z0+s*L[:,0]; k=np.array(o.get('lift',((0,0),)),float); l_=np.interp(z,k[:,0],k[:,1]); w_=wide(y+o.get('round',.6)*l_); y=y+l_; return z,w_,y,wide,y0-s*F[[0,-1],0]

def shape(P,T,part,skin,c,o):
    """P points of face and neck (mm, welded or not: equal places are moved alike), T triangles, part 0 face 1 neck, skin: point shows skin, no hair"""
    from costume import gauss
    zg,wg,yg,wide,(ytop,ychin)=goal(c,o); face=T[(part[T]==0).all(1)]; neck=T[(part[T]==1).all(1)]; zs=np.arange(-9.,75.1,1.5); ys=np.arange(645.,ytop+13,1.5); a=np.abs(P[:,0]); rep=[]
    fade=lambda z: smooth(z,*o.get('back',(-10.,2.)))*(1-smooth(z,*o.get('chin',(60.,71.))))
    # present corner of every section, and where it has to go: where the neck stands further out than the edge of the picture, the edge runs into the neck
    C=[];E=[]
    for z in zs:
        q=section(P,face,z,640.,725.); g=q[:,0]*np.cos(np.radians(50))-q[:,1]*np.sin(np.radians(50)); C.append(q[g.argmax()]); y=np.interp(z,zg,yg); w=np.interp(z,zg,wg); n=section(P,neck,z,y-1.5,y+1.5) if len(neck) else np.zeros((0,2)); w=max(w,n[:,0].max()-.6) if len(n) and z<24 else max(w,np.interp(z,*o.get('root',((0,8,16,24),(45.,40.,33.,0.))))); m=section(P,T,z,640.,690.); m=m[m[:,0]<2.5]; y=max(y,m[:,1].min()+o.get('over',.5)) if len(m) and z>30 else y; E.append((w,y))
    C,E=(np.column_stack([gauss(np.array(q)[:,i],1.2) for i in(0,1)]) for q in(C,E)); k=fade(zs)[:,None]; E=C+(E-C)*k; at=lambda A,z,i: np.interp(z,zs,A[:,i])
    # side of the face: a thin plate through the outline from the front, the edge of the jaw and, loosely, what is there
    V=sheet(P,face,ys,zs,skin); Y,Z=np.meshgrid(ys,zs,indexing='ij'); ec=at(C,Z,1); ok=np.isfinite(V)&(Y>=ec+4); y1=o.get('low',704.); firm=np.maximum(smooth(Z,*o.get('front_from',(30.,42.)))*smooth(Y,y1-6,y1+6),smooth(Z,56,62)); W=np.where(ok,o.get('hold',.02)+(1-o.get('hold',.02))*firm,0.)
    f0=o.get('seen',(6.,13.,24.)); k=(Z>f0[0])&(Z<f0[1])&(Y>at(E,Z,1)+5); V[k]=wide(Y[k]); W[k]=4.; k=(Z>=f0[1])&(Z<f0[2])&(Y>y1-12); V[k]=wide(Y[k])-.03*(Z[k]-f0[1])**2/2*(1-smooth(Y[k],y1-12,y1+20)); W[k]=.3*smooth(Y[k],y1-12,y1+14); k=(Z<=f0[0])&(Y>at(E,Z,1)+8); V[k]=wide(Y[k])-.02*(f0[0]-Z[k])**2/2; W[k]=.05
    for j,z in enumerate(zs):
        if z>66: continue
        v=(E[j,1]-ys[0])/1.5; i=int(np.floor(v)); f=v-i; V[i,j]=E[j,0]-0.3*f; V[i+1,j]=E[j,0]+.6*(1-f); W[i,j]=W[i+1,j]=6.
    F=plate(V,W,o.get('stiff',.6)); Q=P.copy(); x,y,z=P.T; yc,ac=at(C,z,1),at(C,z,0); ye,ae=at(E,z,1),at(E,z,0); on=fade(z)
    # which side of the corner: on the line through the corner that halves it
    up=((y-yc)*np.cos(np.radians(40))+(a-ac)*np.sin(np.radians(40))>0)&(part==0); top=1-smooth(y,ytop-7,ytop+12)
    y2=y+(ye-yc)*(1-smooth(y-yc,0,o.get('up',30.))); a1=bil(F,ys,zs,y2,z); lat=np.where(up,on*top*smooth(a,14,24),0); Q[:,1]=y+(y2-y)*lat; na=a+(a1-a)*lat
    # the painted hair beside the cheek: drawn in, the hair of the model covers it
    hid=(part==0)&(~skin)&(z<34)&(y>yc-3); cap_=bil(F,ys,zs,y2,np.maximum(z,-9.))+np.maximum(-9-z,0)*.25; na=np.where(hid&(na>cap_),na+(cap_-na)*top*(1-smooth(z,24,34)),na)
    h=smooth(a/np.maximum(ac,1),.12,1.)*(~up)*np.where(part==1,smooth(y,yc-34,yc-6),1.)*smooth(z,*o.get('neck',(2.,14.))); Q[:,1]=np.where(up,Q[:,1],y+(ye-yc)*h); na=np.where(up,na,a+(ae-ac)*h*np.where(a>0,a/np.maximum(ac,1),0)); Q[:,0]=np.sign(x)*na
    rep.append('edge of the jaw moved in / down by depth (mm): '+' '.join('%.0f:%+.1f/%+.1f'%(zs[i],E[i,0]-C[i,0],E[i,1]-C[i,1]) for i in range(4,len(zs),5))); return Q,(zs,C,E,F,ys),rep

def fair(P0,Q,T,keep,rounds=30,back=.57):
    """evens the moved part: every point goes towards the middle of its neighbours and half of it back (no shrinking); keep 1 = stays"""
    _,key=np.unique(P0.round(3),axis=0,return_inverse=True); key=key.ravel(); n=key.max()+1; q=np.zeros((n,3)); q[key]=Q; k=np.ones(n); np.minimum.at(k,key,1-keep); e=np.unique(np.sort(key[T][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); e=e[e[:,0]!=e[:,1]]; deg=np.bincount(e.ravel(),minlength=n)
    for r in range(rounds):
        for g in(.55,-back):
            s=np.zeros((n,3)); np.add.at(s,e[:,0],q[e[:,1]]); np.add.at(s,e[:,1],q[e[:,0]]); q=q+g*(k*(deg>0))[:,None]*(s/np.maximum(deg,1)[:,None]-q)
    return q[key]

def run(P,T,part,skin,c,o):
    Q,inf,rep=shape(P,T,part,skin,c,o); moved=np.linalg.norm(Q-P,axis=1); y,z=P[:,1],P[:,2]; a=np.abs(P[:,0]); zone=smooth(moved,.05,.8)*smooth(a,5,14)*(1-smooth(z,56,66)); Q=fair(P,Q,T,1-zone,o.get('even',30)); rep.append(f'{int((moved>.1).sum())} points moved, up to {moved.max():.1f} mm'); return Q,rep,zone

def hook(reg,d,t):
    """d points of the head in portrait px (triangles t), before it is painted"""
    c=reg.c; o=c.jawline; P=reg.world(d); w=np.zeros(len(d)); m=reg.mane[2]; w[:len(m)]=m; Q,rep,zone=run(P,t,np.zeros(len(P)),w<.3,c,o); [print('jawline:',r) for r in rep]; mv=np.linalg.norm(Q-P,axis=1); ytop=goal(c,o)[4][0]; w=w*(1-smooth(mv,0,1)*(P[:,2]>-12)*(1-smooth(P[:,1],ytop-6,ytop+8))); reg.mane=(*reg.mane[:2],w); return reg.portrait(Q)

def under(model,reg):
    """the skin under the jaw, between its edge, the middle line and the neck: evened, it had steps there"""
    c=reg.c; o=c.jawline; use=[q for n,q in model.parts if n in('Portrait','Neck')]; P=np.concatenate([q['pos']*1000 for q in use]); off=0; T=[]
    for q in use: T.append(q['tris']+off); off+=len(q['pos'])
    T=np.concatenate(T); zg,wg,yg,_,_=goal(c,o); k=zg.argsort(); a=np.abs(P[:,0]); x,y,z=P.T; w=np.interp(z,zg[k],wg[k]); e=np.interp(z,zg[k],yg[k]); f=smooth(z,2,10)*(1-smooth(z,50,60))*smooth(a,2.,7.)*np.maximum(1-smooth(a-w,-3.5,.5),smooth(e-y,2.,7.))*(1-smooth(y-e,-1.,1.5))*smooth(y,612,634)
    Q=fair(P,P,T,1-f,o.get('under',40)); r_=o.get('tip',(1.2,10.,12)); g=smooth(z,46,54)*(1-smooth(y,657,661.5))*(1-smooth(a,18,24)); Q=fair(Q,Q,T,1-g,r_[2],0.); Q[:,1]-=r_[0]*np.exp(-(a/r_[1])**2)*smooth(z,40,52)*(1-smooth(y,652,664));      # the chin is round from the front, its lowest point in the middle
    off=0; N=normals(Q,T); d=np.linalg.norm(Q-P,axis=1); print(f'jawline: under the jaw {int((d>.1).sum())} points evened, up to {d.max():.1f} mm')
    for q in use: k=slice(off,off+len(q['pos'])); off=k.stop; q['pos']=Q[k]/1000; q['normal']=unit(mix(q['normal'],N[k],smooth(d[k],.05,.5)))

def light(model,reg):
    """what the front camera sees of cheeks, jaw and neck: the pictures already hold the shadow there, the light of the game must not lay a second one over it (dark rim round the chin, grey cheek)"""
    o=reg.c.jawline['tone']; f=o.get('light',.8); y1=o.get('top',(765.,800.)); s_=o.get('flat',.3)
    for n,q in model.parts:
        if n not in('Portrait','Neck'): continue
        p=q['pos']*1000; N=q['normal']; k=f*smooth(N[:,2],*o.get('seen',(-.05,.25)))*(1-smooth(p[:,1],*y1))*smooth(p[:,2],-25,-5)*np.maximum(smooth(np.abs(p[:,0]),18,36),1-smooth(p[:,1],668,684)); q['normal']=unit(mix(N,unit(np.column_stack([s_*N[:,0],s_*N[:,1]+.1,np.ones(len(N))])),k))
        # under the chin: one even course of the light from the chin into the neck for both parts, they cross each other there and a step showed as a jagged edge from below
        zg,wg,yg,_,_=goal(reg.c,reg.c.jawline); i=zg.argsort(); x,y,z=p.T; a=smooth(z,30,64); N=q['normal']; k=smooth(np.interp(z,zg[i],wg[i])-np.abs(x),2,9)*smooth(z,18,28)*smooth(-N[:,2],-.98,-.9)*(1-smooth(y,668,676))*(1-smooth(z,62,68)); q['normal']=unit(mix(N,unit(np.column_stack([x/45,.15-1.15*a,1-.8*a])),k))

def shadow(model,reg):
    """the soft shadow under chin and jaw as in the front picture; jaw and neck were moved after they were painted, so it had slipped upwards out of sight"""
    from project import fragments; from skin import classes,matte,read,soft,shrink,inpaint,grow,fblur
    c=reg.c; o=c.jawline['tone']; F=reg.head['front'].data.astype(np.float32); cl=classes(c.name,'front'); hm=matte(c.name,'front'); H,W=cl.shape; row=np.arange(H)[:,None]; lo,hi=o.get('rows',(800,985)); face=(cl==3)&(row>lo)&(row<hi)
    edge=np.where(face.any(0),H-1-face[::-1].argmax(0),np.nan); ok_=np.isfinite(edge); cols=np.arange(W); edge=np.interp(cols,cols[ok_],edge[ok_]); edge=np.convolve(np.pad(edge,6,mode='edge'),np.ones(13)/13,'valid')
    g=shrink(((cl==2)&(hm<.06)).astype(np.float32),5); g=soft(g,1.5); fl=inpaint(F,(((cl==2)&(hm<.06))).astype(np.float32)*(row>edge[None]+3)); wide=fblur(fl,o.get('calm',9.)); y0,y1=o.get('fade',(985,1040)); under_=o.get('under',5.); A=model.atlas; rep=[]
    for n,q in model.parts:
        if n not in('Portrait','Neck'): continue
        d=reg.portrait(q['pos']*1000); N=q['normal']; D=np.column_stack([d,N,q['pos'][:,2]*1000]); uv=q['uv']*4096; tot=0; seen=np.zeros((4096,4096),bool) if n=='Neck' else None
        for x,y,tri,s,w in fragments(uv,q['tris']):
            a,b,e=tri.T; s=s[:,None]; w=w[:,None]; X=D[a]*(1-s-w)+D[b]*s+D[e]*w; u,v=X[:,0]+c.skull_axis,X[:,1]; m=np.linalg.norm(X[:,3:6],axis=1)+1e-9; ny,nz=X[:,4]/m,X[:,5]/m; j=np.interp(u,cols,edge)
            up=j-v; t=np.maximum(smooth(up,2,40),.6*smooth(66-X[:,6],4,30)*smooth(up,0,10)); r=np.maximum(v,j+under_+o.get('open',34.)*t)      # below the edge the picture itself; what only other cameras see gets lighter again with the distance, the same for jaw and neck
            if n=='Neck': k=smooth(np.maximum(nz,-ny*smooth(X[:,6],0,8)),.05,.3)*(1-smooth(v,y0,y1))*smooth(u,cols[ok_][0]-6,cols[ok_][0]+14)*(1-smooth(u,cols[ok_][-1]-14,cols[ok_][-1]+6)); k=k*np.where(v>j+under_,smooth(read(g,u,r),.3,.9),smooth(read(g,u,j+under_+6),.3,.9))
            else: k=o.get('below',1.)*smooth(-ny,*o.get('round',(.2,.65)))*smooth(-nz,*o.get('hidden',(-.35,0.)))*smooth(X[:,6],4,16)*smooth(v,j-75,j-60)
            i=k>.004; x,y,k=x[i],y[i],k[i]; h=A.pixels[y,x,:3].astype(np.float32); A.pixels[y,x,:3]=mix(h,mix(read(fl,u[i],r[i]),read(wide,u[i],r[i]),1-smooth(v[i]-j[i],under_-1,under_+12)),k).clip(0,255).round().astype('uint8'); tot+=int((k>.5).sum())
            if n=='Neck': seen[y,x]=True
        if n=='Neck' and seen.any():
            yy,xx=np.nonzero(seen); l,r_,t,b=xx.min()-8,xx.max()+9,yy.min()-8,yy.max()+9; full=np.zeros((4096,4096),bool)
            for x,y,*_ in fragments(uv,q['tris']): full[y,x]=True
            M=full[t:b,l:r_]; z=inpaint(A.pixels[t:b,l:r_,:3].astype(np.float32),M.astype(np.float32)); yy,xx=np.nonzero((grow(M.astype(np.float32),5)>.5)&~M&(grow(seen[t:b,l:r_].astype(np.float32),7)>.5)); A.pixels[yy+t,xx+l,:3]=z[yy,xx].clip(0,255).astype('uint8')
        rep.append(f'{n} {tot}')
    print('jawline: shadow under the jaw from the front picture, texels',', '.join(rep))

def spots(model,reg):
    """the shadow of the hair at the edge of the front picture lies as a smudge on the side of the cheek: the tone in the large follows head_left there, tied to the skin around the spot. spots=((side, column, row, half width, half height), ...) in px of head_left"""
    from project import fragments; from skin import read,inpaint,fblur
    c=reg.c; S=c.jawline['tone'].get('spots',()); q=dict(model.parts)['Portrait']; A=model.atlas; d=reg.portrait(q['pos']*1000); uv=q['uv']*4096; D=np.column_stack([d[:,2],curve(d[:,1],c.side_y),q['normal'][:,0]]); L=fblur(reg.head['left'].data.astype(np.float32),7); H,W=L.shape[:2]; Y,X=np.mgrid[0:H,0:W].astype(np.float32)
    for sg,u0,v0,rx,ry in S:
        t=q['tris'][d[q['tris']][:,:,0].mean(1)*sg>40]; near=(np.abs(D[t][:,:,0]-u0).min(1)<4*rx)&(np.abs(D[t][:,:,1]-v0).min(1)<4*ry)&(D[t][:,:,2].mean(1)*sg>.1); t=t[near]; col=np.zeros((H,W,3),np.float32); hit=np.zeros((H,W),np.float32); B=[]
        for x,y,tri,s,w in fragments(uv,t): a,b,e=tri.T; s=s[:,None]; w=w[:,None]; Q=D[a]*(1-s-w)+D[b]*s+D[e]*w; B.append((x,y,Q)); i=Q[:,1].round().astype(int).clip(0,H-1),Q[:,0].round().astype(int).clip(0,W-1); np.add.at(col,i,A.pixels[y,x,:3].astype(np.float32)); np.add.at(hit,i,1)
        m=hit>0; col[m]/=hit[m][:,None]; r=np.sqrt(((X-u0)/rx)**2+((Y-v0)/ry)**2); k=1-smooth(r,.55,1.15); ratio=fblur(inpaint(col,m.astype(np.float32)),5)/np.maximum(L,8); lum=col.mean(2); out=m&(r>1.25)&(lum>105)&(X>u0-.6*rx); goal_=fblur(inpaint(ratio,out.astype(np.float32)),8); g=1+((goal_/np.maximum(ratio,.05)).clip(.92,1.5)-1)*k[...,None]
        for x,y,Q in B: h=A.pixels[y,x,:3].astype(np.float32); A.pixels[y,x,:3]=(h*read(g,Q[:,0],Q[:,1])).clip(0,255).round().astype('uint8')
        print(f'jawline: spot on the cheek {sg:+d} at {u0},{v0}: tone x {g[int(v0),int(u0)].round(2)}, most {g.max():.2f}')

def chin(model,reg):
    """evening the underside drew the corners of the chin in: back to the outline of the front picture, by height"""
    c=reg.c; o=c.jawline; r_=o['tone'].get('chin')
    if not r_: return
    wide=goal(c,o)[3]; q=dict(model.parts)['Portrait']; P=q['pos']*1000; T=q['tris']; Q=P.copy(); ys=np.arange(r_[0]-3,r_[3]+3,.75); a_=np.abs(P[:,0]); T_=T[(P[T][:,:,2].min(1)>8)&(P[T][:,:,1].max(1)<r_[3]+8)]; E=np.concatenate([T_[:,[0,1]],T_[:,[1,2]],T_[:,[2,0]]]); rep=[]
    from costume import gauss
    def outline(Q):
        A,B=Q[E[:,0]],Q[E[:,1]]; w=[]
        for y in ys: k=(A[:,1]-y)*(B[:,1]-y)<0; f=(y-A[k,1])/(B[k,1]-A[k,1]); w.append(np.abs(A[k,0]+(B[k,0]-A[k,0])*f).max() if k.any() else 0.)
        return np.array(w)
    for n in range(3):
        w=outline(Q); d=np.where(w>4,wide(ys)-w,0.); rep.append('/'.join('%.1f'%v for v in d[4:-4:4])); d=gauss(d.clip(-1.5,4.5),1.)*smooth(ys,r_[0],r_[1])*(1-smooth(ys,r_[2],r_[3])); x,y,z=Q.T; k=np.interp(y,ys,d)*smooth(np.abs(x)/np.maximum(np.interp(y,ys,w),4),.35,1.)*smooth(z,20,44); Q[:,0]+=np.sign(x)*k
    e=np.linalg.norm(Q-P,axis=1); N=normals(Q,T); q['normal']=unit(mix(q['normal'],N,.6*smooth(e,.05,.5))); q['pos']=Q/1000; print('jawline: corner of the chin, mm too narrow from height %.0f up in steps of 3: '%(ys[4])+' | '.join(rep+['/'.join('%.1f'%v for v in (wide(ys)-outline(Q))[4:-4:4])]))

def tone(model,reg):
    chin(model,reg); shadow(model,reg); spots(model,reg); light(model,reg)
