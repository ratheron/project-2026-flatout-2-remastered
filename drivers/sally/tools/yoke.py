"""Shoulders beside the neck: a clean, even piece in place of the squeezed walls of the old collar, whose texture area is far too small.
A grid around the neck follows the top of the fitted body; the triangles of the body below it are left out."""
from surface import *

OUT=((0,45,90,135,180),(96,114,124,108,82))

def heights(X,Z,q,n,w_,t,top):
    """highest point of the triangles t above every place (X,Z), with its normal and weights"""
    a,b,c=(q[t[:,i]][:,[0,2]] for i in range(3)); e=b-a; f=c-a; det=e[:,0]*f[:,1]-e[:,1]*f[:,0]; ok=np.abs(det)>1e-3; t,a,e,f,det=t[ok],a[ok],e[ok],f[ok],det[ok]; H=np.full(len(X),np.nan); N=np.zeros((len(X),3)); B=np.full((len(X),w_.shape[1]),np.nan)
    for i,(x,z) in enumerate(zip(X,Z)):
        u,v=x-a[:,0],z-a[:,1]; s=(u*f[:,1]-v*f[:,0])/det; w=(v*e[:,0]-u*e[:,1])/det; k=np.nonzero((s>=-.001)&(w>=-.001)&(s+w<=1.001))[0]
        if not len(k): continue
        g=np.stack([1-s[k]-w[k],s[k],w[k]],1); y=(q[t[k],1]*g).sum(1); m=(n[t[k]]*g[...,None]).sum(1); y=np.where((m[:,1]>0)&(y<top),y,-1e9); j=y.argmax()
        if y[j]>-1e8: H[i]=y[j]; N[i]=m[j]; B[i]=(w_[t[k[j]]]*g[j][:,None]).sum(0)
    return H,N,B

def shape(cfg,b,around=96,rows=18):
    from costume import FLAT,gauss
    F=FLAT[cfg.gender]; q,t,part=b['q'],b['tris'],b['part']; nz=cfg.world.get('neckz',0.); n=normals(q,t); a=np.linspace(-np.pi,np.pi,around+1)[:-1]; d=np.degrees(np.abs(a)); r1=np.interp(d,*OUT); r0=np.interp(d,(0,45,90,135,180),F['r'])-1; f=np.linspace(0,1,rows); R=r0[:,None]*(1-f)+r1[:,None]*f; X=R*np.sin(a)[:,None]; Z=nz+R*np.cos(a)[:,None]
    s=np.isin(part,(0,1,2))&(q[t][...,1].max(1)>cfg.collar[0]-120); H,N,B=heights(X.ravel(),Z.ravel(),q,n,b['W'],t[s],max(F['h'])+30); B=B.reshape(R.shape+(-1,)); H=H.reshape(R.shape); N=N.reshape(R.shape+(3,)); raw=H.copy(); m_=(-np.arange(around))%around; H=np.fmin(H,np.where(np.abs(H-H[m_])>5,H[m_],H)); raw=np.where(raw>H+5,np.nan,raw)      # a tip of the old collar stands on one side only
    # holes and folds: from the neighbours, then even
    for _ in range(40):
        if np.isfinite(H).all(): break
        J=np.stack([np.roll(B,1,0),np.roll(B,-1,0),np.concatenate([B[:,1:],B[:,-1:]],1),np.concatenate([B[:,:1],B[:,:-1]],1)]); g_=np.isfinite(J); B=np.where(np.isfinite(B),B,np.where(g_.any(0),np.where(g_,J,0).sum(0)/np.maximum(g_.sum(0),1),np.nan)); W=np.stack([np.roll(H,1,0),np.roll(H,-1,0),np.c_[H[:,1:],H[:,-1]],np.c_[H[:,0],H[:,:-1]]]); H=np.where(np.isfinite(H),H,np.nanmean(W,0))
    def med(h): P=np.pad(np.r_[h[-3:],h,h[:3]],((0,0),(1,1)),mode='edge'); W=np.stack([P[3+i:P.shape[0]-3+i,1+j:P.shape[1]-1+j] for i in range(-3,4) for j in(-1,0,1)]); return np.median(W,0)
    S=med(med(H)); S=np.r_[S[-12:],S,S[:12]]; S=np.column_stack([gauss(S[:,j],2.) for j in range(rows)])[12:-12]; S=np.stack([gauss(S[i],1.) for i in range(around)]); g=smooth(np.arange(rows),rows-5,rows-1)[None]; ok=np.isfinite(raw); y=np.where(ok,S*(1-g)+np.where(ok,raw,0)*g,S)+.8-2.2*smooth(np.arange(rows),rows-3,rows-1)[None]
    P=np.stack([X,y,Z],-1); P=np.concatenate([np.stack([X[:,0]*.72,y[:,0]+3,nz+(Z[:,0]-nz)*.72],-1)[:,None],P],1); nb=np.concatenate([N[:,:1],N],1); P=np.concatenate([P,P[:1]],0); nb=np.concatenate([nb,nb[:1]],0); wb=np.concatenate([B[:,:1],B],1); wb=np.concatenate([wb,wb[:1]],0); wb=np.nan_to_num(wb); wb/=np.maximum(wb.sum(-1,keepdims=True),1e-6)
    # body triangles that lie under it
    k=np.isin(part,(0,1,2)); C=q[t]; rr=np.hypot(C[...,0],C[...,2]-nz); aa=np.degrees(np.arctan2(np.abs(C[...,0]),C[...,2]-nz)); ang=np.arctan2(C[...,0],C[...,2]-nz); i=np.rint((ang+np.pi)/(2*np.pi)*around).astype(int)%around; lim=np.interp(aa,*OUT); j=((rr-r0[i])/(r1[i]-r0[i])*(rows-1)).clip(0,rows-1).astype(int); under=(rr<lim-9)&(C[...,1]>S[i,j]-45); flap=(cfg.gender=='male')&(rr<lim+32)&(C[...,1]>S[i,-1]+7)&(np.abs(C[...,0])<105)&(np.abs(C[...,0])>14); far=flap&(C[...,1]>S[i,-1]+30); drop=k&(under|(flap&(C[...,1]>S[i,-1]+12))).all(1)|k&far.any(1)&(rr<lim+32).all(1)&(C[...,1]>S[i,-1]+6).all(1); print(f"shoulders: {drop.sum()} triangles of the body replaced by {2*around*(rows)}, holes {int((~ok).sum())}, evened out up to {np.nanmax(np.abs(S-raw)):.0f} mm"); return P,nb,wb,drop

def front(X,Y,q,w_,t):
    """nearest surface to the camera in front at every place (X,Y): depth, weights"""
    a,b,c=(q[t[:,i]][:,:2] for i in range(3)); e=b-a; f=c-a; det=e[:,0]*f[:,1]-e[:,1]*f[:,0]; ok=np.abs(det)>1e-3; t,a,e,f,det=t[ok],a[ok],e[ok],f[ok],det[ok]; Z=np.full(len(X),np.nan); B=np.full((len(X),w_.shape[1]),np.nan); lo=np.minimum(np.minimum(a,a+e),a+f); hi=np.maximum(np.maximum(a,a+e),a+f)
    for i,(x,y) in enumerate(zip(X,Y)):
        c_=np.nonzero((lo[:,0]<=x)&(hi[:,0]>=x)&(lo[:,1]<=y)&(hi[:,1]>=y))[0]; u,v=x-a[c_,0],y-a[c_,1]; s=(u*f[c_,1]-v*f[c_,0])/det[c_]; w=(v*e[c_,0]-u*e[c_,1])/det[c_]; k=(s>=-.001)&(w>=-.001)&(s+w<=1.001)
        if not k.any(): continue
        g=np.stack([1-s[k]-w[k],s[k],w[k]],1); T=t[c_[k]]; z=(q[T,2]*g).sum(1); j=z.argmax(); Z[i]=z[j]; B[i]=(w_[T[j]]*g[j][:,None]).sum(0)
    return Z,B

def chest(cfg,o,b,cols=33,rows=70):
    """front of the torso between hem and shoulders: smooth, without the edges of the old jacket. Returns points (rows,cols), weights, triangles to leave out"""
    from costume import gauss,fill,crossings
    q,t=b['q'],b['tris']; k=np.nonzero(b['show']==0)[0]; ring=b['yoke'][0][:,-3]; nz=cfg.world.get('neckz',0.); ring=ring[(ring[:,2]>nz+25)]; ring=ring[np.argsort(ring[:,0])]; bot=cfg.world['hem']+18
    Y=np.arange(bot,cfg.collar[0]-20,6.); l,r=crossings(q,t,1,0,Y,np.abs(q[:,0])<cfg.world['armpit']); hw=np.minimum(gauss(fill(np.minimum(-l,r)),3)*.80,118); u=np.linspace(-1,1,cols); v=np.linspace(0,1,rows)
    yt=lambda x: np.interp(x,ring[:,0],ring[:,1]); X=np.zeros((rows,cols)); H=X.copy()
    for _ in range(4): W=np.interp(H if _ else np.broadcast_to((bot+v*(cfg.collar[0]-60-bot))[:,None],X.shape),Y,hw); X=u[None]*W; top=yt(X); H=bot+v[:,None]*(top-bot)
    Z,B=front(X.ravel(),H.ravel(),q,b['W'],t[k]); Z=Z.reshape(X.shape); B=B.reshape(X.shape+(-1,)); miss=int((~np.isfinite(Z)).sum()); raw=Z.copy()
    for i in range(rows): Z[i]=fill(Z[i])
    m=(Z+Z[:,::-1])/2; Z=np.where(np.abs(Z-m)>2.5,np.minimum(Z,Z[:,::-1])+1,Z)
    P=np.pad(Z,((3,3),(3,3)),mode='reflect',reflect_type='odd'); S=np.median(np.stack([P[3+i:3+i+rows,3+j:3+j+cols] for i in range(-3,4) for j in range(-3,4)]),0); S=np.stack([gauss(r_,1.6) for r_ in S]); S=np.stack([gauss(c_,1.6) for c_ in S.T],1)
    e=np.minimum(np.arange(cols),np.arange(cols)[::-1])[None]; f=np.minimum(np.arange(rows)[:,None]*1.,99); edge=1-np.minimum(smooth(e,0,4),smooth(f,0,4)); S=S*(1-edge)+np.where(np.isfinite(raw),raw,S)*edge+.6-1.6*(1-np.minimum(smooth(e,0,1),smooth(f,0,1)))
    for i in range(rows):
        for j in range(B.shape[2]): B[i,:,j]=fill(B[i,:,j])
    B=np.nan_to_num(B); B/=np.maximum(B.sum(-1,keepdims=True),1e-6)
    # what lies behind it
    C=q[t]; lim=np.interp(C[...,1],Y,hw)-9; zs=np.full(C.shape[:2],np.nan); iv=np.clip((C[...,1]-bot)/np.maximum(yt(C[...,0])-bot,1),0,1)*(rows-1); iu=np.clip((C[...,0]/np.maximum(lim+9,1)+1)/2,0,1)*(cols-1); zs=S[iv.round().astype(int),iu.round().astype(int)]
    drop=(b['show']==0)&((np.abs(C[...,0])<lim)&(C[...,1]>bot+9)&(C[...,1]<yt(C[...,0])+4)&(C[...,2]>zs-40)).all(1); print(f'chest: {drop.sum()} triangles replaced, {miss} holes, evened out up to {np.nanmax(np.abs(S-raw)):.0f} mm (95%: {np.nanpercentile(np.abs(S-raw),95):.0f})'); return np.stack([X,H,S],-1),B,drop

BOX=(24,1764,704,3310)      # chest on the skin

def chestpart(b,box=BOX):
    """(points, triangles, atlas, weights, normals, attributes) for the painter"""
    P,W=b['chest']; r,c,_=P.shape; T=grid(r,c); n=normals(P.reshape(-1,3),T)
    if n[:,2].mean()<0: T=T[:,::-1]; n=-n
    uv=rect(box,griduv(r,c,1-np.linspace(0,1,r))).reshape(-1,2); return P.reshape(-1,3),T,uv,W.reshape(r*c,-1),n,np.stack([0*n[:,0],0*n[:,0],np.abs(n[:,0])],1)

def prepare(cfg,b,o=None):
    P,N,W,drop=shape(cfg,b); h,m,_=P.shape; b['yoke']=(P,N,W); b['show']=np.where(drop,-1,b['part'])
    if o is not None and getattr(cfg,'chest',True): C,CW,dc=chest(cfg,o,b); b['chest']=(C,CW); tuck_rim(cfg,b); b['show']=np.where(dc|remains(cfg,b,dc),-1,b['show'])
    T=grid(h,m); f=normals(P.reshape(-1,3),T)[:,1].mean()<0; b['flip']=bool(f); T=grid(h,m,bool(f)); keep=b['tris'][~drop&np.isin(b['part'],(0,))]; b['sq']=np.r_[b['q'],P.reshape(-1,3)]; b['st']=np.r_[keep,T+len(b['q'])]; sink(cfg,b); return b

def tuck_rim(cfg,b):
    """the outer rim of the shoulder piece goes on under the chest instead of standing in it as a wall (setting rim)"""
    if not getattr(cfg,'rim',None): return
    P=b['yoke'][0]; C=b['chest'][0]; k=(np.abs(P[:,-3,0])<np.abs(C[-1,-1,0])-6)&(P[:,-3,2]>cfg.world.get('neckz',0.)+25)
    for i,d in((-2,.5),(-1,1.)): P[k,i]=P[k,-3]-np.array([0,9.,cfg.rim])*d

def remains(cfg,b,dc,near=30.):
    """what is left of the old collar behind the front of chest and shoulder piece, or not far before it (setting rim)"""
    out=np.zeros(len(b['tris']),bool)
    if not getattr(cfg,'rim',None): return out
    P,C=b['yoke'][0],b['chest'][0]; q=np.r_[P.reshape(-1,3),C.reshape(-1,3)]; t=np.r_[grid(*P.shape[:2]),grid(*C.shape[:2])+P.shape[0]*P.shape[1]]; nz=cfg.world.get('neckz',0.); k=np.nonzero((b['show']==0)&~dc)[0]; V=b['q'][b['tris'][k]]; s=(V[...,1].min(1)>cfg.collar[0]-150)&(np.abs(V[...,0]).max(1)<np.abs(C[-1,-1,0])+30)&(V[...,2].max(1)>nz+5); k,V=k[s],V[s]
    w=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3,1/3,1/3]]); p=np.einsum('sj,kjc->ksc',w,V); f=q[t]; t=t[f[...,2].max(1)>nz]; Z,_=front(p[...,0].ravel(),p[...,1].ravel(),q,np.zeros((len(q),1)),t); Z=Z.reshape(p.shape[:2]); hid=np.isfinite(Z)&(p[...,2]<Z+near); out[k[hid.mean(1)>np.where(np.abs(V[...,0]).max(1)>np.abs(C[-1,-1,0])-14,.99,.7)]]=True; print('old collar:',int(out.sum()),'triangles behind chest and shoulders left out'); return out

def sink(cfg,b,deep=5.):
    """what is left of the old collar under the new pieces goes below their surface"""
    import throat; nz=cfg.world.get('neckz',0.); at=throat.top(b,nz); q=b['q']; a=np.arctan2(q[:,0],q[:,2]-nz); r=np.hypot(q[:,0],q[:,2]-nz); H,_,_,r0,r1=at(a,r); up=np.zeros(len(q),bool); up[np.unique(b['tris'][np.isin(b['part'],(0,1,2))])]=True
    # columns under the shoulder piece; at its rim the body goes on, there nothing moves
    d=deep*smooth(r1-r,1,9); k=up&(r<r1-1)&(r>r0*.6)&(q[:,1]>H-d)&(q[:,1]<H+70)&(q[:,1]>cfg.collar[0]-110); n1=int(k.sum()); q[k,1]=(H-d)[k]; n2=0
    if 'chest' in b:
        P,_=b['chest']; h,m,_=P.shape; Y=P[:,m//2,1]; i=np.interp(q[:,1],Y,np.arange(h)); j=np.rint(i).astype(int); W=np.abs(P[j,-1,0]); u=(q[:,0]/np.maximum(W,1)+1)/2*(m-1); l=np.rint(u).astype(int).clip(0,m-1); top=P[-1,l,1]; j=np.rint((q[:,1]-P[0,l,1])/np.maximum(top-P[0,l,1],1)*(h-1)).astype(int); on=up&(np.abs(q[:,0])<W-3)&(j>=2)&(j<h); Z=P[j.clip(0,h-1),l,2]; e=deep*smooth(W-np.abs(q[:,0]),3,12)*smooth(j,2,6); k=on&(q[:,2]>Z-e)&(q[:,2]>0); n2=int(k.sum()); q[k,2]=(Z-e)[k]
    print(f'old collar: {n1} points under the shoulders and {n2} under the chest pushed below the surface')

def build(model,cfg,b,shade,box=(2280,2200,4070,2560)):
    P,N,W=b['yoke']; h,m,_=P.shape; T=grid(h,m,b['flip']); n=normals(P.reshape(-1,3),T).reshape(h,m,3); n[0]=n[-1]=unit(n[0]+n[-1]); g=smooth(np.arange(m),m-5,m-1)[None,:,None]; n=unit(n*(1-g)+N*g); attr=np.stack([np.zeros((h,m)),np.zeros((h,m)),np.abs(n[...,0])],-1); v=np.linspace(0,1,h); Q=P.transpose(1,0,2)
    import throat; throat.join(model,cfg,shade)
    model.patch('Yoke',Q,box,shade,W.transpose(1,0,2).reshape(-1,W.shape[-1]),not b['flip'],u=v,n=n.transpose(1,0,2).reshape(-1,3),attr=attr.transpose(1,0,2))

def light(model,cfg):
    """the light on the neckline: neck and chest meet at an angle that no picture shows, so in the game the chest would be bright and the neck dark. Both normals turn to the same direction there"""
    nz=cfg.world.get('neckz',0.); F=cfg.landmarks['neckFront']; from_=None
    if hasattr(model,'flare_'): return      # the neck curves into the chest: its real directions are right
    for name,q in model.parts:
        if name=='Neck': from_=q['pos'][:,1].min()*1000
    if from_ is None: return
    base=None
    for name,q in model.parts:
        if name=='Yoke': p=q['pos']*1000; r=np.hypot(p[:,0],p[:,2]-nz); k=(p[:,2]>nz+20)&(np.abs(p[:,0])<25); base=(np.median(p[k&(r<np.quantile(r[k],.3)),1]),np.quantile(r[k],.1)) if k.any() else None
    if base is None: return
    y0,r0=base; print(f'neckline at {y0:.0f} mm, {r0:.0f} mm from the axis')
    for name,q in model.parts:
        if name not in('Yoke','Chest','Body','Neck'): continue
        p=q['pos']*1000; x,z=p[:,0],p[:,2]-nz; r=np.hypot(x,z)+1e-6; front=smooth(z/r,.1,.55); to=unit(np.column_stack([x/r,np.full(len(r),.22),z/r]))
        w=front*((1-smooth(r,r0+8,r0+75))*(1-smooth(p[:,1],y0+20,y0+60)) if name!='Neck' else 1-smooth(p[:,1],y0-5,y0+50))*.85
        q['normal']=unit(mix(q['normal'],to,w))
