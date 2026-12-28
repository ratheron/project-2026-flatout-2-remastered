"""Where a bare neck runs into chest and shoulders: the last rows of the neck curve into the surface of the shoulders instead of cutting through it,
and the colour goes over into the one of the body pictures on the way. driver.py: bare=dict(turn=(48,72) degrees from the front up to where it does so, size=(up, out) in mm)"""
from surface import *

def top(b,nz):
    """height, normal and weights of the shoulder piece at (angle, distance from the axis)"""
    P,_,W=b['yoke']; h,m,_=P.shape; r=np.hypot(P[...,0],P[...,2]-nz)[:,1:]; H=P[:,1:,1]; W=W[:,1:]; T=grid(h,m-1); n=normals(P[:,1:].reshape(-1,3),T).reshape(h,m-1,3); n=n*np.sign(n[...,1].mean()); n[0]=n[-1]=unit(n[0]+n[-1])
    def at(a,R):
        i=(np.mod(a+np.pi,2*np.pi)/(2*np.pi)*(h-1)).clip(0,h-1-1e-6); k=i.astype(int); g=(i-k)[...,None]; r0=r[k,0]*(1-g[...,0])+r[k+1,0]*g[...,0]; r1=r[k,-1]*(1-g[...,0])+r[k+1,-1]*g[...,0]; j=((R-r0)/(r1-r0)*(m-2)).clip(0,m-2-1e-6); l=j.astype(int); q=(j-l)[...,None]
        f=lambda V: (V[k,l]*(1-g)+V[k+1,l]*g)*(1-q)+(V[k,l+1]*(1-g)+V[k+1,l+1]*g)*q
        return f(H[...,None])[...,0],unit(f(n)),f(W),r0,r1
    return at

def flare(reg,p,f,rows=11):
    """p (rows, columns, 3) in mm, f the rows' place 0 jaw .. 1 collar -> points, places, how far into the shoulders (0..1), end normals, end weights"""
    import costume
    c=reg.c; o,b=costume.fitted(c,reg)
    if 'yoke' not in b: return None
    nz=c.world.get('neckz',0.); at=top(b,nz); t0,t1=c.bare.get('turn',(48,72)); up,out=c.bare.get('size',(24.,26.)); h,m,_=p.shape; fine=np.linspace(0,h-1,400); k=np.minimum(fine.astype(int),h-2); g=(fine-k)[:,None,None]; Q=p[k]*(1-g)+p[k+1]*g; F=np.interp(fine,np.arange(h),f.ravel()); a=np.arctan2(Q[...,0],Q[...,2]-nz); R=np.hypot(Q[...,0],Q[...,2]-nz); H,_,_,_,_=at(a,R); under=(Q[...,1]<H)&(F[:,None]>.3); cut=np.where(under.any(0),under.argmax(0),len(F)-40)
    s=1-smooth(np.degrees(np.abs(a[cut,np.arange(m)])),t0,t1) if t1<180 else np.ones(m); L=np.concatenate([np.zeros((1,m)),np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=-1),0)]); OP=c.bare.get('open'); far=np.full(m,out)
    if OP is not None:      # only as far as the clothes are open there (width by height in the front picture, less OP mm)
        NY,NL,NR=costume.neckline(c,reg,o); J=np.arange(m); aj=a[cut,J]; xj=np.abs(np.sin(aj))*R[cut,J]; W_=lambda y: np.where(aj<0,np.interp(y,NY,NL),np.interp(y,NY,NR))-OP; room=np.minimum(W_(Q[cut,J,1]),W_(Q[cut,J,1]-8)+2)-xj; s=s*smooth(room,-1.5,2.5); far=np.minimum(out,np.maximum(room,0)/np.maximum(np.abs(np.sin(aj)),.05)+1.5)
    P=np.zeros((h+rows-4,m,3)); FF=np.zeros((h+rows-4,m)); G=np.zeros_like(FF); n1=np.zeros((m,3)); w1=np.zeros((m,11)); up_=h-4
    for j in range(m):
        x=Q[cut[j],j]; aj=a[cut[j],j]; rj=R[cut[j],j]; u,v=up*s[j]*np.sqrt(far[j]/out)+1.,far[j]*s[j]+1.; la=max(L[cut[j],j]-u,L[cut[j],j]*.45); A=np.array([np.interp(la,L[:,j],Q[:,j,i]) for i in range(3)]); fa=np.interp(la,L[:,j],F); hB,nB,wB,_,r1=at(np.array(aj),np.array(min(rj+v,rj+60))); d=np.array([np.sin(aj),0,np.cos(aj)]); B=np.array([0,0,nz])+d*(rj+v); B[1]=hB-.5
        # upper rows: the old neck down to A
        old=np.interp(np.linspace(0,1,up_)**1.0,np.linspace(0,1,up_),np.minimum(f.ravel()[:up_]/max(f.ravel()[up_-1],1e-6),1))*la; P[:up_,j]=np.stack([np.interp(old,L[:,j],Q[:,j,i]) for i in range(3)],1); FF[:up_,j]=np.interp(old,L[:,j],F)
        # curve: leaves A in the direction of the neck, meets B in the direction of the shoulders
        dn=unit(np.array([np.interp(la+3,L[:,j],Q[:,j,i])-np.interp(la-3,L[:,j],Q[:,j,i]) for i in range(3)])); hB2=at(np.array(aj),np.array(rj+v-4))[0]; ds=unit(np.array([d[0]*4,hB-hB2,d[2]*4])); e=np.linalg.norm(B-A)*.42; t=np.linspace(0,1,rows+1)[1:,None]; C=A*(1-t)**3+3*(A+dn*e)*t*(1-t)**2+3*(B-ds*e)*t*t*(1-t)+B*t**3
        P[up_:,j]=C[:len(P)-up_]; FF[up_:,j]=fa+t[:len(P)-up_,0]*.35; G[up_:,j]=t[:len(P)-up_,0]*s[j]; n1[j]=nB; w1[j]=wB
        # where it does not flare (under the collar) it goes on down as before
        if s[j]<.999:
            low=np.interp(np.linspace(la,min(L[cut[j],j]+28,L[-1,j]),rows+1)[1:],L[:,j],np.arange(400)); D=np.stack([np.interp(low,np.arange(400),Q[:,j,i]) for i in range(3)],1); P[up_:,j]=P[up_:,j]*s[j]+D*(1-s[j])
    # on the way it never dips under the shoulders
    q=P[up_:-1]; ah=np.arctan2(q[...,0],q[...,2]-nz); rh=np.hypot(q[...,0],q[...,2]-nz); hh=at(ah,rh)[0]; q[...,1]=np.where(s[None]>.6,np.maximum(q[...,1],hh+.6*(1-G[up_:-1]**3)-.3),q[...,1]); P[up_:-1]=q
    print('neck flares into the shoulders: starts',np.round(P[up_-1,:,1].min()),'..',np.round(P[up_-1,:,1].max()),'mm high, ends',np.round(P[-1,m//2]),'columns flared',int((s>.5).sum()),'of',m); return P,FF,G,n1,w1,s

def join(model,reg,shade):
    """paint: the end of the neck takes the colour of the body pictures"""
    if not hasattr(model,'flare_'): return
    model.bare_join=reg.bare.get('blend',(.12,.92)); p,n,uv,t,g=model.flare_; A=model.atlas; px=A.pixels
    def sh(q,m,a):
        w=smooth(a[:,0],*model.bare_join); u,v=a[:,1],a[:,2]; i,j=np.rint(u).astype(int).clip(0,4095),np.rint(v).astype(int).clip(0,4095); old=px[j,i,:3].astype(np.float32); new=shade(q,m,np.column_stack([0*w,0*w,np.abs(m[:,0])])); hue=lambda c: c/np.maximum(c.sum(-1,keepdims=True),30)
        if reg.bare.get('skin_only'): w=w*(1-smooth(np.abs(hue(new)-hue(old)).sum(-1),.06,.14))*smooth(new.sum(-1)/np.maximum(old.sum(-1),30),.5,.7)      # never the jacket beside the throat
        return mix(old,new,w)
    k=(g[t]>0).any((1,2)); A.paint(uv,t[k],np.column_stack([p,n,g,uv]),sh)

def shoulders(cfg,reg,o):
    """bare shoulders: in the front picture hair lies over them; under the hair of the model there has to be skin. Hair further down on the chest stays"""
    from project import inpaint; from skin import soft,fblur
    if 'shoulders' not in cfg.bare: return None
    out=dict(reg.body)
    for v in('front','back'): out[v]=under(cfg,reg,o,v)
    return out

def under(cfg,reg,o,v):
    from project import inpaint; from skin import soft,fblur
    P=reg.body[v]; D=P.data; k=P.w/1254; x0=o.x0[v]; y0,y1=(q_*k for q_ in cfg.bare['shoulders'].get('rows',(238,262))); a,b=(q_*k for q_ in(cfg.bare['shoulders'].get('x',(36,124)) if v=='front' else (0,124))); H,W=D.shape[:2]; yy,xx=np.mgrid[0:H,0:W]; ax=np.abs(xx-x0); m=((ax>a)&(ax<b)&(yy<y1)).astype(np.float32); w=soft(m,5*k)*(1-smooth(yy,y0,y1)); w=np.where((yy<y0)&(ax>a+6*k)&(ax<b-6*k),1,w)
    # known skin: throat and the outer shoulders, by hue
    c=int(x0); r=int(230*k); n=int(9*k); F=reg.body['front'].data; c0=int(o.x0['front']); ref=np.median(F[r-n:r+n,c0-n:c0+n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30); s=(np.abs(hue(D)-hue(ref)).sum(-1)<.075)&P.mask&((ax<a)*(v=='front')|(ax>b))&(yy>195*k)&(yy<(y1+30*k)); t=int(300*k); box=(slice(0,t),slice(int(x0-190*k),int(x0+190*k))); f=D.copy(); f[box]=inpaint(D[box],s[box].astype(np.float32)); g=int(26*k); src=c-g+np.abs(np.mod(xx,4*g)-2*g); ry=np.clip(r-g//2+np.abs(np.mod(yy,2*g)-g),0,H-1); f=f+(F-fblur(F,5*k))[ry,(src-c+c0).clip(0,W-1)]*.8
    q=P.__class__.__new__(P.__class__); q.__dict__.update(P.__dict__); q.data=mix(D,f,w); print('shoulders: skin under the hair,',v,int(s[box].sum()),'px, tone',ref.round()); return q
