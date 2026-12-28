"""Where a bare neck runs into chest and shoulders: the last rows of the neck curve into the surface of the shoulders instead of cutting through it,
and the colour goes over into the one of the body pictures on the way. driver.py: bare=dict(turn=(48,72) degrees from the front up to where it does so, size=(up, out) in mm)"""
from surface import *

def top(b,nz):
    """height, normal and weights of the shoulder piece at (angle, distance from the axis)"""
    P,_,W=b['yoke']; h,m,_=P.shape; r=np.hypot(P[...,0],P[...,2]-nz)[:,1:]; H=P[:,1:,1]; W=W[:,1:]; T=grid(h,m-1); n=normals(P[:,1:].reshape(-1,3),T).reshape(h,m-1,3); n=n*np.sign(n[...,1].mean()); n[0]=n[-1]=unit(n[0]+n[-1])
    def at(a,R):
        i=(np.mod(a+np.pi,2*np.pi)/(2*np.pi)*(h-1)).clip(0,h-1-1e-6); k=i.astype(int); g=(i-k)[...,None]; r0=r[k,0]*(1-g[...,0])+r[k+1,0]*g[...,0]; r1=r[k,-1]*(1-g[...,0])+r[k+1,-1]*g[...,0]; rr=r[k]*(1-g)+r[k+1]*g; R=np.asarray(R,float); l=((rr<=R[...,None]).sum(-1)-1).clip(0,m-3); pick=lambda o_: np.take_along_axis(rr,o_[...,None],-1)[...,0]; q=((R-pick(l))/np.maximum(pick(l+1)-pick(l),1e-6)).clip(0,1)[...,None]
        f=lambda V: (V[k,l]*(1-g)+V[k+1,l]*g)*(1-q)+(V[k,l+1]*(1-g)+V[k+1,l+1]*g)*q
        return f(H[...,None])[...,0],unit(f(n)),f(W),r0,r1
    return at

def flare(reg,p,f,rows=11):
    """p (rows, columns, 3) in mm, f the rows' place 0 jaw .. 1 collar -> points, places, how far into the shoulders (0..1), end normals, end weights"""
    import costume
    c=reg.c; o,b=costume.fitted(c,reg)
    if 'yoke' not in b: return None
    to=c.bare.get('to_chain')      # mm up the neck from which it curves out to the upper edge of the chain (band.py) at the sides and at the back
    if to: import band; edge=lambda a_: np.interp(np.degrees(abs(a_)),band.DEG,band.lines(c)['r'][:,0])
    nz=c.world.get('neckz',0.); at=top(b,nz); t0,t1=c.bare.get('turn',(48,72)); up,out=c.bare.get('size',(24.,26.)); h,m,_=p.shape; fine=np.linspace(0,h-1,400); k=np.minimum(fine.astype(int),h-2); g=(fine-k)[:,None,None]; Q=p[k]*(1-g)+p[k+1]*g; F=np.interp(fine,np.arange(h),f.ravel()); a=np.arctan2(Q[...,0],Q[...,2]-nz); R=np.hypot(Q[...,0],Q[...,2]-nz); H,_,_,_,_=at(a,R); under=(Q[...,1]<H)&(F[:,None]>.3); cut=np.where(under.any(0),under.argmax(0),len(F)-40)
    s=1-smooth(np.degrees(np.abs(a[cut,np.arange(m)])),t0,t1) if t1<180 else np.ones(m); L=np.concatenate([np.zeros((1,m)),np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=-1),0)]); P=np.zeros((h+rows-4,m,3)); FF=np.zeros((h+rows-4,m)); G=np.zeros_like(FF); n1=np.zeros((m,3)); w1=np.zeros((m,11)); up_=h-4
    for j in range(m):
        x=Q[cut[j],j]; aj=a[cut[j],j]; rj=R[cut[j],j]; u,v=up*s[j]+1.,out*s[j]+1.; e_=float(smooth(np.degrees(abs(aj)),45,75)) if to else 0.; u+=(to-u)*e_; v+=(max(edge(aj)-1.-rj,1.5)-v)*e_ if to else 0.; la=max(L[cut[j],j]-u,L[cut[j],j]*.45); A=np.array([np.interp(la,L[:,j],Q[:,j,i]) for i in range(3)]); fa=np.interp(la,L[:,j],F); hB,nB,wB,_,r1=at(np.array(aj),np.array(min(rj+v,rj+60))); d=np.array([np.sin(aj),0,np.cos(aj)]); B=np.array([0,0,nz])+d*(rj+v); B[1]=hB-.5+.7*e_
        if to and j%4==0: print('  neck at %4d degrees: radius %.1f -> chain %.1f, height there %.1f'%(np.degrees(aj),rj,edge(aj),hB))
        # upper rows: the old neck down to A
        old=np.interp(np.linspace(0,1,up_)**1.0,np.linspace(0,1,up_),np.minimum(f.ravel()[:up_]/max(f.ravel()[up_-1],1e-6),1))*la; P[:up_,j]=np.stack([np.interp(old,L[:,j],Q[:,j,i]) for i in range(3)],1); FF[:up_,j]=np.interp(old,L[:,j],F)
        # curve: leaves A in the direction of the neck, meets B in the direction of the shoulders
        dn=unit(np.array([np.interp(la+3,L[:,j],Q[:,j,i])-np.interp(la-3,L[:,j],Q[:,j,i]) for i in range(3)])); hB2=at(np.array(aj),np.array(rj+v-4))[0]; ds=unit(np.array([d[0]*4,hB-hB2,d[2]*4])); co=c.bare.get('cone',0.)*e_; ds=unit(ds*(1-co)+unit(B-A)*co) if co else ds;      # cone=0..1: runs to the chain in one slope instead of a step
        e=np.linalg.norm(B-A)*.42; t=np.linspace(0,1,rows+1)[1:,None]; C=A*(1-t)**3+3*(A+dn*e)*t*(1-t)**2+3*(B-ds*e)*t*t*(1-t)+B*t**3
        P[up_:,j]=C[:len(P)-up_]; FF[up_:,j]=fa+t[:len(P)-up_,0]*.35; G[up_:,j]=t[:len(P)-up_,0]*s[j]; n1[j]=nB; w1[j]=wB
        # where it does not flare (under the collar) it goes on down as before
        if s[j]<.999:
            low=np.interp(np.linspace(la,min(L[cut[j],j]+28,L[-1,j]),rows+1)[1:],L[:,j],np.arange(400)); D=np.stack([np.interp(low,np.arange(400),Q[:,j,i]) for i in range(3)],1); P[up_:,j]=P[up_:,j]*s[j]+D*(1-s[j])
    # on the way it never dips under the shoulders
    q=P[up_:-1]; ah=np.arctan2(q[...,0],q[...,2]-nz); rh=np.hypot(q[...,0],q[...,2]-nz); hh=at(ah,rh)[0]; q[...,1]=np.where(s[None]>.6,np.maximum(q[...,1],hh+.6*(1-G[up_:-1]**3)-.3),q[...,1]); P[up_:-1]=q
    print('neck flares into the shoulders: starts',np.round(P[up_-1,:,1].min()),'..',np.round(P[up_-1,:,1].max()),'mm high, ends',np.round(P[-1,m//2]),'columns flared',int((s>.5).sum()),'of',m); return P,FF,G,n1,w1,s

def join(model,reg,shade,*more):
    """paint: the end of the neck takes the colour of the body pictures"""
    if not hasattr(model,'flare_'): return
    p,n,uv,t,g=model.flare_; A=model.atlas; px=A.pixels; sharp=getattr(model,'neck_tone',None) if reg.bare.get('sharp') else None; sharp=np.asarray(sharp,float) if sharp is not None else None
    if hasattr(reg,'collar_band'): import band; lay=band.painter(model.reg_,reg)
    else: lay=chain(model,reg,p,t,*more) if 'chain' in reg.bare else None
    model.chain_=lay
    if hasattr(reg,'collar_band'): model.neck_ring=band.ring(reg,p,uv,t,px)
    def sh(q,m,a):
        w=smooth(a[:,0],.12,.92); u,v=a[:,1],a[:,2]; i,j=np.floor(u).astype(int).clip(0,4095),np.floor(v).astype(int).clip(0,4095); old=px[j,i,:3].astype(np.float32); new=shade(q,m,np.column_stack([0*w,0*w,np.abs(m[:,0])]))
        if sharp is not None: hue=lambda c: c/np.maximum(c.sum(-1,keepdims=True),30); s=1-smooth(np.abs(hue(new)-hue(sharp)).sum(-1),.07,.14); w=mix(smooth(a[:,0],.02,.14)[:,None],w[:,None],s)[:,0]      # cloth and chain begin at once, only skin goes over into skin
        return mix(old,new,w) if lay is None else lay(q,m,mix(old,new,w),old)
    k=(g[t]>0).any((1,2))
    if hasattr(reg,'collar_band'): d,_,at=band.place(reg,p); k|=(p[:,1]<at('h')[:,0]+9)[t].any(1)      # the chain reaches higher than the curve
    A.paint(uv,t[k],np.column_stack([p,n,g,uv]),sh)

def chain(model,cfg,p,t,p2=None,t2=None):
    """a chain around the neck in one piece: front and back picture show it ending at the sides. bare['chain']: right, left = (depth, height) in mm on the surface from the nape to where the front picture goes on;
    back = its height there; until = depth up to where there is skin above it, from skin_above on everywhere; at = middle row and column in head_back.png, bend, half width in pixels; above it is skin"""
    from skin import read
    d=cfg.bare['chain']; P,axis=model.plate_; nz=cfg.world.get('neckz',0.); i,j=np.mgrid[0:9,0:9]; k=i+j<9; B=np.stack([i[k],j[k],8-i[k]-j[k]],1)/8.; C=np.einsum('kb,tbi->tki',B,p[t]).reshape(-1,3); ends=[]
    if p2 is not None:      # the shoulder piece from the end of the neck on
        E=np.einsum('kb,tbi->tki',B,p2[t2]).reshape(-1,3); an=lambda q: ((np.arctan2(q[:,0],q[:,2]-nz)+np.pi)/(2*np.pi)*72).astype(int)%72; ra=lambda q: np.hypot(q[:,0],q[:,2]-nz); rim=np.zeros(72); np.maximum.at(rim,an(C),ra(C)); C=np.concatenate([C,E[ra(E)>rim[an(E)]-1]])
    from yoke import lift; C0=C.copy(); C0[:,1]-=lift(cfg,C)      # the heights in the settings are those of the pictures
    for sg,name in((-1,'right'),(1,'left')):
        z,y=np.array(d[name],float).T; u=np.linspace(0,len(z)-1,60); z,y=np.interp(u,np.arange(len(z)),z),np.interp(u,np.arange(len(z)),y); S=C[C[:,0]*sg>15]; S0=C0[C[:,0]*sg>15]; ends.append(S[((S0[None,:,2]-z[:,None])**2+(S0[None,:,1]-y[:,None])**2).argmin(1)])
    a0,a1=(np.arctan2(e[0,0],e[0,2]-nz) for e in ends); a=np.linspace(a0,a1-2*np.pi,90)[1:-1]; ca=np.arctan2(C[:,0],C[:,2]-nz); back=C[[((np.angle(np.exp(1j*(ca-v)))*60)**2+(C0[:,1]-d['back']-(ye-d['back'])*u_*u_)**2).argmin() for v,u_,ye in((v,(v-a.mean())/(a.max()-a.mean()),d['right'][0][1] if v>a.mean() else d['left'][0][1]) for v in a)]]; L=np.concatenate([ends[0][::-1],back,ends[1]])
    for _ in range(12): L[1:-1]=(L[:-2]+2*L[1:-1]+L[2:])/4
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]; s0=s[np.argmin(np.abs(L[:,0])+(L[:,2]>nz)*999)]; v=np.arange(0,s[-1],.5); L=np.column_stack([np.interp(v,s,L[:,i]) for i in range(3)]); T=unit(np.gradient(L,axis=0)); r0,bend,half=d.get('at',(1021.5,3.4e-4,13.)); mm=d.get('mm',.266); h=half*mm*.92; reach=185.; print('chain:',len(L)//2,'mm long')
    def lay(q,m,c,old):
        c=c.copy()
        for g in range(0,len(q),20000):
            e=slice(g,g+20000); D=((q[e,None]-L[None])**2).sum(-1); i=D.argmin(1); w=q[e]-L[i]; b=unit(np.cross(T[i],m[e])); up=np.column_stack([-q[e,0],0*i+60.,nz-q[e,2]]); b*=np.sign((b*up).sum(1))[:,None]; off=(w*b).sum(1); al=(w*T[i]).sum(1); x=(v[i]+al-s0)/mm; x=np.abs(np.mod(x+reach,4*reach)-2*reach)-reach; near=smooth(v[i]+al,0,5)*smooth(s[-1]-v[i]-al,0,5)
            f=c[e]
            if 'taper' in d: z0,z1,k_,top_=d['taper']; f=np.where(((q[e,2]>z0)&(q[e,2]<z1)&((off>h+k_*(q[e,2]-z0))|(q[e,1]-lift(cfg,q[e])>top_)))[:,None],old[e],f)      # the edge of the collar comes out from under the chain little by little
            f=np.where((((off>0)|(q[e,1]-lift(cfg,q[e])>d.get('skin_above',1e9)))&(L[i,2]<d.get('until',-9.)))[:,None],old[e],f); f=f*(1-.35*near*np.exp(-np.maximum(-off-h,0)/1.6)*(off<0))[:,None]; f=mix(f,read(P,axis+x,r0-bend*x*x-off/mm),near*smooth(h+.35-np.abs(off),0,.7)); c[e]=f
        return c
    return lay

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
