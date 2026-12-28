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
    nz=c.world.get('neckz',0.); at=top(b,nz); t0,t1=c.bare.get('turn',(48,72)); SZ=c.bare.get('size',(24.,26.)); h,m,_=p.shape; ud=np.degrees(np.abs(np.arctan2(p[-4,:,0],p[-4,:,2]-nz))); up,out=(np.interp(ud,SZ[0],q_) for q_ in SZ[1:]) if len(SZ)==3 else (np.full(m,q_) for q_ in SZ); fine=np.linspace(0,h-1,400); k=np.minimum(fine.astype(int),h-2); g=(fine-k)[:,None,None]; Q=p[k]*(1-g)+p[k+1]*g; F=np.interp(fine,np.arange(h),f.ravel()); a=np.arctan2(Q[...,0],Q[...,2]-nz); R=np.hypot(Q[...,0],Q[...,2]-nz); H,_,_,_,_=at(a,R); under=(Q[...,1]<H)&(F[:,None]>.3); cut=np.where(under.any(0),under.argmax(0),len(F)-40)
    s=1-smooth(np.degrees(np.abs(a[cut,np.arange(m)])),t0,t1) if t1<180 else np.ones(m); L=np.concatenate([np.zeros((1,m)),np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=-1),0)]); P=np.zeros((h+rows-4,m,3)); FF=np.zeros((h+rows-4,m)); G=np.zeros_like(FF); n1=np.zeros((m,3)); w1=np.zeros((m,11)); up_=h-4
    for j in range(m):
        x=Q[cut[j],j]; aj=a[cut[j],j]; rj=R[cut[j],j]; u,v=up[j]*s[j]+1.,out[j]*s[j]+1.; la=max(L[cut[j],j]-u,L[cut[j],j]*.45); A=np.array([np.interp(la,L[:,j],Q[:,j,i]) for i in range(3)]); fa=np.interp(la,L[:,j],F); hB,nB,wB,_,r1=at(np.array(aj),np.array(min(rj+v,rj+60))); d=np.array([np.sin(aj),0,np.cos(aj)]); B=np.array([0,0,nz])+d*(rj+v); B[1]=hB-.5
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
    p,n,uv,t,g=model.flare_; A=model.atlas; px=A.pixels
    def sh(q,m,a):
        w=smooth(a[:,0],.12,.92); u,v=a[:,1],a[:,2]; i,j=np.rint(u).astype(int).clip(0,4095),np.rint(v).astype(int).clip(0,4095); old=px[j,i,:3].astype(np.float32); new=shade(q,m,np.column_stack([0*w,0*w,np.abs(m[:,0])])); return mix(old,new,w)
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

def necklace(model,cfg,Q,uv,T,n):
    """neckline of a shirt with a chain on it: around the foot of the neck the pictures of the body are too coarse and see the shoulders edge-on, so front, side and
    back portrait are laid around it along two measured lines. driver.py: necklace=dict(edge={picture: points on the upper edge of the shirt}, chain={picture:
    points on the lower edge of the chain}, ring=((degrees,...),(mm,...)) = distance of the shirt's edge from the axis of the neck, gap = mm of skin between both,
    turn = (degrees where the side picture takes over from the front, and the back picture from the side)). Q = shoulder piece (rows from the neck outwards, columns, 3)"""
    from skin import read
    reg=model.reg_; N=cfg.necklace; nz=cfg.world.get('neckz',0.); mm=float(np.abs(np.asarray(cfg.scale)).mean()); G=N.get('gap',2.5); t1,t2=N.get('turn',(50,130)); A=np.linspace(-np.pi,np.pi,181); Re=np.interp(np.degrees(np.abs(A)),*N['ring']); X=Re*np.sin(A); Z=nz+Re*np.cos(A); P={}
    for v,xs in(('front',X),('left',Z),('back',-X)):
        E=np.array(sorted(N['edge'][v]),float); K=np.array(sorted(N['chain'][v]),float); lo,hi=E[0,0],E[-1,0]; u=lo+(xs-xs.min())/(xs.max()-xs.min())*(hi-lo); fine=np.arange(lo,hi+1.); w=np.ones(15)/15
        e,k=(np.convolve(np.pad(np.interp(fine,*q.T),7,mode='reflect',reflect_type='odd'),w,'valid') for q in(E,K)); g=np.gradient(e); P[v]=(u,fine,e,k,-g/np.hypot(1,g),1/np.hypot(1,g))
    def lay(v,a,s,d):
        """places in picture v for the angle a and the distance s (mm) from the edge of the shirt"""
        u,fine,e,k,nx,ny=P[v]; wf=np.interp(d,*N['wide']) if 'wide' in N else 1.; x=np.interp(a,A,u); e_,k_,nx_,ny_=(np.interp(x,fine,q) for q in(e,k,nx,ny)); gap=(e_-k_)*ny_; o=np.where(s>0,s/mm,np.where(s>-G,s/G*gap,-gap+(s+G)/mm/wf)); o=np.where(o<-gap-8/mm,-gap-8/mm+(o+gap+8/mm)*.3,o); return x+nx_*o,e_+ny_*o
    meet={}; over={}; back_=lambda d: 123-(d-t1)*(123-60)/(t2-t1)      # where the turned chain is read: neither end of the side picture is sharp
    def turned(a,s,d,sg):
        """side picture for the side of the body it does not show: mirrored, the links of the chain lean the wrong way (a curb chain is not the same mirrored), so the chain itself, not skin and shirt, is laid in the other direction"""
        c0=read(reg.head['left'].data,*lay('left',a,s,d)); da,ds=meet[sg]; f=1-smooth(d,t1+3,t1+30); d_=back_(d+da*f); c1=read(reg.head['left'].data,*lay('left',np.radians(d_)*sg,s+ds*f,d_)); return mix(c0,c1,smooth(s,-G-8.2,-G-7.3)*(1-smooth(s,-G+1.,-G+1.8))*(1-smooth(d,over.get(sg,999)-1.2,over.get(sg,999)+1.2)))
    for sg in N.get('join',()):      # join=(1,): his left (-1 right); the links of the side picture move until they go on where those of the front picture end
        dd,ss=np.meshgrid(np.arange(t1-5,t1+5,.2),np.linspace(-G-7,-G+.5,31),indexing='ij'); F=read(reg.head['front'].data,*lay('front',np.radians(dd)*sg,ss,dd)); t0=t1; best=None
        for da in np.arange(-3,3.1,.2):
            for ds in np.arange(-1.5,1.6,.25):
                d_=back_(dd+da); L=read(reg.head['left'].data,*lay('left',np.radians(d_)*sg,ss+ds,d_)); c_=np.abs((L-L.mean((0,1)))-(F-F.mean((0,1)))).mean()+.1*abs(da)+.5*abs(ds)
                if best is None or c_<best[0]: best=(c_,da,ds)
                if abs(da)<.05 and abs(ds)<.05: was=c_
        meet[sg]=best[1:]; print('chain: side',sg,'turned round, moved by %.2f degrees along and %.2f mm across, difference %.1f -> %.1f'%(best[1],best[2],was,best[0]))
        ds_=np.linspace(-G-7,-G+.5,31); D=np.arange(84,112,.2); dd,ss=np.meshgrid(D,ds_,indexing='ij'); a_=(np.radians(dd)*sg).ravel(); c0=read(reg.head['left'].data,*lay('left',a_,ss.ravel(),dd.ravel())); c1=turned(a_,ss.ravel(),dd.ravel(),sg); q=np.abs(c0-c1).mean(-1).reshape(dd.shape).mean(1); q=np.convolve(np.pad(q,6,mode='edge'),np.ones(13)/13,'valid'); over[sg]=float(D[q.argmin()]); print('chain: side',sg,'as in the side picture again from %.1f degrees, difference %.1f (middle %.1f)'%(over[sg],q.min(),np.median(q)))      # behind the bend at the shoulder the links have to meet those of the back picture
    def shade(q,m,at):
        px=model.atlas.pixels; a,s=np.mod(at[:,0]+np.pi,2*np.pi)-np.pi,at[:,1]; i,j=np.rint(at[:,2]-.5).astype(int).clip(0,4095),np.rint(at[:,3]-.5).astype(int).clip(0,4095); old=px[j,i,:3].astype(np.float32); on=at[:,4]; d=np.degrees(np.abs(a)); c=0; ok=0; wf=np.interp(d,*N['wide']) if 'wide' in N else 1.      # wide=((degrees),(factor)): a real chain is round, on the slope of the shoulders the painted one would look thin from the front
        W={'front':1-smooth(d,t1-2,t1+2),'left':smooth(d,t1-2,t1+2)*(1-smooth(d,t2-2,t2+2)),'back':smooth(d,t2-2,t2+2)}; out=np.interp(d,*N.get('out',((0,45,90,140,180),(5,9,16,9,3))))
        for v,(u,fine,e,k,nx,ny) in P.items():
            x=np.interp(a,A,u); e_,k_,nx_,ny_=(np.interp(x,fine,q) for q in(e,k,nx,ny)); gap=(e_-k_)*ny_; o=np.where(s>0,s/mm,np.where(s>-G,s/G*gap,-gap+(s+G)/mm/wf)); o=np.where(o<-gap-8/mm,-gap-8/mm+(o+gap+8/mm)*.3,o); r=e_+ny_*o; t_=read(reg.head[v].data,x+nx_*o,r)
            for sg in(meet if v=='left' else ()): k_=(a*sg>0)&(W[v]>0); t_[k_]=turned(a[k_],s[k_],d[k_],sg)
            c=c+W[v][:,None]*t_; ok=ok+W[v]*(1-smooth(r,1238,1250))
        y=on>1.5
        if y.any():     # skin of the shoulder piece between neck and chain: the skin of the neck goes on, mirrored where the two meet
            aj=np.interp(a[y],ae[od],np.arange(len(od))); dj=(2+np.abs(s[y]-np.interp(a[y],ae[od],end[od]))).clip(0,34)*2; j0=np.floor(aj).astype(int).clip(0,len(od)-2); i0=np.floor(dj).astype(int).clip(0,TU.shape[0]-2); fa,fi=(aj-j0)[:,None],(dj-i0)[:,None]; w_=(TU[i0,j0]*(1-fa)+TU[i0,j0+1]*fa)*(1-fi)+(TU[i0+1,j0]*(1-fa)+TU[i0+1,j0+1]*fa)*fi; k=smooth(s[y],-G-13,-G-9.5); c=np.array(c); ok=np.array(ok); c[y]=mix(read(NP_,w_[:,0]-.5,w_[:,1]-.5),c[y],k); ok[y]=1-k+k*ok[y]
        return mix(old,c,on.clip(0,1)*(1-smooth(s-out,0,8))*ok)
    paint=lambda p,n,uv,t,a,s,on: model.atlas.paint(uv,t,np.column_stack([p,n,a,s,uv,on]),shade)
    m,h,_=Q.shape; r=np.hypot(Q[...,0],Q[...,2]-nz); a=np.arctan2(Q[...,0],Q[...,2]-nz); a[:,0]=-np.pi; a[:,-1]=np.pi; L=np.concatenate([np.zeros((1,h)),np.cumsum(np.linalg.norm(np.diff(Q[1:],axis=0),axis=-1),0)]); L=np.concatenate([L[:1]-9,L])
    S=L-np.array([np.interp(np.interp(abs(np.degrees(a[2,i])),*N['ring']),r[1:,i],L[1:,i]) for i in range(h)])
    # the neck above it goes on where the shoulder piece begins to be seen
    p,pn,puv,pt,at=model.neck_; q=p.reshape(model.neck_rows,-1,3); l=np.concatenate([np.zeros((1,q.shape[1])),np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=-1),0)]); ae=np.arctan2(q[-1,:,0],q[-1,:,2]-nz); re=np.hypot(q[-1,:,0],q[-1,:,2]-nz); col=[int(np.abs(np.angle(np.exp(1j*(a[2]-v)))).argmin()) for v in ae]
    end=np.array([np.interp(re[i],r[1:,j],S[1:,j]) for i,j in enumerate(col)])
    od=np.argsort(ae); U_=puv.reshape(model.neck_rows,-1,2); TU=np.stack([[np.interp(l[-1,j]-v,l[:,j],U_[:,j,i]) for i in(0,1)] for v in np.arange(0,36,.5) for j in od]).reshape(-1,len(od),2); NP_=model.atlas.pixels[...,:3].astype(np.float32)
    paint(Q.reshape(-1,3),n,uv,T,a.ravel(),S.ravel(),np.full(S.size,2.)); s=end+l-l[-1]; true_=np.arctan2(p[:,0],p[:,2]-nz); true_=at[:,0]+np.mod(true_-at[:,0]+np.pi,2*np.pi)-np.pi; paint(p,pn,puv,pt,true_,s.ravel(),smooth(s,-G-13,-G-9.5).ravel()); print('necklace: the neck ends',np.round(end[::max(len(end)//12,1)]),'mm from the edge of the shirt')
