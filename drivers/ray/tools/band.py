"""A ribbed collar around a bare neck with a chain on it. Its edges are measured in the pictures as lines in space: (sideways, depth, height) in mm; the front picture gives
sideways and height, the side picture depth and height. The shoulder piece (yoke.py) gets its shape from them, and every picture is read by the same lines, so the stripes run around the neck in one piece.
driver.py: collar_lines=[edges from the neck outwards: top edge, then the stripes], collar_band=dict(drop=mm the nape lies lower than in the side picture, chain=((depth),(mm the chain stands above the top edge there)),
lift=((depth),(mm)) by which the collar stands higher beside the neck than in the side picture (the front picture shows it higher), tight=(share of the height of the chain, at most mm) by which the top of the chain lies closer to the neck than the collar,
ends=heights between which the front portrait ends, back=((sideways),(heights of the same edges in the back picture)), slope=(place, height) of the back below the collar, shape=(degrees from the front between which the piece takes the shape of the lines), side=(degree where the front picture ends, where the back picture begins, soft over so many))"""
from surface import *

DEG=np.arange(0.,181.)

def lines(cfg):
    """per degree from the front (0..180) and edge: radius, height on the model, place and height in front and side picture, height in the back picture. Edge 0 = top of the chain, 1 = top of the collar, last = the seam below the last stripe"""
    if hasattr(cfg,'band_'): return cfg.band_
    b=cfg.collar_band; nz=cfg.world.get('neckz',0.); L=[]
    for l in cfg.collar_lines:
        x,z,h=np.array(l,float).T; a=np.degrees(np.arctan2(x,z-nz)); i=np.argsort(a); r=np.hypot(x,z-nz); L.append(np.stack([np.interp(DEG,a[i],r[i]),np.interp(DEG,a[i],h[i])],1))
    L=np.stack(L,1); k=np.ones(9)/9
    P=np.concatenate([L[8:0:-1],L,L[-2:-10:-1]]); L=np.stack([[np.convolve(P[:,i,j],k,'same')[8:-8] for j in(0,1)] for i in range(L.shape[1])]).transpose(2,0,1)     # (degree, edge, (r,h))
    s=np.radians(DEG)[:,None]; last=L[:,-1]*2-L[:,-2]; L=np.concatenate([L,last[:,None]],1)      # the seam as far below the last stripe as that is wide
    z0=nz+L[:,0,0]*np.cos(s[:,0]); c=np.interp(z0,*b['chain']); tq=b.get('tight',(.5,4.5)); top=np.stack([L[:,0,0]-np.minimum(c*tq[0],tq[1]),L[:,0,1]+c],1); L=np.concatenate([top[:,None],L],1)
    x=L[...,0]*np.sin(s); z=nz+L[...,0]*np.cos(s); side=L[...,1]; h=side-b.get('drop',0.)*smooth(-z,14,46)*(1-smooth(x,30,64))+(np.interp(z,*b['lift'])*smooth(x,30,50) if 'lift' in b else 0.); bx,bh=b['back']; bx=np.array(bx,float); bh=np.array(bh,float); hb=np.stack([np.interp(x[:,i],bx,bh[:,i]) for i in range(L.shape[1])],1)
    cfg.band_=dict(r=L[...,0],h=h,x=x,z=z,side=side,back=hb,chain=c); return cfg.band_

def place(cfg,p):
    """points -> degrees from the front, radius, per point the lines there"""
    nz=cfg.world.get('neckz',0.); z=p[...,2]-nz; d=np.degrees(np.arctan2(np.abs(p[...,0]),z)); r=np.hypot(p[...,0],z); i=d.clip(0,179.999).astype(int); g=(d-i)[...,None]; B=lines(cfg); return d,r,(lambda k: B[k][i]*(1-g)+B[k][i+1]*g)

def rows(cfg,d,r0,r1,n):
    """radii of the rows of the shoulder piece at the directions d (degrees from the front): one row on every edge of the collar, so that the edges do not run in steps across the triangles"""
    r=lines(cfg)['r']; E=np.stack([np.interp(d,DEG,r[:,k]) for k in range(r.shape[1])],1); E[:,0]=np.minimum(E[:,0],E[:,1]-1.5); for_=n-1-E.shape[1]; f=np.linspace(0,1,for_+1)[1:]; return np.concatenate([np.minimum(r0,E[:,0]-2)[:,None],E,E[:,-1:]*(1-f)+np.maximum(r1,E[:,-1]+8)[:,None]*f],1)

def raise_(cfg,a,r,H,rim):
    """a = degrees (columns), r and H (columns, rows) = radius and height of the shoulder piece as it is, rim = radius of its edge -> mm to add"""
    b=cfg.collar_band; B=lines(cfg); D=np.zeros_like(H); sr,sh=b['slope']; g=smooth(np.abs(a),*b.get('shape',(8,30)))
    for i,d in enumerate(np.abs(a)):
        k=int(round(min(d,180))); rk,hk=B['r'][k],B['h'][k]; base=lambda q: np.interp(q,r[i],H[i]); q=np.r_[rk[0]-4,rk]; v=np.r_[hk[0]+.5,hk]-base(q); back=float(smooth(d,125,165)); m=max(sr,rk[-1]+8)
        out_=v[-1]*(rim[i]-m)/(rim[i]-rk[-1]); q=np.r_[q,m,rim[i]]; v=np.r_[v,out_*(1-back)+(sh-base(m))*back,0.]; o=np.argsort(q); D[i]=np.interp(r[i],q[o],v[o])*g[i]
        if 'fill' in b:
            # fill=(from,to degrees,mm): no hollow outside of the seam, the cloth goes on in one slope there
            d0,d1,far=b['fill']; e=smooth(d,d0,d0+12)*(1-smooth(d,d1,d1+15)); h2=H[i]+D[i]; rs=rk[-1]+1.; hs,he=np.interp([rs,rs+far],r[i],h2); on=(r[i]>rs)&(r[i]<rs+far); add=np.where(on,np.maximum(hs+(he-hs)*(r[i]-rs)/far-h2,0),0)*e; D[i]+=add
            if i%8==0 and add.max()>.3: print('  hollow beside the collar filled at %4d degrees by up to %.1f mm'%(a[i],add.max()))
    return D

def down(cfg,p):
    """mm by which the cloth outside of the collar lies higher on the model than in front and back picture"""
    b=cfg.collar_band; d,r,at=place(cfg,p); R=at('r')[...,-1]; h=at('h')[...,-1]; hb=at('back')[...,-1]; from yoke import out; rim=out(cfg,d); s=1-smooth((r-R)/np.maximum(rim-R,1),0,1); return (h-hb)*smooth(d,85,110)*s

def sink(cfg,p,deep=4.):
    """in front the neck goes under the collar as soon as it is below the edge, instead of coming through it in splinters"""
    ex,_,eh=np.array(cfg.collar_lines[0][:16],float).T; nz=cfg.world.get('neckz',0.); x,z=p[...,0],p[...,2]-nz; r=np.hypot(x,z)+1e-6; d=np.degrees(np.arctan2(np.abs(x),z)); s=deep*(1-smooth(d,42,58))*smooth(np.interp(np.abs(x),ex,eh)-p[...,1],-.5,5); q=p.copy(); q[...,0]-=x/r*s; q[...,2]-=z/r*s; q[...,1]-=s; return q

def ring(cfg,p,uv,t,px):
    """colour of the neck just above the chain, all around -> function of points"""
    from skin import read; nz=cfg.world.get('neckz',0.); B=np.array([(i,j,6-i-j) for i in range(7) for j in range(7-i)])/6.; q=np.einsum('kb,tbi->tki',B,p[t]).reshape(-1,3); u=np.einsum('kb,tbi->tki',B,uv[t]).reshape(-1,2); _,_,at=place(cfg,q); dh=q[:,1]-at('h')[:,0]; k=(dh>0)&(dh<12); a=np.degrees(np.arctan2(q[k,0],q[k,2]-nz)); c=read(px[...,:3].astype(np.float32),u[k,0],u[k,1]); g=np.arange(-180,180,4.); w=np.exp(-(((a[:,None]-g+180)%360-180)/5.)**2); T=(w.T@c)/np.maximum(w.sum(0),1e-6)[:,None]; print('neck above the chain: colour front, side, back',T[[45,68,0]].round())
    return lambda q: (lambda b: np.column_stack([np.interp(b,g,T[:,i],period=360) for i in range(3)]))(np.degrees(np.arctan2(q[:,0],q[:,2]-nz)))

def painter(reg,cfg):
    """(places, directions, colour of the cloth, colour of the skin) -> colour with collar and chain"""
    from skin import read
    b=cfg.collar_band; H={v:reg.head[v].data for v in('front','left','back')}; mm=.266; s0,s1,sw=b.get('side',(60,128,2.)); ax=b.get('axis',(638.4,627.)); ex,_,eh=np.array(cfg.collar_lines[0][:16],float).T; row=lambda h: 627+(580.7-h)/mm
    def lay(q,m,c,old):
        out=np.array(c,float); old=np.asarray(old,float)
        for e in range(0,len(q),50000):
            g=slice(e,e+50000); p=q[g]; d,r,at=place(cfg,p); R,h,x,z,hs,hb=(at(k) for k in('r','h','x','z','side','back')); n=R.shape[1]; best=np.full(len(p),1e9); t=np.zeros(len(p)); off=np.zeros(len(p))
            for k in range(n-1):       # nearest place on the profile chain - collar - stripes - seam; off = mm beyond its ends
                ux,uy=R[:,k+1]-R[:,k],h[:,k+1]-h[:,k]; l=np.sqrt(np.maximum(ux*ux+uy*uy,1e-4)); w=((r-R[:,k])*ux+(p[:,1]-h[:,k])*uy)/l**2; wc=w.clip(0,1); D=(r-R[:,k]-ux*wc)**2+(p[:,1]-h[:,k]-uy*wc)**2; flat=np.hypot(R[:,1]-R[:,0],h[:,1]-h[:,0])<1; s=(D<best)&~(flat&(k==0)); best=np.where(s,D,best); t=np.where(s,k+wc,t); off=np.where(s,-np.sqrt(D)*(w<0)*(flat|(k==0)) if k<2 else np.sqrt(D)*(w>1) if k==n-2 else 0*w,off)      # in front there is no chain on the collar: there its edge comes first
            far=np.maximum(off,0); i=t.clip(0,n-1.001).astype(int); u=t-i+far/l; j=np.arange(len(p));      # beyond the seam the pictures go on in the same direction
            X,Z,S,K=(V[j,i]*(1-u)+V[j,i+1]*u for V in(x,z,hs,hb)); sg=np.sign(p[:,0])
            F=read(H['front'],ax[0]+sg*X/mm,row(S)); L=read(H['left'],627+(Z-17.7)/mm,row(S)); B=read(H['back'],ax[1]-sg*X/mm,row(K)); col=mix(mix(F,L,smooth(d,s0-sw,s0+sw)),B,smooth(d,s1-sw,s1+sw))
            fz=1-smooth(d,34,46); dv=p[:,1]-np.interp(np.abs(p[:,0]),ex,eh); end=smooth(p[:,1],414.2,416.5); col=mix(col,read(H['front'],ax[0]+p[:,0]/mm,row(p[:,1]-dv+np.maximum(dv,np.maximum(1.5,-.8*off)))),fz*(off<0)); l_=lambda a,b_: a+(b_-a)*fz      # in front the skin above the collar from the portrait, straight on
            e_=smooth(d,64,76); new=mix(col,out[g],ramp(off,8*e_,2.5+19*e_)); new=mix(new,old[g],l_(smooth(-off,0,1.2),np.where(off<0,np.maximum(smooth(dv,1.5,8),1-end*smooth(dv,-6,-3)),0))); out[g]=mix(out[g],new,np.where(off<0,1,l_(smooth(S,*b.get('ends',(414.5,420.))),end)))      # further down the front portrait ends
        return out
    return lay
