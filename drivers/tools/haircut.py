"""Short to medium hair: the scalp is lifted to the outline the hair has in the front and side portraits (volume), and thin
cards standing in the outline carry the ragged tips cut out of the pictures (fringe). Portrait pixels: X from the middle, Y down, Z to the face.

driver.py: hair = dict(centre=(Y,Z), line=[(Z, Y of the hairline in head_left)...], lift=px over which the volume rises, top=..)"""
from surface import *
from PIL import Image,ImageFilter

def polar(mask,cx,cy,n=720):
    """distance from (cx,cy) to the outermost figure pixel per direction (angle 0 = +x, 90 = up)"""
    h,w=mask.shape; R=np.zeros(n); r=np.arange(0,1500.)
    for i in range(n):
        a=2*np.pi*i/n; x=np.rint(cx+r*np.cos(a)).astype(int); y=np.rint(cy-r*np.sin(a)).astype(int); ok=(x>=0)&(x<w)&(y>=0)&(y<h); k=np.nonzero(mask[y[ok],x[ok]])[0]; R[i]=r[k.max()] if len(k) else 0
    return R

def wrap(R,a): n=len(R); x=(np.asarray(a)/(2*np.pi)*n)%n; i=x.astype(int); return R[i%n]*(1-(x-i))+R[(i+1)%n]*(x-i)

class Hull:
    """star-shaped surface around the skull that has the outlines of the front and the side portrait"""
    def __init__(self,reg):
        c=reg.c; self.c=c; H=c.hair; self.Y0,self.Z0=H['centre']; self.p=H.get('round',2.6)
        solid=lambda P: np.array(Image.fromarray(P.mask.astype('uint8')*255).filter(ImageFilter.MinFilter(H.get('solid',9))).filter(ImageFilter.MaxFilter(H.get('solid',9))))>0
        self.fa=c.skull_axis; self.front=polar(solid(reg.head['front']),self.fa,self.Y0); self.sy=curve(self.Y0,c.side_y); self.side=polar(solid(reg.head['left']),self.Z0,self.sy)
        k=H.get('smooth',7); g=np.exp(-.5*(np.arange(-3*k,3*k+1)/k)**2); g/=g.sum()
        for n in('front','side'): a=getattr(self,n); setattr(self,n,np.convolve(np.r_[a[-3*k:],a,a[:3*k]],g,'valid'))
        # one symmetric front outline, asymmetry stays in the cards
        i=np.arange(720); self.front=(self.front+self.front[(360-i)%720])/2
    def radius(self,v):
        """v (N,3): X, up (-Y), Z relative to the centre, any length -> distance to the hull"""
        u=unit(v); a=np.hypot(u[:,0],u[:,1]); b=np.hypot(u[:,2],u[:,1]); r1=wrap(self.front,np.arctan2(u[:,1],u[:,0]))/np.maximum(a,1e-3); r2=wrap(self.side,np.arctan2(u[:,1],u[:,2]))/np.maximum(b,1e-3); p=self.p
        # where both views see the outline (straight up) the plain minimum is right, on the diagonals the round one
        rnd=(r1**-p+r2**-p)**(-1/p); up=smooth(np.abs(u[:,1]),.55,.97); return rnd*(1-up)+np.minimum(r1,r2)*up*H_UP+rnd*up*(1-H_UP)
H_UP=.85

def weight(cfg,d):
    """0 on skin, 1 well inside the hair"""
    H=cfg.hair; line=curve(d[:,2],sorted(H['line'])); return smooth(line-d[:,1],0,H.get('lift',110))*(1-smooth(d[:,1],*H.get('flat',(520,680))))

def volume(reg,p,t,uv,extra=1):
    """lift the scalp of the portrait mesh; returns new points, triangles, uv (finer in the hair)"""
    cfg=reg.c; hull=Hull(reg); d=reg.portrait(p); w=weight(cfg,d)
    for _ in range(extra):
        s=(w[t]>0).any(1); T=t[s]; E=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); e,inv=np.unique(E,axis=0,return_inverse=True); inv=inv.ravel(); n=len(T); m=len(d)+inv; a,b,c=m[:n],m[n:2*n],m[2*n:]
        dm=(d[e[:,0]]+d[e[:,1]])/2; wm=weight(cfg,dm); wm[(w[e]<=0).all(1)]=0; d=np.vstack([d,dm]); w=np.r_[w,wm]; uv=np.vstack([uv,(uv[e[:,0]]+uv[e[:,1]])/2])
        t=np.vstack([t[~s],stack(T[:,0],a,c),stack(a,T[:,1],b),stack(c,b,T[:,2]),stack(a,b,c)])
    v=np.column_stack([d[:,0],hull.Y0-d[:,1],d[:,2]-hull.Z0]); r=np.linalg.norm(v,axis=1); R=hull.radius(v)*cfg.hair.get('scale',.985); ear=smooth(np.abs(d[:,0]),265,290)*smooth(d[:,1],470,510); new=r+(np.maximum(R,r*.97)-r)*w*(1-ear); v*=(new/np.maximum(r,1))[:,None]
    d=np.column_stack([v[:,0],hull.Y0-v[:,1],v[:,2]+hull.Z0]); return reg.world(d),t,uv,w

def fringe(model,reg,box):
    """cards in the outline: front (seen from front and back), side, and both diagonals"""
    cfg=reg.c; H=cfg.hair; hull=Hull(reg); l,t0,r0,b0=box; n=int(H.get('steps',64)); k=0; rows=6; Y0,Z0=hull.Y0,hull.Z0
    def strip(name,plate,pix,place,R,a0,a1,off,tilt=0.):
        nonlocal k
        A=np.linspace(np.radians(a0),np.radians(a1),n); f=np.linspace(0,1,rows)[:,None]; inn=H.get('inner',.93) if name!='Diag' else H.get('inner_diag',.985); rad=wrap(R,A)[None]*(inn+f*(H.get('outer',1.17)-inn)); c,s=np.cos(A)*rad,np.sin(A)*rad
        rad=np.minimum(rad,(hull.Y0-H.get('roof',24))/np.maximum(np.sin(A),1e-3)); c,s=np.cos(A)*rad,np.sin(A)*rad
        h=(b0-t0-20*7)//8; bx=(l,t0+k*(h+20),r0,t0+k*(h+20)+h); k+=1; D=place(c,s,off,f); P=reg.world(D); px=pix(c,s); hair=curve(D[...,2],sorted(H['line']))-D[...,1]; end=np.minimum(np.arange(n),n-1-np.arange(n))[None]/n; hair=np.where(f/np.maximum(end,1e-3)>H.get('taper',9),-1.,hair) if name!='Front' else hair
        def shade(p,nn,a):
            x,y,hh=a.T; col=plate(x,y); m=plate.mask[np.rint(y).astype(int).clip(0,plate.h-1),np.rint(x).astype(int).clip(0,plate.w-1)]&(x>=0)&(y>=0)&(x<plate.w)&(y<plate.h)&(hh>(H.get('tips',45) if name!='Diag' else H.get('tips_diag',130))); return np.column_stack([col,m*255.])
        nn=unit((D-[0,Y0,Z0])*[1,-1,1]).reshape(-1,3); model.patch('Fringe',P,bx,shade,6,n=nn,attr=np.stack([*px,hair],-1))
    F,S=reg.head['front'],reg.head['left']; a0,a1=H.get('front_arc',(8,172)); b0_,b1=H.get('side_arc',(25,200))
    front=lambda c,s:(hull.fa+c,Y0-s); side=lambda c,s:(Z0+c,curve(Y0-s,cfg.side_y))
    for off in H.get('front_off',(-45,45)): strip('Front',F,front,lambda c,s,o,f: np.stack([c,Y0-s,np.full_like(c,Z0+o)],-1),hull.front,a0,a1,off)
    for off in H.get('side_off',(-70,0,70)): strip('Side',S,side,lambda c,s,o,f: np.stack([np.full_like(c,o)*(1-.0*f),Y0-s*(1-.10*(o/70.)**2),Z0+c],-1),hull.side,b0_,b1,off)
    # diagonals: outline between both views, tips taken from the 3/4 portrait
    q=cfg.oblique; Q=reg.head['34']
    for sg in(-1,1):
        th=np.radians(45); df=H.get('diag_from',58); A=np.linspace(np.radians(df),np.radians(168),n); dirs=np.stack([np.cos(A)*np.sin(th)*sg,np.sin(A),np.cos(A)*np.cos(th)],-1); R=hull.radius(dirs); R2=np.interp(np.linspace(0,2*np.pi,720,endpoint=False),A,R)
        rq=polar(Q.mask,q['centre'],curve(Y0,q['rows'])); rq=np.convolve(np.r_[rq[-21:],rq,rq[:21]],np.ones(43)/43,'valid')
        def pix(c,s): a=np.arctan2(s,c); g=np.hypot(c,s)/np.maximum(wrap(R2,a),1)*wrap(rq,a); return q['centre']+g*np.cos(a),curve(Y0,q['rows'])-g*np.sin(a)
        strip('Diag',Q,pix,lambda c,s,o,f,sg=sg: np.stack([c*np.sin(th)*sg,Y0-s,Z0+c*np.cos(th)],-1),R2,df,168,1)

def build(model,reg):
    box=reg.c.hair.get('box',(2280,30,4070,1740)); fringe(model,reg,box); import shell; shell.lone(model,box,.2,.4)
