"""Eyes for every character: a ball with a cornea, an iris that is round from every side, lids with a thickness.

build(model,reg) once, after everything that moves the face and before the clothes (they give up the triangles). It takes the lid edge of the finished face, so a face that was
changed after portrait.fit has no gap at the eye any more. The painting waits until model.finish: only then is it known which places of the picture are free.

Names: rim = lid edge of the face (28 points); opening = line in head_front where the lids end and the eye begins; lip = edge of the lid above that line; ball = the eye below it."""
import json,copy
from PIL import Image as _I,ImageDraw
from surface import *
from portrait import front_x,boundary
from project import inpaint,fragments
LID={1:[263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466],-1:[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]}      # points of the opening in lm.json, iris 473 / 468
DEFAULT=dict(R=12.,cornea=7.8,turn=11.,lid=.8,low=.25,corner=.15,relax=(1.8,3.4),calm=3.,round=(12.,22.),wet=.7,under=1.1,trim=2,ease=(3.,1.5,5.,2.2),rim=(.55,1.2),shade=.42,forward=.8,around=(56,28),hold=4.5,iris={},lids={},pupil=None,out=0.)

# ---- the picture ----
def read(a,x,y):
    x=np.clip(x,0,a.shape[1]-1.01); y=np.clip(y,0,a.shape[0]-1.01); i,j=x.astype(int),y.astype(int); f,g=x-i,y-j
    if a.ndim>2: f,g=f[...,None],g[...,None]
    return (a[j,i]*(1-f)+a[j,i+1]*f)*(1-g)+(a[j+1,i]*(1-f)+a[j+1,i+1]*f)*g

def blur(a,s):
    n=max(int(np.ceil(3*s)),1); k=np.exp(-.5*(np.arange(-n,n+1)/s)**2); k/=k.sum(); a=np.asarray(a,np.float32)
    for x in(0,1): b=np.pad(a,[(n,n) if y==x else (0,0) for y in range(a.ndim)],mode='edge'); a=sum(w*np.take(b,np.arange(i,i+a.shape[x]),x) for i,w in enumerate(k))
    return a

def ring(q,n=160):
    """closed line through the points, rounded (Catmull-Rom with even speed), n points"""
    q=np.asarray(q,float); a,b,c,d=(np.roll(q,-k,0) for k in(-1,0,1,2)); f=np.linspace(0,1,12,endpoint=False)[None,:,None]; m0=(c-a)[:,None]*.5; m1=(d-b)[:,None]*.5; l=np.linalg.norm(c-b,axis=1)[:,None,None]
    m0=m0/np.maximum(np.linalg.norm(m0,axis=-1,keepdims=True),1e-6)*np.minimum(np.linalg.norm(m0,axis=-1,keepdims=True),l*1.1); m1=m1/np.maximum(np.linalg.norm(m1,axis=-1,keepdims=True),1e-6)*np.minimum(np.linalg.norm(m1,axis=-1,keepdims=True),l*1.1)
    p=((2*f**3-3*f**2+1)*b[:,None]+(f**3-2*f**2+f)*m0+(-2*f**3+3*f**2)*c[:,None]+(f**3-f**2)*m1).reshape(-1,2)
    s=np.r_[0,np.cumsum(np.linalg.norm(np.roll(p,-1,0)-p,axis=1))]; w=np.linspace(0,s[-1],n,endpoint=False); p=np.vstack([p,p[:1]]); return np.column_stack([np.interp(w,s,p[:,k]) for k in(0,1)])

def depth(x,y,line):
    """distance to the closed line, positive inside"""
    sh=np.shape(x); p=stack(np.ravel(x),np.ravel(y)).astype(float); a=line; b=np.roll(line,-1,0); out=np.empty(len(p))
    for k in range(0,len(p),20000):
        q=p[k:k+20000,None]; d=b-a; t=(((q-a)*d).sum(-1)/np.maximum((d*d).sum(-1),1e-9)).clip(0,1); e=np.sqrt((((q-a)-t[...,None]*d)**2).sum(-1)).min(1)
        with np.errstate(divide='ignore',invalid='ignore'): s=(((a[:,1]>q[...,1])!=(b[:,1]>q[...,1]))&(q[...,0]<(b[:,0]-a[:,0])*(q[...,1]-a[:,1])/(b[:,1]-a[:,1])+a[:,0])).sum(1)%2
        out[k:k+20000]=np.where(s>0,e,-e)
    return out.reshape(sh)

def snap(L,line,iris,reach=(-2.,3.5)):
    """the line from lm.json is off by a pixel or two: it moves to the edge between the bright eye and the darker lid; over the iris, which has no such edge, the neighbours decide"""
    t=unit(np.roll(line,-2,0)-np.roll(line,2,0)); n=stack(t[:,1],-t[:,0]); n=n*np.sign((n*(line-line.mean(0))).sum(1).mean()); k=np.arange(reach[0],reach[1]+.1,.25); at=lambda d: read(L,line[:,:1]+n[:,:1]*d,line[:,1:]+n[:,1:]*d); st=np.clip((at(k-.7)+at(k-1.5)-at(k+.7)-at(k+1.5))/2,0,60)*(at(k-1.)>55)*np.exp(-(k/3.)**2)
    w=st.max(1); d=k[st.argmax(1)]; w=np.where(w>12,w,0); m=len(line); j=np.arange(-.5,4.1,.25); x,r=iris; iris=(np.abs(line[:,0]-x)<.92*r)&(n[:,1]<-.5); d=np.where(iris,j[(at(j)+2.5*np.abs(j)).argmin(1)],d); w=np.where(iris,9.,w)      # over the iris the lash line, the darkest place, is the edge
    j=np.arange(-6.5,1.1,.25); e=np.clip((at(j+.7)+at(j+1.5)-at(j-.7)-at(j-1.5))/2,0,50)*(at(j-1.2)<125)*np.exp(-(j/6.)**2); u=(np.abs(line[:,0]-x)<.8*r)&(n[:,1]>.5)&(e.max(1)>10); d=np.where(u,j[e.argmax(1)]+.4,d); w=np.where(u,e.max(1),w)      # under it the step from the dark iris to the bright edge of the lid
    q=((np.arange(m)[:,None]-np.arange(m)+m/2)%m-m/2)**2; g=(np.exp(-q/np.where(n[:,1]>.3,98,18)[:,None])+.03*np.exp(-q/300))*w+1e-6; d=(g*d).sum(1)/(g.sum(1)+.5); return line+n*d[:,None]

def circle(L,line,c0):
    """edge of the iris: the circle with the largest step from dark to bright, only where it lies inside the lids"""
    a=np.radians(np.arange(0,360,4)); a=a[np.abs(np.cos(a))>.3]; ca,sa=np.cos(a),np.sin(a); x0,y0=np.floor(line.min(0)).astype(int)-12; w,h=np.ceil(line.max(0)).astype(int)+12-[x0,y0]; X,Y=np.meshgrid(np.arange(w)+x0,np.arange(h)+y0); D=depth(X,Y,line)
    def best(cx,cy,r):
        cx,cy,r=(q.ravel()[:,None] for q in np.meshgrid(cx,cy,r,indexing='ij')); ok=read(D,cx+(r+2.5)*ca-x0,cy+(r+2.5)*sa-y0)>.5; st=read(L,cx+(r+1.8)*ca,cy+(r+1.8)*sa)-read(L,cx+(r-1.8)*ca,cy+(r-1.8)*sa); n=ok.sum(1); s=np.where(n>14,(np.clip(st,-20,60)*ok).sum(1)/np.maximum(n,1)*np.minimum(n/30,1)**.3,-1e9); k=s.argmax(); return cx[k,0],cy[k,0],r[k,0],s[k]
    x,y,r,s=best(c0[0]+np.arange(-6,7,2.),c0[1]+np.arange(-10,11,2.),np.arange(17,34,1.)); x,y,r,s=best(x+np.arange(-2,2.1,.5),y+np.arange(-2,2.1,.5),r+np.arange(-1.5,1.6,.5)); return best(x+np.arange(-.4,.5,.2),y+np.arange(-.4,.5,.2),r+np.arange(-.4,.5,.2))

class Look:
    """what the front picture says about one eye: the opening, the circle of the iris, colours also where a lid lies over them"""
    Z=3     # pixels of the patch per pixel of the picture
    def __init__(self,cfg,plate,side,o):
        f=ROOT/'tools/cache/lm.json'; P=np.asarray(plate.data,np.float32); lm=np.array(json.load(open(f))[f'{cfg.name}_front'])[:,:2]; self.line=ring(o['lids'].get(side,lm[LID[side]])); L=blur(P@np.float32([.3,.59,.11]),.8); self.side=side; self.L=L; raw=self.raw=self.line; mid=lm[473 if side>0 else 468,0],.2*np.ptp(self.line[:,0]); self.line=self.line if side in o['lids'] else snap(L,snap(L,self.line,mid),mid,(-1.,1.5)); print(f'eye {side:+d}: line of the lids moved by {np.linalg.norm(self.line-raw,axis=1).mean():.1f} px, at most {np.linalg.norm(self.line-raw,axis=1).max():.1f}')
        self.x,self.y,self.r,step=(*o['iris'][side],0) if side in o['iris'] else circle(L,self.line,lm[473 if side>0 else 468]); a=np.radians(np.arange(20,161,4))
        # pupil: largest step from dark to bright further inside (the highlight lies in the upper half)
        q=np.arange(.2,.62,.01); m=np.array([np.median(read(L,self.x+(k*self.r+1)*np.cos(a),self.y+(k*self.r+1)*np.sin(a))-read(L,self.x+(k*self.r-1)*np.cos(a),self.y+(k*self.r-1)*np.sin(a))) for k in q]); self.pupil=o['pupil'] or float(q[m.argmax()])
        x0,y0=self.line.min(0)-14; x1,y1=self.line.max(0)+14; self.x0,self.y0=x0,y0=min(x0,self.x-self.r-3),min(y0,self.y-self.r-3); x1,y1=max(x1,self.x+self.r+3),max(y1,self.y+self.r+3); z=self.Z; X,Y=np.meshgrid(x0+np.arange(int((x1-x0)*z))/z,y0+np.arange(int((y1-y0)*z))/z)
        D=depth(X,Y,self.line).astype(np.float32); C=read(P,X,Y).astype(np.float32); G=C@np.float32([.3,.59,.11]); q=np.hypot(X-self.x,Y-self.y)/self.r; self.D=D; top=self.upper(X,Y)
        # white of the eye: only bright pixels well inside, the rest from their surroundings
        w=(D>2.5)&(q>1.12); ref=np.quantile(G[w],.7) if w.any() else 200.; ok=w&(G>.74*ref)&(G<1.25*ref); W=inpaint(C,ok.astype(np.float32)); self.white=blur(W,1.2*z); self.tone=np.median(C[ok],0) if ok.any() else np.array([205,190,180.])
        # iris: the lower half stands in for what the lid covers, then the median of the ring; darker towards the lid
        see=D>2.; e=np.clip((q*40).astype(int),0,63); prof=np.zeros((64,3),np.float32); last=np.zeros(3)
        for k in range(64):
            m=(e==k)&see&(Y>self.y-.25*self.r)
            if m.sum()>6: last=np.median(C[m],0)
            prof[k]=last
        ring_=np.stack([np.interp(q*40-.5,np.arange(64),prof[:,k]) for k in range(3)],-1); my=2*self.y-Y; low=read(P,X,my).astype(np.float32); lk=smooth(read(D,(X-x0)*z,(my-y0)*z),1.5,3.5)*(Y<self.y); self.iris=mix(ring_,low,lk*.9)
        s=lambda d,a: 1-(1-a)*(1-smooth(d,-1.5,6.)); k=s(D,o['shade'])*(top>0)+s(D,.5+.5*o['shade'])*(top<=0); self.iris=self.iris*k[...,None]; edge=blur(inpaint(C,((D>.2)&(D<2.)).astype(np.float32)),.6*z); edge=edge*(1-np.where(top>0,.72*smooth(-D,.2,2.2),.5*smooth(-D,1.,5.)))[...,None]; self.white=mix(edge,self.white*k[...,None],np.maximum(smooth(-D,3.,6.),smooth(D,1.5,4.))); self.see=smooth(D,-.8,.2); self.plate=plate; t=unit(np.roll(self.line,-3,0)-np.roll(self.line,3,0)); n=stack(t[:,1],-t[:,0]); n=n*np.sign((n*(self.line-self.line.mean(0))).sum(1).mean()); k=(n[:,1]>.6)&(np.abs(self.line[:,0]-self.x)<1.6*self.r); q=np.vstack([self.line[k]+n[k]*d for d in(4.,5.5,7.)]); self.lidtone=np.median(read(P,*q.T),0); print(f'eye {side:+d}: iris at {self.x:.1f} {self.y:.1f} radius {self.r:.1f} px (step {step:.0f}), pupil {self.pupil:.2f}')
    def upper(self,x,y):
        """1 above the line from corner to corner, 0 below"""
        a,b=self.line[self.line[:,0].argmin()],self.line[self.line[:,0].argmax()]; return (y<a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0])).astype(float)
    def corner(self,u,v):
        """px to the nearer corner of the eye"""
        a,b=self.line[self.line[:,0].argmin()],self.line[self.line[:,0].argmax()]; return np.minimum(np.hypot(u-a[0],v-a[1]),np.hypot(u-b[0],v-b[1]))
    def lashes(self,u,v,e,far=4.):
        """px from here outwards to the darkest place of the lash line"""
        k=np.arange(0,far+.1,.5); return k[(read(self.L,u[:,None]+e[:,:1]*k,v[:,None]+e[:,1:]*k)+k*1.5).argmin(1)]
    def calm(self,c,w):
        """the bright line of tears at the edge of the lower lid is a highlight for the view from the front; as skin it would be a white step from the side: brighter than the lid it is only a part, w = how much of it goes"""
        g=np.float32([.3,.59,.11]); l=(c@g)[:,None]; r=self.lidtone@g; x=np.maximum(l/r-1.04,0); k=w[:,None]*smooth(x,0.,.25); return mix_(c,self.lidtone*(1.04+.35*x),k)
    def patch(self,a,u,v): return read(a,(u-self.x0)*self.Z,(v-self.y0)*self.Z)
    def colour(self,u,v,front):
        """picture px -> colour; front 0..1: how far the picture may be used (it looks along the surface at the sides)"""
        q=np.hypot(u-self.x,v-self.y)/self.r; own=mix(self.patch(self.iris,u,v),self.patch(self.white,u,v),smooth(q,.985,1.05)); return mix(own,self.plate(u,v),self.patch(self.see,u,v)*np.where(q<1.03,1,front))

# ---- the shape ----
class Ball:
    """Directions from the centre of the ball: t = angle to the axis of the eye, f = angle around it (0 to the right of the picture, up positive)."""
    def __init__(self,reg,rim,normal,look,side,o):
        c=self.c=reg.c; self.o=o; self.look=look; s=abs(float(np.ravel(c.scale)[0])); R=o['R']; a=self.a=look.r*s; rc=max(o['cornea'],a*1.12); self.reg=reg; self.tl=np.arcsin(min(a/R,.8)); self.h=R*np.cos(self.tl)-np.sqrt(rc*rc-a*a); self.rc=rc; d=np.radians(o['turn'])
        self.g=np.array([side*np.sin(d),0,np.cos(d)]); self.e1=unit(np.array([1.,0,0])-self.g[0]*self.g); self.e2=np.cross(self.g,self.e1); z=rim[:,2].max()
        I=self.world(np.array([look.x]),np.array([look.y]),z)[0]; self.I=I; self.C=I-self.g*R*np.cos(self.tl); self.C[2]=0
        # rim, against the clock, and close points on it
        self.edges(rim,normal); rim=self.rim
        # the opening of the picture around the middle of the iris, not further out than the rim
        l=self.world(look.line[:,0],look.line[:,1],z); f=np.arctan2(l[:,1]-I[1],l[:,0]-I[0]); r=np.hypot(l[:,0]-I[0],l[:,1]-I[1]); F=np.linspace(-np.pi,np.pi,721); k=np.argsort(f); r=np.interp(F,np.r_[f[k]-2*np.pi,f[k],f[k]+2*np.pi],np.tile(r[k],3)); ring_=np.column_stack([np.cos(F),np.sin(F)]); at=lambda r: I[:2]+r[:,None]*ring_
        for _ in range(40):
            k=(depth(*at(r).T,rim[:,:2])<.4)&(r>.5)
            if not k.any(): break
            r=np.where(k,r*.96,r)
        r=self.even(np.maximum(r,.5),.4); q,_,gap=self.beside(at(r)); self.F,self.rl=F,r
        l=self.line[0][:,:2]-I[:2]; f=np.arctan2(l[:,1],l[:,0]); k=np.argsort(f); f3=np.r_[f[k]-2*np.pi,f[k],f[k]+2*np.pi]; turn=lambda v: np.interp(F,f3,np.tile(v[k],3)); w=smooth(r,1.15*a,1.6*a)      # at the corners of the eye the face falls back steeply: there the edge straight outwards counts, not the nearest one
        qz=mix_(q[:,2],turn(self.line[0][:,2]),w); rr=mix_(np.hypot(q[:,0]-I[0],q[:,1]-I[1]),turn(np.hypot(*l.T)),w)
        # how deep the ball sits: the lids over the iris lie on it with their thickness, the upper and the lower one count alike
        b=lambda x: np.sqrt(np.maximum(13.5**2-x*x,(.35*13.5)**2)); top=self.front(r); near=smooth(-r,-1.5*a,-1.15*a); zl=self.even(qz+.8*(b(r)-b(rr)),4); want=zl-o['lid']-top; up=F>0; k=[(want*near)[m].sum()/max(near[m].sum(),1e-6) for m in(up,~up) if near[m].sum()>1]; self.C[2]=(np.mean(k) if k else np.median(want))+o['out']
        zl=mix_(zl,np.minimum(zl,self.C[2]+self.bed(r)+o['lid']),smooth(self.even(gap,6),.8,2.5))      # far from the lid edge (tear corner) the skin comes down to the ball
        # away from the iris the white follows the lids (corner of the eye), the iris stays a clean cap
        zb=self.C[2]+top; ze=mix_(self.along(mix_(zl-o['lid'],zb,near),at(r),1.),zb,near); D=np.column_stack([at(r),ze])-self.C
        # no waves in the outline of the white from the side: height over the ball evened out along the lid, the place from the front stays
        t,_=self.polar(D); far=self.along(np.linalg.norm(D,axis=1)-self.base(t),at(r),o['calm'])+self.base(t); h=np.sqrt(np.maximum(far**2-(D[:,:2]**2).sum(1),1.)); ze=mix_(mix_(ze,self.C[2]+h,smooth(-t,-1.32,-1.1)),zb,near); D[:,2]=ze-self.C[2]; t,f_=self.polar(D); off=np.linalg.norm(D,axis=1)-self.base(t)
        # rounded, and not only along the lid: at the pointed corner the angle of the edge jumps from one direction to the next, that would give ridges in the white
        k=np.argsort(f_); f3=np.r_[f_[k]-2*np.pi,f_[k],f_[k]+2*np.pi]; g=lambda v,d: (lambda w: (lambda f: np.interp((f+np.pi)%(2*np.pi)-np.pi,F,w)))(self.even(np.interp(F,f3,np.tile(v[k],3)),d)); self.ramp=g(t,o['round'][1]); w=g(off,o['round'][0])(F); need=np.interp(F,f3,np.tile((np.linalg.norm(D-(D@self.g)[:,None]*self.g,axis=1)/np.sin(1.45)-self.base(t))[k],3))      # the corner of the eye may lie beside the ball: there it has to reach further, but as a wide swelling and not as a beak
        for d in(22.,22.,18.,18.,14.,14.,10.,10.): w=w+1.5*self.even(np.maximum(need-w,0),d)
        self.reach=float(np.maximum(need-w,0).max()); self.off=lambda f: np.interp((f+np.pi)%(2*np.pi)-np.pi,F,w)
        for _ in range(6):      # the edge again on this surface, at the same place from the front
            rad=self.surface(t,f_); D[:,2]=np.sqrt(np.maximum(rad**2-(D[:,:2]**2).sum(1),1.)); t,f_=self.polar(D)
        k=np.argsort(f_); f3=np.r_[f_[k]-2*np.pi,f_[k],f_[k]+2*np.pi]; e_=np.tile(t[k],3); self.edge=lambda f: np.interp(f,f3,e_)
        x=at(r)[:,0]; a_,b_=at(r)[x.argmin()],at(r)[x.argmax()]; top=self.even((at(r)[:,1]>a_[1]+(b_[1]-a_[1])*(x-a_[0])/(b_[0]-a_[0]))*1.,8); near=smooth(np.minimum(*(np.linalg.norm(at(r)-k,axis=1) for k in(a_,b_))),1.5,9.); up_=mix_(o['corner'],mix_(o['low'],o['lid'],top),near); self.lift=lambda f: np.interp((f+np.pi)%(2*np.pi)-np.pi,F,up_)      # the thickness of the lid shows at the upper one only; the lower one and the corners lie flat on the ball
        i=[np.abs(((np.degrees(F)-g_+180)%360)-180).argmin() for g_ in(90,-90,0,180)]; self.said=f"eye {side:+d}: iris radius {a:.2f} mm, centre of the ball {np.round(self.C,1).tolist()}, front of the cornea {self.C[2]+self.h+rc:.1f}, lid edge in front at most {rim[:,2].max():.1f}; above below right left of the iris: opening {np.round(r[i],1).tolist()}, lid minus ball {np.round((zl-zb)[i],1).tolist()}"
    def edges(self,rim,normal):
        x,y=rim[:,:2].T
        if (x*np.roll(y,-1)-y*np.roll(x,-1)).sum()<0: rim,normal=rim[::-1],normal[::-1]
        h=np.linspace(0,1,16,endpoint=False)[None,:,None]; fine=lambda a: (a[:,None]*(1-h)+np.roll(a,-1,0)[:,None]*h).reshape(-1,3); self.rim,self.rn,self.line=rim,normal,(fine(rim),fine(normal))
    def even(self,v,deg):
        """values around the eye (721, first = last) smoothed over some degrees"""
        n=int(np.ceil(6*deg)); k=np.exp(-.5*(np.arange(-n,n+1)/(2.*deg))**2); w=v[:-1]; w=np.convolve(np.r_[w[-n:],w,w[:n]],k/k.sum(),'valid'); return np.r_[w,w[0]]
    def along(self,v,p,mm):
        """values on the closed line p (first = last) smoothed over some mm of its length"""
        l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; u=np.linspace(0,l[-1],721); n=int(np.ceil(3*mm/u[1])); k=np.exp(-.5*(np.arange(-n,n+1)*u[1]/mm)**2); w=np.interp(u,l,v)[:-1]; w=np.convolve(np.r_[w[-n:],w,w[:n]],k/k.sum(),'valid'); return np.interp(l,u,np.r_[w,w[0]])
    def beside(self,p):
        """closest point of the lid edge of the face, its direction, distance (seen from the front)"""
        d=np.linalg.norm(p[:,None,:2]-self.line[0][:,:2],axis=-1); k=d.argmin(1); return self.line[0][k],self.line[1][k],d.min(1)
    def world(self,u,v,z):
        """picture px at a depth z (mm) -> mm"""
        q=self.reg.portrait(np.column_stack([0*u,0*u,0*u+z])); y=v; x=u-front_x(self.c,0*u,y,q[:,2]); return self.reg.world(np.column_stack([x,y,q[:,2]]))
    def px(self,p): d=self.reg.portrait(p); return front_x(self.c,*d.T),d[:,1]
    def base(self,t):
        """distance of the surface from the centre: ball, and the cornea on it with a soft change at the edge of the iris"""
        R=self.o['R']; h=self.h; cor=h*np.cos(t)+np.sqrt(np.maximum(self.rc**2-(h*np.sin(t))**2,1.)); e=cor-R; k=.12; return R+.5*(e+np.sqrt(e*e+k*k))*(t<self.tl+.35)
    def front(self,r):
        """height of the surface over the centre at the distance r from the axis"""
        t=np.linspace(0,1.45,600); b=self.base(t); return np.interp(r,b*np.sin(t),b*np.cos(t))
    def bed(self,r):
        """the same, but flatter towards the corners of the eye, which lie beside the ball"""
        return np.maximum(self.front(r),np.sqrt(np.maximum(196-r*r,24))-2.2)
    def polar(self,d): z=d@self.g; x,y=d@self.e1,d@self.e2; return np.arctan2(np.hypot(x,y),z),np.arctan2(y,x)
    def surface(self,t,f): return self.base(t)+self.off(f)*smooth(t,self.tl*1.04,np.maximum(self.ramp(f),self.tl*1.55))
    def point(self,t,f):
        r=self.surface(t,f); d=np.cos(t)[:,None]*self.g+(np.sin(t)*np.cos(f))[:,None]*self.e1+(np.sin(t)*np.sin(f))[:,None]*self.e2; return self.C+d*r[:,None],d

def mix_(a,b,f): return a+(b-a)*f

def ball_(model,reg,s,rim,n,fresh=False):
    """the ball of one eye; once found it stays, only the lid edge is the one of now (relax moves it, and the face may have moved as a whole)"""
    k=model.eye_ball.get(s)
    if fresh or k is None: B=Ball(reg,rim,n,look_(model,reg,s),s,model.eye_o); return B
    B0,m=k; d=rim.mean(0)-m
    if np.abs(d[:2]).max()>.3: print(f'eye {s:+d}: the face has moved sideways by {d[:2].round(1).tolist()} mm since eyeball.build, the eye is made anew'); return Ball(reg,rim,n,look_(model,reg,s),s,model.eye_o)
    B=copy.copy(B0); B.C=B0.C+[0,0,d[2]]; B.I=B0.I+[0,0,d[2]]; B.edges(rim,n); return B

def zip_(A,B):
    """triangles between two closed lines (same direction, numbers of points as they are), always the shorter way across. The points are A[0..n], n = 0 again, then B[k], B[k+1] .. B[k] again; also returned: these numbers of B, and beside which part of A they lie"""
    n,m=len(A),len(B); k=int(np.linalg.norm(B-A[0],axis=1).argmin()); i=j=0; out=[]; first=np.zeros(m+1); last=np.full(m+1,float(n)); d=lambda i,j: np.linalg.norm(A[i%n]-B[(k+j)%m])
    while i<n or j<m:
        if j==m or (i<n and d(i+1,j)<=d(i,j+1)): out.append((i,n+1+j,i+1)); i+=1
        else: last[j]=i; out.append((i,n+1+j,n+2+j)); j+=1; first[j]=i
    w=(first+last)/2; w[0]=(last[0]+first[m]-n)/2; w[m]=w[0]+n; s=.2*np.arange(m+1); w=np.minimum(np.maximum.accumulate(w-s)+s,w[m]-s[::-1]); return np.array(out),(k+np.arange(m+1))%m,w

def mesh(B,M,low):
    """one eye: points, triangles, directions, place in its picture (px around the middle of the chart), data for the painting"""
    o=B.o; look=B.look; F=B.F; e=np.column_stack([B.rl*np.cos(F),B.rl*np.sin(F)]); e=np.linalg.norm(np.diff(e,axis=0),axis=1); e=np.r_[0,np.cumsum(.55*e/e.sum()+.45/len(e))]; f=np.interp((np.arange(M)+.5)/M,e,F); corner=[F[(B.rl*(np.cos(F)*s>.5)).argmax()] for s in(-1,1)]
    for w in corner: f[np.abs((f-w+np.pi)%(2*np.pi)-np.pi).argmin()]=(w+np.pi)%(2*np.pi)-np.pi
    f=np.sort((f+np.pi/2)%(2*np.pi)-np.pi/2); f[0]=-np.pi/2; te=np.maximum(B.edge(f)+o['under']/o['R'],B.tl+.1); tp=np.arcsin(np.clip(look.pupil*B.a/(B.h+B.rc),0,.9)); te=np.maximum(te,B.edge(f)+.02); ed=np.maximum(B.edge(f),B.tl+.05); mid=[.5] if low else [.2,.4,.6,.8,.93]; far=[.5,1] if low else [.07,.21,.4,.6,.8,1]      # the last ring lies exactly at the edge of the lids, one more hidden behind it: whatever moves that one, no slit opens at the edge
    T=[np.full(M,tp)]+[np.full(M,tp+(B.tl-tp)*k) for k in mid]+[np.full(M,B.tl)]+[B.tl+(ed-B.tl)*k for k in far]+[te]; n=len(T); t=np.concatenate(T); ff=np.tile(f,n); p,d=B.point(t,ff); apex,_=B.point(np.zeros(1),np.zeros(1)); p=np.vstack([p,apex]); d=np.vstack([d,B.g]); t=np.r_[t,0]; ff=np.r_[ff,0]
    i=np.arange(M); j=(i+1)%M; tri=[stack(i,j,len(p)-1)]+[q for k in range(n-1) for q in(stack(i+k*M,i+(k+1)*M,j+k*M),stack(j+k*M,i+(k+1)*M,j+(k+1)*M))]
    nb=unit(d+o['forward']*np.array([0,0,1]))
    # the place in the chart: the iris takes the larger part
    KI,K=10.,5.5; rho=lambda t: np.where(t<B.tl,B.base(t)*np.sin(t)*KI,B.a*KI+(t-B.tl)*o['R']*K); chart=rho(t)[:,None]*np.column_stack([np.cos(ff),-np.sin(ff)])
    # the lid: down on the ball <- lip over the opening <- half way <- rim
    tl=B.edge(f); q,_=B.point(tl,f); lip=q.copy(); lip[:,2]+=B.lift(f); r,rn,wide=B.beside(lip); y=lip[:,:2]-B.I[:2]; y=y/np.linalg.norm(y,axis=1,keepdims=True); half=(r+lip)/2; half[:,2]+=.12*wide; d_=half-B.C; e=np.linalg.norm(d_,axis=1); s_,g=B.polar(d_); half=B.C+d_*(np.maximum(e,B.base(s_)+B.off(g)+.3)/e)[:,None]
    foot=B.point(tl,f)[0]; foot[:,2]-=.3; ring_=[foot,lip]+([] if low else [half]); m=len(ring_); b=len(p); inward=np.column_stack([-y,0*tl]); up=np.array([0,0,1.]); ln=[unit(rn+.9*inward+.5*up),unit(rn+.35*inward+.3*up)]+([] if low else [rn])
    zt,kb,w=zip_(ring_[-1][:,:2],B.rim[:,:2]); c=np.r_[i,0]; L=np.vstack([q[c] for q in ring_]+[B.rim[kb]]); M1=M+1; lt=np.vstack([q for k in range(1,m-1) for q in(stack(i+k*M1,i+(k+1)*M1,i+1+k*M1),stack(i+1+k*M1,i+(k+1)*M1,i+1+(k+1)*M1))]+[zt+(m-1)*M1]); foot_t=np.vstack([stack(i,i+M1,i+1),stack(i+1,i+M1,i+1+M1)])
    # its place: a band below the ball, unrolled along the lip; the light one has its own below that, because its triangles cut the pointed corners otherwise
    G=F+np.pi/2; tf=B.edge(G); q,_=B.point(tf,G); q[:,2]+=B.lift(G); x=np.interp(np.r_[f,1.5*np.pi],G,np.r_[0,np.cumsum(np.maximum(np.linalg.norm(np.diff(q,axis=0),axis=1),.02))]*K); wall=B.lift(f)*K+2; y0=(rho(np.maximum(tf+o['under']/o['R'],B.tl+.1))*-np.sin(G)).max()+6; q=np.linalg.norm(B.rim[:,None,:2]-lip[:,:2],axis=-1).min(1)*K+1; rows=[0*wall,wall]+([] if low else [wall+wide*K/2+1]); X=np.interp(w,np.arange(-M,2*M+1),np.r_[x[:-1]-x[-1],x[:-1],x+x[-1]]); Y=np.interp(w,np.arange(-M,2*M+1),np.r_[wall,wall,wall,wall[:1]])+q[kb]+1; mid=x[-1]/2
    if low: y0=B.band+4
    else: B.band=y0+max(Y.max(),max(np.max(k) for k in rows))
    ch=[np.column_stack([x-mid,y0+k[c]]) for k in rows]+[np.column_stack([X-mid,y0+Y])]
    P=np.vstack([p,L]); N=np.vstack([nb]+[q[c] for q in ln]+[B.rn[kb]]); U=np.vstack([chart]+ch)
    # what the picture shows in front of the lid; the foot takes the colour of the lash line
    u,v=B.px(np.vstack(ring_)); u,v=u.reshape(m,M).copy(),v.reshape(m,M).copy(); e=y*[1,-1]; top,far_=look.upper(u[1],v[1]),look.corner(u[1],v[1]); w=look.lashes(u[1],v[1],e)*top*smooth(far_,3.,9.); w=np.maximum(w,.25*(np.roll(w,1)+np.roll(w,-1)+2*w)); cut=np.maximum(np.max([depth(mix_(u[1],np.roll(u[1],-1),k),mix_(v[1],np.roll(v[1],-1),k),look.line) for k in(.25,.5,.75)],0),0); cut=np.maximum(cut,np.roll(cut,1))+.4*low; w=np.maximum(w,cut)      # the straight line between two points cuts into the white, mostly in the light eye: read further out by that
    h=np.maximum(w,2.); u[0]=u[1]+e[:,0]*h; v[0]=v[1]+e[:,1]*h; u[1]+=e[:,0]*w; v[1]+=e[:,1]*w
    if not low: k=w*.7*(1-smooth(wide,1.,3.)); u[2]+=e[:,0]*k; v[2]+=e[:,1]*k
    ur,vr=B.px(B.rim[kb]); u,v=np.r_[u[:,c].ravel(),ur],np.r_[v[:,c].ravel(),vr]; data=np.zeros((len(P),7)); data[b:b+(m-1)*M1,6]=np.concatenate([((1-top)*g)[c] for g in(1.,1.,.8)[:m-1]])*o['wet']; data[b:b+M1,4:6]=(np.column_stack([-e[:,1],e[:,0]])*2.5)[c]; data[b+M1:b+2*M1,4:6]=data[b:b+M1,4:6]*.25; data[:b,0]=1; data[b:,1:3]=np.column_stack([u,v]); data[b:b+M1,3]=(.45*top*smooth(far_,1.,6.))[c]
    # the front looks outwards, the foot of the lid at the eye
    tri=np.vstack(tri); n=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]]); tri=tri if (n*d[tri[:,0]]).sum()>0 else tri[:,::-1]; n=np.cross(L[lt[:,1]]-L[lt[:,0]],L[lt[:,2]]-L[lt[:,0]])[:,2]; lt=np.vstack([foot_t,lt]); lt=lt if n.sum()>0 else lt[:,::-1]; return P,np.vstack([tri,lt+b]),N,U,data,b+M1

# ---- the parts of the model ----
def openings(model,reg):
    """lid edges of the face as it is now: side -> points, directions (mm)"""
    P,N,T,i=[],[],[],0
    for l,q in model.parts:
        if l=='Portrait': P.append(q['pos']*1000); N.append(q['normal']); T.append(q['tris']+i); i+=len(q['pos'])
    P,N,T=np.vstack(P),np.vstack(N),np.vstack(T); _,a,k=np.unique(P.round(3),axis=0,return_index=True,return_inverse=True); t=k.ravel()[T]; t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]; out={}
    c=reg.world(np.array(reg.c.landmarks['upperLid'],float)*np.array([[1,1,1],[-1,1,1]])); L=[a[l] for l in boundary(t) if 11<len(l)<80]
    for s,m in zip((1,-1),c): l=min(L,key=lambda l: np.linalg.norm(P[l].mean(0)-m)); assert np.linalg.norm(P[l].mean(0)-m)<20,'no opening for the eye in the face'; out[s]=(P[l],N[l])
    return out

def under(P,model,keep,lid,gap=.35):
    """points of the ball beyond the opening stay below the face and below the lid (triangles)"""
    p=P.copy(); F=[(q['pos']*1000,q['tris']) for l,q in model.parts if l=='Portrait']+[(P,lid)]
    for X,t in F:
        c=X[t].mean(1); m=np.abs(c-p[keep].mean(0)).max(1)<30; t=t[m]; a,b,d=X[t[:,0]],X[t[:,1]],X[t[:,2]]; e,f=(b-a)[:,:2],(d-a)[:,:2]; det=e[:,0]*f[:,1]-e[:,1]*f[:,0]; ok=np.abs(det)>1e-4; a,b,d,e,f,det=a[ok],b[ok],d[ok],e[ok],f[ok],det[ok]
        for i in np.nonzero(keep)[0]:
            g=p[i,:2]-a[:,:2]; u=(g[:,0]*f[:,1]-g[:,1]*f[:,0])/det; v=(e[:,0]*g[:,1]-e[:,1]*g[:,0])/det; k=(u>-.02)&(v>-.02)&(u+v<1.02)
            if k.any():
                z=(a[k,2]*(1-u[k]-v[k])+b[k,2]*u[k]+d[k,2]*v[k]); z=z[z>p[i,2]-6]
                if len(z): p[i,2]=min(p[i,2],z.min()-gap)
    return p

def make(model,reg,say=False):
    o=model.eye_o; E=openings(model,reg); out=[]
    for s in(1,-1):
        rim,n=E[s]; B=ball_(model,reg,s,rim,n); say and print(B.said)
        both=[mesh(B,o['around'][low],low) for low in(0,1)]; U=np.vstack([m[3] for m in both]); c=(U.max(0)+U.min(0))/2
        for low,(P,t,N,U,A,b) in enumerate(both):
            U=U-c; th,f=B.polar(P-B.C); hid=(A[:,0]>.5)&(th>B.edge(f)+.015); P=under(P,model,hid,t[(t>=b).all(1)],.5 if low else .35); out.append((s,low,B,P,t,N,U,A))
    return out

def trim(model,reg):
    """the lids of the stock head go 4 mm straight back into the socket, painted like skin: the inner rows of triangles (o['trim']) go, the edge in front stays and gets its own thickness here"""
    E=openings(model,reg); model.eye_gone=[]
    for _ in range(model.eye_o['trim']):
        rim=np.vstack([E[s][0] for s in E]).round(3); key=set(map(tuple,rim))
        for l,q in model.parts:
            if l=='Portrait': hit=np.array([tuple(p) in key for p in (q['pos']*1000).round(3)]); k=hit[q['tris']].any(1); model.eye_gone.append((q,q['tris'][k])); q['tris']=q['tris'][~k]
        E=openings(model,reg)
    print('eyes: lid edge of the face now',[len(E[s][0]) for s in E],'points, front at',[round(float(E[s][0][:,2].max()),1) for s in E])

def split(model,reg,longest=2.4):
    """long edges of the lid (up to 8 mm in the middle of the upper lid) are halved, so that the lid can follow the round eye"""
    for _ in range(4):
        far=set()
        for p,_n in openings(model,reg).values():
            q=np.roll(p,-1,0); k=np.linalg.norm(p-q,axis=1)>longest
            for a,b in zip(p[k].round(3),q[k].round(3)): far|={(tuple(a),tuple(b)),(tuple(b),tuple(a))}
        if not far: break
        ends={a for a,_ in far}
        for l,q in model.parts:
            if l!='Portrait': continue
            key=[tuple(p) for p in (q['pos']*1000).round(3)]; on=np.array([k in ends for k in key]); n=len(key); new={k:[] for k in q if k!='tris'}; T=q['tris'].copy(); add=[]
            for i in np.nonzero(on[T].sum(1)>1)[0]:
                for j in range(3):
                    a,b,c=T[i,j],T[i,(j+1)%3],T[i,(j+2)%3]
                    if (key[a],key[b]) in far:
                        for k in new: v=(q[k][a]+q[k][b])/2; new[k].append(v/max(np.linalg.norm(v),1e-9) if k=='normal' else v)
                        T[i]=a,n,c; add.append((n,b,c)); n+=1; break
            if add:
                for k in new: q[k]=np.concatenate([q[k],np.array(new[k],q[k].dtype)])
                q['tris']=np.vstack([T,np.array(add,T.dtype)])
    print('eyes: lid edges with',[len(p) for p,_n in openings(model,reg).values()],'points')

def move(model,R,D,far):
    """the lid edge R of the face moves by D, the skin around it goes along, less and less up to the distance far; model.eye_skin: what has to be painted again"""
    for l,q in model.parts:
        if l!='Portrait': continue
        p=q['pos']*1000; i=np.nonzero(np.abs(p-R.mean(0)).max(1)<34)[0]; d=np.linalg.norm(p[i][:,None]-R,axis=-1); w=1/(d+.05)**3; p[i]+=(w@D/w.sum(1,keepdims=True))*(1-smooth(d.min(1),0,far))[:,None]; q['pos']=p/1000
        k=np.zeros(len(p)); k[i]=1-smooth(d.min(1),far*.8,far*1.4); model.eye_skin.append((q,k))

def look_(model,reg,s):
    if s not in model.eye_look: model.eye_look[s]=Look(reg.c,reg.head['front'],s,model.eye_o)
    return model.eye_look[s]

def turned_(model,E):
    """triangles of the face beside the eyes that look away from the viewer"""
    n=0
    for l,q in model.parts:
        if l=='Portrait': p=q['pos']*1000; a,b,c=(p[q['tris'][:,k]] for k in range(3)); d=np.min([np.linalg.norm(a-e[0].mean(0),axis=1) for e in E.values()],0); n+=int(((np.cross(b-a,c-a)[:,2]<-1e-3)&(d<20)).sum())
    return n

def widen(model,reg):
    """the lid edge of the face goes in even steps around the opening the picture shows, a little outside of it: where the opening of the head is too small, a part of the eye is painted on the lid; where rows of triangles are missing, it has steps. The skin is painted again in settle, so nothing moves from the front."""
    o=model.eye_o; far=o['ease'][2]; near_,out=o['rim']; model.eye_skin=[]; before=turned_(model,openings(model,reg))
    for turn in range(3):
        E=openings(model,reg)
        for s in(1,-1):
            R=E[s][0]; look=look_(model,reg,s); z=R[:,2].max(); Q=reg.world(np.column_stack([look.line[:,0]-front_x(reg.c,0*look.line[:,0],look.line[:,1],reg.portrait(np.array([[0,0,z]]))[0,2]+0*look.line[:,0]),look.line[:,1],0*look.line[:,0]]))[:,:2]
            x,y=Q.T; Q=Q if (x*np.roll(y,-1)-y*np.roll(x,-1)).sum()>0 else Q[::-1]; x,y=R[:,:2].T; w=(x*np.roll(y,-1)-y*np.roll(x,-1)).sum()<0; R=R[::-1] if w else R
            # the opening a little larger, then the place of every point on this line, in their order and not too close together
            m=len(Q); t=unit(np.roll(Q,-3,0)-np.roll(Q,3,0)); nq=np.column_stack([t[:,1],-t[:,0]]); L=np.r_[0,np.cumsum(np.linalg.norm(np.roll(Q,-1,0)-Q,axis=1))]; at=lambda v,a: np.column_stack([np.interp(v%L[-1],L,np.r_[a[:,k],a[0,k]]) for k in(0,1)])
            d=-depth(R[:,0],R[:,1],Q); v=L[np.linalg.norm(R[:,None,:2]-Q,axis=-1).argmin(1)]; n=len(v); a=np.unwrap(v*2*np.pi/L[-1])*L[-1]/2/np.pi; k=int(round((a[-1]-a[0]+((v[0]-v[-1]+L[-1]/2)%L[-1]-L[-1]/2))/L[-1])); assert k==1,('lid edge runs round the opening',k)
            step=.45*L[-1]/n; h=np.arange(3*n)*step; b=np.r_[a-L[-1],a,a+L[-1]]-h; b=(np.maximum.accumulate(b)+np.minimum.accumulate(b[::-1])[::-1])/2+h; v=b[n:2*n]; g=np.clip(d,near_,out); g=np.convolve(np.r_[g[-2:],g,g[:2]],[.1,.2,.4,.2,.1],'valid')
            D=at(v,Q)+unit(at(v,nq))*g[:,None]-R[:,:2]; l=np.linalg.norm(D,axis=1); D*=np.minimum(1,o['ease'][3]/np.maximum(l,1e-6))[:,None]
            if l.max()>.05: move(model,R,np.column_stack([D,0*l]),far)
            if not turn: print(f'eye {s:+d}: lid edge of the face was {d.min():.1f} .. {d.max():.1f} mm outside of the painted opening, moved by {l.mean():.1f}, at most {l.max():.1f} mm')
    print('eyes: triangles of the face turned round beside the eyes',before,'->',turned_(model,openings(model,reg)))

def ease(model,reg,part=1.):
    """the lid edge goes onto the ball, in depth only. ease = back, forward at most (mm), how far the change reaches on the skin, outwards at most (widen)"""
    o=model.eye_o; E=openings(model,reg); back,forth,far,_=o['ease']
    for s in(1,-1):
        rim,n=E[s]; B=Ball(reg,rim,n,look_(model,reg,s),s,o); R=B.rim; r=np.hypot(R[:,0]-B.I[0],R[:,1]-B.I[1]); k=np.exp(-.5*(np.linalg.norm(R[:,None]-R,axis=-1)/2.)**2); k/=k.sum(1,keepdims=True)
        dz=B.C[2]+B.bed(r)+o['lid']-.25-R[:,2]; dz=k@(np.clip(dz,-back*part,forth*part)*np.where(dz<0,smooth(-r,-2.5*B.a,-1.7*B.a),smooth(-r,-1.6*B.a,-1.2*B.a))); print(f'eye {s:+d}: lid edge moved in depth by {dz.min():.1f} .. {dz.max():.1f} mm'); move(model,R,np.column_stack([0*dz,0*dz,dz]),far)

def relax(model,reg):
    """the lid edge of the stock head turns inwards once more: lip, groove, cheek, one behind the other. In depth only, the lid edge and the first rows of the skin (o['relax']: mm at the upper lid, at the lower one and the corners) are drawn like a skin between the lip on the ball and the face further out (height over the lip beside it, so that it keeps the bend of the eye)"""
    o=model.eye_o; E=openings(model,reg); parts=[q for l,q in model.parts if l=='Portrait']; P=np.vstack([q['pos'] for q in parts])*1000; i0=np.cumsum([0]+[len(q['pos']) for q in parts]); T=np.vstack([q['tris']+i for q,i in zip(parts,i0)]); _,a,k=np.unique(P.round(3),axis=0,return_index=True,return_inverse=True); k=k.ravel(); p=P[a].copy(); N0=np.vstack([q['normal'] for q in parts]); nn=np.zeros_like(p); np.add.at(nn,k,N0); nn=unit(nn); t=k[T]; e=np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); e=np.unique(np.sort(e[e[:,0]!=e[:,1]],1),axis=0); moved=np.zeros(len(p))
    for s in(1,-1):
        rim,n=E[s]; B=ball_(model,reg,s,rim,n,True); model.eye_ball[s]=(B,rim.mean(0)); R=B.rim; f=np.linspace(-np.pi,np.pi,1441)[:-1]; q,_=B.point(B.edge(f),f); q[:,2]+=B.lift(f); x=q[:,0]; a_,b_=q[x.argmin()],q[x.argmax()]
        near=np.unique(e); near=near[np.abs(p[near]-R.mean(0)).max(1)<34]; g=np.linalg.norm(p[near][:,None,:2]-B.line[0][:,:2],axis=-1).min(1); lip=np.linalg.norm(p[near][:,None,:2]-q[:,:2],axis=-1).argmin(1); y=p[near]; top=smooth(y[:,1]-(a_[1]+(b_[1]-a_[1])*((y[:,0]-a_[0])/(b_[0]-a_[0])).clip(0,1)),-.5,1.)*smooth(np.minimum(*(np.linalg.norm(q[lip]-c,axis=1) for c in(a_,b_))),1.5,9.); far=mix_(o['relax'][1],o['relax'][0],top)
        free=near[g<far]; w=1-smooth(g/far,.55,1.)[g<far]; at=np.full(len(p),-1); at[free]=np.arange(len(free)); m=len(free); ref=q[np.concatenate([np.linalg.norm(c[:,None,:2]-q[:,:2],axis=-1).argmin(1) for c in np.array_split(p,40)]),2]; v=np.column_stack([p[:,2]-ref,nn]); A=np.eye(m)*1e-3; b=v[free]*1e-3; u=e[(at[e]>=0).any(1)]; l=1/np.maximum(np.linalg.norm(p[u[:,0],:2]-p[u[:,1],:2],axis=1),.15)
        for (i,j),h in zip(u,l):
            for i,j in((i,j),(j,i)):
                if at[i]>=0:
                    A[at[i],at[i]]+=h
                    if at[j]>=0: A[at[i],at[j]]-=h
                    else: b[at[i]]+=h*v[j]
        An=A.copy(); r=np.linalg.norm(p[free][:,None]-R,axis=-1).min(1)<2e-3; c=lip[g<far][r]; h=1/np.maximum(np.linalg.norm(p[free][r][:,:2]-q[c,:2],axis=1),.15); j=np.nonzero(r)[0]; A[j,j]+=h; assert r.sum()==len(R),(r.sum(),len(R)); d=(np.linalg.solve(A,b[:,0])-v[free,0]).clip(-5,5)*w
        print(f'eye {s:+d}: white {B.off(np.linspace(-3,3,99)).min():+.1f} .. {B.off(np.linspace(-3,3,99)).max():+.1f} mm beside the ball, {B.reach:.2f} missing; lid edge and {m-len(R)} points of the skin beside it drawn smooth in depth, {d.min():.1f} .. {d.max():.1f} mm'); p[free,2]+=d; nn[free]=unit(mix_(nn[free],unit(np.linalg.solve(An,b[:,1:])),w[:,None])); moved[free]=np.maximum(moved[free],w)
    for q,i in zip(parts,i0):
        j=k[i:i+len(q['pos'])]; m=moved[j]>0; z=q['pos'].copy(); z[m]=p[j[m]]/1000; q['pos']=z; z=q['normal'].copy(); z[m]=nn[j[m]]; q['normal']=z; model.eye_skin.append((q,(moved[j]>0)*1.))

def skin(model,reg):
    """the picture again on the skin beside the lid edge, for the place where it is now"""
    P=getattr(reg,'skin',reg.head)['front']; px=model.atlas.pixels; n=0
    # the rows cut off by trim take the colour of the lid edge, so that nothing of them shines through at the edge
    R=np.vstack([e[0] for e in openings(model,reg).values()]); todo=[]
    for q,t in model.eye_gone: use=np.unique(t); p=q['pos']*1000; p[use]=R[np.linalg.norm(p[use][:,None]-R,axis=-1).argmin(1)]; todo.append((q,np.ones(len(p)),t,p))
    for q,k in model.eye_skin: todo.append((q,k,q['tris'][k[q['tris']].max(1)>0],q['pos']*1000))
    for q,k,t,p in todo:
        for x,y,tri,a,b in fragments(q['uv']*4096,t):
            w=np.stack([1-a-b,a,b],1); c=(p[tri]*w[...,None]).sum(1); d=reg.portrait(c); f=(k[tri]*w).sum(1); px[y,x,:3]=mix(px[y,x,:3].astype(float),P(front_x(reg.c,*d.T),d[:,1]),f).clip(0,255).astype('uint8'); n+=len(x)
    print('eyes:',n,'px of skin beside the lids painted for their new place')

def put(model,made,uv=None,turned=None):
    """the parts go into the model: 'Eyes' of the full one, the light ones among the parts of their own of the shared one"""
    model.parts=[(l,q) for l,q in model.parts if l!='Eyes']; model.low=[(l,q) for l,q in (getattr(model,'low',None) or []) if l!='Eyes']; model.eye_n=[]
    for i,(s,low,B,P,t,N,U,A) in enumerate(made):
        n=unit(N+(turned[i] if turned else 0)); q=dict(pos=P/1000,tris=t,uv=(uv[i] if uv else 0*U+100.)/4096,normal=n,W=rigid(len(P),6)); (model.low if low else model.parts).append(('Eyes',q)); model.eye_n.append((N,q))

def places(model,want):
    """two free rectangles of the picture, as large as possible, h : w of want"""
    m=np.zeros((1024,1024),bool); m[990:,990:]=True; m[:,[0,-1]]=m[[0,-1]]=True
    for l,q in list(model.parts)+list(model.low):
        if l=='Eyes': continue
        u=q['uv']*1024; t=u[q['tris']]; a,b=np.floor(t.min(1)).astype(int).clip(0,1023),np.ceil(t.max(1)).astype(int).clip(0,1023); big=((b-a).max(1)>24)
        for x,y in zip(a[~big],b[~big]): m[x[1]:y[1]+1,x[0]:y[0]+1]=True
        if big.any():
            I=_I.new('L',(1024,1024)); d=ImageDraw.Draw(I)
            for g in t[big]: d.polygon([tuple(k) for k in g],fill=1,outline=1)
            m|=np.asarray(I)>0
    w0,h0=want
    for k in np.arange(1.25,.3,-.05):
        w,h=int(np.ceil(w0*k/4))+3,int(np.ceil(h0*k/4))+3; S=np.pad(m.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1); free=(S[h:,w:]-S[:-h,w:]-S[h:,:-w]+S[:-h,:-w])==0; y,x=np.nonzero(free)
        if not len(x): continue
        for i in (0,len(x)//2,len(x)-1):
            g=(np.abs(x-x[i])>=w)|(np.abs(y-y[i])>=h)
            if g.any(): j=np.nonzero(g)[0][0]; return k,[(x[a]*4+6+w0*k/2,y[a]*4+6+h0*k/2) for a in(i,j)]
    raise SystemExit('eyes: no free place in the picture')

def settle(model,reg):
    """last step: the lid edge once more (the face may have moved), place in the picture, painting"""
    turned=[q['normal']-unit(N) for N,q in model.eye_n]; made=make(model,reg,True); size=np.max([2*np.abs(m[6]).max(0) for m in made],0)+4; k,at=places(model,size); at=dict(zip((1,-1),at)); uv=[m[6]*k+at[m[0]] for m in made]; put(model,made,uv,turned); atlas=model.atlas; skin(model,reg); print('eyes: %d triangles each, %d in the shared model; %.1f px per mm on the iris at'%(len(made[0][4]),len(made[1][4]),10*k),[tuple(int(x) for x in v) for v in at.values()])
    for (s,low,B,P,t,N,U,A),v in zip(made,uv):
        x,y=at[s]; w,h=size*k/2; look=B.look
        if low: t=t[(A[t,0]<.5).all(1)]      # of the light one only the lid, the ball has the picture of the full one
        else: atlas.mask[int(y-h):int(y+h)+1,int(x-w):int(x+w)+1]=False
        def shade(p,n,a,B=B,look=look):
            u,w=B.px(p); d=p-B.C; ball=look.colour(u,w,smooth(d[:,2]/np.linalg.norm(d,axis=1),0.,.2)); lid=sum(look.plate(a[:,1]+k*a[:,4],a[:,2]+k*a[:,5])*g for k,g in((-3,.06),(-2,.13),(-1,.2),(0,.22),(1,.2),(2,.13),(3,.06)))*(1-a[:,3:4]); lid=look.calm(lid,a[:,6]); return mix(lid,ball,(a[:,0]>.5)*1.)
        atlas.paint(v,t,np.column_stack([P,N,A]),shade)

def hold(model,reg):
    """the skin beside the lids stays as it is in the thinned model (it sank by up to 3 mm there and the eye came through): simplify.py never moves a point whose place is there twice,
    so every triangle up to `hold` mm from the lid edge gets points of its own; merge() of shared.py puts them together again"""
    E=openings(model,reg)
    for l,q in model.parts:
        if l!='Portrait': continue
        c=q['pos'][q['tris']].mean(1)*1000; k=np.zeros(len(c),bool); far=model.eye_o['hold']
        for rim,_ in E.values():
            n=np.nonzero(np.abs(c-rim.mean(0)).max(1)<40)[0]
            if len(n): k[n]|=np.linalg.norm(c[n][:,None]-rim[None],axis=-1).min(1)<far
        if k.any(): v=q['tris'][k].ravel(); i=len(q['pos']); t=q['tris'].copy(); t[k]=np.arange(i,i+len(v)).reshape(-1,3); q.update({a:np.concatenate([b,b[v]]) for a,b in q.items() if a!='tris'},tris=t); print('eyes:',int(k.sum()),'triangles of the skin beside the lids stay in the shared model')

def build(model,reg):
    model.eye_o=dict(DEFAULT,**(getattr(reg.c,'eyes',None) or {})); model.eye_look={}; model.eye_ball={}; trim(model,reg); split(model,reg); widen(model,reg); ease(model,reg); ease(model,reg,.5); relax(model,reg); put(model,make(model,reg)); print('eyes:',[len(q['tris']) for l,q in model.parts if l=='Eyes'],'triangles')
    if hasattr(model,'eye_done'): return
    end=model.finish; model.eye_done=True
    def finish(out,name):
        settle(model,reg); hold(model,reg)
        for l,q in model.parts:
            if l=='Portrait': k,t=np.unique(q['tris'],return_inverse=True); q.update({a:b[k] for a,b in q.items() if a!='tris'},tris=t.reshape(-1,3))
        m=end(out,name); f=out/(name+'.parts.npz'); q=dict(np.load(f,allow_pickle=True)); part=q.get('part',q['names'])
        q['names']=np.array(['Ear' if a=='Eyes' else str(b) for a,b in zip(part,q['names'])]); q['part']=part; np.savez(f,**q); return m      # shared.py leaves out the full parts named Ear and takes those of <name>.low.npz, so nothing thins the eyes
    model.finish=finish
