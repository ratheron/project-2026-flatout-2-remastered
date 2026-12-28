"""The tips of the hair at the outline of every picture, one row each (HAIR.md). The hair itself is painted on the grown hair (skin.py, crown()); on it stands a row of locks exactly where the hair of the picture ends:
from the direction of the picture they are its outline, from any other direction small tufts on the crown. More than one row (rows=3-5) is possible but looks like shingles from the other directions.

driver.py: tufts=dict(sheet=dict(front=dict(rows=1,only=1,...),left=...,back=...,'34'=...,rear=...), scales=((l,t,r,b),...)): scales = places in the atlas; per picture: centre, from_, to, low, angles = the rays;
wave=mm the locks stand one behind the other; tilt, tilt_top=how much a lock leans back; edge, strand, gap=how ragged the ends are; blend, root_=tone of the hair at the root; most=px a tip may stand out of the other pictures' outline;
left only: off=mm from the middle, splay=how far it leans to the side, splay_back=the same behind the crown, crown=(from, to) degrees that are kept, dark_back; 34 and rear: turn_, at, rows_ (class Turned)"""
from surface import *
from scipy import ndimage as nd
from PIL import Image
from skin import read
from sheet import View
from tufts import envelope
mm=.2506

class Turned:
    """a picture from a diagonal direction (head_34, head_rear) as an orthographic camera: turn=degrees to her right, at=(x, z) in mm that lies in the middle column, rows=((row there, row in head_front),...)"""
    def __init__(self,reg,v,S,far=False):
        self.reg,self.v,self.sg=reg,v,(-1 if far else 1); a=np.radians(S['turn_']); self.t=np.array([-np.sin(a),0,np.cos(a)]); self.r=np.array([np.cos(a),0,np.sin(a)]); self.a=S['at']; self.q=np.array(S['rows_'],float).T; self.s=S.get('size',.25063)
    def to(self,d):
        p=np.asarray(self.reg.world(d),float)*[self.sg,1,1]-[self.a[0],0,self.a[1]]; o,sy=self.reg.c.origin[1],-self.reg.c.scale[1]; return 627+p@self.r/self.s,np.interp((o-p[:,1])/sy,self.q[1],self.q[0]),p@self.t/mm
    def back(self,u,r,w):
        o,sy=self.reg.c.origin[1],-self.reg.c.scale[1]; p=((u-627)*self.s)[...,None]*self.r+(w*mm)[...,None]*self.t+np.array([self.a[0],0,self.a[1]]); p[...,1]=o-np.interp(r,*self.q)*sy; p[...,0]*=self.sg; return self.reg.portrait(p)
    def toward(self): return self.t*[self.sg,1,1]

class Shelf:
    """places in the atlas, every one filled row by row"""
    def __init__(self,boxes): self.B=[[*b,b[0],b[1],0] for b in boxes]
    def get(self,w,h,gap=8):
        for q in self.B:
            l,t,r,b,x,y,m=q
            if x+w>r: x,y,m=l,y+m+gap,0
            if x+w<=r and y+h<=b: q[4:]=[x+w+gap,y,max(m,h)]; return x,y
        raise AssertionError(f'no room for the tufts ({w} x {h})')

def zone(depth,X,Y,r,first,last,turn):
    """by ray: where the surface turns away, where it ends, and its depth"""
    n=len(X); z=np.array([depth(X[i],Y[i]) for i in range(n)]); rc=np.zeros(n); rs=np.zeros(n); Z=np.zeros((n,len(r)))
    for i in range(n):
        g=np.nonzero(np.isfinite(z[i])&(r<last[i]+30))[0]; j=g[-1] if len(g) else 5; q=np.interp(r,r[g],z[i][g]) if len(g) else np.zeros(len(r)); s=nd.gaussian_filter1d(q,3.); d=-np.gradient(s,r); Z[i]=q; rs[i]=r[j]; k=np.nonzero((d>turn)&(nd.minimum_filter1d(d,9,origin=-4)>turn*.8)&(r>first[i]+24)&(r<=r[j]))[0]; rc[i]=r[k[0]] if len(k) else max(r[j]-16,first[i]+24)
    f=lambda q,s: nd.gaussian_filter1d(nd.median_filter(q,5,mode='nearest'),s,mode='nearest'); rs=f(rs,1.); rc=np.minimum(f(rc,1.5),rs-14); return rc,rs,Z

def build(model,reg,H,V,S,shelf,far,C,m,hp,th,X,Y,r,first,last,zone_,texture=None):
    """C = colours, m = share of hair, hp = light strands -1..1"""
    a=model.atlas; cx,cy=S['centre']; K=S.get('rows',4); rc,rs,Z=zone_; res=S.get('res',.9); lift=S.get('lift',3.)/mm; tilt=S.get('tilt',.15); D=V.toward(); R=np.random.default_rng(5+4*bool(far)); out=nd.maximum_filter1d(last,3)+6; n=len(th); tri=0; tex=[] if texture is None else texture; hi=0; low=S['low']
    for k in range(K):
        f=lambda j: rc+(rs-rc)*(j/K); ov=S.get('over',26.); r0=np.maximum(f(k)-14,first*.5+f(k)*.5); r1=np.minimum(f(k+1)+ov,out) if k<K-1 else out; r1=np.maximum(r1,r0+16); at=lambda q: np.array([np.interp(q[i],r,Z[i]) for i in range(n)])
        last_=k==K-1; r0=np.maximum(rs-16,0) if last_ else r0; r1=np.maximum(r1,r0+16); z0=at(r0)-1.5/mm; base=at(rs-5) if last_ else at(f(k)); tl=tilt if V.v=='left' else tilt+(S.get('tilt_top',1.)-tilt)*smooth(np.sin(th),.5,.85); z1=base+lift-tl*(r1-(r0 if last_ else f(k))); z1=nd.gaussian_filter1d(z1,1.)+R.normal(0,.8,n)
        z0=z1+tl*(r1-r0)      # flat: the root lies inside of the head anyway, where the surface is higher
        if V.v=='left': z0=z0.clip(1./mm,S.get('off',3.)/mm); sp_=S.get('splay',.35); sp_=sp_+(S.get('splay_back',sp_)*(.5 if far else 1.)-sp_)*smooth(np.degrees(th),105,130); z1=z0+(sp_+R.uniform(-.3,.3,n)*(sp_>.5))*(r1-r0)      # both sides end before the middle; splay_back: behind the crown they spread out to the sides, else the back view sees them edge-on
        if last_ and texture is None:      # no tip beyond the outline of the hair in the other pictures
            for v in dict(front=('left',),back=('left',),left=()).get(V.v,('front','left','back')):
                W_=View(reg.c,v); O=envelope(reg.c,v,61,S.get('most',14))
                for _ in range(24):
                    d_=V.back(cx+r1*np.cos(th),cy-r1*np.sin(th),z1); bad=np.zeros(n,bool)
                    for s_ in(-1,1): u_,v_,_w=W_.to(d_*[s_,1,1]); bad|=~O[v_.clip(0,1253).astype(int),u_.clip(0,1253).astype(int)]
                    bad&=r1>rs-8
                    if _==0 and bad.any(): print(f'  {V.v}: {bad.sum()} of {n} rays end outside of the outline in {v}')
                    if not bad.any(): break
                    r1=np.where(bad,r1-3,r1); z1=np.where(bad,z1+tl*3,z1)
        if last_: S['ends_']=r1 if texture is None else S['ends_']; z1=z1+(tl*(r1-S['ends_']) if V.v!='left' else 0); r1=S['ends_']      # both sides share the texture
        if V.v!='left' and S.get('wave'): w_=nd.gaussian_filter1d(R.uniform(-1,1,n),.6)*S['wave']*1.5/mm; z0=z0+w_; z1=z1+w_      # locks one behind the other: a row in one plane is a single straight line from the side
        G=np.stack([np.stack([cx+q*np.cos(th),cy-q*np.sin(th),z],-1) for q,z in((r0,z0),(r1,z1))],1)      # rays, (root, tip), (column, row, depth)
        half=n//2; parts=[(0,half),(half,n-1)]
        if k<K-1: use=np.nonzero(np.sin(th)>S.get('top',.7)-.08)[0]; parts=[(use[0],use[-1])]      # only what is needed takes room in the atlas
        for pi,(i0,i1) in enumerate(parts):
            idx=k+pi; arc=np.abs(th[i1]-th[i0])*np.mean(r1[i0:i1+1]); w=int(arc*res); h=int(np.percentile(r1[i0:i1+1]-r0[i0:i1+1],95)*res)
            if texture is None:
                x0,y0=shelf.get(w,h); ii=np.linspace(i0,i1,w); t=((np.arange(h)+.5)/h)[:,None]; q0=np.interp(ii,np.arange(n),r0)[None]; q1=np.interp(ii,np.arange(n),r1)[None]; T_=np.interp(ii,np.arange(n),th)[None]; q=q0+(q1-q0)*t; u,v_=cx+q*np.cos(T_),cy-q*np.sin(T_); 
                zq=np.interp(ii,np.arange(n),z0)[None]*(1-t)+np.interp(ii,np.arange(n),z1)[None]*t; own_=H.at(reg.world(V.back(u[::3,::3].ravel(),v_[::3,::3].ravel(),zq[::3,::3].ravel())))[2].reshape(*u[::3,::3].shape,3); own_=np.stack([np.asarray(Image.fromarray(own_[...,q_].astype(np.float32)).resize((w,h),Image.Resampling.BILINEAR)) for q_ in range(3)],-1); b_=smooth(q,*[np.interp(ii,np.arange(n),k_)[None] for k_ in(rs-6,rs+(r1-rs).clip(8,None)*S.get('blend',.7))])      # at its root a tuft has the colour of the hair it stands in
                low_=lambda A: nd.gaussian_filter(A,(5,9,0))
                g=lambda A: read(A.astype(np.float32),u.ravel(),v_.ravel()).reshape(h,w,-1)
                c_=g(C); hq=g(hp)[...,0]; hq=np.clip((hq-hq.mean())/(hq.std()+1e-6),-2,2); al=(g(m)[...,0]-S.get('strand',.12)*(1-hq)>S.get('edge',.4))&(hq>S.get('gap',-.45)-.35*(1-smooth(q,*[np.interp(ii,np.arange(n),k_)[None] for k_ in(rs-4,rs+8)])));      # points along the light strands, gaps where it is dark al&=v_<low+12*np.sin(u*.33)
                if k<K-1: al&=(q1-q)>ov*(.5-.5*g(hp)[...,0])+2      # points along the light strands
                al=nd.binary_opening(al,np.ones((2,2))); lab,_=nd.label(al); size=np.bincount(lab.ravel()); al&=size[lab]>120; dark=1-S.get('dark',.3)*(1-smooth(t[...,None],0,.6)); a.pixels[y0:y0+h,x0:x0+w]=np.dstack([(c_*mix(np.ones(3),(low_(own_)/np.maximum(low_(c_),8)).clip(.35,1.35)*S.get('root_',.9),(1-b_))*(1-S.get('dark_back',0.)*smooth(np.degrees(T_),105,130))[...,None]).clip(0,255),al*255.]).astype('uint8'); a.mask[y0-4:y0+h+4,x0-4:x0+w+4]=True; tex.append((x0,y0,w,h))
            x0,y0,w,h=tex[idx]; g_=G[i0:i1+1]; P=reg.world(V.back(g_[...,0],g_[...,1],g_[...,2]).reshape(-1,3)).reshape(g_.shape); y_,c__=S.get('calm',(885.,.5)); P[...,1]=np.where(P[...,1]>y_,y_+(P[...,1]-y_)*c__,P[...,1]); P[...,1]=np.minimum(P[...,1],897.); hi=max(hi,P[...,1].max()); U=np.stack(np.meshgrid(x0+np.linspace(.5,w-.5,i1-i0+1),y0+np.array([.5,h-.5]),indexing='ij'),-1)
            side=np.cross([0,1.,0],D)*(-1 if far else 1); e=th[i0:i1+1]; M=unit(.7*D[None]+(.25+.35*np.sin(e).clip(0,1))[:,None]*np.array([[0,1.,0]])+.5*np.cos(e)[:,None]*side[None]); M=np.repeat(M[:,None],2,1); p=P.reshape(-1,3); T=grid(*P.shape[:2]); s=np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]])@D; T=T if np.median(s)>0 else T[:,::-1]; uv=U.reshape(-1,2); keep=[]
            for tr in T: q_=uv[tr]; lo=np.floor(q_.min(0)).astype(int); hi_=np.ceil(q_.max(0)).astype(int)+1; keep.append((a.pixels[lo[1]:hi_[1],lo[0]:hi_[0],3]>0).mean()>.02)
            keep=np.array(keep)
            if V.v=='left':      # only where the hair faces upwards: at the forehead and at the back of the head such a row would stand edge-on to the front and back picture
                nr=H.at(P[:,0])[1]; up_=nd.minimum_filter1d(nr[:,1],3)>S.get('up',.62); mid_=(np.degrees(e)>S.get('crown',(28,184))[0])&(np.degrees(e)<S.get('crown',(28,184))[1]); on_=up_ if k<K-1 else mid_; keep&=on_[T//2].all(1)
            elif k<K-1: keep&=(np.sin(e)>S.get('top',.7))[T//2].all(1)      # at the sides the hair painted on the head is right already: only the tips beyond the outline
            T=T[keep]
            if len(T): pt,Tn=np.unique(T,return_inverse=True); model.add('Fringe',p[pt],Tn.reshape(-1,3),uv[pt],6,M.reshape(-1,3)[pt]); tri+=len(T)
    print(f'scales {V.v}{" far" if far else ""}: {K} rows, {tri} triangles, from {np.median(rc):.0f} over {np.median(rs):.0f} to {np.median(out):.0f} px, highest {hi:.0f} mm'); return tex
