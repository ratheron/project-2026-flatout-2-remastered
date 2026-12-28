"""Locks: short cards on the grown hair that lift the strands painted there. Every card shows the piece of the head's own texture it lies on (from the pictures: dark roots, light ends),
starts in the surface and rises towards its end; there it splits into several points that follow the light strands. So colour and direction go on without an edge, and the outline is no longer a smooth cap.
No point reaches further out than the tips of the hair in the front, side and back picture. The game knows only on and off for transparency.

On the crown lie clumps cut out of the pictures where the strands are clearest, from dark roots to light ends (stand=dict(...)).

driver.py: tufts=dict(count=cards at most, long=(mm from, to), wide=mm, flat=(degrees from, to), crown=(degrees from, to) at the very top, box=place in the atlas, seed=...)   needs shell=dict(...,grown=...)"""
from surface import *
from PIL import Image,ImageFilter
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from skin import matte
from project import fragments
gray=lambda q: q@np.array([.35,.45,.2])

def lighter(C,k=.16):
    """the light strands a little lighter, the dark ones as they are: on the model hair is seen at an angle and comes out darker than in the picture"""
    return C*(1+k*smooth(gray(C),55.,165.))[...,None]

def darker(C,k):
    """towards the roots: dark and warm, not grey"""
    return C*np.exp(np.log(np.clip(1-np.asarray(k),.02,1))[...,None]*np.array([.92,1.03,1.15]))

def tangent(v,n): v=v-(v*n).sum(-1,keepdims=True)*n; return unit(v)

class Surface:
    """the head as the cloud of its texels: place, direction, colour, share of hair"""
    def __init__(self,p,n,t,uv,w,px):
        X=[]; T=t[(w[t]>.02).any(1)]
        for x,y,tri,s,k in fragments(uv,T):
            ok=(x>=0)&(y>=0)&(x<4096)&(y<4096); x,y,tri,s,k=x[ok],y[ok],tri[ok],s[ok],k[ok]; a,b,c=tri.T; m=lambda q: q[a]*(1-s-k)[:,None]+q[b]*s[:,None]+q[c]*k[:,None]; X.append(np.column_stack([m(p),m(n),m(w[:,None]),px[y,x,:3],x,y]).astype(np.float32))
        X=np.concatenate(X); self.P,self.N,self.w,self.C,self.xy=X[:,:3],unit(X[:,3:6]),X[:,6],X[:,7:10],X[:,10:].astype(int); self.tree=cKDTree(self.P)
    def at(self,q,k=4):
        """nearest place of the surface: position, direction, colour, share of hair, index"""
        s=q.shape[:-1]; d,i=self.tree.query(q.reshape(-1,3),k=k,workers=3); d,i=d.reshape(-1,k),i.reshape(-1,k); g=1/(d+.05)**2; g/=g.sum(1,keepdims=True); f=lambda V: (V[i]*g[...,None]).sum(1).reshape(*s,-1); return f(self.P),unit(f(self.N)),f(self.C),(self.w[i]*g).sum(1).reshape(s),i[:,0].reshape(s)

def points(Y,s,ln,u,wide,g,k,R,base=.64,deep=.16,slope=2.4):
    """transparency of a card: it ends in several points that follow the light strands. Y = brightness (rows from the root to the end), g = px per mm, k = stretch of the rows"""
    ridge=nd.gaussian_filter(Y,(3.2*g*k,.55*g))-nd.gaussian_filter(Y,(3.2*g*k,2.6*g)); ridge=np.clip(ridge/(ridge.std()+1e-6),-1.6,1.5); w0=len(u); e=1-np.abs(u)/wide*2; no=np.interp(np.arange(w0),np.linspace(0,w0-1,12),R.normal(0,1,12)); end=ln*(base+deep*ridge+.03*no[None]-.5*(1-smooth(e,0,.75))[None])
    e1=end[int(len(s)*.7)]; on_=e1>np.median(e1); D_=nd.distance_transform_edt(np.pad(on_,1))[1:-1]/g; end=end-(slope*(nd.maximum_filter1d(D_,int(6*g))-D_)*on_)[None]; return s[:,None]<np.minimum(end,ln-.6)

def lean(m,x,y,s=22):
    """direction of the strands around a point (normal to them) and how clear it is"""
    p=m[max(int(y-s),0):int(y+s),max(int(x-s),0):int(x+s)]; gy,gx=np.gradient(nd.gaussian_filter(p,1.2)); a,b,c=(gx*gx).sum(),(gy*gy).sum(),(gx*gy).sum(); return .5*np.arctan2(2*c,a-b),np.hypot(a-b,2*c)/max(a+b,1e-6)

def clumps(reg,pl,wide,long,most,mm=.2506):
    """the clearest clumps in the pictures: strands in one direction, from a dark root to light ends. [(view, x, y of the root, dx, dy)]"""
    from skin import read,shrink
    c=reg.c; W,L=wide/mm,long/mm; out=[]; f=np.linspace(0,L,13)[:,None]; u=np.linspace(-W/2,W/2,7)[None]
    for v in('back','rear','left','front'):
        m=matte(c.name,v); solid=shrink(m,15); Y=gray(pl[v]); row=c.landmarks['earTop'][1]+20; ys,xs=np.mgrid[30:int(row):9,30:1224:9]; ok=solid[ys,xs]>.9
        for x,y in zip(xs[ok].astype(float),ys[ok].astype(float)):
            n,sure=lean(Y,x,y); dx,dy=-np.sin(n),np.cos(n); best=None
            for sg in(1,-1):
                X=x+sg*dx*f-sg*dy*u; Z=y+sg*dy*f+sg*dx*u; q=read(Y,X.ravel(),Z.ravel()).reshape(X.shape); h=read(solid,X.ravel(),Z.ravel()).reshape(X.shape)*((X>1)&(X<1252)&(Z>1)&(Z<1252)); top=q[6:10,1:6]; r=1.1*sure+(top.mean()-q[:3].mean())/70+top.mean()/160+top.std()/90-4*(h[:10]<.6).mean(); best=(r,v,x,y,sg*dx,sg*dy) if best is None or r>best[0] else best
            out.append(best)
    out.sort(key=lambda q:-q[0]); keep=[]; per={}
    for q in out:
        if per.get(q[1],0)<most*.4 and all(q[1]!=p[1] or np.hypot(q[2]-p[2],q[3]-p[3])>W*.6 for p in keep): keep.append(q); per[q[1]]=per.get(q[1],0)+1
        if len(keep)==most: break
    print('clumps from the pictures:',per,'clearness',round(keep[0][0],2),'to',round(keep[-1][0],2)); return [q[1:] for q in keep]

def envelope(c,v,reach=61,more=9):
    """the pictures' outline through the tips of the hair"""
    from auto import figure
    m=(matte(c.name,v)>.3)|(np.asarray(figure(c.root/f'head_{v}.png'))>0); i=Image.fromarray((np.pad(m,80)*255).astype('uint8')); return np.asarray(i.filter(ImageFilter.MaxFilter(reach)).filter(ImageFilter.MinFilter(reach-more)))[80:-80,80:-80]>127

def build(model,reg,p,t,uv,n,w):
    """p, n = points of the grown head (world mm), uv in texels, w = how much of it is hair (0..1)"""
    c=reg.c; S=c.tufts; L=c.landmarks; R=np.random.default_rng(S.get('seed',1)); W_=lambda k: reg.world(np.array([L[k]],float))[0]; ear=W_('earTop'); a=model.atlas; n=unit(n); use=np.unique(t); mid=p[use].mean(0); n=n*np.sign((n*(p-mid)).sum(1).mean()); H=Surface(p,n,t,uv,w,a.pixels)
    fold=c.shell['grown']['fold'][0]; yw=reg.world(np.array([[0,float(np.interp(fold,*np.array(sorted((b_,a_) for a_,b_ in c.rear_y),float).T)),0]]))[0,1]; k=(np.abs(H.P[:,0])<3)&(np.abs(H.P[:,1]-yw)<3)&(H.N[:,2]<0); wh=H.P[k].mean(0)      # the whorl
    before=lambda X: False
    if S.get('strands'): import strands,scales; strands.build(model,reg,H,S['strands'],scales.Shelf(S['scales']))
    if S.get('spikes'): import spikes,scales; rt=spikes.build(model,reg,H,S['spikes'],scales.Shelf(S['scales']))
    if S.get('sides'): import sidehair; sidehair.build(model,reg,H,S['sides'])
    if S.get('sheet') is not None: import sheet; before=sheet.build(model,reg,H,S['sheet'],lambda C: lighter(C,.05),S.get('scales'))
    # candidates, with the direction of the strands painted there
    low=np.where(H.N[:,2]<-.4,ear[1]+S.get('back',52),ear[1]+S.get('side',62)); i=R.choice(np.nonzero((H.w>.75)&(H.P[:,1]>low)&((H.N[:,1]<S.get('below',.62))|(H.P[:,2]<wh[2]+S.get('whorl',24.)))&(H.N[:,2]<S.get('front',.3)))[0],2600); P,N=H.P[i],H.N[i]; nx,ny,nz=N.T; m=len(P); top=smooth(ny,.35,.8); side=smooth(np.abs(nx),.45,.85); back=smooth(-nz,.3,.7); front=smooth(nz,.3,.65)
    pre=tangent(P-wh,N)*(1-side*.8)[:,None]*(1-front*.7)[:,None]+tangent(np.tile([[0,-.85,-.35]],(m,1)),N)*(side*(1-top))[:,None]*1.2+tangent(np.tile([[0,-1.,0]],(m,1)),N)*(back*(1-top))[:,None]; pre=tangent(pre,N); si=np.cross(N,pre)
    g=np.arange(-9,9.1,.75); u,v=np.meshgrid(g,g); q=P[:,None,None]+pre[:,None,None]*v[None,...,None]+si[:,None,None]*u[None,...,None]; Y=gray(H.at(q,1)[2]); Y=nd.gaussian_filter(Y,(0,.8,.8)); gy,gx=np.gradient(Y,axis=(1,2)); A,B,D=(gx*gx).sum((1,2)),(gy*gy).sum((1,2)),(gx*gy).sum((1,2)); th=.5*np.arctan2(2*D,A-B); sure=np.hypot(A-B,2*D)/np.maximum(A+B,1e-6); du,dv=-np.sin(th),np.cos(th); s_=np.sign(dv)+(dv==0)
    # in front the hair is combed to both sides and up: from the dark roots to the light ends
    slope=lambda a_,b_: (Y*(u*a_[:,None,None]+v*b_[:,None,None])).sum((1,2)); s_=np.where((front>.4)&(np.abs(dv)<.75),np.sign(slope(du,dv))+0.,s_); du,dv=du*s_,dv*s_; ok=np.where(front>.4,1.,smooth(dv,.2,.5))*smooth(sure,.1,.3); F=tangent(pre*(1-ok)[:,None]+(pre*dv[:,None]+si*du[:,None])*ok[:,None],N); E=np.cross(N,F)
    l0,l1=S.get('long',(30.,44.)); wide=S.get('wide',25.); line=np.arange(0,38,2.); prof=gray(H.at(P[:,None]+F[:,None]*line[None,:,None],2)[2]); good=.9*sure+.011*(prof[:,7:].mean(1)-prof[:,:5].mean(1))+R.normal(0,.08,m); most=S.get('count',84); o=np.argsort(-good); gap=S.get('gap',11.)
    while True:
        keep=[]
        for j in o:
            if not keep or (np.linalg.norm(P[keep]-P[j],axis=1)>gap*(1+.25*(1-top[j]))).all(): keep.append(j)
        if len(keep)<=most: break
        gap*=1.04
    P,N,F,E,top,front,ny=(q[keep] for q in(P,N,F,E,top,front,ny)); m=len(P); ln=R.uniform(l0,l1,m)*(1-.22*front); f0,f1=S.get('flat',(12.,22.)); c0,c1=S.get('crown',(26.,40.)); up=np.radians(mix(R.uniform(f0,f1,m)[:,None],R.uniform(c0,c1,m)[:,None],smooth(ny,.4,.8))[:,0]*(1-.3*front)); ht=ln*np.sin(up)
    env={v_:envelope(c,v_,61,S.get('more',37)) for v_ in('front','left','back')}
    def free(X):
        d=reg.portrait(X); r=np.ones(len(X),bool)
        for v_,(uu,rr) in dict(front=(d[:,0]+c.skull_axis,d[:,1]),left=(d[:,2],curve(d[:,1],c.side_y)),back=(c.back_axis-d[:,0],curve(d[:,1],c.rear_y))).items(): r&=env[v_][rr.clip(0,1253).astype(int),uu.clip(0,1253).astype(int)]|(rr>c.landmarks['earTop'][1])
        return r&(X[:,1]<S.get('roof',897.))
    # cards: the texture under them, cut into points along the light strands
    res=S.get('res',3.2); l,to,r,b=S.get('box',(2280,30,4070,620)); w0,h0=int(wide*res),int(l1*res); col=(r-l)//(w0+6); u=((np.arange(w0)+.5)/w0-.5)*wide; shade=np.zeros((4096,4096),np.float32); tri=0; hi=0; cutback=0; G=grid(3,4)
    for j in range(0 if S.get('scales') else m):
        s=(np.arange(h0)+.5)/h0*ln[j]; q=P[j]+F[j]*(s[:,None,None]-ln[j]*.3)+E[j]*u[None,:,None]; _,_,C,hw,near=H.at(q,3); Y=gray(C); g=res; k=h0/(ln[j]*res)
        al=points(Y,s,ln[j],u,wide,g,k,R)
        lab,_=nd.label(al); al=lab==np.bincount(lab[:h0//5][al[:h0//5]].ravel(),minlength=2)[1:].argmax()+1 if al[:h0//5].any() else al; tip=smooth(s/ln[j],.35,.95)[:,None,None]; C=lighter(C)*(1+S.get('light',.0)*tip); C=C+(C-C.mean((0,1)))*S.get('contrast',.08)*tip; x0,y0=l+j%col*(w0+6),to+j//col*(h0+6); assert y0+h0<=b,'box of the locks too small'
        a.pixels[y0:y0+h0,x0:x0+w0]=np.dstack([C.clip(0,255),al*255.]).astype('uint8'); a.mask[y0-3:y0+h0+3,x0-3:x0+w0+3]=True; far=al&(s[:,None]>ln[j]*.45); xy=H.xy[near[far]]; shade[xy[:,1],xy[:,0]]=1
        rows=np.array([0,.5,1.])*ln[j]-ln[j]*.3; q=P[j]+F[j]*rows[:,None,None]+E[j]*(np.array([-.5,-.17,.17,.5])*wide)[None,:,None]; X,M,_,_,_=H.at(q,6); lift=np.array([0,.4,1.])[:,None]*np.array([.62,1,1,.62])[None]; z=ht[j]
        while z>2. and not free((X[2]+M[2]*(z*lift[2])[:,None])[1:3]).all(): z*=.88
        cutback+=z<ht[j]; X=X+M*(z*lift-np.array([.8,-.2,0])[:,None])[...,None]
        if before(X): continue
        UV=np.stack(np.meshgrid(x0+.5+np.array([0,.33,.67,1])*(w0-1),y0+.5+np.array([0,.5,1.])*(h0-1)),-1); T=G if (np.cross(X[0,1]-X[0,0],X[1,0]-X[0,0])*N[j]).sum()>0 else G[:,::-1]; model.add('Fringe',X,T,UV,6,M.reshape(-1,3)); tri+=len(T); hi=max(hi,X[...,1].max())
    # clumps on the crown in rings: they lean outwards from the whorl, steeper in the middle
    Q=S.get('stand'); roots=np.zeros((4096,4096),np.float32)
    if Q is not None:
        from project import inpaint; from skin import shrink,read
        w_,l_=Q.get('wide',21.),Q.get('long',36.); pl={v_:inpaint(reg.head[v_].original.astype(np.float32),(shrink(matte(c.name,v_),5)>.8).astype(np.float32)) for v_ in('front','back','left','rear')}; sc=Q.get('res',4.2); w1,h1=int(w_*sc),int(l_*sc); l,to,r,b=Q.get('box',(2280,630,4070,960)); col=(r-l)//(w1+8); bx=[]; s=(np.arange(h1)+.5)/h1*l_; u=((np.arange(w1)+.5)/w1-.5)*w_; f=(s/l_)[:,None]
        for i,(v_,x,y,dx,dy) in enumerate(clumps(reg,pl,w_,l_,Q.get('kinds',26))):
            X,Z=(x+dx*s[:,None]/.2506-dy*u[None]/.2506),(y+dy*s[:,None]/.2506+dx*u[None]/.2506); C=read(pl[v_],X.ravel(),Z.ravel()).reshape(h1,w1,3); no=np.interp(np.arange(w1),np.linspace(0,w1-1,9),R.random(9)); al=points(gray(C),s,l_,u,w_,sc,1.,R,base=.66,deep=.2,slope=3.2)&(np.abs(u)[None]/w_*2<.62+.38*smooth(f,0,.4)+(no[None]-.5)*.12); al=nd.binary_opening(al,np.ones((3,3))); lab,_=nd.label(al); al=lab==np.bincount(lab.ravel())[1:].argmax()+1
            C=lighter(C); g_=gray(C); C=C*(np.minimum(g_,200+(g_-200)*.35)/np.maximum(g_,1))[...,None]; C=darker(C,Q.get('root',.46)*(1-smooth(f[:,0],0,.3))[:,None]); x0,y0=l+i%col*(w1+8),to+i//col*(h1+8); assert y0+h1<=b,'box of the clumps too small'; a.pixels[y0:y0+h1,x0:x0+w1]=np.dstack([C.clip(0,255),al*255.]).astype('uint8'); a.mask[y0-4:y0+h1+4,x0-4:x0+w1+4]=True; bx.append((x0,y0))
        ku=np.nonzero((H.w>.6)&(H.N[:,1]>.25)&(H.P[:,1]>ear[1]+45))[0]; flat=cKDTree(H.P[ku][:,[0,2]]); zz=H.P[ku][H.N[ku][:,1]>.6][:,2]; at_=lambda q: zz.min()*(1-q)+zz.max()*q; rx,rz=Q.get('radius',(66.,80.)); put=[]
        for k_,(rho,cnt) in enumerate(Q.get('rings',((.1,5),(.22,8),(.36,12),(.5,15),(.64,18),(.82,22),(1.,26)))):
            for i in range(cnt):
                ph=2*np.pi*(i+.5*(k_%2)+R.normal(0,.12))/cnt; rh=rho+R.normal(0,.03); di,j=flat.query([rh*rx*np.sin(ph),at_(.45)+rh*rz*np.cos(ph)]); j=ku[j]; P,N=H.P[j],unit(H.N[j][None])[0]
                if di>6 or N[2]>Q.get('front',.3) or N[1]<Q.get('above',.5) or N[2]<-Q.get('behind',.28) or P[2]<wh[2]+Q.get('whorl',9.): continue
                dz=P[2]-at_(.36); sd=1 if R.random()<.5+.5*np.tanh(P[0]/11) else -1; F=tangent(np.array([[P[0]*1.1+sd*(.5*max(dz,0)+3),.0,dz*(.3 if dz>0 else 1.)]]),N[None])[0]      # in front combed to both sides, crossing in the middle, not towards the viewer
                if F[2]>=-.55 and not(F[2]>.7 and N[1]>.7): put.append((P,N,F,rho))
        pos=np.array([q[0] for q in put]); near=np.array([(np.linalg.norm(pos-q,axis=1)<27).sum()-1 for q in pos]); order=np.concatenate([R.permutation(len(bx)) for _ in range(9)]); done=0; short=0
        for (P,N,F,rho),nb in zip(put,near):
            if nb<3: continue      # one alone never looks like hair
            lone=1-smooth(nb,2.,6.); an=np.radians(R.normal(0,Q.get('messy',11.))); F=F*np.cos(an)+np.cross(N,F)*np.sin(an); tw=np.radians(R.normal(0,8.)); U=np.cross(N,F)*(1 if R.random()<.5 else -1); x0,y0=bx[order[done]]; f0,f1=Q.get('up',(18.,40.)); g_=np.radians((f0+(f1-f0)*smooth(N[1],.6,.98)+R.normal(0,3.))*(1-.3*lone)+Q.get('fore',16.)*(fw:=smooth(F[2],.35,.85)+.75*smooth(abs(F[0]),.6,.95)*(1-smooth(N[1],.85,.98)))); size=Q.get('size',1.3)*R.uniform(.84,1.12)*(1-.35*lone)*(1-.25*smooth(N[2],0,.3)); k0=size      # what stands alone or at the forehead is shorter and flatter; what points at the front or the side view stands up more, seen end-on it would look chopped off
            while True:
                ln_,hw=l_*size,w_/2*size*Q.get('slim',.74)*(1-.15*fw); d=np.cos(g_)*F+np.sin(g_)*N; up=np.cross(U,d); up=up*np.sign(up@N); U2=U*np.cos(tw)+up*np.sin(tw); P0=P-N*3.; P2=P0+d*ln_; P1=P0+(d*.8+N*.35)*ln_*.5; X=np.stack([P0,.25*P0+.5*P1+.25*P2,P2])[:,None]+U2*np.array([-1,-.36,.36,1])[None,:,None]*hw-(np.array([1,.0,.0,1])[None]*np.array([.7,.6,.45])[:,None]*.14*hw)[...,None]*F
                X[0]=(lambda q_: q_[0]-q_[1]*3.5)(H.at(X[0],6)[:2]); q_,n_=H.at(X[1:],6)[:2]; h_=((X[1:]-q_)*n_).sum(-1); X[1:]+=n_*np.maximum(np.array([[1.4],[3.4]])-h_,0)[...,None]      # the root follows the head, the rest stays clear of it
                if size<k0*.55 or free(X[2,1:3]-d*ln_*.12).all(): break
                if g_>Q.get('least',.24): g_-=.06      # first flatter, then smaller
                else: size*=.95
            if size<k0*.55 or before(X): short+=1; continue
            # what one sees of a leaning clump is its outer side: that is the front, and the light falls on it
            M=unit((F+Q.get('light',1.5)*N)[None]); UV=np.stack(np.meshgrid(x0+.5+np.array([0,.33,.67,1])*(w1-1),y0+.5+np.array([0,.5,1.])*(h1-1)),-1); gn=np.cross(X[0,1]-X[0,0],X[1,1]-X[0,0]); T=G if gn@N<0 else G[:,::-1]; model.add('Fringe',X,T,UV,6,np.tile(M,(12,1))); tri+=len(T); hi=max(hi,X[...,1].max()); done+=1
            q=P+F*np.arange(-3,ln_*.4,1.)[:,None,None]+U*np.arange(-hw*.7,hw*.7,1.)[None,:,None]; xy=H.xy[H.at(q,1)[4].ravel()]; roots[xy[:,1],xy[:,0]]=1
        print('clumps on the crown:',done,'without room:',short,'alone:',int((near<3).sum()),'base up to',round(float(H.P[:,1].max()),1))
    # between and under the ends it is darker
    sh=nd.gaussian_filter(shade,S.get('soft',5.)); y,x=H.xy[:,1],H.xy[:,0]; k=(1-S.get('shadow',.3)*np.clip(sh[y,x]*1.6,0,1)); k2=1-(1-S.get('roots',.4)*np.clip(nd.gaussian_filter(roots,14.)[y,x]*1.3,0,1))*(1-S.get('ground',.17)*smooth(H.N[:,1],.5,.95)*(1-smooth(H.N[:,2],.1,.6))); C_=(mix(H.C,lighter(H.C),smooth(H.w,.3,.9))*k[:,None]); C_=darker(C_,k2)
    if S.get('strands') or S.get('spikes'): import strands; C2=strands.warm(C_,model.palette_,smooth(H.w,.35,.8)); print('hair: grey made warm on',round(float((abs(C2-C_).max(1)>6).mean()),3)); C_=C2
    a.pixels[y,x,:3]=C_.clip(0,255).astype('uint8')
    print(f'locks: {m} with {tri} triangles, {gap:.1f} mm apart, highest {hi:.0f} mm, {cutback} kept inside of the outline, strands clear at {np.mean(sure>.25):.0%}')
