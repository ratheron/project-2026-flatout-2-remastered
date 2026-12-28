"""The tips of the hair as real strands: narrow curved blades that end in a point because of their SHAPE (the transparency of the game is only on or off and tears every cut-out edge).
They hang all round the lower rim of the hair (kind rim) and stand at the outline above it (edge: laid in the plane of the outline that a camera sees, so that the root is hidden by the hair in front of it), follow the strands of the picture that looks at the place, root under the surface.
Colour: every blade has a place of its own on the skin, read lengthwise along one strand of head_back or head_left and brought to the colour of the hair at its root.
driver.py: polish['strands']=dict(to=(from,to) directions of the camera (degrees, 0 = front, -90 = her right side, -180 = back) between which hair hangs, step=, rim=(big,small) per direction, edge=dict(at=(camera, side of the picture, strands)), own=strands laid by hand, seed=, box=place on the skin)
Two sizes: big 5 points long, small 4; two points across, both sides drawn (the game leaves out back faces). count() = triangles, needed before the clothes are built; build() runs after them, because the blades lie on collar and jacket."""
from surface import *
import ras
SIZE=dict(big=(23.,29.,2.3,3.3,5),small=(15.,21.,1.3,2.0,4)); TW,TH,PX,PY=90,11,97,15
def plan(o):
    """(direction, kind, size, number, of how many)"""
    a,b=o.get('to',(-80.,-272.)); st=o.get('step',8.); th=np.arange(a,b-1e-6,-st); out=[(t,'rim',size,j,n) for t in th for size,n in zip(('big','small'),o.get('rim',(3,3))) for j in range(n)]
    return th,out
def outlines(o):
    """(camera, side, size, number, of how many)"""
    e=o.get('edge',{}); return [(c,sd,'big' if j%3==1 else 'small',j,n) for c,sd,n in e.get('at',((0,1,16),(0,-1,14),(-29,1,18),(-29,-1,8),(-60,-1,10),(-90,-1,14),(-120,-1,12),(-150,-1,12))) for j in range(n)]
def count(o): return sum(4*(SIZE[q[2]][4]-1) for q in plan(o)[1]+outlines(o))+16*len(o.get('own',()))

def blur(a,s):
    from skin import fblur
    return fblur(a.astype(np.float32),s)

class Source:
    """strands of one picture: lines along the direction of the hair, from the root to the tip"""
    def __init__(s,reg,v,rng,n,rows):
        from skin import classes,matte
        I=np.asarray(reg.head[v].original)[...,:3].astype(np.float32); s.I=I; g=I@np.array([.35,.45,.2],np.float32); ok=(classes(reg.c.name,v)==1)&(np.asarray(matte(reg.c.name,v))>.97); s.ok=blur(ok,3.)>.999
        L=blur(g,.8); gy,gx=np.gradient(L); a,b,c=blur(gx*gx,3.5),blur(gy*gy,3.5),blur(gx*gy,3.5); t=.5*np.arctan2(2*c,a-b)+np.pi/2; fx,fy=np.cos(t),np.sin(t); k=np.sign(fy+1e-9); s.fx,s.fy=fx*k,fy*k; s.sure=np.hypot(a-b,2*c)/np.maximum(a+b,1e-6); s.L=L
        y,x=np.nonzero(s.ok[rows[0]:rows[1]]); y+=rows[0]; j=rng.choice(len(y),min(6000,len(y)),replace=False); Q=[np.column_stack([x[j],y[j]]).astype(float)]; at=lambda A,q: A[q[:,1].astype(int).clip(0,1253),q[:,0].astype(int).clip(0,1253)]; d=np.column_stack([at(s.fx,Q[0]),at(s.fy,Q[0])])
        for _ in range(48): f=np.column_stack([at(s.fx,Q[-1]),at(s.fy,Q[-1])]); w=(.5*at(s.sure,Q[-1]))[:,None]; d=unit(d*(1-w)+f*w); Q.append(Q[-1]+d*2.)
        Q=np.stack(Q,1); T=np.gradient(Q,axis=1); T=T/np.maximum(np.linalg.norm(T,axis=-1),1e-6)[...,None]; S=np.stack([-T[...,1],T[...,0]],-1); l=lambda e: np.stack([at(L,Q[:,i]+S[:,i]*e) for i in range(0,49,4)],1).mean(1); good=np.stack([at(s.ok,Q[:,i]) for i in range(0,49,4)],1).all(1); mid=l(0.); ridge=mid-np.maximum(l(6.),l(-6.)); turn=np.abs((T[:,1:]*T[:,:-1]).sum(-1)-1).max(1); score=np.where(good&(turn<.03),ridge+.06*mid+rng.uniform(0,6,len(mid)),-1e9); keep=[]
        for i in np.argsort(-score):
            if score[i]<-1e8 or len(keep)>=n: break
            if all(np.abs(Q[i,::8]-Q[k,::8]).max(1).min()>6 for k in keep): keep.append(i)
        s.lines=Q[keep]; s.side=S[keep]; s.mean=np.array([I[Q[k,:,1].astype(int),Q[k,:,0].astype(int)].mean(0) for k in keep])
    def tile(s,k,wide=5.2,start=0.):
        u=np.linspace(start*48,48,TW); a=np.linspace(-1,1,TH); q=np.stack([np.interp(u,np.arange(49),s.lines[k][:,e]) for e in(0,1)],-1); n=np.stack([np.interp(u,np.arange(49),s.side[k][:,e]) for e in(0,1)],-1); P=q[None]+n[None]*(a*wide)[:,None,None]; x,y=P[...,0].clip(0,1252.9),P[...,1].clip(0,1252.9); i,j=y.astype(int),x.astype(int); f,g=(y-i)[...,None],(x-j)[...,None]; I=s.I; return (I[i,j]*(1-g)+I[i,j+1]*g)*(1-f)+(I[i+1,j]*(1-g)+I[i+1,j+1]*g)*f

def fill1(v):
    k=np.isfinite(v); return np.interp(np.arange(len(v)),np.nonzero(k)[0],v[k]) if k.any() else v

def build(model,reg,o):
    rng=np.random.default_rng(o.get('seed',5)); th,B=plan(o); A=model.atlas.pixels; x0,y0,x1,y1=o.get('box',(2280,1044,4070,1316)); nx,ny=(x1-x0)//PX,(y1-y0)//PY; E_=outlines(o); assert len(B)+len(E_)+len(o.get('own',()))<=nx*ny,f'{len(B)} strands, {nx*ny} places'
    A[y0:y1,x0:x1,3]=255; model.atlas.mask[y0:y1,x0:x1]=True      # never see-through: the points come from the shape of the blades, and what is left over of the box may be used by others (the eyes did)
    src={v:Source(reg,v,rng,60 if v in('back','left') else 1,r) for v,r in(('back',(430,900)),('left',(470,900)),('34',(470,930)),('front',(560,900)))}; CAM={'front':0.,'34':-29.,'left':-90.,'back':-180.}; m=ras.of([q for q in model.parts if q[0]!='Strands'],A); hairs=('Hair','HairIn'); names=set(m.names); K=.5; bx=(540,450,860,1420); W,H=int((bx[2]-bx[0])*K),int((bx[3]-bx[1])*K); px=ras.A*K; yy=737-((np.arange(H)+.5)/px*1.+ (bx[1]-700)/ras.A); uu=((np.arange(W)+.5)/K+bx[0]-700)/ras.A
    made={'big':[],'small':[]}; done=0; low=[]
    def colour(loc,T_):
        nonlocal done
        """a place of its own on the skin for a blade: a strand of the picture brought to the colour loc"""
        want=(loc*(1-o.get('own_tone',.35))+T_.mean.mean(0)*o.get('own_tone',.35))*rng.uniform(*o.get('bright',(.85,1.3))); k_=np.argsort(np.abs(T_.mean.mean(1)-want.mean()))[:12]; k_=int(rng.choice(k_)); tl=T_.tile(k_); g=np.clip(want/np.maximum(tl.mean((0,1)),1),.6,1.7); ramp=np.interp(np.linspace(0,1,TW),(0,.3,.8,1),(.8,.95,1.05,1.1))[None,:,None]; tl=(tl*g*ramp).clip(0,255); X0,Y0=x0+(done%nx)*PX+3,y0+(done//nx)*PY+2; E=np.pad(tl,((2,2),(3,3),(0,0)),mode='edge'); A[Y0-2:Y0+TH+2,X0-3:X0+TW+3,:3]=E.round().astype('uint8'); A[Y0-2:Y0+TH+2,X0-3:X0+TW+3,3]=255
        return lambda s: np.stack([np.column_stack([X0+.5+s*(TW-1),0*s+Y0+e]) for e in(.5,TH-.5)]).reshape(-1,2)
    # the outline as the cameras see it
    kx,ky=250,440; C_=None
    for cam,sd,size,j,n in E_:
        a=np.radians(cam); R=np.array([np.cos(a),0,-np.sin(a)]); F=np.array([np.sin(a),0,np.cos(a)]); up=np.array([0,1.,0])
        if C_!=cam:
            C_=cam; b_=(kx,ky,1150,1300); pic,_,Q,N=ras.view(m,cam,b_,K,1,hide=tuple(names-set(hairs))); _,_,Qb,_=ras.view(m,cam,b_,K,1,hide=hairs); h=np.isfinite(Q[...,0]); other=np.isfinite(Qb[...,0]); lt=ras.LO+(ras.HI-ras.LO)*np.clip(N@ras.L,0,1); col=ras.srgb((ras.lin(pic/255.)/lt[...,None]).clip(0,1))*255; Y=737-((np.arange(h.shape[0])+.5)/K+ky-700)/ras.A; X=((np.arange(h.shape[1])+.5)/K+kx-700)/ras.A
        rows_=np.nonzero(h.sum(1)>20)[0]; e=np.array([(np.nonzero(h[r])[0].max() if sd>0 else np.nonzero(h[r])[0].min()) for r in rows_]); free_=np.array([not other[r,max(c+sd*4,0):c+sd*9:sd].any() if 0<=c+sd*9<h.shape[1] else True for r,c in zip(rows_,e)]); w9=np.ones(9)/9; es=np.convolve(np.pad(X[e],4,mode='edge'),w9,'valid'); yr=Y[rows_]; top=o.get('top',770.); good=rows_[free_&(yr<top)]
        if len(good)<12: continue
        lo_,hi_=Y[good.max()],Y[good.min()]; l0,l1,w0,w1,rw=SIZE[size]; long=rng.uniform(l0,l1)*o.get('edge_long',.9); wide=rng.uniform(w0,w1)*o.get('edge_wide',.72); y0_=lo_+4+(hi_-lo_-4)*(j+rng.uniform(.1,.9))/n; r=int(np.argmin(np.abs(yr-y0_)))
        if not free_[max(r-2,0):r+3].all(): continue
        E0=lambda y: np.interp(y,yr[::-1],es[::-1]); s=np.linspace(0,1,rw); y=y0_-long*s; f=rng.uniform(.3,.7); lean=rng.uniform(.04,.3); u=E0(y)*(1-f)+E0(y0_)*f+sd*(-2.6*(1-s)**1.5+long*(lean*s+rng.uniform(-.08,.12)*s*s)); over=sd*(u-E0(y)); u=u-sd*np.maximum(over-9.,0)*.8; k2=np.polyfit(s,u,2); u=np.polyval(k2,s)-k2[0]*(1-min(1,.16*long/max(abs(k2[0]),1e-6)))*(s*s-s); c=int(e[r]-sd*1); q_=Q[rows_[r],c]
        if not np.isfinite(q_).all(): continue
        dp=(q_-ras.C)@F+rng.uniform(-3,3); P=ras.C+R*u[:,None]+up*(y-ras.C[1])[:,None]+F*dp; T=unit(np.gradient(P,axis=0)); U=unit(np.cross(T,F)); U=U*np.sign(U@R+1e-9)[:,None]; V=np.cross(U,T); tw=np.radians(rng.uniform(-30,30)); w=np.interp(s,(0,.3,.62,1),(.7,1,.72,.05))*wide/2; Xw=(U*np.cos(tw)+V*np.sin(tw))*w[:,None]; r9=slice(max(rows_[r]-3,0),rows_[r]+12); c9=slice(*sorted((c,c-sd*12))); hh=h[r9,c9]; loc=col[r9,c9][hh].mean(0)*rng.uniform(.75,1.); nm=unit((N[r9,c9][hh].sum(0)+F*2.+up*1.)[None])[0]; vw='back' if abs(cam)>=119 else 'left'; uv=colour(loc,src[vw]); made[size].append((np.stack([P-Xw,P+Xw]),uv(s),np.broadcast_to(nm,(2*rw,3)).copy(),grid(2,rw))); done+=1
    for t in sorted({q[0] for q in B},reverse=True):
        a=np.radians(t); R=np.array([np.cos(a),0,-np.sin(a)]); F=np.array([np.sin(a),0,np.cos(a)]); up=np.array([0,1.,0]); mine=[q for q in B if q[0]==t]
        pic,_,Q,N=ras.view(m,t,bx,K,1,hide=tuple(names-set(hairs))); D=(Q-ras.C)@F; _,_,Qb,_=ras.view(m,t,bx,K,1,hide=hairs); Db=np.nan_to_num((Qb-ras.C)@F,nan=-1e3); top=np.nanmax(np.where(np.isfinite(D),D,-1e3)); D=np.where(np.isfinite(D)&(D>top-42),D,np.nan); lt=ras.LO+(ras.HI-ras.LO)*np.clip(N@ras.L,0,1); col=ras.srgb((ras.lin(pic/255.)/lt[...,None]).clip(0,1))*255; view='34' if t>-78 else 'left' if t>-135 else 'back' if t>-225 else 'left' if t>-288 else 'front'; sg=-1 if view=='left' and t<-180 else 1; S_=src[view]; turn_=np.cos(np.radians(t-(CAM[view] if sg>0 else -270.))); T_=src['back' if view=='back' else 'left']; mean_=T_.mean.mean(0)
        for (_,kind,size,j,n) in mine:
            l0,l1,w0,w1,rows=SIZE[size]; long=rng.uniform(l0,l1); wide=rng.uniform(w0,w1); st=(th[0]-th[-1])/(len(th)-1); arc=top*np.radians(st)*.5; u0=(2*(j+rng.uniform(.2,.8))/n-1)*arc if kind=='rim' else rng.uniform(-4,4); ci=int(np.clip((u0-uu[0])*px,2,W-3)); ok=np.isfinite(D[:,max(ci-2,0):ci+3]).sum(1)>=3; r_=np.nonzero(ok)[0]
            if len(r_)<10: continue
            rim=yy[r_.max()]
            if rim>o.get('rim_to',666.): continue      # the lock in front of the ear ends high above the collar and falls to the side: strands straight down would lie across it
            low.append((t,u0,rim))
            if kind=='rim': tip=rim-rng.uniform(*o.get('over',(2.,8.)))
            else: lo_,hi_=rim+5,o.get('top',768.); tip=lo_+(hi_-lo_)*(j+rng.uniform(.1,.9))/n
            root=tip+long; s=np.linspace(0,1,rows)
            # direction of the strands in the picture that looks here
            p0=ras.C+R*u0+up*(root-long*.35-ras.C[1])+F*top; f=frame_(reg,view,p0*[sg if view=='left' else 1,1,1]); fi,fj=int(np.clip(f[1],0,1253)),int(np.clip(f[0],0,1253)); dx=blurred(S_,fi,fj); slope=dx*sg/max(turn_,.45)      # px to the right per px down
            slope=np.clip(slope,-.75,.75)*o.get('lean',.8) if t>-280 else .25; slope+=rng.normal(0,.08); bend=rng.normal(0,.10)+np.sign(slope)*.05; y=root-long*s; u=u0+long*(slope*s+bend*s*s); c_=((u-uu[0])*px).astype(int).clip(0,W-1); dpt=[]
            line=fill1(np.nanmedian(D[:,max(ci-2,0):ci+3],1) if ok.any() else D[:,ci]); r0=int(np.argmin(np.abs(yy-rim))); k=int(6*px); fall=np.clip((line[max(r0-1,0)]-line[max(r0-1-k,0)])/6.,-.5,.25)      # how the surface runs at the rim
            for y_ in y: q_=np.interp(y_,yy[::-1],line[::-1]) if y_>=rim+.5 else line[max(r0-1,0)]+fall*(rim-y_)*.7; dpt.append(q_)
            dpt=np.array(dpt); c2=np.polyfit(s,dpt,2); sm=np.polyval(c2,s); lift=rng.uniform(*o.get('lift_'+kind,(1.,3.) if kind=='rim' else (3.,6.5))); free=rng.uniform(*o.get('free',(.0,.6))) if kind=='rim' else rng.uniform(.1,.6)
            line_=sm[0]+np.maximum(c2[1],-.25*long)*s      # free: hangs straight on from its root instead of following the hair inwards
            d=np.maximum(sm*(1-free)+line_*free,sm)-2.+(lift+2.)*s**.75
            body=np.array([Db[int(np.clip((yy[0]-y_)*px,0,H-1)),max(cc-3,0):cc+4].max() for y_,cc in zip(y,c_)]); need=np.maximum(body+1.3-d,0)*(s>.2); 
            if need.max()>7: continue
            need=np.maximum.accumulate(need) if need.max()>0 else need; d=d+need
            P=ras.C+R*u[:,None]+up*(y-ras.C[1])[:,None]+F*d[:,None]; T=unit(np.gradient(P,axis=0)); tw=np.radians(rng.choice([-1,1])*rng.uniform(*(o.get('twist',(25.,60.)) if kind=='rim' else (62.,84.)))); U=unit(np.cross(T,F)); U=U*np.sign(U@R+1e-9)[:,None]; V=np.cross(U,T); V=V*np.sign(V@F+1e-9)[:,None]; w=np.interp(s,(0,.3,.62,1),(.7,1,.72,.05))*wide/2; X=(U*np.cos(tw)+V*np.sin(tw))*w[:,None]; G=np.stack([P-X,P+X])
            jn=int(np.clip(np.argmin(np.abs(yy-max(root-long*.3,rim+3))),3,H-4)); n_=N[jn-3:jn+4,max(ci-3,0):ci+4][np.isfinite(D[jn-3:jn+4,max(ci-3,0):ci+4])]; n_=unit((n_.sum(0)+F*.5)[None])[0]; nr=np.broadcast_to(unit((n_+np.linspace(0,.15,rows)[:,None]*up)),(rows,3)); nn=np.stack([nr,nr])
            # colour: hair of the surface round the root, light of the kit taken out
            q0,q1=int(np.clip((yy[0]-root)*px,0,H-8)),int(np.clip((yy[0]-max(tip,rim+2))*px,6,H-1)); q0=min(q0,q1-6); box=col[q0:q1,max(ci-6,0):ci+7]; h_=np.isfinite(D[q0:q1,max(ci-6,0):ci+7]); loc=box[h_].mean(0) if h_.sum()>8 else mean_; uv=colour(loc,T_)
            made[size].append((G,uv(s),nn.reshape(-1,3),grid(2,rows))); done+=1
    for root,tip,wide,bright,bend in o.get('own',()):      # single strands laid by hand: root and tip in mm, width, brightness, bend sideways in mm
        rows=5; s=np.linspace(0,1,rows); a_,b_=np.array(root,float),np.array(tip,float); F=np.array([np.sin(np.radians(-15)),0,np.cos(np.radians(-15))]); P=a_+(b_-a_)*s[:,None]; T=unit((b_-a_)[None])[0]; U=unit(np.cross(T,F)[None])[0]; P=P+U*(4*s*(1-s)*bend)[:,None]; w=np.interp(s,(0,.3,.62,1),(.7,1,.72,.05))*wide/2; G=np.stack([P-U*w[:,None],P+U*w[:,None]]); T_=src['left']; k_=int(np.argsort(np.abs(T_.mean.mean(1)-T_.mean.mean()*bright))[rng.integers(0,6)]); tl=(T_.tile(k_)*np.clip(T_.mean.mean(0)*bright/np.maximum(T_.tile(k_).mean((0,1)),1),.25,1.7)).clip(0,255); X0,Y0=x0+(done%nx)*PX+3,y0+(done//nx)*PY+2; E=np.pad(tl,((2,2),(3,3),(0,0)),mode='edge'); A[Y0-2:Y0+TH+2,X0-3:X0+TW+3,:3]=E.round().astype('uint8'); A[Y0-2:Y0+TH+2,X0-3:X0+TW+3,3]=255
        uv=np.stack([np.column_stack([X0+.5+s*(TW-1),0*s+Y0+e]) for e in(.5,TH-.5)]).reshape(-1,2); made['big'].append((G,uv,np.broadcast_to(unit((F+[0,.3,0])[None]),(2*rows,3)).copy(),grid(2,rows))); done+=1
    N_=0
    for size,Z in made.items():      # sides in the order front front back back: shared.py leaves out every second part, half of the strands stay with both sides
        for i in range(0,len(Z),2):
            for q in(1,-1):
                for G,uv,nn,T in Z[i:i+2]: model.add('Strands',G,T[:,::q],uv,6,nn); N_+=len(T)
    print('strands:',{k:len(v) for k,v in made.items()},'of',len(B),',',N_,'triangles; lowest hair at',np.round([min(l[2] for l in low),max(l[2] for l in low)],0)); return N_

def frame_(reg,v,p):
    from polish import frame
    return frame(reg,v,np.asarray(p,float)[None])[0]
def blurred(S,i,j,r=9):
    a=S.ok[max(i-r,0):i+r+1,max(j-r,0):j+r+1]*S.sure[max(i-r,0):i+r+1,max(j-r,0):j+r+1]; fx,fy=S.fx[max(i-r,0):i+r+1,max(j-r,0):j+r+1],S.fy[max(i-r,0):i+r+1,max(j-r,0):j+r+1]
    if a.sum()<3: return 0.
    return float((fx*a).sum()/max((fy*a).sum(),1e-3))
