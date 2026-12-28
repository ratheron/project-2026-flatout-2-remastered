"""The tips of the hair as single strands (HAIR.md): every tip that the outline of the hair shows in a picture is followed back into the hair along the direction of the strands, and becomes one long blade, pointed at both ends.
The blade is geometry (8 triangles, no transparency), its colour is that of the full hair in the picture, so there is neither a ragged edge nor grey of the background. It lies on the grown hair and ends where the tip ends in the picture.

driver.py: tufts=dict(strands=dict(long=mm, wide=mm, shade=share of the light at the root, light=darker strands are left out, front=dict(root=(x,y) whorl in the picture, gap=px, from_=, to= degrees on the outline, broad=times wide), left=..., back=...)),
places in the atlas: tufts['scales']. inside=dict(...) also takes light locks inside of a picture: not used, on the back and the sides they look like grey splinters. palette(), warm(): grey in the hair back to the hue of the pictures (also used by skin.py)."""
from surface import *
from scipy import ndimage as nd
from PIL import Image
from skin import matte,read,classes
from project import inpaint
mm=.2506
gray=lambda q: q@np.array([.35,.45,.2])

def disc(r): y,x=np.mgrid[-r:r+1,-r:r+1]; return x*x+y*y<=r*r+r*.5

def pure(I,mk,cl):
    """the hair's own colours only: 2 px inside of the full hair, carried on outwards; near the outline the hue of the light hair further in"""
    full=nd.binary_erosion((mk>.96)&(cl==1),iterations=2); C=inpaint(I,full.astype(np.float32)); g=lambda A,s: nd.gaussian_filter(A,s); inner=nd.binary_erosion(full,iterations=8); L=gray(I); lt=(smooth(L,90.,170.)*inner).astype(np.float32); W=g(lt,30.)+1e-5; hue=np.stack([g(I[...,k]*lt,30.) for k in range(3)],-1)/W[...,None]; hue/=np.maximum(gray(hue),1)[...,None]
    near=(1-smooth(nd.distance_transform_edt(inner),0.,14.*1.)) ; near=smooth(nd.distance_transform_edt(~inner),0.,8.)*smooth(gray(C),60.,130.); return C*(1-near[...,None])+gray(C)[...,None]*hue*near[...,None]

def palette(reg,views=('front','left','back','34','rear')):
    """how warm the hair is in the pictures at every brightness: (R-B)/brightness and (G-B)/brightness, lower quarter and middle"""
    X=[]
    for v in views: I=reg.head[v].original.astype(np.float32); f=nd.binary_erosion((np.asarray(matte(reg.c.name,v))>.97)&(classes(reg.c.name,v)==1),iterations=12); X.append(I[f][::7])
    X=np.concatenate(X); g=gray(X); b=np.arange(20,240,20.); r=[]
    for q in b: k=abs(g-q)<14; Y=X[k]/g[k][:,None]; r.append([np.percentile(Y[:,0]-Y[:,2],30),np.median(Y[:,0]-Y[:,2]),np.median(Y[:,1]-Y[:,2])] if k.sum()>50 else [np.nan]*3)
    r=np.array(r); ok=np.isfinite(r[:,0]); return b[ok],r[ok]

def warm(C,pal,w=1.,full=False):
    """grey in the hair gets the hue the pictures show at that brightness; everything that is warm already stays"""
    b,r=pal; g=np.maximum(gray(C),4.); ch=(C[...,0]-C[...,2])/g; lo,md,gr=(np.interp(g,b,r[:,i]) for i in range(3)); k=(smooth(md-ch,0,.07) if full else smooth(lo-ch,-.02,.1))*w; T=np.stack([md,gr,md*0],-1); T=T-gray(T)[...,None]+1; return C*(1-k[...,None])+T*g[...,None]*k[...,None]

def flow(I,ok,s=5.):
    """direction of the strands (unit vector per px, sign open) and how clear it is"""
    L=nd.gaussian_filter(gray(I),1.1); gy,gx=np.gradient(L); w=ok.astype(np.float32); f=lambda A: nd.gaussian_filter(A*w,s); a,b,c=f(gx*gx),f(gy*gy),f(gx*gy); t=.5*np.arctan2(2*c,a-b)+np.pi/2; return np.cos(t),np.sin(t),np.hypot(a-b,2*c)/np.maximum(a+b,1e-6)

def trace(I,mk,cl,rows,root,long=110,gap=22,round_=9,least=8):
    """strands from the outline: list of (n,2) lines in px from the tip inwards, 4 px a step"""
    H=(mk>.45)&(cl!=3)&(cl!=4); H=nd.binary_opening(H,disc(1)); lab,_=nd.label(H); H=lab==np.bincount(lab.ravel())[1:].argmax()+1; O=nd.binary_opening(H,disc(round_)); lab,_=nd.label(O); O=lab==np.bincount(lab.ravel())[1:].argmax()+1; bg=nd.binary_opening((mk<.2)&(cl!=3)&(cl!=2)&(cl!=4)&(cl!=5),disc(3)); lab,_=nd.label(bg); edge=np.unique(np.r_[lab[0],lab[:,0],lab[:,-1]]); bg=np.isin(lab,edge[edge>0]); air=nd.distance_transform_edt(~bg)
    d,(iy,ix)=nd.distance_transform_edt(~O,return_indices=True); T=H&~O; lab,n=nd.label(T,np.ones((3,3))); tips=[]
    for i,sl in enumerate(nd.find_objects(lab),1):
        m=lab[sl]==i; q=np.where(m,d[sl],0)
        while q.max()>=least and len(tips)<400:
            y,x=np.unravel_index(q.argmax(),q.shape); h=q[y,x]; y0,x0=y+sl[0].start,x+sl[1].start
            if air[y0,x0]<5 and rows[0]<=y0<=rows[1]: tips.append((x0,y0,h))
            yy,xx=np.ogrid[:q.shape[0],:q.shape[1]]; q[(yy-y)**2+(xx-x)**2<max(9,h*.9)**2]=0
    # between them: strands that end on the outline itself
    B=O&~nd.binary_erosion(O); by,bx=np.nonzero(B&(air<8)); k=(by>=rows[0])&(by<=rows[1]); by,bx=by[k],bx[k]; P=[t[:2] for t in tips]; R=np.random.default_rng(2)
    for j in R.permutation(len(by)):
        if all((bx[j]-p[0])**2+(by[j]-p[1])**2>gap**2 for p in P): P.append((bx[j],by[j])); tips.append((bx[j],by[j],0))
    C=pure(I,mk,cl); fx,fy,sure=flow(C,nd.binary_erosion(mk>.9,iterations=2)); E=nd.distance_transform_edt(H); gy,gx=np.gradient(nd.gaussian_filter(E,4.)); out=[]; root=np.asarray(root,float)
    for x,y,h in tips:      # the first direction: along the strands under the first 40 px, towards the roots
        p=np.array([x,y],float); to=root-p; to/=np.linalg.norm(to); q=(np.array([ix[y,x]-x,iy[y,x]-y],float) if h else np.array([gx[y,x],gy[y,x]])); q=q/max(np.linalg.norm(q),1e-6); best=None
        for t_ in np.radians(np.arange(-75,76,15)):
            u=np.array([to[0]*np.cos(t_)-to[1]*np.sin(t_),to[0]*np.sin(t_)+to[1]*np.cos(t_)]); S=p+u*np.arange(4,46,6)[:,None]; i,j=S[:,1].clip(0,1253).astype(int),S[:,0].clip(0,1253).astype(int); r=(np.abs(fx[i,j]*u[0]+fy[i,j]*u[1])*sure[i,j]*H[i,j]).mean()+.25*u@to+.3*max(u@q,0)*(h>0)+.35*H[i,j].mean(); best=(r,u) if best is None or r>best[0] else best
        v=best[1]; L=[p.copy()]
        for s in range(int(long/4)):
            i,j=int(np.clip(p[1],0,1253)),int(np.clip(p[0],0,1253)); f=np.array([fx[i,j],fy[i,j]]); f=f*np.sign(f@v+1e-9); to=root-p; to/=max(np.linalg.norm(to),1.); w=.4*smooth(sure[i,j],.1,.35)*smooth(E[i,j],2.,9.)*smooth(f@v,.4,.8); g=np.array([gx[i,j],gy[i,j]]); g=g/max(np.linalg.norm(g),1e-6); v=v*(1-w)+f*w+g*.14*(1-smooth(E[i,j],8.,26.))+to*.05; v=v/np.linalg.norm(v); p=p+v*4
            if not(2<p[0]<1251 and 2<p[1]<1251): break
            L.append(p.copy())
        L=np.array(L); L[:,0],L[:,1]=(nd.gaussian_filter1d(L[:,q_],2.,mode='nearest') for q_ in(0,1)); out.append((L,h))
    return out,H,O,C

def inside(I,mk,cl,rows,root,cols=(0,1254),long=110,gap=26,most=60):
    """light locks inside of the picture, from their tip to the root: [(line, clearness)]. Lying on the hair they are not seen from this side, but from the others their tips stand out"""
    C=pure(I,mk,cl); full=nd.binary_erosion((mk>.9)&(cl==1),iterations=3); fx,fy,sure=flow(C,full,4.); L=nd.gaussian_filter(gray(C),1.6); wide=nd.gaussian_filter(gray(C),11.); root=np.asarray(root,float); n=int(long/4); ys,xs=np.mgrid[rows[0]:rows[1]:7,cols[0]:cols[1]:7]; k=full[ys,xs]; P=np.column_stack([xs[k],ys[k]]).astype(float); to=root-P; to/=np.maximum(np.linalg.norm(to,axis=1),1)[:,None]; at=lambda A,q: A[q[:,1].clip(0,1253).astype(int),q[:,0].clip(0,1253).astype(int)]
    v=np.column_stack([at(fx,P),at(fy,P)]); v*=np.sign((v*to).sum(1))[:,None]+1e-9; v=unit(v+to*.15); ahead=P-v*11; lines=[P.copy()]; p=P.copy()
    for _ in range(n):
        f=np.column_stack([at(fx,p),at(fy,p)]); f*=np.sign((f*v).sum(1))[:,None]+1e-9; w=.45*smooth(at(sure,p),.1,.35)*smooth((f*v).sum(1),.4,.8); v=unit(v*(1-w)[:,None]+f*w[:,None]); p=p+v*4; lines.append(p.copy())
    Q=np.stack(lines,1); ok=full[Q[...,1].clip(0,1253).astype(int),Q[...,0].clip(0,1253).astype(int)].mean(1)>.97; l_=lambda q: L[q[...,1].clip(0,1253).astype(int),q[...,0].clip(0,1253).astype(int)]; T=np.gradient(Q,axis=1); T/=np.maximum(np.linalg.norm(T,axis=-1),1e-6)[...,None]; S_=np.stack([-T[...,1],T[...,0]],-1); m=int(n*.7); up=l_(Q[:,1:m]).mean(1); side=np.minimum(l_(Q[:,1:m]+S_[:,1:m]*9).mean(1),l_(Q[:,1:m]-S_[:,1:m]*9).mean(1)); sc=(up-side)+.5*(l_(Q[:,1:5]).mean(1)-l_(ahead))+20*at(sure,P); sc=np.where(ok,sc,-1e9); out=[]
    for j in np.argsort(-sc):
        if sc[j]<18 or len(out)>=most: break
        if all(np.hypot(*(Q[j,0]-q[0]))>gap and np.linalg.norm(Q[j,::4]-q[::4],axis=1).min()>gap*.45 for q,_ in out): out.append((nd.gaussian_filter1d(Q[j],2.,axis=0,mode='nearest'),float(sc[j])))
    return out,C

def turned(l,deg,short):
    """the neighbour of a strand in the same tuft: from the same root, turned and shorter"""
    a=np.radians(deg); l=l[int((1-short)*(len(l)-1)):]; d=l-l[-1]; w=np.linspace(1,.25,len(l))[:,None]*a; return l[-1]+np.column_stack([d[:,0]*np.cos(w[:,0])-d[:,1]*np.sin(w[:,0]),d[:,0]*np.sin(w[:,0])+d[:,1]*np.cos(w[:,0])])

def lying(H,whorl,D,tip,foot,k,R,along,back=18.):
    """a strand in space, from the tip to the root: it lies on the hair, coming from the whorl, and lifts off towards the tip of the picture. k = share of its free length"""
    f,n=(np.asarray(e,float).reshape(-1,3)[0] for e in H.at(foot[None],4)[:2]); on_=lambda e,m: unit((e-(e@m)*m)[None])[0]; go=unit((.6*on_(f-whorl,n)+.7*(along-(along@n)*n))[None])[0]; tip=f+(tip-foot); free=np.linalg.norm(tip-f)
    if free<5: tip=f+n*R.uniform(2.5,4.5)+go*R.uniform(6,10)+(tip-f)
    else: tip=tip+D*(go@D)*.7*free
    tip=f+(tip-f)*k; L=[tip,f+n*1.8+(tip-f)*.12]; p=f; m=n
    for s in range(3): p,m=(np.asarray(e,float).reshape(-1,3)[0] for e in H.at((p-on_(go if s==0 else p-whorl,m)*back/3)[None],4)[:2]); L.append(p+m*(1.6,.6,-2.5)[s])
    L=np.array(L); s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]); x=np.linspace(0,s[-1],41); Q=np.column_stack([np.interp(x,s,L[:,e]) for e in range(3)]); G=nd.gaussian_filter1d(Q,4.,axis=0,mode='nearest'); w=np.minimum(np.arange(41),np.arange(41)[::-1])[:,None]/8.; w=np.clip(w,0,1); return Q*(1-w)+G*w

def build(model,reg,H,S,shelf):
    """H = the grown hair (tufts.Surface), shelf = places in the atlas"""
    from sheet import View
    from scales import Turned
    from tufts import envelope
    c=reg.c; a=model.atlas; R=np.random.default_rng(S.get('seed',4)); n_t=0; n_s=0; hi=0; DK={}; VB=View(c,'back'); u,r_,w=VB.to(reg.portrait(H.P)); k=(H.N@VB.toward())>.03; k=np.nonzero(k)[0]; whorl=H.P[k[np.argmin(np.hypot(u[k]-S['back']['root'][0],r_[k]-S['back']['root'][1]))]]; print('strands: whorl at',np.round(whorl,0).tolist()); pal=palette(reg); model.palette_=pal; print('hair: (R-B)/brightness by brightness',list(zip(pal[0].astype(int).tolist(),pal[1][:,1].round(2).tolist()))); long=S.get('long',26.)/mm; wide=S.get('wide',4.6)/mm; ENV={v:(View(c,v),envelope(c,v,61,S.get('most',10))) for v in('front','left','back')}
    for v in('front','left','back','34','rear'):
        if v not in S: continue
        O_=S[v]; I=reg.head[v].original.astype(np.float32); mk=np.asarray(matte(c.name,v),np.float32); cl=classes(c.name,v); L,H_,O2,C=trace(I,mk,cl,O_.get('rows',(0,560)),O_['root'],long,O_.get('gap',22)); L=[(l,h,0) for l,h in L]; L=[q for l,h,_ in L for q in([(l,h,0)]+([(turned(l,sg_*R.uniform(7,15),R.uniform(.62,.86)),2,0) for sg_ in(-1,1)] if h and l[0,1]<O_.get('tufts',330) else []))]; B_=O_.get('inside'); L+=[(l,1,B_.get('rise',5.5)) for l,_ in inside(I,mk,cl,B_['rows'],O_['root'],B_.get('cols',(0,1254)),long,B_.get('gap',26),B_.get('most',40))[0]] if B_ else []; full=nd.binary_erosion((mk>.9)&(cl==1),iterations=2); C=(C+.3*(C-nd.gaussian_filter(C,(6,6,0)))).clip(4,250); g_=gray(C); C=C*(np.minimum(g_,205+(g_-205)*.35)/np.maximum(g_,1))[...,None]; tex=[]
        for far in((False,True) if v in('left','34','rear') else(False,)):
            V=Turned(reg,v,O_,far) if 'turn_' in O_ else View(c,v,far); D=V.toward(); u,r_,w=V.to(reg.portrait(H.P)); k=(H.N@D)>.03; Z=np.full((627,627),-1e4,np.float32); np.maximum.at(Z,((r_[k]/2).clip(0,626).astype(int),(u[k]/2).clip(0,626).astype(int)),w[k]); Z=nd.grey_closing(Z,size=(5,5)); on=Z>-9e3; edge=on&~nd.binary_erosion(on,iterations=2); f=lambda A: nd.gaussian_filter(A,6.); lo=nd.minimum_filter(np.where(on,Z,1e9),7); zb=f(np.where(edge,lo,0).astype(np.float32))/np.maximum(f(edge.astype(np.float32)),1e-5); out,(iy,ix)=nd.distance_transform_edt(~on,return_indices=True); eo,(ey,ex)=nd.distance_transform_edt(~edge,return_indices=True); inn=nd.distance_transform_edt(on); zb=zb[ey,ex]; j_=0; vv=[]; bw=wide*O_.get('broad',1.)
            an=np.radians(np.arange(-20,211,10)); ra=np.arange(40,620,2.); xx,yy=O_['root'][0]+ra*np.cos(an)[:,None],O_['root'][1]-ra*np.sin(an)[:,None]; far_=lambda M,k_: np.array([ra[np.nonzero(M[(q[1]/k_).clip(0,M.shape[0]-1).astype(int),(q[0]/k_).clip(0,M.shape[1]-1).astype(int)])[0].max(initial=0)] for q in zip(xx,yy)]); print(f'  {v}: full hair of the picture beyond the head, mm, every 10 degrees from -20:',((far_(O2,1)-far_(nd.binary_erosion(on,border_value=0)|(on),2))*mm).round(1).tolist())
            for l,h,rise in L:
                d_=np.degrees(np.arctan2(-(l[0,1]-O_['root'][1]),l[0,0]-O_['root'][0]))%360; d_=d_-360 if d_>270 else d_
                if not rise and not O_.get('from_',-90)<=d_<=O_.get('to',270): continue
                if not rise and not h and O_.get('more',4.): l=np.concatenate([l[:1]+(l[0]-l[2])/max(np.linalg.norm(l[0]-l[2]),1e-6)*np.arange(int(R.uniform(0,O_.get('more',4.))/mm/4),0,-1)[:,None]*4,l])
                m=5; t=np.array([0,.17,.4,.68,1.] if h else [0,.2,.44,.72,1.]); t0=0.; s=t*(len(l)-1); q=np.column_stack([np.interp(s,np.arange(len(l)),l[:,e]) for e in(0,1)]); i,j=(q[:,1]/2).clip(0,626).astype(int),(q[:,0]/2).clip(0,626).astype(int); di=np.maximum(inn[i,j]*2-2,0); do=out[i,j]*2; z0=zb[i,j][np.argmin(abs(di+do))]; lift=S.get('lift',1.2)/mm
                z=np.where(on[i,j],np.minimum(np.where(on[i,j],Z[i,j],0)+lift,z0+S.get('slope',1.9)*di),z0-S.get('lean',.35)*do); z=z+(R.uniform(1.5,13.) if v=='left' else R.uniform(-5,5.))/mm*(1 if v!='left' else 1); z[-1]=min(z[-1],Z[i[-1],j[-1]] if on[i[-1],j[-1]] else z[-1])-3./mm
                if rise:      # it lies on the hair and lifts off towards its tip
                    z=np.where(on[i,j],Z[i,j],z0); X_,N_=H.at(reg.world(V.back(q[:,0],q[:,1],z)),4)[:2]; X_=X_+N_*(np.interp(t,(0,.17,.4,.68,1.),(1.,.68,.32,.08,-.3))*rise*R.uniform(.6,1.2))[:,None]; q=np.column_stack(V.to(reg.portrait(X_))); z=q[:,2]; q=q[:,:2]
                # no tip beyond the outline of the hair in the other pictures
                pt=V.back(q[:,0],q[:,1],z); q0,zz0=q.copy(),z.copy(); k_s=1.
                if not rise: li,lj=(l[:,1]/2).clip(0,626).astype(int),(l[:,0]/2).clip(0,626).astype(int); fo=int(np.argmax(on[li,lj])); e3=reg.world(V.back(l[[0,fo],0],l[[0,fo],1],np.repeat(z0+(R.uniform(-5,5) if h==1 else R.uniform(-8,8) if h else R.uniform(-17,17))/mm,2))); sd=int(R.integers(1<<30)); al_=reg.world(V.back(l[[0,14],0],l[[0,14],1],np.repeat(z0,2))); al_=unit((al_[0]-al_[1])[None])[0]; way=lambda k_: lying(H,whorl,D,e3[0],e3[1],k_,np.random.default_rng(sd),al_)[np.round(t*40).astype(int)]; pt=reg.portrait(way(1.))
                for _ in range(14):
                    bad=False
                    for e,(W_,E_) in ENV.items():
                        if e==v: continue
                        for sg in(-1,1): x_,y_,_w=W_.to(pt[:2]*[sg,1,1]); bad|=(~E_[y_.clip(0,1253).astype(int),x_.clip(0,1253).astype(int)]).any()
                    if not bad: break
                    k_s*=.93; t0+=.045; t2=t0+(1-t0)*t; q,z=np.column_stack([np.interp(t2,t,q0[:,e]) for e in(0,1)]),np.interp(t2,t,zz0); pt=reg.portrait(way(k_s)) if not rise else V.back(q[:,0],q[:,1],z)      # the whole strand shorter, it stays pointed
                if bad: vv.append(0); 
                bare=False
                if rise:      # not over the ear or bare skin
                    X_=reg.world(pt); g_=unit((X_[0]-X_[1])[None])[0]; bare=(np.asarray(H.at(np.stack([X_[0],X_[0]+g_*5,X_[0]+g_*10,X_[1]]),4)[3])<.93).any()
                P=reg.world(pt); y_,k_=S.get('calm',(885.,.5)); P[:,1]=np.minimum(np.where(P[:,1]>y_,y_+(P[:,1]-y_)*k_,P[:,1]),897.); hi=max(hi,P[:,1].max())
                T=np.gradient(P,axis=0); T=unit(T); A=unit(np.cross(T,D if rise else unit(.6*D+.8*np.asarray(H.at(P,4)[1])))); fi=np.radians(R.uniform(-1,1)*S.get('twist',35.)); B=np.cross(T,A); A=A*np.cos(fi)+B*np.sin(fi); hw=np.interp(t,(0,.17,.4,.68,1.),(.0,.38,.8,1.,.12))*bw/2*mm*R.uniform(.8,1.15)*(1. if rise else O_.get('slim',.8)); hw=np.maximum(hw,.05); X=np.stack([P-A*hw[:,None],P+A*hw[:,None]],1).reshape(-1,3)
                if not far and h==2 and tex: tex.append(tex[-1])      # a neighbour in the tuft shares the picture of the strand
                elif not far:      # colour: along the strand, beyond the full hair the strand itself turned over
                    ph=len(l)*4; pw=int(bw*1.15)+6; x0,y0=shelf.get(pw,ph); s_=np.linspace(0,len(l)-1,ph); c_=np.column_stack([np.interp(s_,np.arange(len(l)),l[:,e]) for e in(0,1)]); ins=nd.uniform_filter1d(full[c_[:,1].clip(0,1253).astype(int),c_[:,0].clip(0,1253).astype(int)].astype(np.float32),9); first=int(np.argmax(ins>.95)) if (ins>.95).any() else 0; first=min(first+4,ph-20); r=np.arange(ph); r=np.where(r<first,np.minimum(first+(first-r),ph-1),r); c2=c_[r]; tg=np.gradient(nd.gaussian_filter1d(c_,3.,axis=0),axis=0); tg/=np.maximum(np.linalg.norm(tg,axis=1),1e-6)[:,None]; tg=tg[r]; ac=(np.arange(pw)-pw/2+.5)[None]
                    px_=warm(read(C,(c2[:,:1]-tg[:,1:]*ac).ravel(),(c2[:,1:]+tg[:,:1]*ac).ravel()).reshape(ph,pw,3),pal,full=True); g_r=nd.gaussian_filter1d(gray(px_).mean(1),6.); lo_=.74*np.percentile(g_r,70); px_=px_*(np.maximum(g_r,lo_+.3*(g_r-lo_).clip(None,0))/np.maximum(g_r,1)*np.interp(np.linspace(0,1,ph),(0,.35,1.),(1.03,.97,S.get('shade',.74))))[:,None,None]; a.pixels[y0:y0+ph,x0:x0+pw]=np.dstack([px_.clip(0,255),np.full((ph,pw),255.)]).astype('uint8'); a.mask[max(y0-3,0):y0+ph+3,x0-3:x0+pw+3]=True; tex.append((x0,y0,pw,ph)); DK[(x0,y0)]=float(np.median(g_r))
                x0,y0,pw,ph=tex[j_]; j_+=1
                if bare or DK[(x0,y0)]<S.get('light',92.): continue      # light=: no dark splinters
                ty=y0+.5+t*(ph-1); hx=hw/mm; UV=np.stack([np.column_stack([x0+pw/2-hx,ty]),np.column_stack([x0+pw/2+hx,ty])],1).reshape(-1,2)
                N=unit(H.at(X,4)[1]+.25*D)
                for e in(0,4):      # two pieces of 3 rows x 2 points: shared.py keeps the first, middle and last row of every Fringe part, so they reach the shared model unchanged (r/py/lowcheck.py)
                    x_,n_=X[e:e+6],N[e:e+6]; tri=grid(3,2); tri=tri if (np.cross(x_[tri[:,1]]-x_[tri[:,0]],x_[tri[:,2]]-x_[tri[:,0]])*n_[tri].sum(1)).sum()>0 else tri[:,::-1]; model.add('Fringe',x_,tri,UV[e:e+6],6,n_); n_t+=len(tri)
                    if e==4 and S.get('back_face',1):      # the game draws a face from one side only: the other side as one more, coarser strip
                        k_=[0,1,4,5,8,9]; tri=grid(3,2); x_,n_=X[k_],N[k_]; f_=np.cross(X[4:10][grid(3,2)[:,1]]-X[4:10][grid(3,2)[:,0]],X[4:10][grid(3,2)[:,2]]-X[4:10][grid(3,2)[:,0]]); tri=tri if (f_*N[4:10][grid(3,2)].sum(1)).sum()<=0 else tri[:,::-1]; model.add('Fringe',x_,tri,UV[k_],6,n_); n_t+=len(tri)
                n_s+=1
            print(f'strands {v}{" far" if far else ""}: {j_} ({sum(r>0 for _,_,r in L)} inside), shortened to the limit {len(vv)}')
    print(f'strands: {n_s} with {n_t} triangles, highest {hi:.0f} mm')
