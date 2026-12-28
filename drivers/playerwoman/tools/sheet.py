"""Hair of the pictures as bent sheets on the grown hair: a sheet lies on the surface where that faces its picture and leaves it where the surface turns away (not steeper than `slope`),
so that the tufts at temples and crown stand off exactly as in the picture. Its edge is the edge of the hair in the picture. One sheet each from head_front and head_back, two from head_left (the far side mirrored).

driver.py: tufts=dict(sheet=dict(front=dict(...),left=dict(...),back=dict(...))), every one with: box=place in the atlas, centre=(px, row), from_/to=angles (degrees, 0 = right in the picture, 90 = up), low=last row,
start=share of the radius where it begins, lift=mm, slope, angles, steps, edge=share of hair at which a texel is kept, inner=px it begins inside of the hair at the forehead

With only=1 and rows=1 there is no bent sheet, only the row of tips of scales.py (what the female player uses now). unmix(reg,view): takes the background out of the colours of the hair near its outline (tufts['unmix'])."""
from surface import *
from PIL import Image
from scipy import ndimage as nd
from scipy.ndimage import map_coordinates as mc
from skin import matte,read,classes
from project import inpaint
mm=.2506

class View:
    """picture (column, row, height towards the viewer) <-> portrait point"""
    def __init__(self,c,v,far=False):
        self.c,self.v,self.sg=c,v,(-1 if v=='left' and not far else 1); self.Y=np.arange(-200.,1500.); T=dict(left=getattr(c,'side_y',None),back=getattr(c,'rear_y',None)).get(v); self.R=self.Y if v=='front' else curve(self.Y,T)
        if v!='front':      # above the first row of the table it goes on (there it was flat before: points above it landed far up)
            k0,k1=np.asarray(T,float)[:2]; s=np.clip((k1[1]-k0[1])/(k1[0]-k0[0]),.9,1.1); self.R=np.where(self.Y<k0[0],k0[1]+(self.Y-k0[0])*s,self.R)
    def to(self,d):
        x,y,z=d.T; c=self.c; r=np.interp(y,self.Y,self.R)
        if self.v=='front': from portrait import front_x; return front_x(c,x,y,z),r,z
        return (z,r,x*self.sg) if self.v=='left' else (c.back_axis-x,r,-z)
    def back(self,u,r,w):
        c=self.c; y=np.interp(r,self.R,self.Y)
        if self.v=='left': return np.stack([w*self.sg,y,u],-1)
        if self.v=='back': return np.stack([c.back_axis-u,y,-w],-1)
        ax=c.skull_axis; zz=curve(w.ravel(),c.like['z']).reshape(w.shape) if hasattr(c,'like') else w; return np.stack([u-ax-(curve(y.ravel(),c.front_axis).reshape(y.shape)-ax)*smooth(zz,620,905),y,w],-1)
    def toward(self): return np.array(dict(front=(0,0,1.),left=(self.sg,0,0.),back=(0,0,-1.))[self.v])

def limit(c,v):
    """largest height towards the viewer at every portrait row, from the outline of the hair in the picture that shows it from the side"""
    from tufts import envelope
    Y=np.arange(1254.); e=envelope(c,'left' if v!='left' else 'front',31,27); q=np.full(1254,-1e4)
    for i,o in enumerate(e[:1254]):
        j=np.nonzero(o)[0]
        if len(j): q[i]=dict(front=j.max(),back=-j.min(),left=min(c.skull_axis-j.min(),j.max()-c.skull_axis))[v]
    g=np.nonzero(q>-9e3)[0]; q=np.interp(np.arange(1254),g,q[g]); q=nd.minimum_filter1d(nd.gaussian_filter1d(q,3),5); return np.interp(curve(Y,c.side_y) if v!='left' else Y,Y,q)

def colours(reg,v,S,light,cx,yy,xx):
    """hair of the picture without the grey behind it, carried on beyond its edge"""
    c=reg.c; I=reg.head[v].original.astype(np.float32); bg=np.median(np.concatenate([I[:40,:60].reshape(-1,3),I[:40,-60:].reshape(-1,3)]),0); mk=np.asarray(matte(c.name,v),np.float32)[...,None]; F_=np.where(mk>.97,I,(I-(1-mk)*bg)/np.maximum(mk,.3)); lo_=nd.minimum_filter(np.where(mk>.9,I,255.),(15,15,1)); hi_=nd.maximum_filter(np.where(mk>.9,I,0.),(15,15,1)); has=hi_>lo_; F_=np.where(has,np.clip(F_,lo_,hi_),F_)
    free=nd.binary_dilation((np.abs(I-bg).max(-1)<14)&(mk[...,0]<.05),iterations=34)&~nd.binary_dilation(np.isin(classes(c.name,v),(2,3,5)),iterations=14); skin=np.isin(classes(c.name,v),(3,))&~free&~((np.abs(xx-cx)>S.get('ear',(250,512))[0])&(yy>S.get('ear',(250,512))[1])); C=inpaint(np.where(free[...,None],F_,I),((mk[...,0]>np.where(free,.5,.7))|skin).astype(np.float32))
    # near the edge the hue is that of the full hair further in: grey of the background has got into the tips
    full=nd.binary_erosion((mk[...,0]>.97)&(classes(c.name,v)==1),iterations=3).astype(np.float32); g=lambda A,q=9.: nd.gaussian_filter(A,q); W=g(full)+1e-4; L_=lambda A: A@np.array([.35,.45,.2],np.float32); lum=L_(I); lt=smooth(lum,90.,170.)*full; Wl=g(lt,14.)+1e-4; hue=np.stack([g(I[...,i]*lt,14.) for i in range(3)],-1)/Wl[...,None]; hue=hue/np.maximum(L_(hue),1)[...,None]; near=(1-smooth(nd.distance_transform_edt(mk[...,0]>.6),6.,26.))*free*smooth(Wl,.002,.02)*smooth(L_(C),70.,140.); C=C*(1-near[...,None])+(L_(C)[...,None]*hue)*near[...,None]
    C=light(C); C=(C+S.get('crisp',.3)*(C-nd.gaussian_filter(C,(7,7,0)))).clip(4,255); g_=C.mean(-1); return C*(np.minimum(g_,205+(g_-205)*.35)/np.maximum(g_,1))[...,None]*np.array(S.get('tone',(1,1,1.))),mk,free,skin,I

def unmix(reg,v):
    """the picture itself: near the outline of the hair without the grey behind it (before it is painted on the head)"""
    yy,xx=np.mgrid[0:1254,0:1254]; h=reg.head[v]; C,mk,free,_,_=colours(reg,v,dict(crisp=0.),lambda q:q,627,yy,xx); import strands; C=strands.pure(h.original.astype(np.float32),mk[...,0],classes(reg.c.name,v)) if reg.c.tufts.get('strands') or reg.c.tufts.get('spikes') else C; m=mk[...,0]; h.data=h.data.astype(np.float32); k=(1-smooth(nd.distance_transform_edt(m>.6),5.,22.))*nd.gaussian_filter(nd.binary_dilation(free,iterations=8).astype(np.float32),4.)*(nd.maximum_filter(m,9)>.3); h.data=(h.data*(1-k[...,None])+C*k[...,None]).astype(np.float32); print('unmixed',v,round(float((k>.5).mean()),3))

def one(model,reg,H,v,S,light,far=False,texture=None,shelf=None):
    v=S.get('view',v); c=reg.c; a=model.atlas; V=None if S.get('turn_') else View(c,v,far)
    if V is None: import scales; V=scales.Turned(reg,v,S,far)
    m=nd.gaussian_filter(matte(c.name,v).astype(np.float32),.7); lift=S.get('lift',3.)/mm; sl=S.get('slope',(1.,1.)); cx,cy=S['centre']; low=S['low']
    # height of the surface as this picture sees it, 2 px a cell
    u,r_,w=V.to(reg.portrait(H.P)); k=(H.N@V.toward())>.05; Z=np.full((627,627),-1e4,np.float32); np.maximum.at(Z,((r_[k]/2).clip(0,626).astype(int),(u[k]/2).clip(0,626).astype(int)),w[k])
    if S.get('skin'):      # where it begins on the bare skin: the head itself
        hd=[q for n_,q in model.parts if n_=='Portrait'][-1]; q0,t0,n0=np.asarray(hd['pos'])*1000,np.asarray(hd['tris']),np.asarray(hd['normal']); g_=np.random.default_rng(3).dirichlet([1,1,1],24); X_=np.einsum('kc,tcd->tkd',g_,q0[t0]).reshape(-1,3); f_=np.einsum('kc,tcd->tkd',g_,n0[t0]).reshape(-1,3)@V.toward()>.05; u,r_,w=V.to(reg.portrait(X_[f_])); np.maximum.at(Z,((r_/2).clip(0,626).astype(int),(u/2).clip(0,626).astype(int)),w)
    Z=nd.grey_closing(Z,size=(5,5)); Z[Z<-9e3]=np.nan
    depth=lambda x,y: np.where((x>0)&(x<1252)&(y>0)&(y<1252),Z[(y/2).clip(0,626).astype(int),(x/2).clip(0,626).astype(int)],np.nan)
    # hair in the picture down to a ragged row; one piece
    yy,xx=np.mgrid[0:1254,0:1254]; hair=(m>.45)&(yy<low+14*np.sin(xx*.33)+9*np.sin(xx*.81+1)); lab,_=nd.label(hair); hair=lab==np.bincount(lab.ravel())[1:].argmax()+1
    n,q=S.get('angles',44),S.get('steps',7); th=np.radians(np.linspace(S.get('from_',-30.),S.get('to',210.),n)); r=np.arange(30,620,2.); X=cx+r[None]*np.cos(th)[:,None]; Y=cy-r[None]*np.sin(th)[:,None]; on=hair[Y.clip(0,1253).astype(int),X.clip(0,1253).astype(int)]&(X>0)&(X<1253)&(Y>0)&(Y<1253)
    first=np.array([r[o][0] if o.any() else np.nan for o in on]); last=np.array([r[o][-1] if o.any() else np.nan for o in on]); ok=np.isfinite(first)&(last-first>16); th,X,Y,first,last=th[ok],X[ok],Y[ok],first[ok],last[ok]; own=first.copy()
    top=smooth(np.sin(th),.35,.75); last=nd.maximum_filter1d(last,3)+6; first=np.maximum(nd.minimum_filter1d(first,3)-6-S.get('skin',0.)*1.7+top*S.get('inner',0.),nd.gaussian_filter1d(last,2.)*S.get('start',0.)); G=[]
    for t_,x,y,f,l,o_ in zip(th,X,Y,first,last,own):
        slope=sl[0]+(sl[1]-sl[0])*smooth(np.sin(t_),.2,.75)      # at the sides .. at the top
        z=depth(x,y); near=(r>f-14)&(r<f+30)&np.isfinite(z); g=np.nanmax(z[near]) if near.any() else np.nan; run=np.nan; out=np.full(len(r),np.nan)
        for i,rr in enumerate(r):
            if rr<f-4: continue
            up=lift*(.2+.8*min(max(rr-f,0)/30.,1)); s=z[i]+up if np.isfinite(z[i]) else -1e4
            if S.get('skin') and rr<o_+S.get('hug',14.) and np.isfinite(z[i]): run=out[i]=s; continue      # up to the hairline it follows the head
            run=max(s,run-slope*2.) if np.isfinite(run) else (g+up if np.isfinite(g) else s); out[i]=run
        if S.get('fin'):       # only the tufts beyond the outline: from inside of the head out along its middle, seen from the front or from behind it is only an edge
            g_=np.nonzero(np.isfinite(z)&(r<l+40))[0]; r2=r[g_[-1]] if len(g_) else l; r2=min(r2,l-8.); f=max(r2-S.get('root',26.),60.); d_=r-r2; out=np.where(d_<0,S['fin']-d_*.4,S['fin']+d_*S.get('splay',.45)); out[r<f-4]=np.nan
        e=f+(l-f)*np.linspace(0,1,q)**.9; k=np.isfinite(out); G.append(np.column_stack([np.interp(e,r,x),np.interp(e,r,y),np.interp(e,r[k],out[k])]))
    if S.get('rows'):
        import scales
        if texture is None: C,mk,free,skin,I=colours(reg,v,S,light,cx,yy,xx); lu=C.mean(-1); hp=nd.gaussian_filter(lu,1.6)-nd.gaussian_filter(lu,9.); hp=np.tanh(1.3*hp/(hp[hair].std()+1e-6)); m_=np.where(nd.binary_dilation(hair,iterations=2),m,0.)
        else: C=hp=m_=None
        zn=scales.zone(depth,X,Y,r,own,last,S.get('turn',1.1)); st=scales.build(model,reg,H,V,S,shelf,far,C,m_,hp,th,X,Y,r,own,last,zn,None if texture is None else texture[1])
        if S.get('only'): return (lambda X_,by=1.: False),(None,st)
        last=np.minimum(last,zn[0]+S.get('over',26.)); G=[]
        for t_,x,y,f,l,o_ in zip(th,X,Y,first,last,own):      # the sheet itself only as far as the surface faces the picture
            z=depth(x,y); g=np.isfinite(z); z=np.interp(r,r[g],z[g]); e=f+(l-f)*np.linspace(0,1,q)**.9; up=lift*(.2+.8*((e-f)/30.).clip(0,1)); j_=np.interp(l-S.get('over',26.),r,z); G.append(np.column_stack([np.interp(e,r,x),np.interp(e,r,y),np.maximum(np.interp(e,r,z)+up,np.where(e>l-S.get('over',26.),j_+up-S.get('tilt',.15)*(e-l+S.get('over',26.)),-1e4))]))
    G=np.array(G); G[...,2]=nd.gaussian_filter1d(np.maximum(G[...,2],np.nanmin(Z)),1.,axis=0)
    G[...,2]+=np.random.default_rng(11).normal(0,1,G.shape[:2])*S.get('rough',3.)*np.linspace(0,1,q)[None]**2; y_=np.interp(G[...,1],V.R,V.Y); lim=np.interp(y_,np.arange(1254),limit(c,v)); hold=(np.sin(th)[:,None]>.5)&(np.arange(q)[None]>1)&(not S.get('fin')); G[...,2]=np.where(hold,np.minimum(G[...,2],np.maximum(lim-4,S.get('least',-1e4))),G[...,2])
    # texture: the picture itself, the colour of the hair carried on beyond its edge
    if texture is None:
        x0,y0,x1,y1=int(G[...,0].min())-2,max(int(G[...,1].min())-2,0),int(G[...,0].max())+3,int(G[...,1].max())+3; l,t,b_r,b=S['box']; sc=min((b_r-l)/(x1-x0),(b-t)/(y1-y0),1.3); w_,h_=int((x1-x0)*sc),int((y1-y0)*sc)
        if not S.get('rows'): C,mk,free,skin,I=colours(reg,v,S,light,cx,yy,xx)
        thr=np.full(m.shape,S.get('edge',.45),np.float32)
        if S.get('inner'): a_=np.arctan2(cy-yy,xx-cx); a_=np.where(a_<-np.pi/2,a_+2*np.pi,a_); f_=np.interp(a_,th,own); thr=np.where((np.hypot(xx-cx,yy-cy)<f_+34)&(np.sin(a_)>.5),.85,thr)      # at the forehead only full hair: single ones are painted on the skin below
        cut=lambda A: np.asarray(Image.fromarray(A.astype(np.float32)).crop((x0,y0,x1,y1)).resize((w_,h_),Image.Resampling.LANCZOS)); T=np.stack([cut(C[...,i]) for i in range(3)],-1); al=cut(np.where(nd.binary_dilation(hair,iterations=2),m,0.))>cut(thr)
        if S.get('skin'):      # where the hair borders on the face the picture goes on a little: fine hairs with the skin between them, no hard edge
            no=nd.gaussian_filter(np.random.default_rng(2).normal(0,1,m.shape),2.5); no/=no.std(); d_=nd.distance_transform_edt(~(hair&(m>.45))); al|=cut(((d_<S['skin']*(1+.45*no)*(1-smooth(yy,425,470)))&(skin&((mk[...,0]>.03)|(d_<5))|(mk[...,0]>.02)&~free&(np.abs(xx-cx)<S.get('ear',(250,512))[0]))&(yy<low-6)).astype(np.float32))>.5
        if S.get('skin'): al&=~(cut(nd.binary_dilation(np.isin(classes(c.name,v),(3,))&(np.abs(xx-cx)>S.get('ear',(250,512))[0])&(yy>S.get('ear',(250,512))[1]),iterations=4).astype(np.float32))>.4)      # nothing of the ears
        a_=np.arctan2(cy-yy,xx-cx); a_=np.where(a_<-np.pi/2,a_+2*np.pi,a_); rr=np.hypot(xx-cx,yy-cy)
        if S.get('skin'):      # low at the temple the head turns away: there the side picture on the head shows the edge, the sheet begins further out and runs out in strands
            lu=C.mean(-1); hp=nd.gaussian_filter(lu,1.6)-nd.gaussian_filter(lu,9.); hp=np.tanh(1.3*hp/(hp[hair].std()+1e-6)); t_=smooth(yy,S['temple'][0],S['temple'][1]); al&=cut(((t_<=0)|(rr>np.interp(a_,th,own)+t_*S['temple'][2]*(1-.55*hp))).astype(np.float32))>.5
        teeth=lambda q_,n_,seed: np.interp(q_,np.arange(n_*2+1)/(n_*2),np.where(np.arange(n_*2+1)%2,1.,0.)*np.random.default_rng(seed).uniform(.35,1.,n_*2+1))
        if S.get('start') and not S.get('fin'): f_=np.interp(a_,th,first); sp=(a_-th[0])/(th[-1]-th[0]); lu=C.mean(-1); hp=nd.gaussian_filter(lu,1.6)-nd.gaussian_filter(lu,9.); hp=np.tanh(1.3*hp/(hp[hair].std()+1e-6)); rag=(rr>f_+S.get('teeth',70.)*(.5-.5*hp))&(sp>.004+.07*teeth((rr/600).clip(0,1),30,5))&(sp<1-(.004+.07*teeth((rr/600).clip(0,1),30,7))); al=al&(cut(rag.astype(np.float32))>.5)      # where it begins on the hair it runs out in points
        if S.get('rows'):      # it ends in points along the light strands on the first row of tufts
            lu=C.mean(-1); hp_=nd.gaussian_filter(lu,1.6)-nd.gaussian_filter(lu,9.); hp_=np.tanh(1.3*hp_/(hp_[hair].std()+1e-6)); al&=cut((rr<np.interp(a_,th,last)-S.get('over',26.)*(.5-.5*hp_)-2).astype(np.float32))>.5
        al=nd.binary_opening(al,np.ones((3,3))); lab,_=nd.label(al); size=np.bincount(lab.ravel()); al=(size[lab]>400)&al
        a.pixels[t:t+h_,l:l+w_]=np.dstack([T.clip(0,255),al*255.]).astype('uint8'); a.mask[t-4:t+h_+4,l-4:l+w_+4]=True; texture=(l,t,x0,y0,sc,(x1,y1))
    l,t,x0,y0,sc,(x1,y1)=texture; P=reg.world(V.back(G[...,0],G[...,1],G[...,2]).reshape(-1,3)).reshape(G.shape); y0_,k_=S.get('calm',(878.,.5)); P[...,1]=np.where(P[...,1]>y0_,y0_+(P[...,1]-y0_)*k_,P[...,1]); P[...,1]=np.minimum(P[...,1],S.get('roof',897.)); UV=np.stack([l+(G[...,0]-x0)*sc,t+(G[...,1]-y0)*sc],-1)
    D=V.toward(); side=np.cross([0,1.,0],D)*(-1 if far else 1); M=unit(.7*D[None]+(.25+.35*np.sin(th).clip(0,1))[:,None]*np.array([[0,1.,0]])+.5*np.cos(th)[:,None]*side[None]); M=np.repeat(M[:,None],q,1); p=P.reshape(-1,3)
    if S.get('skin'): N_=H.at(P[:,:3])[1]; k_=np.array([0,0,.55])[None,:,None]; M[:,:3]=unit(N_*(1-k_)+M[:,:3]*k_)      # at the skin in the light of the skin
    T_=grid(*P.shape[:2]); f=np.cross(p[T_[:,1]]-p[T_[:,0]],p[T_[:,2]]-p[T_[:,0]])@D; T_=T_ if np.median(f)>0 else T_[:,::-1]
    keep=[]
    for tr in T_: q_=UV.reshape(-1,2)[tr]; lo=np.floor(q_.min(0)).astype(int).clip(0,4095); hi=np.ceil(q_.max(0)).astype(int)+1; keep.append((a.pixels[lo[1]:hi[1],lo[0]:hi[0],3]>0).any())
    T_=T_[np.array(keep)]; pt,Tn=np.unique(T_,return_inverse=True); model.add('Fringe',p[pt],Tn.reshape(-1,3),UV.reshape(-1,2)[pt],6,M.reshape(-1,3)[pt]); print(f'sheet {v}{" far" if far else ""}: {len(T_)} triangles, picture {x0}..{x1} x {y0}..{y1} at {sc:.2f}, stands off up to {np.nanmax((G[...,2]-depth(G[...,0],G[...,1]))[:,1:])*mm:.0f} mm, highest {P[...,1].max():.0f} mm')
    # what lies in front of it?
    F=np.full((627,627),-1e4,np.float32); g2=np.meshgrid(np.linspace(0,len(G)-1,len(G)*8),np.linspace(0,q-1,q*12),indexing='ij'); d3=[mc(G[...,k_],g2,order=1).ravel() for k_ in range(3)]; np.maximum.at(F,((d3[1]/2).clip(0,626).astype(int),(d3[0]/2).clip(0,626).astype(int)),d3[2]); F=nd.grey_closing(F,size=(3,3)); inside=nd.binary_dilation(hair[::2,::2],iterations=2)
    def front(X,by=1.): u,r_,w=V.to(reg.portrait(X.reshape(-1,3))); i,j=(r_/2).clip(0,626).astype(int),(u/2).clip(0,626).astype(int); return bool((inside[i,j]&(w>F[i,j]-by/mm)&(F[i,j]>-9e3)).any())
    return front,texture

def build(model,reg,H,S,light,places=None):
    tests=[]; shelf=None
    if places: import scales; shelf=scales.Shelf(places)
    for v in('left','front','back','quiff','nape','34','rear'):
        if v in S:
            f,T=one(model,reg,H,v,S[v],light,shelf=shelf); tests.append(f)
            if S[v].get('view',v) in('left','34','rear'): f,_=one(model,reg,H,v,S[v],light,True,T,shelf); tests.append(f)
    return (lambda X: True) if places else (lambda X: any(f(X) for f in tests))
