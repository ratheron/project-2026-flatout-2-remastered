"""One skin tone from the face over the neck to arms and hands (setting tone_even in driver.py). Last step of the build, only the picture changes and only its low frequencies (pores, hairs and stubble stay): 
neck  = its own low frequencies, but at the rim of the head those of the skin just above the rim, fading out below it (behind the jaw over a longer way: the shade under the jaw does not belong below the ear); beside and behind the ear even; hue of the face at the same lightness.
arms, hands = moved as a whole to the hue of the face; at the wrist the hand begins with the tone of the arm.
The face is only read. Works on <dir>/<name>.npz, .parts.npz and .png: python tone.py <dir> <name> [<out.png>]"""
import numpy as np
from pathlib import Path
from PIL import Image

A=np.array([[.4124,.2126,.0193],[.3576,.7152,.1192],[.1805,.0722,.9505]])/np.array([.9505,1,1.089]); AI=np.linalg.inv(A)
def lab(c):
    c=np.asarray(c,np.float64)/255; c=np.where(c>.04045,((c+.055)/1.055)**2.4,c/12.92); x=c@A; f=np.where(x>.008856,np.cbrt(x),7.787*x+16/116); return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)
def rgb(l):
    y=(l[...,0]+16)/116; f=np.stack([y+l[...,1]/500,y,y-l[...,2]/200],-1); x=np.where(f>.206893,f**3,(f-16/116)/7.787)@AI; x=x.clip(0,1); return (np.where(x>.0031308,1.055*x**(1/2.4)-.055,12.92*x)*255)
def step(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def blur1(x,s,axis):
    if s<=0: return x
    r=int(3*s+1); k=np.exp(-.5*(np.arange(-r,r+1)/s)**2); k/=k.sum(); y=np.moveaxis(x,axis,0); n=y.shape[0]; P=np.concatenate([y,np.zeros((max(0,1),)+y.shape[1:])]); o=np.zeros_like(y)
    for i,w in zip(range(-r,r+1),k): lo,hi=max(0,-i),min(n,n-i); o[lo:hi]+=w*y[lo+i:hi+i] if hi>lo else 0
    return np.moveaxis(o,0,axis)
def low(x,w,sy,sx):
    """weighted gaussian: x (h,w,c), weights w (h,w)"""
    b=blur1(blur1(w,sy,0),sx,1); return blur1(blur1(x*w[...,None],sy,0),sx,1)/np.maximum(b,1e-6)[...,None],b
def raster(uv,p,t,S,box):
    """place (mm) of every pixel in box (x0,y0,x1,y1) of the skin; nan = nothing"""
    X0,Y0,X1,Y1=box; M=np.full((Y1-Y0,X1-X0,3),np.nan); V=uv*S-.5-[X0,Y0]
    for a,b,c in t:
        P,Q,R=V[a],V[b],V[c]; d=(Q[0]-P[0])*(R[1]-P[1])-(Q[1]-P[1])*(R[0]-P[0])
        if abs(d)<1e-9: continue
        x0,x1=int(max(np.floor(min(P[0],Q[0],R[0])),0)),int(min(np.ceil(max(P[0],Q[0],R[0])),X1-X0-1)); y0,y1=int(max(np.floor(min(P[1],Q[1],R[1])),0)),int(min(np.ceil(max(P[1],Q[1],R[1])),Y1-Y0-1))
        if x1<x0 or y1<y0: continue
        x,y=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1)); s=((x-P[0])*(R[1]-P[1])-(y-P[1])*(R[0]-P[0]))/d; w=((Q[0]-P[0])*(y-P[1])-(Q[1]-P[1])*(x-P[0]))/d; q=1-s-w; k=(s>=-1e-4)&(w>=-1e-4)&(q>=-1e-4); M[y[k],x[k]]=p[a]*q[k][:,None]+p[b]*s[k][:,None]+p[c]*w[k][:,None]
    return M
def spread(M,n=14):
    """places for the painted margin round the charts as well"""
    M=M.copy()
    for _ in range(n):
        h=~np.isfinite(M[...,0])
        for ax,s in((0,1),(0,-1),(1,1),(1,-1)): q=np.roll(M,s,ax); k=h&np.isfinite(q[...,0]); M[k]=q[k]; h=h&~k
    return M

def run(folder,name,cfg,out=None):
    folder=Path(folder); z=np.load(folder/f'{name}.npz'); q=np.load(folder/f'{name}.parts.npz',allow_pickle=True); part=np.repeat([str(x) for x in q['names']],q['verts']); p=z['pos']*1000.; uv=z['uv'].astype(float); t=z['tris']; im=Image.open(folder/f'{name}.png'); I=np.asarray(im.convert('RGBA')).copy(); S=I.shape[0]; k=S/4096
    pt=part[t]; box=lambda s,m=16: tuple(int(v) for v in np.r_[np.maximum(np.floor(uv[t[s]].reshape(-1,2).min(0)*S)-m,0),np.minimum(np.ceil(uv[t[s]].reshape(-1,2).max(0)*S)+m,S)])
    hue=lambda L: np.stack([np.full(L.shape,cfg['a']),cfg['b']+cfg.get('warm',.35)*(68-L).clip(-6,18)],-1)      # hue of the face at the lightness L
    # rim of the head: height by the angle round the axis of the neck, and the skin above it
    neck=(pt=='Neck').all(1); N=p[np.unique(t[neck])]; cz=(N[:,2].min()+N[:,2].max())/2; head=(pt=='Portrait').all(1); _,inv=np.unique(np.round(p*10).astype(int),axis=0,return_inverse=True); inv=inv.ravel(); e=np.sort(inv[t[head]][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); x,c=np.unique(e,axis=0,return_counts=True); r=np.isin(inv,np.unique(x[c==1]))&(part=='Portrait')&(p[:,1]<N[:,1].max()+12); an=np.degrees(np.arctan2(p[r,0],p[r,2]-cz)); o=np.argsort(an); an,ay=an[o],p[r,1][o]
    ang=lambda M: np.degrees(np.arctan2(M[...,0],M[...,2]-cz)); under=lambda M: np.interp(ang(M),an,ay)-M[...,1]
    near=head&((np.interp(np.degrees(np.arctan2(p[:,0],p[:,2]-cz)),an,ay)-p[:,1])[t]>-16).any(1)&(p[t][:,:,1].max(1)<N[:,1].max()+30); B=box(near,0); Hm=raster(uv,p,t[near],S,B); Hc=lab(I[B[1]:B[3],B[0]:B[2],:3]); hd,ha=under(Hm),ang(Hm); ok=np.isfinite(hd)&(hd<-1)&(hd>-7); W=np.arange(-112.5,113,2.5); above=np.full((len(W),3),np.nan)
    def skin(C,lo=.35,hi=.95): g=C[:,0]; return np.median(C[(g>=np.quantile(g,lo))&(g<=np.quantile(g,hi))],0)
    for i,w in enumerate(W):
        s=ok&(np.abs(ha-w)<3)
        if s.sum()>40: above[i]=skin(Hc[s])
    for j in range(3): g=np.isfinite(above[:,j]); above[:,j]=np.interp(W,W[g],above[g,j])
    for sg in(-1,1):      # towards the hairline a soft shade, no dark patch
        r_=above[np.argmin(np.abs(W-95*sg))]; q_=np.nonzero(W*sg>95)[0]; above[q_]=np.where((above[q_,0]<r_[0]-5)[:,None],np.array([r_[0]-5,r_[1],r_[2]+.5]),above[q_])
    above=(above+0)*1.; pad=np.concatenate([above[:1]]*6+[above]+[above[-1:]]*6); above=np.stack([np.convolve(pad[:,j],np.exp(-.5*(np.arange(-6,7)/2.)**2)/np.exp(-.5*(np.arange(-6,7)/2.)**2).sum(),'same')[6:-6] for j in range(3)],1)
    f0=np.array([[(np.exp(-.5*((W-w)/9)**2)*above[:,j]).sum()/np.exp(-.5*((W-w)/9)**2).sum() for j in range(3)] for w in W]); k0=(1-step(np.abs(W),30,50))[:,None]; above=above*(1-k0)+f0*k0
    # neck
    B=box(neck); M=spread(raster(uv,p,t[neck],S,B)); C=lab(I[B[1]:B[3],B[0]:B[2],:3]); h,w_=C.shape[:2]; X=np.abs(ang(M)); d=under(M); fin=np.isfinite(d); X=np.where(fin,X,180); d=np.where(fin,d,0).clip(0); sy,sx=cfg.get('sigma',(9.,18.)); sy*=k; sx*=k
    a0,a1=cfg.get('side',(66.,78.)); hair_from=cfg.get('hair',(114.,122.)); col=np.arange(w_)
    Wg=step(X,a0,a1)[...,None]
    base,_=low(C,np.where(C[...,0]>30,1.,.05),sy,sx); fine=C-base
    # beside and behind the ear the grain comes from clean skin of the neck (a patch, mirrored on and on)
    pa=cfg.get('patch',(48.,70.,24.,46.)); mid=w_//2; k_=fin&(X>pa[0])&(X<pa[1])&(d>pa[2])&(d<pa[3]); k_[:,mid:]=False; yy,xx=np.nonzero(k_); y0,y1,x0,x1=int(np.quantile(yy,.1)),int(np.quantile(yy,.9)),int(np.quantile(xx,.05)),int(np.quantile(xx,.95)); Q=fine[y0:y1,x0:x1].copy(); Q-=Q.mean((0,1)); Q[...,0]=np.where(Q[...,0]<0,-4*np.tanh(-Q[...,0]/4),Q[...,0]); tri=lambda n,m: np.abs((np.arange(n)+m)%(2*m)-m).clip(0,m-1); G=Q[tri(h,y1-y0)][:,tri(w_,x1-x0)]; fine=fine*(1-Wg)+G*Wg
    # lightness by the depth below the rim, taken where the skin is clean; towards the back a little darker
    D=np.arange(0,150,3.); prof=np.full((len(D),3),np.nan); s0=fin&(X>45)&(X<a0)
    for i,v in enumerate(D):
        s=s0&(np.abs(d-v)<3)
        if s.sum()>60: prof[i]=skin(C[s])
    g=np.isfinite(prof[:,0]); i0=np.nonzero(g&(D>=cfg.get('clean',24.)))[0]; full=np.median(prof[i0[:4]],0); prof=np.stack([np.interp(D,D[g],prof[g,j]) for j in range(3)],1); lvl=np.interp(d,D,np.minimum(np.maximum(prof[:,0],full[0]),full[0]+1.5))-cfg.get('back',.12)*(X-a1).clip(0,45)
    T=base.copy(); T[...,0]=base[...,0]*(1-Wg[...,0])+lvl*Wg[...,0]
    reach=np.interp(X,(0,45,62,80,180),cfg.get('reach',(9.,10.,16.,30.,24.))); up=np.stack([np.interp(ang(np.where(fin[...,None],M,0)),W,above[:,j]) for j in range(3)],-1)
    # the band of shade below the rim: bridged between the skin above the rim and the neck below the band
    ends=[]; 
    for j,w in enumerate(W):
        rr=np.interp(abs(w),(0,45,62,80,180),cfg.get('reach',(9.,10.,16.,30.,24.))); s=fin&(np.abs(ang(np.where(fin[...,None],M,0))-w)<3)&(np.abs(d-rr)<2.5); ends.append(np.median(T[s],0) if s.sum()>10 else [np.nan]*3)
    ends=np.array(ends); ends=np.stack([np.interp(W,W[np.isfinite(ends[:,j])],ends[np.isfinite(ends[:,j]),j]) for j in range(3)],1); en=np.stack([np.interp(ang(np.where(fin[...,None],M,0)),W,ends[:,j]) for j in range(3)],-1); f=step(d/reach,0,1); blend=1-step(d/reach,.75,1.1); line=up*(1-f)[...,None]+en*f[...,None]; blend=blend*step(X,*cfg.get('rim_from',(56.,74.))); T=T*(1-blend[...,None])+line*blend[...,None]
    way=step(d,0,cfg.get('hue_reach',22.)); ref=np.median(base[fin&(X<60)&(d>25)&(d<50)],0); move=hue(ref[0])-ref[1:]; side=Wg[...,0]*way; T[...,1:]=(T[...,1:]+move*way[...,None])*(1-side)[...,None]+hue(T[...,0])*side[...,None]
    T,_=low(T,np.ones((h,w_)),2.5*k,5*k); new=T+fine; hair=step(X,*hair_from)*(1-step(blur1(blur1(C[...,0],6*k,0),6*k,1),46,54)); new=new*(1-hair[...,None])+C*hair[...,None]; put=fin[...,None]
    I[B[1]:B[3],B[0]:B[2],:3]=np.where(put,rgb(new).round().clip(0,255),I[B[1]:B[3],B[0]:B[2],:3]).astype(np.uint8); print(f'tone: neck L {np.median(base[fin&(X<90)&(d>8)][:,0]):.0f} -> {np.median(T[fin&(X<90)&(d>8)][:,0]):.0f}, a,b {np.median(base[fin&(X<90)&(d>8)][:,1:],0).round(1).tolist()} -> {np.median(T[fin&(X<90)&(d>8)][:,1:],0).round(1).tolist()}, lifted at the rim below the ear by {float(np.median((T-base)[fin&(X>80)&(X<98)&(d<8)][:,0])):.0f}')
    limbs(I,p,uv,t,pt,cfg,S,k,box,hue); o=Path(out) if out else folder/f'{name}.png'; Image.fromarray(I if im.mode=='RGBA' else I[...,:3]).save(o)

def islands(t,k):
    """triangles k in groups that hang together on the skin (by their points)"""
    v=t[k]; u,inv=np.unique(v,return_inverse=True); f=inv.reshape(-1,3); l=np.arange(len(u))
    while True:
        m=l[f].min(1); n=l.copy()
        for i in range(3): np.minimum.at(n,f[:,i],m)
        n=n[n]
        if (n==l).all(): break
        l=n
    g=l[f[:,0]]; return [k[g==i] for i in np.unique(g)]

def limbs(I,p,uv,t,pt,cfg,S,k,box,hue):
    """arms and hands: moved as a whole to the hue of the face; round the wrist the hand takes the tone of the end of the arm (by the place in space, so the charts fit together)"""
    c=p[t]; arm=np.nonzero(np.isin(pt,('Body','Arms')).all(1)&(np.abs(c[...,0]).min(1)>cfg.get('arm_from',215.))&(c[...,1].min(1)>150))[0]; hand=np.nonzero((pt=='Hands').all(1))[0]
    if not len(hand): return
    def group(k_):
        """boxes that do not overlap: (box, triangles)"""
        G=[(list(box(x,6)),x) for x in islands(t,k_)]; again=True
        while again:
            again=False
            for i in range(len(G)):
                for j in range(i+1,len(G)):
                    a,b=G[i][0],G[j][0]
                    if a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]: G[i]=([min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])],np.r_[G[i][1],G[j][1]]); del G[j]; again=True; break
                if again: break
        return G
    def read(k_):
        o=[]
        for B,x in group(k_):
            M=raster(uv,p,t[x],S,B); C=lab(I[B[1]:B[3],B[0]:B[2],:3]); L,a,b=(C[...,i] for i in range(3)); ch=np.hypot(a,b); sk=((np.degrees(np.arctan2(b,a))>46)&(ch>14)&(ch<46)&(a>5)&(a<27)).astype(float); m=blur1(blur1(sk,4*k,0),4*k,1); cl=(((ch<12)&(L>55))|(a>32)|(b<-5)).astype(float); cl=blur1(blur1(cl,1.2*k,0),1.2*k,1); o.append([B,M,C,step(m,.35,.65)*(1-step(cl,.05,.35))])
        return o
    R,Q=read(arm),read(hand); flat=lambda o: [np.concatenate(x) for x in zip(*[(M[f],C[f],w[f]) for _,M,C,w in o for f in [np.isfinite(M[...,0])]])]; Pa,Ca,wa=flat(R); Ph,Ch,wh=flat(Q); good=(wa>.9)&(Ca[:,0]>50); La=np.median(Ca[good],0); to=np.array([cfg.get('L',La[0]),0,0]); to[1:]=cfg.get('arms',hue(np.array(to[0]))); da=to-La; print(f'tone: arms moved by {da.round(1).tolist()} ({len(R)} charts)'); E=[]
    for s,nm in((-1,'right'),(1,'left')):
        ha=(Ph[:,0]*s>0)&(wh>.9); aa=good&(Pa[:,0]*s>0)
        if not ha.any() or not aa.any(): continue
        end=np.quantile(Pa[:,0][Pa[:,0]*s>0]*s,.999); r=Pa[:,0]*s>end-12; cen=np.median(Pa[r][:,1:],0); an=lambda X: np.arctan2(X[...,1]-cen[0],X[...,2]-cen[1]); lo=np.median(Ch[ha&(Ph[:,0]*s>end+8)&(Ch[:,0]>45)],0); dh=da+np.array(cfg.get('hand',(0,0,.8))); ta,th=an(Pa),an(Ph); V=np.linspace(-np.pi,np.pi,25)[:-1]; near=lambda v: (Pa[:,0]*s>end-45)&(np.abs((ta-v+np.pi)%(2*np.pi)-np.pi)<.2); en=np.array([np.quantile(Pa[near(v)][:,0]*s,.99) if near(v).sum()>20 else np.nan for v in V]); g=np.isfinite(en); en=np.interp(np.arange(24),np.nonzero(g)[0],en[g],period=24); rel=lambda x,a,s=s,en=en: x*s-np.interp((a+np.pi)/(2*np.pi)*24,np.arange(25),np.r_[en,en[0]])
        # what the hand differs at the end of the arm, by the nearest places of both
        rng=np.random.default_rng(1); pick=lambda k_,n: rng.permutation(np.nonzero(k_)[0])[:n]; ia=pick(aa&(rel(Pa[:,0],ta)>-7),4000); ih=pick(ha&(rel(Ph[:,0],th)>0)&(rel(Ph[:,0],th)<6)&(Ch[:,0]>38),3000); at=np.zeros((1,3)); st=np.zeros((1,3))
        if len(ia)>200 and len(ih)>100:
            D2=((Ph[ih][:,None]-Pa[ia][None])**2).sum(-1); W2=np.exp(-.5*D2/3.5**2); ok=W2.sum(1)>2; at=Ph[ih][ok]; st=(W2[ok]@(Ca[ia]+da))/W2[ok].sum(1)[:,None]-(Ch[ih][ok]+dh); m=cfg.get('wrist_most',7.); st=st.clip(-m,m)
        E.append((s,rel,an,dh,at,st)); print(f'tone: {nm} hand moved by {dh.round(1).tolist()}, at the wrist by {np.median(st,0).round(1).tolist()} (5 to 95%: {np.quantile(st,.05,0).round(1).tolist()} to {np.quantile(st,.95,0).round(1).tolist()}) more')
    for o,is_hand in((R,0),(Q,1)):
        for B,M,C,w in o:
            f=np.isfinite(M[...,0]); D=np.full(C.shape,np.nan)
            if not is_hand: D[f]=(da*w[...,None])[f]
            else:
                X=M[f]; Y=np.zeros((len(X),3)); W=w[f][:,None]
                for s,rel,an,dh,at,st in E:
                    k_=X[:,0]*s>0; Y[k_]=(dh*W)[k_]; e=np.nonzero(k_&(rel(X[:,0],an(X))<cfg.get('wrist',22.))&(rel(X[:,0],an(X))>-12))[0]
                    for c0 in range(0,len(e),4000):
                        x=e[c0:c0+4000]; w2=np.exp(-.5*((X[x][:,None]-at[None])**2).sum(-1)/8.**2); b2=w2.sum(1)[:,None]; Y[x]+=(w2@st)/np.maximum(b2,1e-9)*np.minimum(b2/3,1)*((1-step(rel(X[x][:,0],an(X[x])),0,cfg.get('wrist',22.)))[:,None]*W[x])
                D[f]=Y
            for _ in range(int(6*k)):      # the painted margin of the charts as well
                hl=~np.isfinite(D[...,0])
                for ax,s in((0,1),(0,-1),(1,1),(1,-1)): q=np.roll(D,s,ax); kk=hl&np.isfinite(q[...,0]); D[kk]=q[kk]; hl=hl&~kk
            f=np.isfinite(D[...,0])&(np.abs(np.nan_to_num(D)).max(-1)>.05); A_=I[B[1]:B[3],B[0]:B[2],:3]; A_[f]=rgb(C[f]+D[f]).round().clip(0,255).astype(np.uint8)
if __name__=='__main__':
    import sys; sys.path[:0]=[str(Path(__file__).resolve().parents[1]/sys.argv[2]/'work')]; run(sys.argv[1],sys.argv[2],dict(a=17.,b=24.,L=65.5,arms=(16.,24.2)),sys.argv[3])
