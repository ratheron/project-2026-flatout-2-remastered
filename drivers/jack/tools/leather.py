"""Cloth that faces up (top of the shoulders and of the sleeves). Front and back picture see it edge-on, so whatever they show there is drawn out into waves.
driver.py: top_leather=dict(view='back',at=(x from, to, y from, to),up=(.60,.84)): the light and dark of the pictures stay, softened, and the fine structure comes from this clean, flat piece of a body picture (mm), laid on from above in its real size."""
from surface import *
from skin import fblur
from PIL import Image,ImageFilter

def softened(P,s,dark):
    """light and dark of the cloth without its fine structure; other colours (stripes, shirt, skin) and the background do not run in. Second picture: how much of the surroundings is this cloth"""
    least=lambda m,k: np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MinFilter(k)))>0; D=P.data; fig=least(P.mask,5); own=least(fig&(D.max(-1)<dark[0])&(D.max(-1)-D.min(-1)<dark[1]),5); f=least(fig,5).astype(np.float32)[...,None]; m=own.astype(np.float32)[...,None]; w=fblur(m,s); low=fblur(D*m,s)/np.maximum(w,1e-4); mid=np.median(D[own],0); low=np.where(w<.01,mid,low); share=fblur(m,s*.35)/np.maximum(fblur(f,s*.35),.02); share=np.where(fblur(f,s*.35)<.06,1.,share)
    def like(d): Q=P.__class__.__new__(P.__class__); Q.__dict__.update(P.__dict__); Q.data=np.broadcast_to(d,D.shape).astype(np.float32); Q.base=Q.data; Q.fine=None; Q.__dict__.pop('keep_',None); Q.__dict__.pop('moved',None); return Q
    return like(low),like(share*255)

class Top:
    def __init__(self,cfg,reg,o,pics,b):
        k=cfg.top_leather; self.k=k; self.cfg=cfg; B=pics or reg.body; s=k.get('soft',16.); S={v:softened(P,s*o.s['front'],k.get('dark',(125,34))) for v,P in B.items()}; self.soft={v:q[0] for v,q in S.items()}; self.share={v:q[1] for v,q in S.items()}
        v=k.get('view','back'); x0,x1,y0,y1=k['at']; self.step=.35; X,Y=np.meshgrid(np.arange(x0,x1,self.step),np.arange(y1,y0,-self.step)); a=B[v](o.px(v,X.ravel()),o.py(v,Y.ravel())).reshape(X.shape+(3,)); d=a-fblur(a,k.get('fine',8.)/self.step); self.tile=d.clip(*k.get('clip',(-30,12))); self.tile-=self.tile.mean((0,1)); self.tile*=0 if getattr(cfg,'leather_grain',None) else 1; print('leather from above: piece of %d x %d mm, structure +-%.1f'%(x1-x0,y1-y0,self.tile.std())); self.slope(b)
    def slope(self,b,cell=6.,even=11.):
        """how much the top faces up, from the evened shape seen from above: chest, shoulder piece, body and sleeves have directions of their own, at their borders one would see it"""
        from yoke import heights
        q=np.r_[b['sq'],b['q']]; t=np.r_[b['st'],b['tris'][np.isin(b['part'],(1,2))]+len(b['sq'])]; C0=self.cfg.collar[0]; t=t[q[t][...,1].max(1)>C0-200]; n=normals(q,t); W=self.cfg.world['wrist']; self.gx=np.arange(-W-30,W+31,cell); self.gz=np.arange(-190,191,cell); X,Z=np.meshgrid(self.gx,self.gz); H,_,_=heights(X.ravel(),Z.ravel(),q,n,np.zeros((len(q),1)),t,C0+70); H=H.reshape(X.shape); ok=np.isfinite(H); m=ok.astype(np.float32)[...,None]; H=np.where(ok,H,0.); s=even/cell; w=fblur(m,s)[...,0]; F=np.where(w>.05,fblur(H[...,None],s)[...,0]/np.maximum(w,.05),C0-100); gz,gx=np.gradient(F,cell); self.up=1/np.sqrt(1+gx**2+gz**2); self.top=F; print('  faces up: %d x %d places, %.0f%% of them more than .74, %d without a surface'%(*X.shape,(self.up[ok]>.74).mean()*100,(~ok).sum()))
    def facing(self,p):
        """0..1 how much the place faces up; nothing further down than the top itself (chest and back stand below it)"""
        i=((p[:,0]-self.gx[0])/(self.gx[1]-self.gx[0])).clip(0,len(self.gx)-1.01); j=((p[:,2]-self.gz[0])/(self.gz[1]-self.gz[0])).clip(0,len(self.gz)-1.01); a,b=i.astype(int),j.astype(int); at=lambda T: mix(mix(T[b,a][:,None],T[b,a+1][:,None],i-a),mix(T[b+1,a][:,None],T[b+1,a+1][:,None],i-a),j-b)[:,0]; return at(self.up),1-smooth(at(self.top)-p[:,1],20,42)
    def structure(self,x,z):
        """mirrored again and again, so that no edge shows"""
        h,w,_=self.tile.shape; t=lambda v,n: np.abs((v/self.step)%(2*(n-1))-(n-1)); u,v=t(x+self.k.get('shift',37.),w).clip(0,w-1.01),t(z,h).clip(0,h-1.01); i,j=u.astype(int),v.astype(int); T=self.tile; return mix(mix(T[j,i],T[j,i+1],u-i),mix(T[j+1,i],T[j+1,i+1],u-i),v-j)
    def over(self,hard,soft,share):
        k=self.k; low=self.cfg.collar[0]-k.get('down',170); A_=self.cfg.world['armpit']
        def shade(p,n,attr):
            c=hard(p,n,attr); up,near=self.facing(p); w=smooth(up,*k.get('up',(.60,.84)))*near*smooth(p[:,1]-low-(k.get('down',170)-60)*(1-smooth(np.abs(p[:,0]),A_-60,A_)),0,30)*smooth(n[:,1],.1,.38); K_=k.get('back'); b2=np.zeros(len(p))
            if K_: b_=smooth(p[:,1],K_[0]-K_[1]*np.abs(p[:,0]),K_[0]-K_[1]*np.abs(p[:,0])+K_[2])*smooth(-n[:,2],.15,.45)*(1-smooth(np.abs(p[:,0]),K_[3]-30,K_[3])); w=np.maximum(w,b_); b2=smooth(-n[:,2],.5,.62)      # b2: the steep part takes the structure as seen from behind, crossfaded (never the coordinates: that gives swirls)
            if hasattr(self.cfg,'band_'): w=w*np.where(np.abs(p[:,0])>self.cfg.band_.x0-60,self.cfg.band_.free(p),1.)      # not over the band at the end of the sleeve
            i=np.nonzero(w>.002)[0]
            if not len(i): return c
            s=soft(p[i],n[i],attr[i]); w=w[i]*smooth(share(p[i],n[i],attr[i]).mean(-1)/255,.4,.78); c=np.array(c,np.float32); c[i]=mix(c[i],s*k.get('light',1.)+mix(self.structure(p[i,0],p[i,2]),self.structure(p[i,0],-p[i,1]),b2[i])*k.get('gain',1.),w); return c
        return shade

def calm(cfg,o,B):
    """black leather of the body pictures without its thin pale veins: head_back and head_left show the same jacket with an even grain. Folds and seams stay. leather_grain=dict(thin=mm, seam=, front=mm from the middle, ...)"""
    k=cfg.leather_grain; out={}; F=lambda m,f,n: np.asarray(Image.fromarray(np.asarray(m).clip(0,255).astype('uint8')).filter(f(n))).astype(np.float32); mx,mn=ImageFilter.MaxFilter,ImageFilter.MinFilter
    for v,P in B.items():
        D=P.data; s=float(o.s['front'])*(P.w/B['front'].w); hi=D.max(-1); own=P.mask&(hi<k.get('dark',140))&(hi-D.min(-1)<36); g=D.mean(-1); n=max(int(round(k.get('thin',6.)*s))//2*2+1,3); op=F(F(g,mn,n),mx,n); op=np.minimum(op,g); d=g-op
        line=(F(F(g,mx,5),mn,5)-g)>k.get('seam',17); big=F(F(line*255.,mx,5),mn,5)>0; from_=np.zeros_like(big)
        from scipy import ndimage as nd
        lab,_=nd.label(big,np.ones((3,3))); size=np.bincount(lab.ravel()); box=nd.find_objects(lab); keep=np.zeros(len(size),bool)
        for i,b in enumerate(box): keep[i+1]=np.hypot(b[0].stop-b[0].start,b[1].stop-b[1].start)>k.get('long',90)*s
        seam=F(keep[lab]*255.,mx,9)>0; w=F(own*255.,mn,5)/255; w=np.asarray(Image.fromarray((w*(~seam)*255).astype('uint8')).filter(ImageFilter.GaussianBlur(1.5)),np.float32)/255
        w=w*(np.arange(P.data.shape[0])<float(o.py(v,cfg.world['hem']))-6)[:,None]      # not the jeans
        if v=='front': w=w*smooth(np.abs(np.arange(P.w)-o.x0['front'])/s,k.get('front',118),k.get('front',118)+20)[None]
        m=float(np.median(d[own&~seam])) if own.any() else 0; to=np.minimum(g,fblur(op,1.5)+m+k.get('left',2.)); q=np.where(g>1,to/np.maximum(g,1),1.); Q=P.__class__.__new__(P.__class__); Q.__dict__.update(P.__dict__); Q.__dict__.pop('keep_',None); Q.data=(D*(1+(q-1)*w)[...,None]).astype(np.float32); out[v]=Q
        print(f'leather {v}: {n} px, veins {np.percentile(d[own&~seam],[50,90,99]).round(1)} above the ground, seams {seam[own].mean():.0%}')
    return out

class Grain:
    """fine grain of the leather from a head picture, laid on every black piece of the jacket in its real size: grain=dict(view=, rows=, cols=), gain="""
    def __init__(self,cfg,reg):
        k=cfg.leather_grain; self.k=k; self.low=cfg.world['hem']; P=reg.head[k.get('view','back')].data; (r0,r1),(c0,c1)=k['rows'],k['cols']; a=P[r0:r1,c0:c1]; d=a-fblur(a,k.get('fine',7.)); d=d-d.mean((0,1)); d=fblur(d,.6); mm=abs(float(cfg.scale[0])); self.step=mm; n=self.n=640; h=min(r1-r0,c1-c0)//2*2; e=np.hanning(h+2)[1:-1]; win=np.outer(e,e)[...,None]; rng=np.random.default_rng(5); T=np.zeros((n,n,3),np.float32); W=np.zeros((n,n,1),np.float32)
        for y in range(0,n,h//2-1):
            for x in range(0,n,h//2-1):
                i,j=rng.integers(0,d.shape[0]-h+1),rng.integers(0,d.shape[1]-h+1); q=d[i:i+h,j:j+h]; q=q[:,::-1] if rng.random()<.5 else q; I=np.ix_((y+np.arange(h))%n,(x+np.arange(h))%n); T[I]+=q*win; W[I]+=win**2
        self.tile=T/np.sqrt(np.maximum(W,1e-6)); self.tile=self.tile.mean(-1,keepdims=True)*np.array([1.,1.,1.04],np.float32); print('grain of the leather: +-%.1f'%self.tile.std())
    def at(self,u,v):
        n=self.n; u,v=np.mod(u/self.step,n),np.mod(v/self.step,n); i,j=u.astype(int),v.astype(int); f,g=(u-i)[:,None],(v-j)[:,None]; T=self.tile; i1,j1=(i+1)%n,(j+1)%n; i,j=i%n,j%n; return (T[j,i]*(1-f)+T[j,i1]*f)*(1-g)+(T[j1,i]*(1-f)+T[j1,i1]*f)*g
    def over(self,sh):
        def shade(p,n,attr):
            c=np.array(sh(p,n,attr),np.float32); hi=c.max(-1); w=smooth(-hi,-130,-100)*smooth(-(hi-c.min(-1)),-38,-26)*smooth(p[:,1],self.low,self.low+12); i=np.nonzero(w>.01)[0]
            if not len(i): return c
            q,a=p[i],np.abs(n[i])**6; a=a/np.maximum(a.sum(1),1e-9)[:,None]; g=self.at(q[:,0],-q[:,1])*a[:,2:3]+self.at(q[:,0],q[:,2])*a[:,1:2]+self.at(q[:,2],-q[:,1])*a[:,:1]; c[i]+=g*(self.k.get('gain',1.)*w[i])[:,None]; return c
        return shade
