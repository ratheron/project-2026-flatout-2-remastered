"""Piecewise registration, padded plate sampling and CPU triangle rasterizer."""
from PIL import Image,ImageFilter,ImageDraw
from surface import *

class Plate:
    def __init__(self,path,sharp=0,erode=0,torso=None):
        im=Image.open(path).convert('RGB')
        self.w,self.h=im.size
        raw=np.array(im).astype(np.int16)
        # Keep fine strands but reject even slightly off-grey AA fringes.
        mask=np.max(abs(raw-raw[0,0]),-1)>16
        # Only grey that is connected to the border is background (faded denim is just as grey).
        plain=mask; mask=~outside(~mask)
        if torso:
            # cloth as grey as the background: the background does not reach into the torso
            z=lambda m,f,k: np.array(Image.fromarray(m.astype('uint8')*255).filter(f(k)))>0; a,b,*o_=torso; k=int((o_[0] if o_ else 16)*self.w/1254)*2+1; w=np.zeros_like(mask); w[a:b]=True; near=mask.copy(); near[:a]=near[b:]=False; q=near
            for _ in range(o_[1] if o_ else 2): q=z(q,ImageFilter.MaxFilter,k)
            for _ in range(o_[1] if o_ else 2): q=z(q,ImageFilter.MinFilter,k)
            mask=mask|(q&w)
            if len(o_)>2 and o_[2]:      # silver sleeves: no background between their upper and lower edge
                c0,lo,hi=o_[2]; C=np.arange(self.w)-c0; R=np.arange(self.h)[:,None]
                for c in(np.nonzero((C>lo)&(C<hi))[0],np.nonzero((C<-lo)&(C>-hi))[0]):
                    m=mask[150:420,c]; t=np.pad(np.where(m.any(0),150+m.argmax(0),420),24,mode='edge'); t=np.min([t[4+j:len(t)-4+j] for j in range(-4,5)],0); t=np.median([t[20+j:len(t)-20+j] for j in range(-20,21)],0); mask[:,c]|=(R>=t)&(R<=np.where(m.any(0),419-m[::-1].argmax(0),0))
        self.mask=mask
        if not erode:
            # portraits: background shows through between loose strands, close to the outline (not the grey of the eyes)
            near=np.array(Image.fromarray((~mask).astype('uint8')*255).resize((self.w//4,self.h//4)).filter(ImageFilter.MaxFilter(21)).resize((self.w,self.h)))>0
            mask=mask&(plain|~near)
            # the grey-ish anti-aliased pixels of loose strands take the colour of the strand next to them
            inner=np.array(Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.MinFilter(7)))>0
            mask=mask&(inner|(np.max(abs(raw-raw[0,0]),-1)>62))
        if erode: mask=np.array(Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.MinFilter(2*erode+1)))>0
        if sharp: im=im.filter(ImageFilter.UnsharpMask(1.35,sharp,2))
        a=np.array(im)
        # Extend silhouette colours along the short axis for oblique projections.
        self.original=a
        x=np.arange(self.w)
        l=np.maximum.accumulate(np.where(mask,x,-10000),1)
        r=np.minimum.accumulate(np.where(mask,x,20000)[:,::-1],1)[:,::-1]
        q=np.where(x-l<r-x,l,r).clip(0,self.w-1)
        rows=np.where(mask.any(1))[0]
        self.data=a[np.arange(self.h)[:,None].clip(rows.min(),rows.max()),q].astype(np.float32); self.base=self.data; self.fine=None
    def finer(self,path):
        """what the enlarged version of the picture (tools/bodyup.sh) shows on top of the picture: read together with it wherever it has not been painted over"""
        im=Image.open(path).convert('RGB'); f=im.size[0]//self.w; self.scale=f; H,W=self.h*f,self.w*f; m=np.asarray(Image.fromarray(self.mask.astype('uint8')*255).filter(ImageFilter.MinFilter(5)).resize((W,H),Image.Resampling.BILINEAR),np.float32)/255; self.fine=np.zeros((H,W,3),np.int8); g=(np.arange(W)+.5)/f-.5
        for r in range(0,H,256): R=np.arange(r,min(r+256,H)); lo=self.plain(g[None],((R+.5)/f-.5)[:,None]); self.fine[R]=((np.asarray(im.crop((0,r,W,R[-1]+1)),np.float32)-lo)*m[R][...,None]).clip(-127,127)
    def clone(self,x0,y0,x1,y1,dx,edge=4):
        """a piece of the picture replaced by the one dx pixels beside it"""
        for A,f in((self.data,1),(self.fine,getattr(self,'scale',1))):
            if A is None: continue
            a,b,c,d,s=(int(q*f) for q in(x0,y0,x1,y1,dx)); w=np.minimum(np.minimum.outer(np.minimum(np.arange(d-b),np.arange(d-b)[::-1]),np.full(c-a,1e9)),np.minimum(np.arange(c-a),np.arange(c-a)[::-1])[None]); w=(w/(edge*f)).clip(0,1)[...,None]; A[b:d,a:c]=(A[b:d,a:c]*(1-w)+A[b:d,a+s:c+s]*w).astype(A.dtype)
    def new(self,x0,y0,x1,y1,rgb,w):
        """a box of the picture (pixels) painted over with rgb at the fine scale, by weight w"""
        f=self.scale; h,b=(y1-y0)*f,(x1-x0)*f; X=(np.arange(x0*f,x1*f)+.5)/f-.5; Y=(np.arange(y0*f,y1*f)+.5)/f-.5; old=self.plain(X[None],Y[:,None])+self.fine[y0*f:y1*f,x0*f:x1*f]; a=old*(1-w[...,None])+rgb*w[...,None]
        s=(slice(y0,y1),slice(x0,x1)); t=w.reshape(y1-y0,f,x1-x0,f).max((1,3))[...,None]>0; self.data=self.data.copy(); self.data[s]=np.where(t,a.reshape(y1-y0,f,x1-x0,f,3).mean((1,3)),self.data[s]); same=self.base is self.data or getattr(self,'moved',None) is None
        if same: self.base=self.data
        k=(slice(y0*f,y1*f),slice(x0*f,x1*f)); self.fine[k]=(a-self.plain(X[None],Y[:,None])).clip(-127,127)
    def cuff(self,rows,tops=(),strip=None,upper=(),lower=(),mirror=1253.,wide=3.5,file=None,tone=(1.,1.,1.)):
        """tops: (from column, to column): above the upper edge of the sleeve the cloth goes on straight up, not the skin of the thumb beside it.
        file: an embroidery that the enlarged picture has torn into wild lines: first the clean leather of the other sleeve, mirrored, in its place, then the strip from the menu portrait between the lines upper and lower [(x,y)...]"""
        f=self.scale; y0,y1=rows
        for a,b in tops:
            for x in range(a,b): m=np.nonzero(self.mask[y0:y1,x])[0]; t=y0+int(m.min())+4; self.data[y0-24:t,x]=self.data[t:t+2,x].mean(0); self.fine[(y0-24)*f:t*f,x*f:(x+1)*f]=0
        if file is None: return
        U,L=np.array(upper,float),np.array(lower,float); x0,x1=int(U[0,0])-8,int(np.ceil(max(U[-1,0],L[-1,0])))+4; X=(np.arange(x0*f,x1*f)+.5)/f-.5; Y=(np.arange(y0*f,y1*f)+.5)/f-.5; up,lo=np.interp(X,U[:,0],U[:,1]),np.interp(X,L[:,0],L[:,1]); V=Y[:,None]; from skin import fblur
        near=((V>up-wide)&(V<lo+wide)&(X>U[0,0]-wide)).astype(np.float32); near=(fblur(near,1.2*f)*1.6-.3).clip(0,1); M=mirror-X[None]; self.new(x0,y0,x1,y1,self.plain(M,V)+self.fine[y0*f:y1*f][:,np.rint((M[0]+.5)*f-.5).astype(int)],near)
        S=np.load(Path(__file__).resolve().parent/file)['strip'].astype(np.float32)*np.array(tone); h,b=S.shape[:2]; end=np.interp(V[:,0],[U[-1,1],L[-1,1]],[U[-1,0],L[-1,0]])[:,None]; u=((X-U[0,0])/(end-U[0,0])*.87+.08)*(b-1); v=(V-up)/np.maximum(lo-up,.3)*(h-1); inside=((V-up)*f+.5).clip(0,1)*((lo-V)*f+.5).clip(0,1)*((X-U[0,0])*f).clip(0,1)*((end-X)*f+.5).clip(0,1)
        thin=np.maximum(h/(np.maximum(lo-up,.3)*f),1.); u,v=np.broadcast_arrays(u,v); u,v=u.clip(0,b-1.01),v.clip(0,h-1.01); out=0
        for d in(-.375,-.125,.125,.375): q=(v+d*thin).clip(0,h-1.01); i,j=u.astype(int),q.astype(int); out=out+mix(mix(S[j,i],S[j,i+1],u-i),mix(S[j+1,i],S[j+1,i+1],u-i),q-j)/4
        self.new(x0,y0,x1,y1,out,inside)
    def undress(self,polys=(),along=(),grain=None,seams=(),rough=.6):
        """things painted on the cloth that are shapes of their own in the model (hanging hair) come off it. Places in pixels of the picture enlarged three times.
        along: (line [(x,y)...], first row, last row, rows further down where the same border is free, from, to beside the line): a border (zip) copied along itself; polys: areas filled evenly from the cloth beside them, with the grain of a free piece of cloth (x0,y0,x1,y1)"""
        from PIL import ImageDraw; from skin import fblur; self.bared=np.zeros((self.h,self.w),bool); sets=[(self.data,1/3.)]+([(self.fine,self.scale/3.)] if self.fine is not None else [])
        def border(line,y0,y1,dy,a,b,fa=5.,fb=5.):       # fa, fb: width of the soft edge at either side
            L=np.array(line,float); at=lambda y: np.interp(y,L[:,1],L[:,0])
            for A,k in sets:
                r=np.arange(int(y0*k),int(y1*k)); xs=np.arange(int((min(at(y0),at(y1))+a)*k)-2,int((max(at(y0),at(y1))+b)*k)+3); Y,X=np.meshgrid((r+.5)/k,(xs+.5)/k,indexing='ij'); o=X-at(Y); u=((at(Y+dy)+o)*k-.5).clip(0,A.shape[1]-1.01); v=((Y+dy)*k-.5).clip(0,A.shape[0]-1.01); i,j=u.astype(int),v.astype(int); q=lambda J,I: A[J,I].astype(np.float32); new=mix(mix(q(j,i),q(j,i+1),u-i),mix(q(j+1,i),q(j+1,i+1),u-i),v-j); w=np.minimum(np.minimum((o-a)/fa,(b-o)/fb),np.minimum(Y-y0,y1-Y)/8.).clip(0,1)[...,None]; s=(slice(r[0],r[-1]+1),slice(xs[0],xs[-1]+1)); A[s]=(A[s]*(1-w)+new*w).astype(A.dtype)
                if k<.5: self.bared[s]|=w[...,0]>.3
        for q in along: border(*q)
        for poly in polys:
            B=self.data.astype(np.float32); im=Image.new('L',(self.w,self.h)); ImageDraw.Draw(im).polygon([(x/3,y/3) for x,y in poly],fill=255); m=np.asarray(im)>0; self.bared|=m; r=np.nonzero(m.any(1))[0]; c=np.nonzero(m.any(0))[0]; s=(slice(r[0]-8,r[-1]+9),slice(c[0]-8,c[-1]+9)); b=B[s]; h=m[s]; cloth=self.mask[s]&~h&(np.ptp(b,axis=-1)<26)&(b.max(-1)>70); w=np.maximum(fblur(cloth.astype(np.float32),1.5),1e-3); base=np.where((w>.15)[...,None],np.stack([fblur(b[...,k]*cloth,1.5) for k in range(3)],-1)/w[...,None],0); know=cloth&(w>.15); low=inpaint(base*know[...,None],know.astype(np.float32)); part=(know|h).astype(np.float32)[...,None]
            low=np.where(know[...,None],base,low)
            for _ in range(900): p=low*part; q=np.pad(p,((1,1),(1,1),(0,0))); n=np.pad(part,((1,1),(1,1),(0,0))); a=(q[2:,1:-1]+q[:-2,1:-1]+q[1:-1,2:]+q[1:-1,:-2])/np.maximum(n[2:,1:-1]+n[:-2,1:-1]+n[1:-1,2:]+n[1:-1,:-2],1); low=np.where(h[...,None],a,low)      # evens out between the edges, only cloth counts there
            x0,y0,x1,y1=grain
            for A,k in sets:
                q=int(round(k*3)); g=(slice(int(y0/3)*q,int(y1/3)*q),slice(int(x0/3)*q,int(x1/3)*q)); G=A[g].astype(np.float32); G=(G-np.stack([fblur(G[...,e],3*q) for e in range(3)],-1))*rough; fold=lambda i,n: np.where(i%(2*n)<n,i%(2*n),2*n-1-i%(2*n)); S=(slice(s[0].start*q,s[0].stop*q),slice(s[1].start*q,s[1].stop*q)); H=np.asarray(Image.fromarray(h.astype('uint8')*255).resize((h.shape[1]*q,h.shape[0]*q),Image.Resampling.BILINEAR),np.float32)/255; H=(fblur(H,1.2*q)*2-1).clip(0,1)[...,None]; yy,xx=np.arange(S[0].start,S[0].stop),np.arange(S[1].start,S[1].stop); fill=G[fold(yy,G.shape[0])[:,None],fold(xx,G.shape[1])[None]]; fill=fill+low if q==1 else fill; A[S]=(A[S]*(1-H)+fill*H).clip(*((0,255) if q==1 else (-127,127))).astype(A.dtype)
        for q in seams: border(*q)       # a seam that goes on over the filled piece
    def keep(self):
        k=getattr(self,'keep_',None)
        if k is None or k[0] is not self.data:
            d=np.abs(self.data-self.base).max(-1)>2.5; d=np.asarray(Image.fromarray(d.astype('uint8')*255).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1)),np.float32)/255; w=1-d; mv=getattr(self,'moved',None); w=np.maximum(w,mv[2]) if mv else w; self.keep_=k=(self.data,w)
        return k[1]
    def __call__(self,x,y):
        c=self.plain(x,y)
        if self.fine is None: return c
        x,y=np.broadcast_arrays(np.asarray(x,np.float32),np.asarray(y,np.float32)); i,j=np.rint(x).astype(int).clip(0,self.w-1),np.rint(y).astype(int).clip(0,self.h-1); w=1.
        if self.data is not self.base:
            w=self.keep()[j,i]; mv=getattr(self,'moved',None)
            if mv: x=x+mv[0][j,i]; y=y+mv[1][j,i]
        f=self.scale; u=((x+.5)*f-.5).clip(0,self.w*f-1.01); v=((y+.5)*f-.5).clip(0,self.h*f-1.01); i,j=u.astype(int),v.astype(int); a=self.fine; q=lambda J,I: a[J,I].astype(np.float32); return c+mix(mix(q(j,i),q(j,i+1),u-i),mix(q(j+1,i),q(j+1,i+1),u-i),v-j)*np.asarray(w)[...,None]
    def plain(self,x,y):
        x,y=np.broadcast_arrays(np.asarray(x,np.float32),np.asarray(y,np.float32))
        x=x.clip(0,self.w-1.01)
        y=y.clip(0,self.h-1.01)
        i,j=x.astype('i'),y.astype('i')
        a=self.data
        return mix(mix(a[j,i],a[j,i+1],x-i),mix(a[j+1,i],a[j+1,i+1],x-i),y-j)
    def opaque(self,x,y):
        return self.mask[np.rint(y).astype(int).clip(0,self.h-1),np.rint(x).astype(int).clip(0,self.w-1)]

def inpaint(a,m):
    """holes (m=0) filled from their surroundings, coarse to fine"""
    A=[a*m[...,None]]; W=[m.astype(np.float32)]
    while min(W[-1].shape)>2:
        x,w=A[-1],W[-1]; h,b=(w.shape[0]+1)//2*2,(w.shape[1]+1)//2*2; x=np.pad(x,((0,h-x.shape[0]),(0,b-x.shape[1]),(0,0))); w=np.pad(w,((0,h-w.shape[0]),(0,b-w.shape[1]))); A.append(x.reshape(h//2,2,b//2,2,3).sum((1,3))/4); W.append(w.reshape(h//2,2,b//2,2).sum((1,3))/4)
    out=np.where(W[-1][...,None]>.02,A[-1]/np.maximum(W[-1],1e-6)[...,None],A[-1].sum((0,1))/max(W[-1].sum(),1e-6))
    for x,w in zip(A[-2::-1],W[-2::-1]):
        i=Image.fromarray; up=np.stack([np.asarray(i(out[...,c].astype(np.float32)).resize((w.shape[1],w.shape[0]),Image.Resampling.BILINEAR)) for c in range(3)],-1); k=np.minimum(w*1.,1)[...,None]; out=x+up*(1-k)
    return out

def skinned(plate,hair,extra=None,clean=19):
    """portrait without the hair that lies over the skin; deep inside the hair the scalp keeps the hair"""
    q=lambda m,f,k: np.array(Image.fromarray((m*255).astype('uint8')).filter(f(k)))/255.
    wide=q(hair>.15,ImageFilter.MaxFilter,clean)>.5; solid=np.array(Image.fromarray((plate.mask*255).astype('uint8')).filter(ImageFilter.MinFilter(7)))>0; bad=wide|~solid|(extra if extra is not None else False); full=inpaint(plate.data,~bad)
    deep=np.array(Image.fromarray(((hair>.5)*255).astype('uint8')).resize((plate.w//4,plate.h//4)).filter(ImageFilter.MinFilter(25)).filter(ImageFilter.GaussianBlur(5)).resize((plate.w,plate.h),Image.Resampling.BILINEAR))/255.
    out=Plate.__new__(Plate); out.__dict__.update(plate.__dict__); soft=np.maximum(np.array(Image.fromarray((bad*255).astype('uint8')).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(5)))/255.*2-1,0); soft=np.maximum(soft,bad); out.data=mix(mix(plate.data,full,soft),plate.data,deep).astype(np.float32); return out

class Registration:
    """Map named image marks to fixed skeleton and fitted geometry, axes in mm."""
    def __init__(self,cfg):
        self.c=cfg
        self.head={v:Plate(cfg.root/('head_'+v+'.png'),30) for v in ('front','left','34','back','rear') if v!='rear' or (cfg.root/'head_rear.png').exists()}
        self.body={v:Plate(cfg.root/('body_'+v+'.png'),35,2,(int(cfg.marks[v]['y']['bottom'])+20,int(cfg.marks[v]['y']['hem'])-4)+((4,1,(cfg.marks[v]['x']['centre'],68,438) if v!='left' else None) if getattr(cfg,'waist',False) else ())) for v in ('front','left','back')}
        for v,P in self.body.items():
            f=Path(__file__).resolve().parent/'cache/bodyup'/f'{cfg.name}_{v}.png'
            if f.exists(): P.finer(f)
            for x0,y0,x1,y1,dx in getattr(cfg,'clone',{}).get(v,()): P.clone(x0,y0,x1,y1,dx)
            if getattr(cfg,'undress',{}).get(v): P.undress(**cfg.undress[v])
            if getattr(cfg,'sleeve_ends',{}).get(v): P.cuff(**cfg.sleeve_ends[v])
        cfg.bared_={v:P.bared for v,P in self.body.items() if hasattr(P,'bared')}
        self.skin=self.head
        self.marks=cfg.marks
        self.axes={}
        for view,m in cfg.marks.items():
            for kind,pairs in m.items():
                a=sorted((cfg.world[k],v) for k,v in pairs.items())
                if kind=='y': self.axes[view,'body']=sorted((cfg.world[k],v) for k,v in pairs.items() if k!='base')
                self.axes[view,kind]=a
    def map(self,view,kind,x): return curve(x,self.axes[view,kind])
    def inv(self,view,kind,y): return curve(y,sorted((b,a) for a,b in self.axes[view,kind]))
    def world(self,d):
        return self.c.origin+np.asarray(d)*self.c.scale
    def portrait(self,p):
        return (p-self.c.origin)/self.c.scale

def fragments(uv,t,batch=155000):
    """Yield texel centres and barycentrics. Batch by bounding-box cost."""
    a,b,c=np.moveaxis(uv[t],1,0)
    lo=np.ceil(np.minimum(np.minimum(a,b),c)-.501).astype(int)
    hi=np.floor(np.maximum(np.maximum(a,b),c)-.499).astype(int)
    width,height=(hi-lo+1).T
    sizes=width*height
    ends=np.cumsum(sizes)
    starts=ends-sizes
    e=b-a
    f=c-a
    det=e[:,0]*f[:,1]-e[:,1]*f[:,0]
    for start in range(0,ends[-1],batch):
        flat=np.arange(start,min(start+batch,ends[-1]))
        tri=np.searchsorted(ends,flat,'right')
        y,x=np.divmod(flat-starts[tri],width[tri])
        x+=lo[tri,0]
        y+=lo[tri,1]
        u=x+.5-a[tri,0]
        v=y+.5-a[tri,1]
        with np.errstate(divide='ignore',invalid='ignore'):
            s=(u*f[tri,1]-v*f[tri,0])/det[tri]
            w=(v*e[tri,0]-u*e[tri,1])/det[tri]
            good=(s>=-1e-6)&(w>=-1e-6)&(s+w<=1.000001)
        if np.any(good):
            yield x[good],y[good],t[tri[good]],s[good],w[good]

class Atlas:
    def __init__(self):
        self.pixels=np.full((4096,4096,4),255,'uint8')
        self.pixels[:,:,:3]=[37,31,29]
        self.mask=np.zeros((4096,4096),bool)
    def paint(self,uv,t,data,shader):
        for x,y,tri,s,w in fragments(uv,t):
            a,b,c=tri.T
            d=data[a]*(1-s-w)[:,None]+data[b]*s[:,None]+data[c]*w[:,None]
            val=shader(d[:,:3],unit(d[:,3:6]),d[:,6:])
            self.pixels[y,x,:val.shape[-1]]=val.clip(0,255).astype('uint8')
            self.mask[y,x]=True
    def place(self,box,picture):
        x,y,r,b=box
        self.pixels[y:b,x:r]=np.asarray(picture.convert('RGBA').resize((r-x,b-y),Image.Resampling.LANCZOS))
        self.mask[y:b,x:r]=True
    def save(self,path):
        # Grow an eight-connected colour border. The transparent fringe is local to cards.
        m=self.mask
        boundary=m & ~np.asarray(Image.fromarray(m.astype('uint8')).filter(ImageFilter.MinFilter(3)),bool)
        y,x=np.nonzero(boundary)
        for step in range(16):
            yy,xx=[],[]
            for u,v in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
                j=(y+v).clip(0,4095)
                i=(x+u).clip(0,4095)
                sel=~m[j,i]
                j,i=j[sel],i[sel]
                self.pixels[j,i,:3]=self.pixels[y[sel],x[sel],:3]
                if step<2: self.pixels[j,i,3]=self.pixels[y[sel],x[sel],3]
                m[j,i]=True
                yy.append(j)
                xx.append(i)
            x,y=np.concatenate(xx),np.concatenate(yy)
        Image.fromarray(self.pixels).save(path,compress_level=2)
