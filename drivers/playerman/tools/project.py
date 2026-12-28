"""Piecewise registration, padded plate sampling and CPU triangle rasterizer."""
from PIL import Image,ImageFilter,ImageDraw
from surface import *

class Plate:
    def __init__(self,path,sharp=0,erode=0,torso=None,bands=()):
        im=Image.open(path).convert('RGB')
        self.w,self.h=im.size
        raw=np.array(im).astype(np.int16)
        # Keep fine strands but reject even slightly off-grey AA fringes.
        mask=np.max(abs(raw-raw[0,0]),-1)>16
        # Only grey that is connected to the border is background (faded denim is just as grey).
        plain=mask; mask=~outside(~mask)
        if torso:
            # cloth as grey as the background: the background does not reach into the torso
            z=lambda m,f,k: np.array(Image.fromarray(m.astype('uint8')*255).filter(f(k)))>0; a,b=torso; k=int(16*self.w/1254)*2+1; w=np.zeros_like(mask); w[a:b]=True; near=mask.copy(); near[:a]=near[b:]=False; q=near
            for _ in range(2): q=z(q,ImageFilter.MaxFilter,k)
            for _ in range(2): q=z(q,ImageFilter.MinFilter,k)
            mask=mask|(q&w)
        for x0,x1,y0,y1 in bands:       # stripes across a sleeve as grey as the background: filled between the edges of the cloth on both sides of them
            e=[(y0+r.min(),y0+r.max()) for r in(np.nonzero(mask[y0:y1,x])[0] for x in(x0,x1))]; f=np.linspace(0,1,x1-x0+1); Y=np.arange(self.h)[:,None]; mask[:,x0:x1+1]|=(Y>=e[0][0]*(1-f)+e[1][0]*f)&(Y<=e[0][1]*(1-f)+e[1][1]*f)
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
        self.body={v:Plate(cfg.root/('body_'+v+'.png'),35,2,(int(cfg.marks[v]['y']['bottom'])+20,int(cfg.marks[v]['y']['hem'])-4),getattr(cfg,'grey_bands',{}).get(v,())) for v in ('front','left','back')}
        for v,P in self.body.items():
            f=Path(__file__).resolve().parent/'cache/bodyup'/f'{cfg.name}_{v}.png'
            if f.exists(): P.finer(f)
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
            if getattr(self,'after',None) is not None and val.shape[-1]==3: val=self.after(d[:,:3],unit(d[:,3:6]),val)      # cloth.py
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
