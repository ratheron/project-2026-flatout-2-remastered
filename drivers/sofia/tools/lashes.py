"""The long upper lashes of the front picture lie flat on the skin between lid and brow and break into zigzag lines from the side. This takes them out of the paint; no point moves.

driver.py: lashes_off={side:dict(arc=((x,y),...),top=((x,y),...),corner=((x,y),...),grain=(x0,y0,x1,y1))}, texels of the 4096 skin; side -1 = her right eye.
  arc     the dark line on top of the painted lid, from corner to corner; some points are enough, it is snapped to the line
  top     how far up the strokes go, below the hairs of the brow
  corner  the dark line that runs from the inner corner of the eye down over the cheek
  keep    (from, to) mm: other lengths for this eye
  grain   a clean place of the eyeshadow without a single hair (may be the one beside the other eye), its fine grain goes over the new skin
How the strokes are found: closing (first the brightest, then the darkest value within 4 texels) removes everything that is dark and thin, the wide eyeshadow stays; closing minus picture = strokes, and the arc."""
import numpy as np
from skin import fblur
from surface import smooth

LUMA=np.float32([.3,.59,.11])
def rolled(a,r,f):
    p=np.pad(a,r,mode='edge'); o=a
    for y in range(-r,r+1):
        for x in range(-r,r+1):
            if x*x+y*y<=r*r+.5: o=f(o,p[r+y:r+y+a.shape[0],r+x:r+x+a.shape[1]])
    return o
def strokes(c,r=4):
    """how much darker than its surroundings a thin line is"""
    g=(c@LUMA).astype(np.float32); return rolled(rolled(g,r,np.maximum),r,np.minimum)-g
def snapped(line,h,near=4.):
    """the arc on the strongest dark line close to the given points -> height for every column"""
    line=np.asarray(line,float); x=np.arange(int(line[0,0]),int(line[-1,0])+1); y=np.interp(x,*line.T); k=np.arange(-near,near+.1,.5); v=np.array([h[np.rint(y+d).astype(int),x]-1.2*abs(d) for d in k]); cost=-v; best=cost[:,0].copy(); back=[]
    for i in range(1,len(x)):
        m=best[:,None]+6.*np.abs(k[:,None]-k[None]); j=m.argmin(0); back.append(j); best=m.min(0)+cost[:,i]
    j=int(best.argmin()); w=[j]
    for b in back[::-1]: j=int(b[j]); w.append(j)
    y=y+k[np.array(w[::-1])]; n=np.exp(-(np.arange(-6,7)/3.)**2); return x,np.convolve(np.pad(y,6,mode='edge'),n/n.sum(),'valid')
def places(tris,uv,pos,box):
    from project import fragments
    l,t,r,b=box; M=np.full((b-t,r-l,3),np.nan)
    for x,y,k,s,w in fragments(uv-[l,t],tris):
        i=(x>=0)&(x<r-l)&(y>=0)&(y<b-t); k,s,w=k[i],s[i,None],w[i,None]; M[y[i],x[i]]=pos[k[:,0]]*(1-s-w)+pos[k[:,1]]*s+pos[k[:,2]]*w
    return M
def clean(px,tris,uv,pos,cfg,keep=(.4,1.3)):
    src=px.copy()
    """px: skin (changed in place), uv in texels, pos in mm; keep: the lashes end between these heights in mm above the arc, along the skin; shorter towards the inner corner"""
    for side,o in cfg.lashes_off.items():
        a,u=np.array(o['arc'],float),np.array(o['top'],float); e=np.vstack([a,u,o['corner']]); l,t=(e.min(0)-40).astype(int); r,b=(e.max(0)+40).astype(int); c=px[t:b,l:r,:3].astype(np.float32); old=c.copy(); Y,X=np.mgrid[t:b,l:r]; h=strokes(c); M=places(tris,uv,pos,(l,t,r,b))
        x,y=snapped(a-[l,t],h); arc=np.interp(X[0]-l,x,y,left=1e4,right=1e4)+t; cap=np.interp(X[0],*u.T,left=1e4,right=1e4); up=arc-Y      # texels above the arc
        # height above the arc in mm: along the skin, column by column
        step=np.linalg.norm(np.diff(M,axis=0),axis=-1); step=np.where(np.isfinite(step),np.minimum(step,2.),.18); s=np.vstack([np.cumsum(step[::-1],0)[::-1],np.zeros((1,r-l))]); i=np.clip(np.rint(arc-t),0,b-t-1).astype(int); mm=s-np.take_along_axis(s,i[None],0)
        side_=smooth(X,x[0]+l-1,x[0]+l+7)*(1-smooth(X,x[-1]+l-7,x[-1]+l+1)); in_=x[0]+l if side>0 else x[-1]+l; run=.1+.9*smooth(np.abs(X-in_),8,34); w=smooth(mm/run,*o.get('keep',keep))*smooth(up,1.,2.5)*smooth(Y-cap,-4.,2.)*side_
        # colour: only from skin that no stroke covers, between the arc and the brow; the wide gradient of the eyeshadow stays
        line=np.maximum.reduce([np.roll(smooth(h,5.,11.),(p,q),(0,1)) for p in(-1,0,1) for q in(-1,0,1)]); ok=(1-line)*(up>3.5)*(Y>cap-9)*1.; ok=np.maximum(ok,(1-line)*(arc>9e3)*(np.abs(Y-b)>0)*(c@LUMA>95)*.3); ok=ok.astype(np.float32)[...,None]
        low=np.zeros_like(c); have=np.zeros_like(ok)
        for q in(3.,5.,8.,14.): n,d=fblur(c*ok,q),fblur(ok.repeat(3,2),q)[...,:1]; f=(smooth(d,.12,.45) if q<14 else np.ones_like(d))*(1-have); low+=n/np.maximum(d,1e-6)*f; have=have+f
        gx0,gy0,gx1,gy1=o['grain']; g=src[gy0:gy1,gx0:gx1,:3].astype(np.float32); g=g-fblur(g,3.); q=2.*np.abs(g).mean(); g=q*np.tanh(g/q); tile=lambda v,n: (lambda z: np.where(z<n,z,2*n-1-z))(v%(2*n)); G=g[tile(Y,gy1-gy0),tile(X,gx1-gx0)]
        new=fblur(low,1.5)+G; c=c*(1-w[...,None])+new*w[...,None]
        # dark line at the inner corner: softened, not gone
        p=np.asarray(o['corner'],float); D=np.full(X.shape,1e3); far=np.zeros(X.shape); at=0.      # far = way along the line from the corner of the eye: it fades out there instead of ending
        for p0,p1 in zip(p[:-1],p[1:]): v=p1-p0; f=np.clip(((X-p0[0])*v[0]+(Y-p0[1])*v[1])/(v@v),0,1); d=np.hypot(X-p0[0]-f*v[0],Y-p0[1]-f*v[1]); far=np.where(d<D,at+f*np.hypot(*v),far); D=np.minimum(D,d); at+=np.hypot(*v)
        wc=(1-smooth(D,3.,8.))*smooth(far,-5.,9.)*o.get('soften',.85); ok=((1-line)*smooth(old@LUMA,105,130)*(1-smooth(old@LUMA,185,205))).astype(np.float32)[...,None]; n,d=fblur(old*ok,5.),fblur(ok.repeat(3,2),5.)[...,:1]; wc=wc*smooth(d[...,0],.05,.2); c=c*(1-wc[...,None])+(n/np.maximum(d,1e-4)+G)*wc[...,None]
        px[t:b,l:r,:3]=(c+.5).clip(0,255).astype('uint8'); ch=np.abs(c-old).max(-1)>4; print(f'lashes {side:+d}: arc at row {y.min()+t:.0f}..{y.max()+t:.0f}, skin from there to the brow {np.nanmax(np.where(w>.5,mm,np.nan)):.1f} mm, {int((w>.5).sum())} texels new, {int((ch&(wc>.3)).sum())} at the inner corner'); o['seen']=(l,t,h,w,wc)

if __name__=='__main__':      # lashes.py <folder of the character> <in.png> <out.png>: the same on a finished model
    import sys,importlib.util; from pathlib import Path; from PIL import Image
    d,a,b=Path(sys.argv[1]),*sys.argv[2:4]; f=next(d.glob('*.parts.npz')); m=np.load(str(f).replace('.parts.npz','.npz')); q=np.load(f); T=m['tris'][np.repeat(q['part'],q['tris'])=='Portrait']
    class C: pass
    src=(d/'driver.py').read_text(encoding='utf8').splitlines(); i=[k for k,x in enumerate(src) if x.startswith('lashes_off=')][0]; ns={}; exec(src[i],ns); C.lashes_off=ns['lashes_off']; px=np.array(Image.open(a)); clean(px,T,m['uv']*4096,m['pos'].astype(float)*1000,C); Image.fromarray(px).save(b)
