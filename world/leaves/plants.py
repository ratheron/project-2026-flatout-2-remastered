"""All plant pictures of the World mod: gives them the light, dark and colour of the original back (tuft.py) and measures detail and flicker as on the screen.
 plants.py make <variant> <s1,s2,low,needles> [name part ...]   -> plants/<variant>/data/...      plants.py measure <variant ...>      plants.py sheet <variant> <out prefix> [name part ...]"""
import sys,numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor; from PIL import Image,ImageDraw,ImageFont
from mips import levels; H=Path.home()/'fo2work/world26'; O=H/'orig'; M=H/"fdet"/__import__("os").environ.get("MOD","mod"); P=H/'fdet/plants'
def files():
    s={}
    for f in sorted((M/'data/tracks').glob('*/textures/*.dds')): s.setdefault(f.read_bytes()[128:200000][::97]+bytes(str(f.stat().st_size),'ascii'),[]).append(f.relative_to(M))
    return list(s.values())
def tex(v,r): return levels({'orig':O,'today':M}.get(v,P/v)/r)[1]
def bil(a,x,y):
    h,w=a.shape[:2]; x=x*w-.5; y=y*h-.5; i,j=np.floor(x).astype(int),np.floor(y).astype(int); u,t=(x-i)[...,None],(y-j)[...,None]; g=lambda b,c: a[b%h,c%w]; return (g(j,i)*(1-u)+g(j,i+1)*u)*(1-t)+(g(j+1,i)*(1-u)+g(j+1,i+1)*u)*t
def draw(L,rho,n0,dx=0.,N=640,turn=.31,bg=(60,62,40)):
    """N x N pixels of the picture, rho texels of the original (n0 wide) per pixel, turned a little, filtered between the levels as the card does it, over a plain dark green"""
    X,Y=np.meshgrid(np.arange(N)-N/2+dx,np.arange(N)-N/2); c,s=np.cos(turn),np.sin(turn); x,y=(X*c-Y*s)*rho/n0+.5,(X*s+Y*c)*rho/n0+.5; lod=np.clip(np.log2(rho*L[0].shape[0]/n0),0,len(L)-1.001); k=int(lod); f=lod-k; q=bil(L[k],x,y)*(1-f)+bil(L[k+1],x,y)*f
    a=q[...,3:]/255; hard=np.where(a>.75,1,np.where(a>.03,a,0)); return q[...,:3]*hard+np.array(bg)*(1-hard),hard[...,0]
Yv=np.array([.299,.587,.114])
def meas(L,rho,n0,mask=None):
    p,a=draw(L,rho,n0); q,_=draw(L,rho,n0,-.5); y,z=p@Yv,q@Yv; f=np.fft.rfftfreq(z.shape[1]); b=np.fft.irfft(np.fft.rfft(z,axis=1)*np.exp(2j*np.pi*f*.5),z.shape[1],axis=1); m=(a>.5) if mask is None else mask; m=m.copy(); m[:8]=m[-8:]=False; m[:,:8]=m[:,-8:]=False
    d=np.zeros_like(y); d[1:-1,1:-1]=np.abs(4*y[1:-1,1:-1]-y[:-2,1:-1]-y[2:,1:-1]-y[1:-1,:-2]-y[1:-1,2:]); return d[m].mean(),np.abs(y-b)[m].mean(),y[m].mean(),m
def one(a):
    r,V=a; o=tex('orig',r); n=o[0].shape[0]; out=[]
    for rho in (.5,1.,2.,4.):
        d0,f0,y0,m=meas(o,rho,n); out.append((rho,[(v,)+tuple(round(float(x),2) for x in ((lambda t:(t[0]/d0,t[1]/f0,t[2]-y0))(meas(tex(v,r),rho,n,m)))) for v in V]))
    return r,out
if __name__=='__main__':
    F=files(); cmd=sys.argv[1]
    if cmd=='make':
        from tuft import build
        v=sys.argv[2]; q=sys.argv[3].split(',')
        for g in F:
            if len(sys.argv)>4 and not any(all(p in str(g[0]) for p in w.split('+')) for w in sys.argv[4:]): continue
            for r in g: build(O/r,M/r,P/v/r,float(q[0]),float(q[1]),q[2],float(q[3]))
        print(v,'done')
    if cmd=='measure':
        with ProcessPoolExecutor(8) as X:
            for (r,o),g in zip(X.map(one,[(g[0],sys.argv[2:]) for g in F]),F): print(f"{r.parts[2]+' '+r.stem:32s} x{len(g)} "+' | '.join(f'{rho:g}: '+'  '.join(f'{v} {d:.2f}/{f:.2f}/{b:+.0f}' for v,d,f,b in w) for rho,w in o))
