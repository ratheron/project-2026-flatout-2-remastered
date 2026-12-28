"""packit.py <hands.npz> <seams.npz> <flat.npz> <out.npz>: places the charts (seams.npz after split.py) in the box of the hands on the skin (760 x 600, pack.HANDS), nails with double density. uvt of the hands is then the place in the box in pixels"""
import sys,types,numpy as np
sys.modules.setdefault('fo2kit',types.ModuleType('fo2kit')); import os; os.environ['OPENBLAS_NUM_THREADS']='1'
from project import fragments
h=dict(np.load(sys.argv[1])); z=np.load(sys.argv[2]); U=np.load(sys.argv[3])['uv']; P=z['pos']; T=z['tris']; lab=z['lab']; part=z['part']; like=z['like']; C=3; BW,BH=760//C,600//C; GAP=2        # cells of 3 pixels, two of them free between the charts
A=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)/2; ids=[]; ch=[]; wt=[]
for pt in(3,4):
    for l in np.unique(lab[part==pt]):
        k=np.nonzero((part==pt)&(lab==l))[0]; i=int(like[k[0]]); u=U[k]; e,f=u[:,1]-u[:,0],u[:,2]-u[:,0]; a=np.abs(e[:,0]*f[:,1]-e[:,1]*f[:,0]).sum()/2; ids.append(k); ch.append((u-u.reshape(-1,2).mean(0))*np.sqrt(A[k].sum()/a)); wt.append(1.12 if i<5 else 2.1 if i<10 else {10:.9,11:1.,12:.4}[i])
def raster(q):
    m=np.zeros((int(np.ceil(q[...,1].max()/C))+2,int(np.ceil(q[...,0].max()/C))+2),bool); p=q.reshape(-1,2)
    for x,y,*_ in fragments(p*3/C,np.arange(len(p)).reshape(-1,3)): m[(y//3).clip(0,m.shape[0]-1),(x//3).clip(0,m.shape[1]-1)]=True
    for i in range(3):
        for t in np.linspace(0,1,24): a=q[:,i]*(1-t)+q[:,(i+1)%3]*t; j=np.floor(a/C).astype(int); m[j[:,1],j[:,0]]=True
    return m
def grow(m,n):
    m=np.pad(m,n)
    for _ in range(n): e=m.copy(); e[1:]|=m[:-1]; e[:-1]|=m[1:]; e[:,1:]|=m[:,:-1]; e[:,:-1]|=m[:,1:]; m=e
    return m
S=(2*BH+40,2*BW+40); F=lambda a: np.fft.rfft2(a.astype(np.float32),S); G=lambda a,b: np.fft.irfft2(a*np.conj(b),S)
def pack(sc,seed=0,turns=24):
    rng=np.random.default_rng(seed); occ=np.zeros((BH,BW),bool); out=[None]*len(ch); order=np.argsort([-A[k].sum()*w*w*np.exp(rng.normal()*.35*(seed>0)) for k,w in zip(ids,wt)])
    for i in order:
        best=None; O=F(occ); near=np.pad(grow(occ,4)[4:-4,4:-4],4,constant_values=True); N=F(near)
        for a in np.arange(turns)*2*np.pi/turns:
            R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); q=ch[i]@R.T*sc*wt[i]; q=q-q.reshape(-1,2).min(0); m=raster(q); H,W=m.shape
            if H>=BH or W>=BW: continue
            free=G(O,F(m))[:BH-H,:BW-W]<.5
            if not free.any(): continue
            edge=grow(m,GAP+2)&~np.pad(m,GAP+2); t=G(N,F(edge))[4-GAP-2+0:,4-GAP-2+0:][:BH-H,:BW-W]/edge.sum(); y,x=np.indices(free.shape); v=np.where(free,t-.0002*(y+x*.3),-9); j=np.unravel_index(v.argmax(),v.shape)
            if best is None or v[j]>best[0]: best=(v[j],j,q,m)
        if best is None: return None
        _,(y,x),q,m=best; g=grow(m,GAP); y0,x0=y-GAP,x-GAP; ys,xs=np.nonzero(g); ys,xs=ys+y0,xs+x0; k=(ys>=0)&(xs>=0)&(ys<BH)&(xs<BW); occ[ys[k],xs[k]]=True; out[i]=q+np.array([x,y])*C
    return out
from multiprocessing import Pool
if __name__=='__main__':
    got=None; lo=1.75
    with Pool(12) as pool:
        while True:
            m=lo*1.015; r=[x for x in pool.starmap(pack,[(m,s) for s in range(36)]) if x is not None]; print(round(m,3),len(r),flush=True)
            if not r: break
            lo=m; got=r[0]
    u=np.zeros((len(T),3,2)); [u.__setitem__(k,q) for k,q in zip(ids,got)]; occ=np.zeros((600,760),int)
    for k in range(len(T)):      # every triangle on its own: a chart may lie over itself (texel centres inside; on a shared edge they count once)
        t=u[k]; e,f=t[1]-t[0],t[2]-t[0]; d=e[0]*f[1]-e[1]*f[0]; x0,y0=np.floor(t.min(0)).astype(int); x1,y1=np.ceil(t.max(0)).astype(int); y,x=np.mgrid[y0:y1+1,x0:x1+1]; a=((x+.5-t[0,0])*f[1]-(y+.5-t[0,1])*f[0])/d; b=((y+.5-t[0,1])*e[0]-(x+.5-t[0,0])*e[1])/d; m=(a>.001)&(b>.001)&(a+b<.999); occ[y[m],x[m]]+=1
    print('pixels per mm: fingers %.2f, nails %.2f, back %.2f, palm %.2f'%tuple(lo*x for x in(1.12,2.1,1.,.9)),'| covered',(occ>0).mean().round(3),'twice',int((occ>1).sum()),'places',u.reshape(-1,2).min(0),u.reshape(-1,2).max(0)); h['uvt']=u.astype(np.float32); np.savez_compressed(sys.argv[4],**h)
