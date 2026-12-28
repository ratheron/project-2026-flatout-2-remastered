"""Array modelling in view space, millimetres. UV rectangles in atlas pixels."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kit'))
import fo2kit as kit

from PIL import Image as _I, ImageFilter as _F
class _Fast:
    """square maximum / minimum filter, separable and with doubled steps (Pillow's own takes seconds for large squares)"""
    def __init__(self,size=3): self.k=int(size)
    def run(self,a):
        r=self.k//2
        for ax in(0,1):
            a=np.moveaxis(np.pad(np.moveaxis(a,ax,0),((r,r),(0,0)),mode='edge'),0,0); w=1
            while w<self.k: s_=min(w,self.k-w); a=self.op(a[:-s_],a[s_:]); w+=s_
            a=np.moveaxis(a,0,ax)
        return a
    def filter(self,core): return _I.fromarray(self.run(np.asarray(_I.Image()._new(core)))).im
class _Max(_Fast): op=staticmethod(np.maximum)
class _Min(_Fast): op=staticmethod(np.minimum)
_F.MaxFilter,_F.MinFilter=_Max,_Min

def outside(free):
    """the free pixels that are connected to the border of the picture"""
    free=np.pad(free,1,constant_values=True); out=np.zeros_like(free); out[0]=out[-1]=True; out[:,0]=out[:,-1]=True
    def sweep(o,fr):
        # carry along a row: position of the last seed and of the last wall
        i=np.arange(o.shape[1]); s=np.maximum.accumulate(np.where(o,i,-1),1); w=np.maximum.accumulate(np.where(fr,-1,i),1); return o|(fr&(s>w))
    for _ in range(10):     # long labyrinths between strands do not matter
        n=out.sum(); out=sweep(out,free); out=sweep(out[:,::-1],free[:,::-1])[:,::-1]; out=sweep(out.T,free.T).T; out=sweep(out.T[:,::-1],free.T[:,::-1])[:,::-1].T
        if out.sum()==n: break
    return out[1:-1,1:-1]

def unit(p):
    return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-10)

def ramp(x,lo,hi):
    return np.clip((x-lo)/(hi-lo),0.,1.)

def smooth(x,lo,hi):
    f=ramp(x,lo,hi)
    return f*f*(3-2*f)

def mix(a,b,f):
    return a+(b-a)*np.asarray(f)[...,None]

def stack(*args):
    return np.stack(np.broadcast_arrays(*args),-1)

def curve(x,keys):
    return np.interp(x,*np.asarray(keys).T)

def grid(rows,cols,reverse=False):
    a=np.arange((rows-1)*cols).reshape(rows-1,cols)[:,:-1].ravel()
    t=(a[:,None]+[0,1,cols,1,cols+1,cols]).reshape(-1,3)
    return t[:,::-1] if reverse else t

def rect(box,uv):
    l,t,r,b=box
    return np.asarray(uv)*[r-l,b-t]+[l,t]

def griduv(h,w,v=None,u=None):
    v=np.linspace(0,1,h) if v is None else v
    u=np.linspace(0,1,w) if u is None else u
    return stack(np.asarray(u),np.asarray(v)[:,None])

def rigid(n,i):
    a=np.zeros((n,11))
    a[:,i]=1
    return a

def weights(i,j,f):
    w=rigid(f.size,i)
    w[:,i]=1-f.ravel()
    w[:,j]=f.ravel()
    return w

def normals(p,t):
    # Angle-weighted normals with shared shading across UV seams.
    _,key=np.unique(p.round(4),axis=0,return_inverse=True)
    key=key.ravel()
    n=np.zeros((key.max()+1,3))
    face=p[t]
    e=unit(np.roll(face,-1,1)-face)
    a=np.arccos((-e*np.roll(e,1,1)).sum(-1).clip(-1,1))
    fn=unit(np.cross(e[:,0],e[:,1]))
    np.add.at(n,key[t],fn[:,None,:]*a[...,None])
    return unit(n[key])

class Model:
    def __init__(self,gender,atlas):
        self.parts=[]
        self.gender=gender
        self.atlas=atlas
        self.J=kit.joints(gender)*1000
        self.base=kit.base(gender)
    def add(self,name,p,t,uv,w=None,n=None):
        p=np.reshape(p,(-1,3))
        t=np.asarray(t,int)
        uv=np.reshape(uv,(-1,2))
        if n is None: n=normals(p,t)
        if w is None:
            w=kit.closest_weights(p/1000,self.gender,self.base,tris=t,smooth=3)
        elif np.isscalar(w): w=rigid(len(p),int(w))
        if callable(w): w=w(p)
        w=w.reshape(-1,11)
        assert len(w)==len(p)==len(uv)==len(n),name
        self.parts.append((name,dict(pos=p/1000,tris=t,uv=uv/4096,normal=n,W=w)))
        return n
    def twice(self,name,row):
        """the points of one row of a patch double (same place, normal and colour, nothing to see): simplify() leaves double points alone, so the line survives in the thinned model of all characters"""
        q=next(q for l,q in self.parts if l==name); v=np.round(q['uv'][:,1],6); cols=int(np.nonzero(v!=v[0])[0][0]); a=row*cols; n=len(q['pos']); t=q['tris'].copy(); below=(t>=a).all(1); k=below[:,None]&(t<a+cols); t[k]+=n-a
        for c in('pos','normal','uv','W'): q[c]=np.concatenate([q[c],q[c][a:a+cols]])
        q['tris']=t

    def patch(self,name,p,box,shader=None,w=None,reverse=False,uv=None,v=None,u=None,n=None,attr=None):
        h,b,_=p.shape
        if uv is None: uv=griduv(h,b,v,u)
        uv=rect(box,uv).reshape(-1,2)
        t=grid(h,b,reverse)
        n=self.add(name,p,t,uv,w,n)
        if shader is not None:
            a=[p.reshape(-1,3),n]
            if attr is not None: a.append(attr.reshape(h*b,-1))
            self.atlas.paint(uv,t,np.column_stack(a),shader)
        return n
    def finish(self,out,name):
        out.mkdir(exist_ok=True)
        i=0
        fields={key:[] for key in ('pos','tris','uv','normal','W')}
        groups={}
        for row in sorted(getattr(self,'keep_rows',()),reverse=True): self.twice('Yoke',row)
        for i_,(label,part) in enumerate(self.parts):       # points without triangles (of the old ears)
            if label in('Portrait','Ear'): use,t_=np.unique(part['tris'],return_inverse=True); self.parts[i_]=(label,{k:(t_.reshape(-1,3) if k=='tris' else v[use]) for k,v in part.items()})
        for label,part in self.parts:
            groups[label]=groups.get(label,0)+len(part['tris'])
            for k,v in part.items(): fields[k].append(v+i if k=='tris' else v)
            i+=len(part['pos'])
        m={k:np.concatenate(f) for k,f in fields.items()}
        a,q,b,r=kit.two(m['W'])
        m['W'][:]=0
        m['W'][np.arange(i),a]=q/255.
        m['W'][np.arange(i),b]+=r/255.
        print(groups,flush=True)
        print(i,'vertices',len(m['tris']),'tris, bounds (mm)',(m['pos'].min(0)*1000).round(2),(m['pos'].max(0)*1000).round(2),flush=True)
        # the parts by name, for the shared model
        np.savez(out/(name+'.parts.npz'),names=[l for l,_ in self.parts],verts=[len(q['pos']) for _,q in self.parts],tris=[len(q['tris']) for _,q in self.parts])
        if getattr(self,'low',None): np.savez(out/(name+'.low.npz'),**{f'{k}_{i}':v for i,(l,q) in enumerate(self.low) for k,v in dict(q,name=l).items()})
        errors=kit.check(m,self.gender)
        print('kit.check',errors,flush=True)
        np.savez(out/(name+'.npz'),**m)
        if not errors:
            e=kit.export(m,out/(name+'.bgm'),self.gender)
            back=kit.load(out/(name+'.bgm'))
            assert not e and not kit.check(back,self.gender)
            for k,v in back.items(): assert np.allclose(v,m[k],atol=2e-6),k
            print('kit.export',e,'BGM round trip OK',flush=True)
        self.atlas.save(out/(name+'.png'))
        return m
