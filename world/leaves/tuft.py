"""Gives an enlarged leaf picture the light and dark tufts and the colour of the original back. tuft.py orig.dds today.dds outdir [name=variant ...]
 Top levels (larger than the original): today's needles times (original / today), both blurred to <s> texels of the original. Levels in the original's size and below: as chosen."""
import sys,struct,numpy as np; from pathlib import Path; from scipy.ndimage import gaussian_filter as gf, zoom
sys.path.insert(0,str(Path.home()/'fo2work/world26')); import torch; from bc1 import blocks; from mips import levels
def enc(I):
    h,w=I.shape[:2]; H,W=max(4,(h+3)//4*4),max(4,(w+3)//4*4); I=np.pad(I,((0,H-h),(0,W-w),(0,0)),mode='edge'); B=I.reshape(H//4,4,W//4,4,4).transpose(0,2,1,3,4).reshape(-1,16,4)
    a=(B[...,3]/17).round().clip(0,15).astype(np.uint64); A=sum(a[:,j]<<np.uint64(4*j) for j in range(16)).astype('<u8'); C=np.concatenate([blocks(p) for p in torch.from_numpy(B[...,:3].copy()).float().clamp(0,255).split(65536)]); o=np.zeros(len(B),dtype=[('a','<u8'),('c','V8')]); o['a']=A; o['c']=C.view('V8'); return o.tobytes()
def nb(c,m,s): k=gf(m,s)+1e-4; return np.stack([gf(c[...,i]*m,s)/k for i in range(3)],-1),k      # blur over solid texels only
def up(a,f): return np.repeat(np.repeat(a,f,0),f,1) if f>1 and a.ndim==2 and False else np.stack([zoom(a[...,i],f,order=1,mode='grid-wrap',grid_mode=True) for i in range(a.shape[-1])],-1)
def carry(M,O,s,g=1.,e=7.,hi=1.):
    """M level (larger or same) gets the light of O (original top level); s in texels of O, g how much of it"""
    f=M.shape[0]//O.shape[0]; mo=(O[...,3]>110).astype(np.float32); mm=(M[...,3]>110).astype(np.float32); a,ka=nb(O[...,:3],mo,s); b,kb=nb(M[...,:3],mm,s*f)
    wide,_=nb(O[...,:3],mo,6.); a=np.where(ka[...,None]>.02,a,wide); r=(up(a,f)+e)/(b+e); far=gf(mm,s*f)<.02; r[far]=1; r=np.clip(r,.3,3.2)**g; X=M[...,:3]; X=np.where(far[...,None],X,np.maximum(b,1)*((X+4)/(b+4))**hi); return np.dstack([(X*r).clip(0,255),M[...,3]]).astype(np.float32)
def build(o,t,dst,s1,s2,low,hi=1.):
    raw=Path(o).read_bytes(); td=Path(t).read_bytes(); co,O=levels(o); ct,T=levels(t); n=O[0].shape[0]; off=128; parts=[]; k=0
    for I in T:
        z=max(1,(I.shape[0]+3)//4)*max(1,(I.shape[1]+3)//4)*16; own=td[off:off+z]; off+=z
        if I.shape[0]>n: f=I.shape[0]//n; s=s1 if f>=4 else s2; parts.append(enc(carry(I,O[0],s,hi=hi)) if s else own); continue
        J=O[k]; q=128+sum(max(1,(x.shape[0]+3)//4)*max(1,(x.shape[1]+3)//4)*16 for x in O[:k]); k+=1
        if low=='orig': parts.append(raw[q:q+z])
        elif low=='own': parts.append(own)
        elif low.startswith('mix'):                     # single bright or dark texels taken back by this share in the two largest of these levels
            x=float(low[3:])*(1,.7)[k-1] if k<3 else 0.; m=J[...,3]>110
            if not x: parts.append(raw[q:q+z]); continue
            X=np.where(m[...,None],J[...,:3],np.nan); S=np.stack([np.roll(X,(dy,dx),(0,1)) for dy in (-1,0,1) for dx in (-1,0,1)]); import warnings; warnings.simplefilter('ignore'); c=np.where(m[...,None],np.nanmedian(S,0)*x+J[...,:3]*(1-x),J[...,:3]); parts.append(enc(np.dstack([c,J[...,3]]).astype(np.float32)))
        else:                                           # mixture: the light of the original, softened by <low> texels, alpha of the original
            m=(J[...,3]>60).astype(np.float32); c,kk=nb(J[...,:3],m,float(low)); c=np.where(kk[...,None]>.02,c,J[...,:3]); parts.append(enc(np.dstack([c,J[...,3]]).astype(np.float32)))
    Path(dst).parent.mkdir(parents=True,exist_ok=True); b=td[:128]+b''.join(parts); assert len(b)==len(td),(len(b),len(td)); Path(dst).write_bytes(b)
if __name__=='__main__':
    o,t,d=sys.argv[1:4]
    for v in sys.argv[4:]: n,p=v.split('='); q=p.split(','); build(o,t,Path(d)/n/Path(t).name,float(q[0]),float(q[1]),q[2],float(q[3]) if len(q)>3 else 1.); print(n,p)
