"""Checks at the end of every build; the build stops when one of them fails (26 Dec: the strands lay on the same place of the skin as the left sleeve and had cleared it, hair on the arm and a hole in it).
1. No two parts share texels of the skin. Parts of the same name may (layers of hair, both hands), and a rim of a few texels where charts touch.
2. Skin and clothes have no see-through texels: that is a hole in the game although no triangle is missing.
3. Open edges of the sleeves (edges with only one triangle, clothes and hands together) in mm, against the last good build: driver.py checks=dict(sleeves=(edges, mm)).
sound.py <folder> ... measures finished models."""
import sys,itertools; from pathlib import Path; import numpy as np
SOLID=('Portrait','Neck','Body','Arms','Chest','Yoke','Collar','Hands','Eyes','Ear'); SHARE=300; CLEAR=60; MORE=1.05
def texels(q):
    from project import fragments
    m=np.zeros((4096,4096),bool); t=q['tris']; u=q['uv'].astype(float)*4096
    for x,y,tri,a,b in fragments(u,t,600000):
        g=(x>=0)&(y>=0)&(x<4096)&(y<4096); m[y[g],x[g]]=True
    return m
def measure(parts,pixels):
    M={}
    for n,q in parts:
        if len(q['tris']): M[n]=M[n]|texels(q) if n in M else texels(q)
    share={(a,b):int((M[a]&M[b]).sum()) for a,b in itertools.combinations(M,2)}; share={k:v for k,v in share.items() if v}
    clear={n:int((M[n]&(pixels[...,3]<128)).sum()) for n in M if n in SOLID}
    cloth=[q for n,q in parts if n in('Arms','Body','Chest','Yoke','Collar','Hands')]; own=np.concatenate([np.full(len(q['tris']),n=='Arms') for n,q in parts if n in('Arms','Body','Chest','Yoke','Collar','Hands')]); i=0; P,T=[],[]
    for q in cloth: P.append(q['pos']*1000.); T.append(q['tris']+i); i+=len(q['pos'])
    P,T=np.concatenate(P),np.concatenate(T); _,inv=np.unique(np.round(P/.02).astype(int),axis=0,return_inverse=True); inv=inv.ravel(); w=inv[T]; e=np.sort(np.concatenate([w[:,[0,1]],w[:,[1,2]],w[:,[2,0]]]),1); f=np.tile(np.arange(len(T)),3); L=np.linalg.norm(np.concatenate([P[T[:,0]]-P[T[:,1]],P[T[:,1]]-P[T[:,2]],P[T[:,2]]-P[T[:,0]]]),axis=1); ok=e[:,0]!=e[:,1]; e,f,L=e[ok],f[ok],L[ok]; _,j,c=np.unique(e,axis=0,return_inverse=True,return_counts=True); k=(c[j.ravel()]==1)&own[f]
    return share,clear,(int(k.sum()),float(L[k].sum()))
def check(model,cfg):
    share,clear,(n,mm)=measure(model.parts,model.atlas.pixels); bad=[]; print('sound: shared texels',{'+'.join(k):v for k,v in share.items()},'| see-through texels in skin and clothes',{k:v for k,v in clear.items() if v},'| open edges of the sleeves',n,'=%.0f mm'%mm)
    bad+=[f'{a} and {b} share {v} texels' for (a,b),v in share.items() if v>SHARE and not {a,b}<=set(getattr(cfg,'checks',{}).get('share',()))]; bad+=[f'{k} has {v} see-through texels' for k,v in clear.items() if v>CLEAR]; was=getattr(cfg,'checks',{}).get('sleeves')
    if was and mm>was[1]*MORE+5: bad.append(f'open edges of the sleeves {mm:.0f} mm, before {was[1]} mm')
    if bad: raise SystemExit('Error: sound.py: '+'; '.join(bad))
if __name__=='__main__':
    from PIL import Image
    here=Path(__file__).resolve().parent; sys.path[:0]=[str(here),str(here.parent/'kit')]
    for d in map(Path,sys.argv[1:]):
        f=next(p for p in d.glob('*.npz') if p.name.count('.')==1); m=np.load(f); q=np.load(f.with_name(f.stem+'.parts.npz'),allow_pickle=True); N=q['part'] if 'part' in q.files else q['names']; vo=np.r_[0,np.cumsum(q['verts'])]; to=np.r_[0,np.cumsum(q['tris'])]; parts=[(str(n),dict(pos=m['pos'][vo[i]:vo[i+1]],uv=m['uv'][vo[i]:vo[i+1]],tris=m['tris'][to[i]:to[i+1]]-vo[i])) for i,n in enumerate(N)]; s,c,e=measure(parts,np.asarray(Image.open(f.with_suffix('.png')).convert('RGBA'))); print(d,'\n  shared',{'+'.join(k):v for k,v in s.items()},'\n  see-through',{k:v for k,v in c.items() if v},'\n  open edges of the sleeves',e)
