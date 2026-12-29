"""All layouts of the World package: scenes, cameras, suns. module + 'lay.py scenes|suns'"""
import sys,os,re,struct,json,subprocess,numpy as np; from pathlib import Path
from paths import WORLD as S,GAME as E,REPO
AREAS={'desert':['desert1a','desert1b','desert1c'],'city':[f'city{n}{l}' for n in '12' for l in 'abc'],'canal':[f'canal1{l}' for l in 'abc'],'fields':[f'fields{n}{l}' for n in '12' for l in 'abc'],'racing':[f'racing{n}{l}' for n in '12' for l in 'abc'],'nascar':[f'nascar1{l}' for l in 'abc'],'arena':[f'arena{n}a' for n in '123456'],'derby':[f'derby{n}a' for n in '123456'],'stunt':['stunt1a','stunt2a']}
def split(L): a=re.match(r'[a-z]+',L).group(); return a,L[:-1],L[-1]
def folder(L): a,t,l=split(L); return S/a/t/l
def est(L): a,t,l=split(L); return E/a/t/l
def scene(L,geom=None,out=None):
    out=out or f'view/w/{L}.bin'
    d=folder(L); src=(geom or d/'geometry/track_geom.w32',d/'lighting/vertexcolors_w2.w32')
    if Path(out).exists() and Path(out).stat().st_mtime>max(Path(x).stat().st_mtime for x in src): return out
    w=Path(f'tmp/ln/{L}'); (w/'geometry').mkdir(parents=True,exist_ok=True); (w/'lighting').mkdir(exist_ok=True); Path(out).parent.mkdir(parents=True,exist_ok=True)
    for s,t in ((geom or d/'geometry/track_geom.w32',w/'geometry/track_geom.w32'),(d/'lighting/vertexcolors_w2.w32',w/'lighting/vertexcolors_w2.w32')): t.write_bytes(Path(s).read_bytes())
    r=subprocess.run([sys.executable,str(REPO/'plants/scene.py'),str(w),out],capture_output=True,text=True)
    if r.returncode: print(L,r.stderr[-400:])
    for f in w.rglob('*.w32'): f.unlink()
    return out
def groups(f):
    b=open(f,'rb').read(); o=4; G=[]
    for _ in range(struct.unpack_from('<I',b,0)[0]):
        q=[b[o+64*i:o+64*i+64].split(b'\0')[0].decode() for i in range(3)]; s,a,nv,nt=struct.unpack_from('<4i',b,o+192); V=np.frombuffer(b,'<f4',nv*11,o+208).reshape(nv,11); T=np.frombuffer(b,'<u4',nt*3,o+208+nv*44).reshape(-1,3); o+=208+nv*44+nt*12; low=lambda x:x.lower().rsplit('.',1)[0]; G.append(dict(mat=q[0],tex=low(q[2]) if low(q[1])=='colormap' or s in(1,2,28,29) else low(q[1]),shader=s,alpha=a,V=V,T=T))
    return G
def cams(L,step=50):
    """chase cameras along the racing line; layouts without a road: along the line as well when it is there, else points on flat ground"""
    import cam
    try: p=cam.path(str(est(L)))
    except Exception as x: p=None
    if p is not None and len(p)>120: return [cam.chase(p,k) for k in range(0,len(p),max(step,len(p)//60))]
    rng=np.random.default_rng(1); P=[]
    for g in groups(scene(L)):
        if g['shader'] in(1,2) and not g['alpha']: q=g['V'][g['T']][...,:3]; N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); A=np.linalg.norm(N,axis=1)/2; k=(np.abs(N[:,1])>.9*2*A)&(A>1); P+= [(a,c) for a,c in zip(A[k],q[k].mean(1))]
    a=np.array([x[0] for x in P]); c=np.array([x[1] for x in P]); m=np.average(c,axis=0,weights=a); near=np.linalg.norm((c-m)[:,[0,2]],axis=1)<np.percentile(np.linalg.norm((c-m)[:,[0,2]],axis=1),70); a=a*near; out=[]
    for i in rng.choice(len(c),30,p=a/a.sum()): t=rng.uniform(0,2*np.pi); e=c[i]+[0,2,0]; out.append((e,e+np.array([np.sin(t)*14,-1.4,np.cos(t)*14])))
    return out
def suns():
    b=open('src/data/data/database/flatout2.db','rb').read(); o=set()
    for m in re.finditer(rb'[a-z]+(_add)\0',b[0x45000:0x50000]):
        p=0x45000+m.start()
        for d in range(0xd8,0x100):
            v=struct.unpack_from('<3f',b,p+d)
            if all(x==0 or 5<=abs(x)<=600 for x in v) and v[1]>50 and sum(x==int(x) for x in v)==3: o.add(tuple(map(int,v))); break
    return sorted(o)
def best_sun(L):
    X=[]; 
    for g in groups(scene(L)):
        if g['shader']!=0 or g['alpha']: continue
        q=g['V'][g['T']]; N=np.cross(q[:,1,:3]-q[:,0,:3],q[:,2,:3]-q[:,0,:3]); A=np.linalg.norm(N,axis=1); k=A>1; c=np.ascontiguousarray(q[...,6]).view('<u4'); lum=(.3*(c>>16&255)+.59*(c>>8&255)+.11*(c&255)).mean(1)/255; X.append(np.c_[N[k]/A[k][:,None],lum[k],A[k]])
    X=np.concatenate(X); w=X[:,4]; R=[]
    for s in suns():
        d=np.array(s,float); d/=np.linalg.norm(d); a=np.clip(X[:,:3]@d,0,1); f=lambda x:x-np.average(x,weights=w); a,l=f(a),f(X[:,3]); R.append((np.average(a*l,weights=w)/np.sqrt(np.average(a*a,weights=w)*np.average(l*l,weights=w)),s))
    return sorted(R,reverse=True)[:3]
if __name__=='__main__':
    al=[l for a in (sys.argv[2:] or AREAS) for l in AREAS[a]]
    for L in al:
        f=scene(L); g=groups(f); print(L,Path(f).stat().st_size>>20,'MB',len(g),'materials',*( [f'{c:.2f}{s}' for c,s in best_sun(L)] if sys.argv[1]=='suns' else []),flush=True)
