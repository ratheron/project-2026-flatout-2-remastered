"""How fine is every picture of an area really seen along the road at 3840x2160? usage: lods.py area [layout ...]   prints per picture: size, memory, share of the screen (per cent, all views / worst view) that uses the full size (level below 0.5: more than half of what is seen comes from level 0)
and the share that touches it at all (level below 1). A picture whose full size is never needed can be stored at half the size: a quarter of the memory, no visible change.
env DIRS=4: also right, back and left (the free look turns the camera); ALPHAS=1: also the groups with alpha, results in tmp/lodsa_*.json"""
import sys,os; from paths import WORLD as S,GAME as E; import numpy as np,lay,rend,shutil,struct,json; from pathlib import Path; from PIL import Image
W=1280; UP=np.log2(3840/W); AL=bool(os.environ.get('ALPHAS'))
def pic(a,L,t):
    x=lay.split(L)
    for p in (S/a/x[1]/x[2]/'textures'/(t+'.dds'),S/a/'textures'/(t+'.dds'),E/a/'textures'/(t+'.dds')):
        if p.exists(): h=p.open('rb').read(128); hh,w=struct.unpack_from('<2I',h,12); return w,hh,h[84:88].decode('latin1'),p.stat().st_size/2**20
def turned(c,d):      # the free look turns the camera around: ahead, right, back, left
    e,t=np.array(c[0],float),np.array(c[1],float); v=t-e; a=d*np.pi/2; w=np.array([v[0]*np.cos(a)-v[2]*np.sin(a),v[1],v[0]*np.sin(a)+v[2]*np.cos(a)]); return ':'.join(f'{x:.4f}' for x in (*e,*(e+w)))
if __name__=='__main__':
    a=sys.argv[1]; H={}; N=0; info={}; MX={}
    for L in sys.argv[2:] or lay.AREAS[a]:
        C=lay.cams(L,60); I=list(range(0,len(C),max(1,len(C)//40))); K=[(i,d) for i in I for d in range(int(os.environ.get('DIRS',1)))]; o=Path(f'tmp/lod/{L}'); o.mkdir(parents=True,exist_ok=True)
        rend.run(rend.job(L,0,[(rend.dyn(L,turned(C[i],d),o/f'{i}_{d}.dyn'),f'{o.as_posix()}/{i}_{d}.bmp') for i,d in K],mask=True),f'l{L}',dict(SIZE=f'{W}x{W*9//16}',MASK='1',LODS='1',**({'ALPHAS':'1'} if AL else {}))); G=[None]+[None if bool(g['alpha'])!=AL else g['tex'] for g in lay.groups(lay.scene(L))]
        for t in set(G)-{None}:
            if t not in info: info[t]=pic(a,L,t)
        for i,d in K:
            m=np.asarray(Image.open(o/f'{i}_{d}.bmp').convert('RGB')).astype(int); k=np.minimum(m[...,0]+256*m[...,1],len(G)-1); need=m[...,2]/255*16+UP; N+=1
            for j in np.unique(k):
                t=G[j]
                if t is None or not info.get(t): continue
                q=need[k==j]; lod=np.log2(max(info[t][:2]))-q; e=np.array([(lod<.5).sum(),(lod<1).sum(),(lod<1.5).sum(),len(q)])/need.size*100; H[t]=H.get(t,0)+e; MX[t]=np.maximum(MX.get(t,0),e)
        shutil.rmtree(o); print(L,len(K),'views',flush=True)
    R=[(info[t][3],t,*info[t][:3],*(H[t]/N),*MX[t]) for t in H]; R.sort(reverse=True); json.dump({r[1]:r for r in R},open(f"tmp/lods{'a' if AL else ''}_{sys.argv[2] if len(sys.argv)==3 else a}.json",'w')); print('MB    picture                          size       format | full size used %: mean, worst view | touched %: mean, worst | seen % mean')
    for r in R:
        if r[0]>1.2: print(f'{r[0]:5.1f} {r[1]:32s} {r[2]}x{r[3]} {r[4]} | {r[5]:7.4f} {r[9]:7.3f} | {r[6]:7.4f} {r[10]:7.3f} | {r[8]:6.3f}')
