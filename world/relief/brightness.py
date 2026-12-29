"""Does the light stay? Brightness of road, ground, wall and sky with relief against the same view without it, for every camera along the road. Every value should lie between .97 and 1.03.
near = road in the lower third of the picture (there a wrong shine shows most), sun = 1: the camera looks straight at the sun. Needs gamelight.json for a true sun and shine. usage: brightness.py layout ...   -> tmp/brightness_<layout>.json"""
import sys,json,shutil,numpy as np; from pathlib import Path; import paths,lay,rend; from PIL import Image
CL=('road','ground','wall','sky')
def kind(g):
    t=g['tex']; return 2 if g['alpha'] or g['shader'] not in(1,2) else 0 if 'road' in t or 'tarmac' in t or 'jumpmiddle' in t else 1
def classes(L): return np.array([3]+[kind(g) for g in lay.groups(lay.scene(L))])
if __name__=='__main__':
    W=dict(SIZE='1280x720')
    for L in sys.argv[1:]:
        C=lay.cams(L,60); K=classes(L); o=Path(f'tmp/br/{L}'); shutil.rmtree(o,ignore_errors=True); o.mkdir(parents=True); d=[rend.dyn(L,str(i),o/f'{i}.dyn') for i in range(len(C))]; s=np.array(rend.sun(L),float)[[0,2]]; s/=max(np.linalg.norm(s),1e-6); R=[]
        for v in (0,1): rend.run(rend.job(L,v,[(d[i],f'{o.as_posix()}/{i}_{v}.bmp') for i in range(len(C))]),f'br{L}',W)
        rend.run(rend.job(L,0,[(d[i],f'{o.as_posix()}/{i}_m.bmp') for i in range(len(C))],mask=True),f'br{L}',{**W,'MASK':'1'})
        for i,(e,t) in enumerate(C):
            A,B,m=[np.asarray(Image.open(o/f'{i}_{x}.bmp').convert('RGB')).astype(np.float32) for x in (0,1,'m')]; k=K[np.minimum((m[...,0]+256*m[...,1]).astype(int),len(K)-1)]; near=k==0; near[:480]=False; f=(np.array(t)-np.array(e))[[0,2]]; r=dict(view=i,sun=round(float(f@s/max(np.linalg.norm(f),1e-6)),2))
            for n,q,least in [(n,k==j,.01) for j,n in enumerate(CL)]+[('near',near,.05)]:
                if q.mean()>least: r[n]=round(float(B[q].mean()/max(A[q].mean(),1)),3)
            R.append(r)
        shutil.rmtree(o); Path(f'tmp/brightness_{L}.json').write_text(json.dumps(R)); w=sorted(((abs(r[n]-1),n,r['view'],r['sun'],r[n]) for r in R for n in ('road','ground','wall','near') if n in r),reverse=True); print(L,len(R),'views, largest differences:',[f'{n} {x} (view {i}, sun {h})' for _,n,i,h,x in w[:4]],flush=True)
