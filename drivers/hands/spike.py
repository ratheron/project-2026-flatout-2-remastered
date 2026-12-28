"""spike.py <in> <out>: men, base of the left little finger: a small spike and a creased step stand out of the edge of the hand (the finger itself is as long as the right one and stays). The surroundings are smoothed (weight falls to 0 over 21 mm), bad triangles there turned within their chart"""
import sys,types,re,numpy as np
sys.modules.setdefault('fo2kit',types.ModuleType('fo2kit'))
src=open('r/women/pinky.py',encoding='utf-8').read(); exec(src[src.index('def edges(T):'):src.index('def patch(')])      # edges, flip, taubin
h=dict(np.load(sys.argv[1])); P=h['pos'].astype(float); T=h['tris'].copy(); U=h['uvt'].copy(); own=np.nonzero(h['part']==4)[0]
C=np.array([794.,270.,8.]); w=1-np.clip((np.linalg.norm(P-C,axis=1)-5)/16,0,1); w=w*w*(3-2*w); w[np.setdiff1d(np.arange(len(P)),np.unique(T[own]))]=0; new=P.copy()
near=own[(w[T[own]].max(1)>0)]
for r in range(5):
    e=np.unique(np.sort(T[own][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); d=np.bincount(e.ravel(),minlength=len(P)).clip(1)[:,None]
    for _ in range(3): s=np.zeros_like(new); np.add.at(s,e[:,0],new[e[:,1]]); np.add.at(s,e[:,1],new[e[:,0]]); new=new+(s/d-new)*.5*w[:,None]
    T[near],U[near]=flip(new,T[near],U[near],h['reg'][near],3)
print('points',int((w>0).sum()),'moved at most',np.linalg.norm(new-P,axis=1).max().round(1),'mm, triangles turned',int((np.sort(T,1)!=np.sort(h['tris'],1)).any(1).sum())); h['pos']=new.astype(h['pos'].dtype); h['tris']=T; h['uvt']=U; np.savez_compressed(sys.argv[2],**h)
