"""The light ears of <name>.low.npz are the finished full ones, thinned to 600 triangles (as ray/tools/shared.py does it). Built on their own (ear.py, 260 triangles) they stood 2 mm further out and had hardly any back.
simplify_seams.py = ray/tools/simplify.py of 26 Dec (goes along open edges); simplify.py stays as it is for shared.py."""
import numpy as np
from simplify_seams import simplify
from surface import smooth

def weld(F,t,cost):
    """points that are the same in everything become one, double triangles go. Triangles with points of their own (lids, lips) are how a builder keeps a place from being thinned: points that were there three times or more are returned as fixed"""
    x=np.column_stack([np.round(F['pos']*1e5),np.round(F['normal']*200),np.round(F['uv']*4096*20),np.round(F['W']*200)]); _,ix,inv=np.unique(x,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); held=np.bincount(inv)>2; c=np.zeros(len(ix)); np.maximum.at(c,inv,cost); t=inv[t]; t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]
    r=t.argmin(1)[:,None]; _,k=np.unique(np.take_along_axis(t,(np.arange(3)[None]+r)%3,1),axis=0,return_index=True); return {k:v[ix] for k,v in F.items()},t[np.sort(k)],c,held

def ears(low,m,parts,target=600):
    """low = [(name, dict(pos (m), tris, uv, normal, W))]; m = finished model, parts = [(name, part)] in its order"""
    i=0; low=list(low)
    for n,q in parts:
        k=len(q['pos']); F={c:np.asarray(m[c][i:i+k]) for c in('pos','normal','uv','W')}; t=np.asarray(q['tris']).astype(int); i+=k
        if n!='Ear' or len(t)<1000 or np.abs(F['pos'][:,0]).max()<.06: continue
        j=next(j for j,(a,h) in enumerate(low) if a=='Ear' and np.sign(h['pos'][:,0].mean())==np.sign(F['pos'][:,0].mean()) and np.abs(h['pos'][:,0]).max()>.06)
        x=np.abs(F['pos'][:,0]); F,t,c,held=weld(F,t,1+7*(1-smooth(x,x.min()+.006,x.min()+.014))); t=simplify(F['pos']*1000,F['uv']*4096,F['W'],t,target,c,.05,True,held); use,t=np.unique(t,return_inverse=True); low[j]=(n,dict({c:v[use] for c,v in F.items()},tris=t.reshape(-1,3))); print('light ear from the full one:',len(t),'triangles, out to',(np.abs(F['pos'][use,0]).max()*1000).round(1),'mm')
    return low
