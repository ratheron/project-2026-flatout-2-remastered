"""No slits between head and neck: where the lower edge of the head has more points than the upper edge of the neck, the neck gets them too (its edge is split there, two triangles for one).

Hook: portrait.py, last line of fit():   if getattr(cfg,'weld',None): import weld; weld.hook(model)          driver.py: weld=1.5 (mm, how far apart the edges may lie)
"""
from surface import *

def border(p,t):
    """edges with only one triangle, as pairs of point numbers (points at the same place count as one)"""
    _,k=np.unique(np.round(p,3),axis=0,return_inverse=True); k=k.ravel(); e=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2); f=np.repeat(np.arange(len(t)),3); q=np.sort(k[e],1); _,i,n=np.unique(q,axis=0,return_inverse=True,return_counts=True); one=(n[i.ravel()]==1)&(q[:,0]!=q[:,1]); return e[one],f[one]

def hook(model,far=None):
    d=dict(model.parts); far=far or 1.5; H,N=d['Portrait'],d['Neck']; hp=H['pos']*1000; e,_=border(hp,H['tris']); B=np.unique(hp[np.unique(e)].round(4),axis=0); n=0; most=0.
    for q in B:
        p=N['pos']*1000; e,f=border(p,N['tris']); a,b=p[e[:,0]],p[e[:,1]]
        if np.linalg.norm(a-q,axis=1).min()<.02 or np.linalg.norm(b-q,axis=1).min()<.02: continue
        s=((q-a)*(b-a)).sum(1)/np.maximum(((b-a)**2).sum(1),1e-9); r=np.linalg.norm(a+(b-a)*s.clip(0,1)[:,None]-q,axis=1); r=np.where((s>.03)&(s<.97),r,9e9); i=int(r.argmin())
        if r[i]>far: continue
        i0,i1=e[i]; t=N['tris'][f[i]]; c=[v for v in t if v not in(i0,i1)][0]; m=len(p); w=s[i]
        for key in('pos','normal','uv','W'):
            v=N[key][i0]*(1-w)+N[key][i1]*w; N[key]=np.concatenate([N[key],[q/1000 if key=='pos' else v]]).astype(N[key].dtype)
        N['tris']=np.concatenate([np.delete(N['tris'],f[i],0),[[i0,m,c],[m,i1,c]]]).astype(N['tris'].dtype); n+=1; most=max(most,r[i])
    N['normal']=unit(N['normal']); print(f'neck: {n} points of the edge of the head added to the edge of the neck, slits of up to {most:.2f} mm closed')

def light(model,reach=13.,wide=6.,side=(30,58)):
    """one direction of the surface across the seam behind the jaw: the neck began with the direction of the open edge of the head and changed 3 mm further down, in the light that was a visible border. side = degrees from the front, from where on (the edge of the jaw stays sharp)"""
    d=dict(model.parts); H,N=d['Portrait'],d['Neck']; A=[q['pos']*1000 for q in(H,N)]; e,_=border(A[1],N['tris']); top=A[1][np.unique(e)]; top=top[top[:,1]>A[1][:,1].max()-45]; near=lambda p: np.sqrt(((p[:,None]-top[None])**2).sum(-1)).min(1)
    X=[];G=[]
    for q,p in((H,A[0]),(N,A[1])): t=q['tris']; c=p[t].mean(1); k=np.nonzero(near(c)<reach+3*wide)[0]; g=np.cross(p[t[k,1]]-p[t[k,0]],p[t[k,2]]-p[t[k,0]]); X.append(c[k]); G.append(g)
    X,G=np.concatenate(X),np.concatenate(G); mid=np.array([0.,A[1][:,2].mean()])
    for q,p in((H,A[0]),(N,A[1])):
        f=near(p); k=np.nonzero(f<reach)[0]; w=np.exp(-((p[k][:,None]-X[None])**2).sum(-1)/2/wide**2); n=unit(w@G); n*=np.sign((n*q['normal'][k]).sum(1))[:,None]; a=np.degrees(np.abs(np.arctan2(p[k,0]-mid[0],p[k,2]-mid[1]))); s=((1-smooth(f[k],reach*.45,reach))*smooth(a,*side))[:,None]; q['normal']=q['normal'].copy(); q['normal'][k]=unit(q['normal'][k]*(1-s)+n*s).astype(q['normal'].dtype); print('seam of the neck: light evened at',int((s>.05).sum()),'points')
