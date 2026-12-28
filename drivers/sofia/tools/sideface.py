"""Brow, root of the nose, chin and the underside of the jaw as pieces of their own (what midline.py leaves over). midline.py lays the whole profile over head_left at once; laid tip of the nose on tip of the
nose (r/line.py) single pieces still stand out by 2 to 3 mm: forehead and brow jut over the eye, the chin pushes forward and the dent under the lower lip gets a step. Only the depth changes: the front view stays.
driver.py: side_face=dict(
  top=([(height, mm), ...],(50,68)),                   upper face with the eyes, one value over the height of the eyes; from the middle fully .. gone
  brow=(-3.5,(6,22),(46,60),(752,760),(771,794)),      ridge of the brow on top of that: mm, from the middle none .. full, full .. gone, height none .. full, full .. gone
  chin=([(height, mm), ...],(9,22)),                   line of the chin and of the dent; from the middle fully .. gone
  dent=(1.5,13,673,5.),                                mm, place beside the middle, height, size: beside the dent the picture is fuller
  jaw=(rounds,(622,634),(6,14)))                       underside of the jaw and throat as one surface: rounds of ironing, height none .. full on the neck, mm from the edge of the head into the face full .. gone
Hook: portrait.py, after corner.hook"""
from surface import *

def field(o,P):
    x,y,z=np.abs(P[:,0]),P[:,1],P[:,2]; d=np.zeros(len(P))
    if 'top' in o: l,(e,f)=o['top']; l=np.array(sorted(l),float); d+=np.interp(y,l[:,0],l[:,1],left=0,right=0)*(1-smooth(x,e,f))*smooth(z,5,30)
    if 'brow' in o: a,(b,c),(e,f),(g,h),(i,j)=o['brow']; d+=a*smooth(x,b,c)*(1-smooth(x,e,f))*smooth(y,g,h)*(1-smooth(y,i,j))*smooth(z,5,30)
    if 'chin' in o: l,(e,f)=o['chin']; l=np.array(sorted(l),float); d+=np.interp(y,l[:,0],l[:,1],left=0,right=0)*(1-smooth(x,e,f))*smooth(z,45,68)
    if 'dent' in o: a,b,c,s=o['dent']; d+=a*np.exp(-((x-b)**2+(y-c)**2)/2/s**2)*smooth(z,45,60)
    return d

def hook(model,reg):
    o=reg.c.side_face; use=[(n,q) for n,q in model.parts if n in('Portrait','Neck')]
    for n,q in model.parts:
        if n not in('Portrait','Neck','Eyes'): continue
        P=q['pos']*1000; d=field(o,P); Q=P.copy(); Q[:,2]+=d; N=q['normal']+(normals(Q,q['tris'])-normals(P,q['tris']))*(np.abs(d)>1e-6)[:,None]; q.update(pos=np.where(np.abs(d)[:,None]>1e-6,Q,P)/1000,normal=unit(N)); print(f'side face: {n} moved by {d.min():.1f} .. {d.max():.1f} mm')
    if 'jaw' in o and len(use)==2: iron(use,*o['jaw'])

def edge_of(t):
    e=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,c=np.unique(e,axis=0,return_counts=True); return u[c==1]

def iron(use,rounds,low,edge):
    """head and neck meet under the jaw at an angle, and the first rows of the neck make a fold of their own: both parts ironed as one surface, along the normal only. The edge of the head has more points
    than the one of the neck: they lie on the edges of the neck and follow them, so that no gap opens"""
    P=np.concatenate([q['pos'] for _,q in use])*1000; n0=len(use[0][1]['pos']); T=np.concatenate([use[0][1]['tris'],use[1][1]['tris']+n0]); own=np.arange(len(P))>=n0; _,first,key=np.unique(np.column_stack([P.round(3),own]),axis=0,return_index=True,return_inverse=True); key=key.ravel(); t=key[T]; t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]; q=P[first].copy(); m=len(q); nk=own[first]
    S=edge_of(t[nk[t[:,0]]]); S=S[(q[S,1]>640).all(1)]; H=np.unique(edge_of(t[~nk[t[:,0]]])); H=H[(q[H,1]<735)&(q[H,2]>-80)]; A,B=q[S[:,0]],q[S[:,1]]; d=B-A; u=(((q[H][:,None]-A[None])*d[None]).sum(-1)/(d*d).sum(-1).clip(1e-9)).clip(0,1); D=np.linalg.norm(A[None]+d[None]*u[...,None]-q[H][:,None],axis=-1); j=D.argmin(1); i=np.arange(len(H)); ok=D[i,j]<.4; sl=H[ok]; a,b=S[j[ok]].T; v=u[i,j][ok]
    held=lambda X: X[a]*(1-v)[:,None]+X[b]*v[:,None]; q0=q.copy(); q[sl]=held(q); R=q[sl]; ds=np.full(m,1e3); near=np.nonzero(~nk&(q[:,1]<700)&(q[:,2]>-5))[0]
    for k in range(0,len(near),2000): x=near[k:k+2000]; ds[x]=np.sqrt(((q[x][:,None]-R[None])**2).sum(-1)).min(1)
    w=np.where(nk,smooth(q[:,1],*low),1-smooth(ds,*edge))*smooth(q[:,2],-8,12)*(1-smooth(np.abs(q[:,0]),44,52)); E=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); s_=np.zeros(m,bool); s_[sl]=True; E=E[~s_[E].all(1)]
    # edges from the points in between go to both ends of the edge of the neck they lie on
    at=np.full(m,-1); at[sl]=np.arange(len(sl)); g=np.ones(len(E)); X=[E[~s_[E].any(1)]]; G=[np.ones(len(X[0]))]
    for c in(0,1): k=s_[E[:,c]]; n=E[k,1-c]; h=at[E[k,c]]; X+=[np.column_stack([a[h],n]),np.column_stack([b[h],n])]; G+=[1-v[h],v[h]]
    X,G=np.concatenate(X),np.concatenate(G); k=(w[X]>0).any(1)&(G>1e-3); X,G=X[k],G[k]; cn=np.bincount(X.ravel(),np.repeat(G,2),m).clip(1e-6); has=np.bincount(X.ravel(),minlength=m)>0
    def turned(p):
        fp=p[t]; e=unit(np.roll(fp,-1,1)-fp); an=np.arccos((-e*np.roll(e,1,1)).sum(-1).clip(-1,1)); fn=unit(np.cross(e[:,0],e[:,1])); n=np.zeros((m,3)); np.add.at(n,t,fn[:,None]*an[...,None]); np.add.at(n,a,n[sl]*(1-v)[:,None]); np.add.at(n,b,n[sl]*v[:,None]); n[sl]=held(n); return unit(n)
    for _ in range(rounds):
        s=np.zeros_like(q); np.add.at(s,X[:,0],q[X[:,1]]*G[:,None]); np.add.at(s,X[:,1],q[X[:,0]]*G[:,None]); nn=turned(q); d=np.where(has[:,None],s/cn[:,None]-q,0); q=q+nn*((d*nn).sum(1)*w*.5)[:,None]; q[sl]=held(q)
    mv=np.linalg.norm(q-q0,axis=1); nn=turned(q); f=np.maximum(w*(mv>.01),0); W=np.zeros(m); W[S.ravel()]=1; W[sl]=1; f=np.maximum(f,W*smooth(q[:,2],-8,12))
    for i,(n,g) in enumerate(use):
        k=key[own==bool(i)]; g.update(pos=np.where(mv[k][:,None]>1e-4,q[k]/1000,g['pos']),normal=unit(mix(g['normal'],nn[k],f[k])))
    print(f'side face: under the jaw {(w>.5).sum()} points ironed, moved by up to {mv.max():.1f} mm, {len(sl)} points of the head on the edge of the neck')
