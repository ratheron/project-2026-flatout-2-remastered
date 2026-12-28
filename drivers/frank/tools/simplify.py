"""Fewer triangles: edges are collapsed onto one of their ends, cheapest first (quadrics over position and texture coordinates,
Garland & Heckbert 1998). Points keep position, normal, uv and weights, so the texture and the shading stay as they were.
Points on seams and open edges only move along nothing: they stay."""
import heapq
import numpy as np

def simplify(pos,uv,W,tris,target,cost=None,uvscale=.25):
    """pos in mm, uv in atlas pixels; cost = factor per point; returns the remaining triangles"""
    T=[list(map(int,t)) for t in tris]; n=len(pos); cost=np.ones(n) if cost is None else cost
    X=np.column_stack([pos,uv*uvscale]).astype(float); _,k,c=np.unique(pos.round(3),axis=0,return_inverse=True,return_counts=True); lock=c[k.ravel()]>1
    e=np.sort(np.asarray(tris)[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,c=np.unique(e,axis=0,return_counts=True); lock[u[c!=2].ravel()]=True
    # quadrics: squared distance to the plane of each triangle in R5, times its area
    t=np.asarray(tris); p,q,r=X[t[:,0]],X[t[:,1]],X[t[:,2]]; e1=q-p; L=np.linalg.norm(e1,axis=1,keepdims=True); e1/=np.maximum(L,1e-9); d=r-p; e2=d-(d*e1).sum(1,keepdims=True)*e1; H=np.linalg.norm(e2,axis=1,keepdims=True); e2/=np.maximum(H,1e-9); area=(L*H/2).ravel()
    I=np.eye(5)[None]; A=I-e1[:,:,None]*e1[:,None]-e2[:,:,None]*e2[:,None]; pe1=(p*e1).sum(1,keepdims=True); pe2=(p*e2).sum(1,keepdims=True); b=pe1*e1+pe2*e2-p; c0=(p*p).sum(1)-pe1.ravel()**2-pe2.ravel()**2
    QA=np.zeros((n,5,5)); QB=np.zeros((n,5)); QC=np.zeros(n)
    for j in range(3): np.add.at(QA,t[:,j],A*area[:,None,None]); np.add.at(QB,t[:,j],b*area[:,None]); np.add.at(QC,t[:,j],c0*area)
    vt=[set() for _ in range(n)]
    for i,f in enumerate(T):
        for v in f: vt[v].add(i)
    ver=[0]*n; heap=[]; P=pos.astype(float)
    def price(a,b):     # a goes to b
        x=X[b]; q=x@(QA[a]+QA[b])@x+2*(QB[a]+QB[b])@x+QC[a]+QC[b]; w=np.abs(W[a]-W[b]).sum(); return (max(q,0)+1e-3*((X[a]-x)**2).sum())*cost[a]*(1+4*w)
    def push(a):
        if lock[a]: return
        best=None
        for b in {v for i in vt[a] for v in T[i]}-{a}:
            c=price(a,b)
            if best is None or c<best[0]: best=(c,b)
        if best: heapq.heappush(heap,(best[0],ver[a],a,best[1]))
    def allowed(a,b):
        na={v for i in vt[a] for v in T[i]}-{a}; nb={v for i in vt[b] for v in T[i]}-{b}
        if len(na&nb)!=2: return False
        for i in vt[a]:
            if b in T[i]: continue
            f=T[i]; g=[b if v==a else v for v in f]; m=np.cross(P[f[1]]-P[f[0]],P[f[2]]-P[f[0]]); k=np.cross(P[g[1]]-P[g[0]],P[g[2]]-P[g[0]])
            if m@k<.35*np.sqrt(m@m)*np.sqrt(k@k)+1e-9: return False
            # no folded texture and no needles
            s=lambda h: (uv[h[1]][0]-uv[h[0]][0])*(uv[h[2]][1]-uv[h[0]][1])-(uv[h[1]][1]-uv[h[0]][1])*(uv[h[2]][0]-uv[h[0]][0])
            if s(f)*s(g)<=0: return False
            l=max(((P[g[j]]-P[g[j-1]])**2).sum() for j in range(3))
            if np.sqrt(k@k)<.06*l: return False
        return True
    for a in range(n): push(a)
    alive=len(T); blocked={}
    while alive>target and heap:
        c,v,a,b=heapq.heappop(heap)
        if v!=ver[a] or not vt[a]: continue
        if not vt[b] or not allowed(a,b):
            # try the other neighbours once
            o=sorted((price(a,x),x) for x in {v for i in vt[a] for v in T[i]}-{a,b}); o=next((x for x in o if allowed(a,x[1])),None)
            if o is None: continue
            if heap and o[0]>heap[0][0]*1.0001+1e-12 and blocked.get(a)!=ver[a]: blocked[a]=ver[a]; heapq.heappush(heap,(o[0],ver[a],a,o[1])); continue
            b=o[1]
        for i in list(vt[a]):
            if b in T[i]:
                for x in T[i]: vt[x].discard(i)
                T[i]=None; alive-=1
            else: T[i]=[b if x==a else x for x in T[i]]; vt[b].add(i)
        vt[a]=set(); QA[b]+=QA[a]; QB[b]+=QB[a]; QC[b]+=QC[a]
        for x in {v for i in vt[b] for v in T[i]}: ver[x]+=1; push(x)
    return np.array([f for f in T if f is not None])
