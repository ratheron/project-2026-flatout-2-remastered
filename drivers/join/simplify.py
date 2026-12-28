"""Fewer triangles: edges are collapsed onto one of their ends, cheapest first (quadrics over position and texture coordinates,
Garland & Heckbert 1998). Points keep position, normal, uv and weights, so the texture and the shading stay as they were.
Points on seams and open edges stay, or with seams=True go along the edge, on both sides of a seam at once."""
import heapq
import numpy as np

def simplify(pos,uv,W,tris,target,cost=None,uvscale=.25,seams=False,fixed=None,steps=None):
    """pos in mm, uv in atlas pixels; cost = factor per point; fixed = points that stay in any case; steps = a list that gets (highest price so far, triangles) every 1.5 % on the way down; returns the remaining triangles"""
    T=[list(map(int,t)) for t in tris]; n=len(pos); cost=np.ones(n) if cost is None else cost
    X=np.column_stack([pos,uv*uvscale]).astype(float); _,k,c=np.unique(pos.round(3),axis=0,return_inverse=True,return_counts=True); lock=c[k.ravel()]>1
    e=np.sort(np.asarray(tris)[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,c=np.unique(e,axis=0,return_counts=True); lock[u[c!=2].ravel()]=True; fixed=np.zeros(n,bool) if fixed is None else fixed; lock|=fixed
    k=k.ravel(); bn={}       # neighbours along the open edges
    if seams:
        for x,y in u[c==1]: bn.setdefault(int(x),[]).append(int(y)); bn.setdefault(int(y),[]).append(int(x))
        bad=set(u[c>2].ravel().tolist()); same={}
        for v in range(n): same.setdefault(int(k[v]),[]).append(v)
        def sides(a):
            """the point and its copy on the other side of the seam; None = has to stay"""
            g=same[int(k[a])]; return None if len(g)>2 or any(fixed[x] or len(bn.get(x,()))!=2 or x in bad for x in g) else [a]+[x for x in g if x!=a]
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
    def along(a):
        """cheapest way of a point on an edge: (price, [(point, goes to) on every side])"""
        g=sides(a); best=None
        if g is None: return None
        for b in bn[a]:
            p=[]; c=0.
            for x in g:
                y=next((y for y in bn[x] if k[y]==k[b]),None)
                if y is None: break
                o=bn[x][0] if bn[x][1]==y else bn[x][1]
                if o==y or o in bn[y]: break
                d=X[o]-X[y]; l=d@d; f=X[x]-X[y]-d*np.clip((X[x]-X[y])@d/max(l,1e-9),0,1)
                if np.sqrt(f[3:]@f[3:])>2.5*uvscale: break      # the border of a piece on the skin moves by 2.5 pixels at most
                c+=price(x,y)+(f@f)*l*cost[x]; p.append((x,y))
            else:
                if best is None or c<best[0]: best=(c,p)
        return best
    def push(a):
        if lock[a]:
            if a in bn:
                z=along(a)
                if z: heapq.heappush(heap,(z[0],ver[a],a,-1))
            return
        best=None
        for b in {v for i in vt[a] for v in T[i]}-{a}:
            c=price(a,b)
            if best is None or c<best[0]: best=(c,b)
        if best: heapq.heappush(heap,(best[0],ver[a],a,best[1]))
    def allowed(a,b,common=2):
        na={v for i in vt[a] for v in T[i]}-{a}; nb={v for i in vt[b] for v in T[i]}-{b}
        if len(na&nb)!=common: return False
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
    def join(a,b):
        """a becomes b; returns how many triangles are gone"""
        gone=0
        for i in list(vt[a]):
            if b in T[i]:
                for x in T[i]: vt[x].discard(i)
                T[i]=None; gone+=1
            else: T[i]=[b if x==a else x for x in T[i]]; vt[b].add(i)
        vt[a]=set(); QA[b]+=QA[a]; QB[b]+=QB[a]; QC[b]+=QC[a]
        return gone
    for a in range(n): push(a)
    alive=len(T); blocked={}
    top=0.; mark=alive+1
    while alive>target and heap:
        if steps is not None and alive<mark: steps.append((top,np.array([f for f in T if f is not None]))); mark=alive*.985
        c,v,a,b=heapq.heappop(heap)
        if v!=ver[a] or not vt[a]: continue
        if b<0:
            z=along(a)
            if z is None or not all(allowed(x,y,1) for x,y in z[1]): continue
            if heap and z[0]>heap[0][0]*1.0001+1e-12 and z[0]>c*1.0001: heapq.heappush(heap,(z[0],ver[a],a,-1)); continue
            for x,y in z[1]:
                o=bn[x][0] if bn[x][1]==y else bn[x][1]; bn[o]=[y if w==x else w for w in bn[o]]; bn[y]=[o if w==x else w for w in bn[y]]; del bn[x]; same[int(k[x])].remove(x); alive-=join(x,y)
            top=max(top,c)
            for x,y in z[1]:
                for w in {v for i in vt[y] for v in T[i]}: ver[w]+=1; push(w)
            continue
        if not vt[b] or not allowed(a,b):
            # try the other neighbours once
            o=sorted((price(a,x),x) for x in {v for i in vt[a] for v in T[i]}-{a,b}); o=next((x for x in o if allowed(a,x[1])),None)
            if o is None: continue
            if heap and o[0]>heap[0][0]*1.0001+1e-12 and blocked.get(a)!=ver[a]: blocked[a]=ver[a]; heapq.heappush(heap,(o[0],ver[a],a,o[1])); continue
            b=o[1]
        alive-=join(a,b); top=max(top,c)
        for x in {v for i in vt[b] for v in T[i]}: ver[x]+=1; push(x)
    return np.array([f for f in T if f is not None])
