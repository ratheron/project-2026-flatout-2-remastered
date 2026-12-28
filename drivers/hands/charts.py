"""charts.py <hands.npz> <seams.npz>: how the skin of the rounder hands is cut: per hand ten charts for fingers and nails, palm, back, end in the sleeve. unwrap.py lays them flat, packit.py places them"""
import sys,types,heapq,numpy as np
sys.modules.setdefault('fo2kit',types.ModuleType('fo2kit'))
import lady,grip; from surface import *; MALE='male' in sys.argv; SIZE=.86 if MALE else lady.SIZE
h=np.load(sys.argv[1]); P=h['pos'].astype(float); T=h['tris']; G=grip.fields('male',h) if MALE else lady.fields(h); part=h['part']; W=np.zeros(len(P))
w,s,a,b,f=G.T; r=lady.bend(a,b)*.9; s=s*SIZE; thumb=np.rint(f)==4; tn=unit(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])); area=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)/2
E=np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); order=np.lexsort((E[:,1],E[:,0])); u,first=np.unique(E[order],axis=0,return_index=True); two=np.array([(order[i]//3,order[i+1]//3) if i+1<len(E) and (E[order[i+1]]==E[order[i]]).all() else (order[i]//3,-1) for i in first]); ln=np.linalg.norm(P[u[:,0]]-P[u[:,1]],axis=1); inner=two[:,1]>=0
def pieces(sel,lab):
    """connected pieces of triangles with the same label"""
    g=np.where(sel,np.arange(len(T)),-1)
    k=inner&sel[two[:,0]]&sel[two[:,1]]&(lab[two[:,0]]==lab[two[:,1]]); q=two[k]
    while True:
        m=g.copy(); lo=np.minimum(g[q[:,0]],g[q[:,1]]); np.minimum.at(m,q[:,0],lo); np.minimum.at(m,q[:,1],lo); m=np.where(m>=0,m[m],-1)
        if (m==g).all(): return g
        g=m
own=np.array([np.bincount(np.rint(x).astype(int),minlength=5).argmax() for x in f[T]]); S=s[T].mean(1); far=np.array([48,50,46,40,40.])
lab=np.where(tn[:,2]>-.1,10,11); lab[S<far[own]]=own[S<far[own]]; ax=np.abs(P[T][:,:,0]).mean(1); lab[h['reg']>=40]=12
def even(lab,rounds,which):
    """borders between palm and back, and of the fingers: every triangle like most of its neighbours (by the length of the edges)"""
    for _ in range(rounds):
        v=np.zeros((len(T),13)); q=two[inner]; l=ln[inner]; np.add.at(v,(q[:,0],lab[q[:,1]]),l); np.add.at(v,(q[:,1],lab[q[:,0]]),l); v[np.arange(len(T)),lab]+=1e-6; new=v.argmax(1); k=np.isin(lab,which)&np.isin(new,which); lab=np.where(k,new,lab)
    return lab
def single(lab):
    """every label is one piece per hand, small ones go to the neighbour"""
    for _ in range(30):
        g=pieces(np.ones(len(T),bool),lab); ids=np.unique(g); A=np.bincount(g,area,len(T)); n=0
        for i in ids:
            t=g==i; l=lab[i]; pt=part[i]; best=max((A[j],j) for j in ids if lab[j]==l and part[j]==pt)[1]
            if i!=best: q=np.concatenate([two[inner&t[two[:,0]]&~t[two[:,1]]][:,1],two[inner&~t[two[:,0]]&t[two[:,1]]][:,0]]); lab[t]=np.bincount(lab[q]).argmax(); n+=1; break
        if not n: return lab
    return lab
lab=single(even(lab,12,(10,11))); lab=single(even(lab,3,(0,1,2,3,4,10,11)))
nail=(b[T]>.02).all(1)&(np.abs(r[T]).max(1)<.8)&(s[T].min(1)<np.where(own==4,12.5,9.5))&(s[T].max(1)<np.where(own==4,19,14.5))&(lab<5); lab[nail]=5+own[nail]; lab=lab if '-plain' in sys.argv else lab
g=pieces(np.ones(len(T),bool),lab)
for pt in(3,4):          # one piece per nail
    for i in range(5):
        k=np.nonzero((part==pt)&(lab==5+i))[0]; j=np.unique(g[k]); A=[area[g==x].sum() for x in j]
        for x in j:
            if x!=j[int(np.argmax(A))]: lab[g==x]=i
lab=single(lab)
def path(start,goal,ok,cost):
    """shortest way over the edges inside of a chart"""
    N={}; [ (N.setdefault(x,[]).append((y,c)),N.setdefault(y,[]).append((x,c))) for (x,y),c in zip(u[ok].tolist(),cost[ok]) ]; d={v:0. for v in start}; pre={}; H=[(0.,v) for v in start]; heapq.heapify(H)
    while H:
        c,v=heapq.heappop(H)
        if c>d[v]: continue
        if v in goal:
            q=[v]
            while v in pre: v=pre[v]; q.append(v)
            return q
        for y,k in N.get(v,()):
            if c+k<d.get(y,1e18): d[y]=c+k; pre[y]=v; heapq.heappush(H,(c+k,y))
    raise SystemExit('no way')
seam=~inner|(lab[two[:,0]]!=lab[two[:,1]])
key={tuple(e):i for i,e in enumerate(u.tolist())}
for pt in(3,4):
    for i in range(13):
        k=(part==pt)&(lab==i)
        if not k.any(): continue
        while True:      # until the chart is a disk: its borders are joined by cuts, for the fingers along their inner side
            me=(k[two[:,0]]|(inner&k[two[:,1]])); q=u[me&seam]; v=np.unique(q); c={x:x for x in v.tolist()}
            def root(x):
                while c[x]!=x: c[x]=c[c[x]]; x=c[x]
                return x
            for x,y in q.tolist(): c[root(x)]=root(y)
            R={}; [R.setdefault(root(x),set()).add(x) for x in v.tolist()]
            if len(R)<2: break
            L=sorted(R.values(),key=len)[::-1]; mid=.5*(b[u[:,0]]+b[u[:,1]]); cost=ln*(1+6*np.clip(mid+1,0,2)) if i<5 else ln*1.; o=set().union(*L[1:]); w_=path(list(L[0]),o,me&~seam,cost); [seam.__setitem__(key[tuple(sorted(e))],True) for e in zip(w_,w_[1:])]
g=pieces(np.ones(len(T),bool),lab); print('charts',len(np.unique(g)),'length of the cuts',ln[seam].sum().round(),'mm')
for pt in(3,4): print(pt,{i:(int(((part==pt)&(lab==i)).sum()),int(area[(part==pt)&(lab==i)].sum())) for i in range(13)})
np.savez(sys.argv[2],pos=P*(.80 if MALE else lady.SIZE),tris=T,seams=u[seam],lab=lab,part=part,grip=G)
