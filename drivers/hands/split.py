"""split.py <seams.npz> <flat.npz> <seams out> <flat out>: a chart that lies over itself is taken apart: from its middle outwards every triangle stays that covers no other, the rest becomes charts of its own.
Adds 'like' per triangle = the kind of chart it came from (0-3 fingers, 4 thumb, 5-9 nails, 10 palm, 11 back, 12 sleeve)"""
import sys,numpy as np,heapq
z=dict(np.load(sys.argv[1])); f=dict(np.load(sys.argv[2])); U=f['uv'].astype(float); T=z['tris']; lab=z['lab'].copy(); part=z['part']; like=lab.copy()
def tri_over(a,b,e):        # share of area: do two triangles overlap by more than e (clip a with b)
    p=[tuple(q) for q in a]
    for i in range(3):
        c,d=b[i],b[(i+1)%3]; s=lambda q: (d[0]-c[0])*(q[1]-c[1])-(d[1]-c[1])*(q[0]-c[0]); o=[]
        for j in range(len(p)):
            q,r=p[j],p[(j+1)%len(p)]; x,y=s(q),s(r)
            if x>=0: o.append(q)
            if x*y<0: t=x/(x-y); o.append((q[0]+(r[0]-q[0])*t,q[1]+(r[1]-q[1])*t))
        p=o
        if len(p)<3: return False
    q=np.array(p); return abs((q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)).sum())/2>e
new=13
for pt in(3,4):
    for l in range(13):
        K=np.nonzero((part==pt)&(lab==l))[0]; u=U[K]; A=((u[:,1,0]-u[:,0,0])*(u[:,2,1]-u[:,0,1])-(u[:,1,1]-u[:,0,1])*(u[:,2,0]-u[:,0,0]))/2
        if np.median(A)<0: u=u[:,::-1]; A=-A
        e=np.abs(A).mean()*.004; lo,hi=u.min(1),u.max(1); N=len(K); O=[[] for _ in K]
        for i in range(N):
            for j in np.nonzero((lo[i+1:]<hi[i]).all(1)&(hi[i+1:]>lo[i]).all(1))[0]+i+1:
                if A[i]>0 and A[j]>0 and tri_over(u[i],u[j],e): O[i].append(j); O[j].append(i)
        if not any(O): continue
        E={}; nb=[[] for _ in K]
        for i,t in enumerate(T[K]):
            for a in range(3): E.setdefault(tuple(sorted((t[a],t[(a+1)%3]))),[]).append(i)
        for v in E.values():
            for a in v:
                for b in v:
                    if a!=b: nb[a].append(b)
        left=set(range(N)); first=True; made=[]
        while left:
            deg={i:len(O[i])>0 for i in left}; m=u.reshape(-1,2).mean(0); start=min(left,key=lambda i:(deg[i],np.linalg.norm(u[i].mean(0)-m))); q=[(0.,start)]; got=set(); seen={start}
            while q:
                d,i=heapq.heappop(q)
                if any(j in got for j in O[i]): continue
                got.add(i)
                for j in nb[i]:
                    if j in left and j not in seen: seen.add(j); heapq.heappush(q,(d+np.linalg.norm(u[j].mean(0)-u[i].mean(0))+(3*np.sqrt(np.abs(A).mean()) if O[j] else 0),j))
            left-=got
            if not first: lab[K[sorted(got)]]=new; new+=1
            made.append(len(got)); first=False
        print('hand',pt,'chart',l,'pairs over each other',sum(map(len,O))//2,'-> pieces',made)
z['lab']=lab; z['like']=like; np.savez_compressed(sys.argv[3],**z); f['uv']=U.astype(f['uv'].dtype); np.savez_compressed(sys.argv[4],**f); print('charts',len(np.unique(lab*10+part)))
