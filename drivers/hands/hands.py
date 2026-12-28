"""Rounder hands. The hands of the game have a few long triangles, so that the knuckles end in wedges. Here every hand is divided finely, its triangles are evened out,
the surface is smoothed (Taubin: without shrinking) and thinned out again. Every point also gets how open it lies to the light and how far it is hidden behind the fingers, and whether it belongs to a finger in front of the palm.
One file per gender, the same for all characters: python -B tools/hands.py -> tools/hands_<gender>.npz (pos, tris, uvt, reg, src = triangle of the game's hand whose chart it lies in, W, part, light, hid, tip)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from costume import CACHE,CUFF,unit,wrists_

def smooth(x,a,b): t=((x-a)/(b-a)).clip(0,1); return t*t*(3-2*t)

def edges(T):
    """edge -> its two triangles; open edges and edges with more triangles have -1"""
    e=np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,inv,c=np.unique(e,axis=0,return_inverse=True,return_counts=True); inv=inv.ravel(); o=np.argsort(inv,kind='stable'); s=np.r_[0,np.cumsum(c)[:-1]]; two=np.where((c==2)[:,None],np.column_stack([o[s],o[np.minimum(s+1,len(o)-1)]])//3,-1); return u,inv.reshape(-1,3),two

def split(P,W,T,U,S,L,onto=None,off=.45,times=7):     # only the longest edge of a triangle, so that no slivers arise
    """all inner edges longer than L are halved, the neighbours agree. onto(points): the surface to stay on; then only edges whose middle lies off it are halved"""
    for _ in range(times):       # (at an open edge it would never end)
        u,te,two=edges(T); l=np.linalg.norm(P[u[:,0]]-P[u[:,1]],axis=1); top=np.zeros(len(u),bool); top[te[np.arange(len(T)),l[te].argmax(1)]]=True; long=(l>L)&(two[:,0]>=0)&top; mid=P[u].mean(1)
        if onto and long.any(): k=np.nonzero(long)[0]; to=onto(mid[k]); long[k]=np.linalg.norm(to-mid[k],axis=1)>off; mid[k]=to
        if not long.any(): break
        no=np.where(long,len(P)+np.cumsum(long)-1,-1); P=np.concatenate([P,mid[long]]); W=np.concatenate([W,W[u[long]].mean(1)]); NT=[];NU=[];NS=[]
        for t,uv,s,e in zip(T,U,S,te):
            m=no[e]; k=int((m>=0).sum())
            if not k: NT.append(t); NU.append(uv); NS.append(s); continue
            h=(uv+uv[[1,2,0]])/2; q=lambda *c: (NT.append([(t[i] if i<3 else m[i-3]) for i in c]),NU.append([(uv[i] if i<3 else h[i-3]) for i in c]),NS.append(s))
            if k==3: q(0,3,5); q(3,1,4); q(5,4,2); q(3,4,5)
            else:
                r=int(np.argmax(m>=0)) if k==1 else int((np.argmax(m<0)+1)%3); a,b,c=r,(r+1)%3,(r+2)%3; ab,bc=3+a,3+b      # one: edge ab; two: ab and bc
                if k==1: q(a,ab,c); q(ab,b,c)
                else:
                    q(ab,b,bc)
                    if np.linalg.norm(P[t[a]]-P[m[b]])<np.linalg.norm(P[m[a]]-P[t[c]]): q(a,ab,bc); q(a,bc,c)
                    else: q(a,ab,c); q(ab,bc,c)
        T,U,S=np.array(NT),np.array(NU),np.array(NS)
    return P,W,T,U,S

def flip(P,T,U,chart,rounds=3):
    """edges are turned where that makes better triangles, within a chart of the texture"""
    area=lambda a,b,c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); n=0
    def worst(a,b,c):   # 1 - cosine of the smallest angle
        e=[(b-a).tolist(),(c-b).tolist(),(a-c).tolist()]; d=lambda x,y: x[0]*y[0]+x[1]*y[1]+x[2]*y[2]; l=[max(d(v,v),1e-18)**.5 for v in e]; return 1-max(-d(e[i],e[i-1])/l[i]/l[i-1] for i in range(3))
    T=T.copy(); U=U.copy()
    for _ in range(rounds):
        u,te,two=edges(T); done=np.zeros(len(T),bool); have={tuple(x) for x in u}; k0=n
        for (a,b),(f,g) in zip(u,two):
            if f<0 or done[f] or done[g] or chart[f]!=chart[g]: continue
            i=[j for j in range(3) if T[f][j] not in(a,b)]; j=[j for j in range(3) if T[g][j] not in(a,b)]
            if len(i)!=1 or len(j)!=1: continue
            i,j=i[0],j[0]; c,d=T[f][i],T[g][j]; p,q=T[f][(i+1)%3],T[f][(i+2)%3]
            if c==d or (min(c,d),max(c,d)) in have or T[g][(j+1)%3]!=q: continue
            uc,ud,up,uq=(v.copy() for v in(U[f][i],U[g][j],U[f][(i+1)%3],U[f][(i+2)%3]))
            if np.abs(up-U[g][(j+2)%3]).max()>1e-6 or np.abs(uq-U[g][(j+1)%3]).max()>1e-6: continue
            s=area(uc,up,uq); s1,s2=area(uc,up,ud),area(uc,ud,uq)
            if s1*s<=.02*s*s or s2*s<=.02*s*s: continue
            n1,n2=np.cross(P[p]-P[c],P[q]-P[c]),np.cross(P[q]-P[d],P[p]-P[d]); m1,m2=np.cross(P[p]-P[c],P[d]-P[c]),np.cross(P[d]-P[c],P[q]-P[c]); nn=n1+n2
            if m1@nn<=0 or m2@nn<=0 or n1@n2<.5*np.linalg.norm(n1)*np.linalg.norm(n2) or m1@m2<.5*np.linalg.norm(m1)*np.linalg.norm(m2): continue
            if min(worst(P[c],P[p],P[d]),worst(P[c],P[d],P[q]))<=min(worst(P[c],P[p],P[q]),worst(P[d],P[q],P[p]))+.02: continue
            T[f]=[c,p,d]; U[f]=[uc,up,ud]; T[g]=[c,d,q]; U[g]=[uc,ud,uq]; done[[f,g]]=True; have.add((min(c,d),max(c,d))); n+=1
        if n==k0: break
    return T,U

def taubin(P,T,w,rounds,a=.5,b=-.53):
    e=np.unique(np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); deg=np.bincount(e.ravel(),minlength=len(P)).clip(1)[:,None]
    for _ in range(rounds):
        for f in(a,b):
            s=np.zeros_like(P); np.add.at(s,e[:,0],P[e[:,1]]); np.add.at(s,e[:,1],P[e[:,0]]); P=P+(s/deg-P)*f*w[:,None]
    return P

def knuckles(P,T,x,cu,deep=12.,power=2.2):
    """seen from the end the four fingers are bars with a narrow edge: every section across a finger gets a round back. x = distance from the middle of the body"""
    # the surface as many points: height, depth, distance
    q=np.column_stack([x,P[:,1:]]); t=T[(x[T]>cu+60).all(1)]; n=8; w=np.array([(i,j,n-i-j) for i in range(n+1) for j in range(n+1-i)])/n; D=np.einsum('kc,tcd->tkd',w,q[t]).reshape(-1,3); O=D[D[:,0]>cu+.62*(x.max()-cu)]
    y=O[:,1]; lines=np.column_stack([np.linspace(y.min()+12,y.max()-12,4),np.zeros(4)]); z0=O[:,2].mean(); at=lambda z: lines[:,0]+lines[:,1]*(z[:,None]-z0)
    for r in range(40):         # middle line of every finger, slanting with the depth
        j=np.abs(y[:,None]-at(O[:,2])).argmin(1)
        for i in range(4):
            k=j==i
            if k.sum()>50: lines[i]=[(y[k].min()+y[k].max())/2,0] if r<12 else (lambda A: np.linalg.lstsq(A.T@A+np.diag([0,3e3*0+1e-6]),A.T@y[k],rcond=None)[0])(np.column_stack([np.ones(k.sum()),O[k,2]-z0]))
        if r>=12: lines[:,1]=lines[:,1].clip(-.25,.25)
    gap=np.diff(np.sort(lines[:,0])).min()/2-.4; v=np.nonzero(x>cu+66)[0]; out=P.copy(); S=[]
    for k in v:
        s=D[np.abs(D[:,2]-P[k,2])<4]; r=np.sort(s[np.abs(s[:,0]-x[k])<1.6][:,1]); y_=P[k,1]
        if len(r)<4: continue
        cut=np.nonzero(np.diff(r)>2.)[0]; lo=max([r[0]]+[r[c+1] for c in cut if r[c+1]<=y_+1]); hi=min([r[-1]]+[r[c] for c in cut if r[c]>=y_-1])        # the finger it belongs to: up to the next gap
        if hi-lo>2.6*gap: c=at(P[k:k+1,2])[0]; c=c[np.abs(c-y_).argmin()]; lo,hi=max(lo,c-gap),min(hi,c+gap)
        m=(lo+hi)/2; n_=s[np.abs(s[:,1]-m)<gap*.8]; e=n_[:,0].max() if len(n_) else 0
        if x[k]<e-deep*1.6: continue
        have=max((hi-lo)/2,1.); u=((x[k]-(e-deep))/(deep+1.2)).clip(0,1); want=gap*(1-u**power)**(1/power); f=np.clip(want/have,1,2.2); f=1+(f-1)*smooth(np.array(x[k]),e-deep*1.6,e-deep*.9); out[k,1]=m+(y_-m)*f; S.append(f)
    print('   fingers at',lines[:,0].round(),'slant',lines[:,1].round(2),'half width',round(gap,1),'widened',np.percentile(S,[10,50,90]).round(2)); return out,(lines,z0,gap)

def normals(P,T):
    f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); n=np.zeros_like(P); [np.add.at(n,T[:,i],f) for i in range(3)]; return unit(n)

def cast(O,d,P,T,far=1e9):
    """distance from the points O in the direction d to the surface"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; h=np.cross(d,f); det=(e*h).sum(1); det=np.where(abs(det)<1e-9,1e-9,det); k=lambda n: (O@n.T-(a*n).sum(1))/det; u=k(h); v=k(np.cross(e,d)); t=k(np.cross(e,f)); return np.where((u>=0)&(v>=0)&(u+v<=1)&(t>1e-3)&(t<far),t,np.inf).min(1)

def walls(O,d,P,T):
    """how many surfaces lie behind the points O in the direction d"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; h=np.cross(d,f); det=(e*h).sum(1); det=np.where(abs(det)<1e-9,1e-9,det); k=lambda n: (O@n.T-(a*n).sum(1))/det; u=k(h); v=k(np.cross(e,d)); t=k(np.cross(e,f)); return ((u>=0)&(v>=0)&(u+v<=1)&(t>1e-3)).sum(1)

def spread(v,T,n,rounds):
    e=np.unique(np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); deg=np.bincount(e.ravel(),minlength=n).clip(1)
    for _ in range(rounds): s=np.zeros(n); np.add.at(s,e[:,0],v[e[:,1]]); np.add.at(s,e[:,1],v[e[:,0]]); v=(v+s/deg)/2
    return v

def thin(P,T,U,S,chart,target,cost):
    """fewer triangles: a point moves onto a neighbour, cheapest first (quadrics). Unlike simplify.py also along the seams of the charts: every corner takes the texture place of the neighbour on its own side"""
    import heapq
    T=T.tolist(); P=P.tolist(); U=np.rint(U*2**20).astype(int).tolist(); U=[[(*c,k) for c in t] for t,k in zip(U,chart.tolist())]; vt=[set() for _ in P]; [vt[v].add(i) for i,t in enumerate(T) for v in t]
    sub=lambda a,b: (a[0]-b[0],a[1]-b[1],a[2]-b[2]); cr=lambda a,b: (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]); dot=lambda a,b: a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; ar=lambda a,b,c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    Q=np.zeros((len(P),4,4))
    for t in T: n=np.array(cr(sub(P[t[1]],P[t[0]]),sub(P[t[2]],P[t[0]]))); l=max(np.linalg.norm(n),1e-9); q=np.append(n/l,-n@P[t[0]]/l); q=np.outer(q,q)*l/2; Q[t]+=q
    u,_,two=edges(np.array(T)); lock=set(u[two[:,0]<0].ravel().tolist()); ver=[0]*len(P); heap=[]; count=len(T); dead=[False]*len(T)
    def moves(a,b):
        both=vt[a]&vt[b]; to={}
        if len(both)!=2 or len({v for i in vt[a] for v in T[i]}&{v for i in vt[b] for v in T[i]})!=4: return None
        for i in both: to[U[i][T[i].index(a)]]=U[i][T[i].index(b)]
        out=[]
        for i in vt[a]-both:
            t,j=T[i],T[i].index(a); c,d=t[j-2],t[j-1]; w=to.get(U[i][j])
            if w is None: return None
            n=cr(sub(P[c],P[a]),sub(P[d],P[a])); m=cr(sub(P[c],P[b]),sub(P[d],P[b])); nn,mm=dot(n,n)**.5,dot(m,m)**.5; e=max(dot(x,x) for x in(sub(P[c],P[b]),sub(P[d],P[b]),sub(P[c],P[d]))); s0,s1=ar(U[i][j],U[i][j-2],U[i][j-1]),ar(w,U[i][j-2],U[i][j-1])
            if dot(n,m)<.6*nn*mm or mm<.12*e or s0*s1<=0 or abs(s1)<.05*abs(s0): return None
            out.append((i,j,w))
        return both,out
    def push(a):
        if a in lock: return
        best=None
        for b in {v for i in vt[a] for v in T[i]}-{a}:
            x=np.array(P[b]+[1.]); d=sub(P[a],P[b]); c=(max(x@(Q[a]+Q[b])@x,0)+.004*dot(d,d))*cost[a]
            if best is None or c<best[0]:
                if moves(a,b): best=(c,b)
        if best: heapq.heappush(heap,(best[0],ver[a],a,best[1]))
    for a in range(len(P)):
        if vt[a]: push(a)
    while count>target and heap:
        c,k,a,b=heapq.heappop(heap)
        if k!=ver[a] or not vt[a]: continue
        m=moves(a,b) if vt[b] else None
        if m is None: ver[a]+=1; push(a) if vt[b] else None; continue
        both,out=m
        for i in both: [vt[v].discard(i) for v in T[i]]; dead[i]=True; count-=1
        for i,j,w in out: T[i][j]=b; U[i][j]=w; vt[b].add(i)
        vt[a]=set(); Q[b]+=Q[a]
        for v in {v for i in vt[b] for v in T[i]}: ver[v]+=1; push(v)
    k=[i for i in range(len(T)) if not dead[i]]; return np.array([T[i] for i in k]),np.array([U[i] for i in k])[...,:2]/2**20,S[k]

def make(gender,target,L=6.,rounds=10,rays=96):
    import pack; z=wrists_(dict(np.load(CACHE/f'body_{gender}.npz')),CUFF[gender]); cu=CUFF[gender]; out=[]; k=np.nonzero(z['part']<9)[0]; chart=np.zeros(len(z['tris']),int)
    for i,c in enumerate(pack.islands(z['uvt'],z['reg'])): chart[c]=i
    rng=np.random.default_rng(1); gold=np.arange(rays)+.5; ph=np.arccos(1-2*gold/rays); th=np.pi*(1+5**.5)*gold; ball=np.column_stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)])
    for sd,sg in((0,-1),(1,1)):
        s=np.nonzero(z['part']==3+sd)[0]; u,T=np.unique(z['tris'][s],return_inverse=True); T=T.reshape(-1,3); P=z['pos'][u].astype(float); W=z['W'][u].astype(float); U=z['uvt'][s].astype(float); S=s.copy(); P0,T0=P.copy(),T.copy()
        P1,W1,T1,U1,S1=P,W,T,U,S; n0=len(P)
        for l_ in(3.5*L,2.2*L,1.5*L,L):
            P1,W1,T1,U1,S1=split(P1,W1,T1,U1,S1,l_); T1,U1=flip(P1,T1,U1,chart[S1],2); free=smooth(P1[:,0]*sg,cu+4,cu+22); ed,_,two=edges(T1); free[ed[two[:,0]<0].ravel()]=0; P1=taubin(P1,T1,free,rounds)
        P1,(lines,z0,gap)=knuckles(P1,T1,P1[:,0]*sg,cu); free=smooth(P1[:,0]*sg,cu+60,cu+80); P1=taubin(P1,T1,free,6)
        # back to the few triangles of the game, now on the smooth surface; more of them only where it is round
        N1=normals(P1,T1); near=lambda q: np.concatenate([np.argmin(((c[:,None]-P1[None])**2).sum(-1),1) for c in np.array_split(q,len(q)//200+1)]); onto=lambda q: (lambda i: q-((q-P1[i])*N1[i]).sum(1,keepdims=True)*N1[i])(near(q)); P=P1[:n0].copy()
        for _ in range(4): P,W,T,U,S=split(P,W,T,U,S,3.5,onto,times=1); T,U=flip(P,T,U,chart[S],2)
        cost=np.where(P[:,0]*sg<cu-6,.1,1.); n1=len(T); T,U,S=thin(P,T,U,S,chart[S],target,cost)
        # light: how much of the half room over a point is open; hidden: something of the hand stands in front of it
        N=normals(P,T); far=60.; v=np.unique(T); w=np.maximum(N[v]@ball.T,0); hit=np.zeros((len(v),rays)); light=np.ones(len(P)); hid=np.zeros(len(P)); C_,T_=P[v]+N[v]*.4,T
        for j in range(rays): m=w[:,j]>0; hit[m,j]=1-(cast(C_[m],ball[j],P,T_,far)/far).clip(0,1)
        light[v]=1-(hit*w).sum(1)/w.sum(1); hid[v]=np.isfinite(cast(C_,np.array([0,0,1.]),P,T_)); light=spread(light,T_,len(P),1); off=np.abs(P[v,1:2]-lines[:,0]-lines[:,1]*(P[v,2:3]-z0)); first=off.argmin(1)==lines[:,0].argmax(); tip=np.zeros(len(P)); tip[v]=(walls(P[v]-N[v]*.4,np.array([0,0,-1.]),P,T)>=3)&(off.min(1)<gap*1.15)&(P[v,0]*sg>cu+np.where(first,47,34))&(N[v,2]>-.3); tip=smooth(spread(tip,T,len(P),1),.3,.7); hid=smooth(spread(hid,T_,len(P),1),.3,.7)
        print(gender,sg,len(T0),'->',n1,'->',len(T),'triangles; length',np.round([(P0[:,0]*sg).max(),(P[:,0]*sg).max()],1),'light',np.percentile(light[v],[5,50,95]).round(2),flush=True)
        out.append((P,T,U,S,W,np.full(len(T),3+sd),light,hid,z['reg'][S],tip))
    o={}; n=0; t=[]
    for r in out: t.append(r[1]+n); n+=len(r[0])
    t=np.concatenate(t); use,t=np.unique(t,return_inverse=True); g=lambda i: np.concatenate([r[i] for r in out]); P=g(0)[use]
    np.savez_compressed(Path(__file__).with_name(f'hands_{gender}.npz'),pos=P.astype(np.float32),tris=t.reshape(-1,3),uvt=g(2),src=g(3),W=g(4)[use],part=g(5),reg=g(8),light=g(6)[use].astype(np.float32),hid=g(7)[use].astype(np.float32),tip=g(9)[use].astype(np.float32))

if __name__=='__main__':
    for g in sys.argv[1:] or('male','female'): make(g,dict(male=2700,female=2250)[g])
