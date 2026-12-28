"""pinky.py <in.npz> <out.npz>: the left little finger of hands_female.npz gets the shape of the right one, mirrored. Triangles, texture places and weights stay as they are, only points move.
Both fingers are laid out on a disc (tip in the middle, the loop around the base on the edge); a point of the left one takes the place of the right one with the same place on the disc. At the base it goes over into the old shape."""
import sys,types,numpy as np
sys.modules.setdefault('fo2kit',types.ModuleType('fo2kit'))
from grip import ways
h=dict(np.load(sys.argv[1])); MALE='male' in sys.argv; TIP=((781,281,40),(779,279,39)) if MALE else ((709,522.4,-33.7),(700.6,522.4,-22.7)); P=h['pos'].astype(float); T=h['tris']; part=h['part']; Q=P*[-1,1,1]
FAR=float(sys.argv[3]) if len(sys.argv)>3 else 36.
smooth=lambda x,a,b: (lambda t:t*t*(3-2*t))(((x-a)/(b-a)).clip(0,1))
# from hands.py: edges, flip, taubin
def edges(T):
    """edge -> its two triangles; open edges and edges with more triangles have -1"""
    e=np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,inv,c=np.unique(e,axis=0,return_inverse=True,return_counts=True); inv=inv.ravel(); o=np.argsort(inv,kind='stable'); s=np.r_[0,np.cumsum(c)[:-1]]; two=np.where((c==2)[:,None],np.column_stack([o[s],o[np.minimum(s+1,len(o)-1)]])//3,-1); return u,inv.reshape(-1,3),two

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


def patch(P,t,seed,far):
    """triangles of the finger up to the way "far" over the surface from its tip"""
    s=ways(P,t,int(seed)); ok=s[t].max(1)<far; adj={}; [adj.setdefault(tuple(sorted((f[i],f[i-1]))),[]).append(k) for k,f in enumerate(t) if ok[k] for i in range(3)]
    st=[int(np.nonzero(ok&(t==seed).any(1))[0][0])]; got=set(st)
    while st:
        f=t[st.pop()]
        for i in range(3):
            for k in adj[tuple(sorted((f[i],f[i-1])))]:
                if k not in got: got.add(k); st.append(k)
    k=np.array(sorted(got)); e={}
    for f in t[k]:
        for i in range(3): e[(f[i],f[(i+1)%3])]=1
    nx={a:b for a,b in e if (b,a) not in e}; loops=[]
    while nx:
        a=next(iter(nx)); l=[a]; b=nx.pop(a)
        while b in nx: l.append(b); b=nx.pop(b)
        loops.append(l)
    return t[k],sorted(loops,key=len)[::-1],s
def disc(P,t,loop,tip):
    v=np.unique(t); no=-np.ones(len(P),int); no[v]=np.arange(len(v)); f=no[t]; X=P[v]; L=np.zeros((len(v),)*2)
    for i in range(3):          # mean value weights: never negative, so nothing folds
        a,b,c=f[:,i],f[:,(i+1)%3],f[:,(i+2)%3]; u,w=X[b]-X[a],X[c]-X[a]; lu,lw=np.linalg.norm(u,axis=1),np.linalg.norm(w,axis=1); ta=np.tan(np.arccos(((u*w).sum(1)/lu/lw).clip(-.9999,.9999))/2); np.add.at(L,(a,b),ta/lu); np.add.at(L,(a,c),ta/lw)
    b=no[np.array(loop)]; q=X[b]; m=q.mean(0); th=np.unwrap(np.arctan2(q[:,1]-m[1],q[:,0]-m[0])); s=np.sign(th[-1]-th[0]); th=np.maximum.accumulate(th*s)*s+s*np.arange(len(th))*1e-4; z=np.exp(1j*th)
    A=np.diag(L.sum(1))-L; r=np.zeros(len(v),complex); A[b]=0; A[b,b]=1; r[b]=z; w=np.linalg.solve(A.astype(complex),r); c=w[no[tip]]; w=(w-c)/(1-np.conj(c)*w); g=w[b]; w=w*np.exp(-1j*np.angle((g/z).mean())); return v,f,w,m
def report(n,t,loops): print(n,len(t),'triangles, loops',[len(l) for l in loops])
tl,tr=T[part==4],T[part==3]; tr=tr[:,::-1]; at=lambda P,t,g: (lambda k: int(k[np.linalg.norm(P[k]-g,axis=1).argmin()]))(np.unique(t)); il,ir=at(P,tl,TIP[0]),at(Q,tr,TIP[1])
a,la,sa=patch(P,tl,il,FAR); b,lb,sb=patch(Q,tr,ir,FAR+2); report('left',a,la); report('right',b,lb)
for n,p,l in(('left',P,la[0]),('right',Q,lb[0])): print(n,'loop',p[l].mean(0).round(1),'x',p[l][:,0].min().round(),p[l][:,0].max().round(),'z',p[l][:,2].min().round(),p[l][:,2].max().round())
va,fa,wa,ma=disc(P,a,la[0],il); vb,fb,wb,mb=disc(Q,b,lb[0],ir); print('root',ma.round(1),mb.round(1))
# left points in the triangles of the right finger, on the disc
lg=lambda w: np.stack([w.real,w.imag],1); A,B=lg(wa),lg(wb); X=B[fb]; e,f=X[:,1]-X[:,0],X[:,2]-X[:,0]; det=e[:,0]*f[:,1]-e[:,1]*f[:,0]; print('turned over on the disc',(det*np.sign(np.median(det))<=0).sum()); out=np.zeros((len(va),3)); more={k:np.zeros(len(va)) for k in('light','hid','tip')}
for i,p in enumerate(A):
    u=p-X[:,0]; s=(u[:,0]*f[:,1]-u[:,1]*f[:,0])/det; w=(e[:,0]*u[:,1]-e[:,1]*u[:,0])/det; bad=np.maximum(np.maximum(-s,-w),s+w-1); k=int(bad.argmin()); c=np.array([1-s[k]-w[k],s[k],w[k]]).clip(0,1); c/=c.sum(); out[i]=c@Q[vb[fb[k]]]
    for n in more: more[n][i]=c@h[n][vb[fb[k]]]
d=FAR-sa[va]; g=smooth(d,1.,14.)[:,None]; new=P.copy(); new[va]=P[va]+(out-P[va])*g
for n in more: h[n]=h[n].copy(); h[n][va]=h[n][va]+(more[n]-h[n][va])*g[:,0]
# the triangles of the old, rolled up finger are slivers on the new shape: edges turned inside the charts of the texture, uneven places smoothed
key=np.sort(a,1); own=np.nonzero((part==4)&np.isin(np.sort(T,1)@np.array([1,10**5,10**10]),key@np.array([1,10**5,10**10])))[0]; assert len(own)==len(a); T=T.copy(); U=h['uvt'].copy(); w=np.zeros(len(P)); w[va]=g[:,0]*(np.arange(len(va))!=int(np.nonzero(va==il)[0][0]))
for _ in range(4): T[own],U[own]=flip(new,T[own],U[own],h['reg'][own],4); new=taubin(new,T[own],w*.6,2)
a=T[own]; h['tris']=T; h['uvt']=U
N0=np.cross(new[a[:,1]]-new[a[:,0]],new[a[:,2]]-new[a[:,0]]); print('moved',len(va),'points, most',np.linalg.norm(new-P,axis=1).max().round(1),'mm; flat triangles',(np.linalg.norm(N0,axis=1)<.05).sum()); print('new tip',new[il].round(1)); h['pos']=new.astype(h['pos'].dtype); np.savez_compressed(sys.argv[2],**h)
