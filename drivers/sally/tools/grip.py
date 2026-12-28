"""Paint of the hands, on top of tools/hands.py (its points, triangles and places on the skin stay untouched, only colours are read differently).
Wrist   arm and hand read the pictures by the place around the arm, both with the same rule: a bare arm, a band or a watch goes over into the hand without an edge
Fingers every finger is painted along its own length. The picture shows a fist whose thumb lies over index and middle finger: all fingers take the ring finger of the picture, the only one that is
        quite free, and thumb and finger tips take the end of the thumb with its nail (the hands of the game had nails too)
driver.py: fist={side: dict(roll=((column,row) of the ring finger beside its last crease,(column,row) at its outer end,half its height),thumb=((column,row) of the tip,(column,row) further back,half its width))}
           in pixels of body_front.png; side -1 = the hand at the left edge of the picture, 1 = at the right edge"""
from surface import *
import heapq
from pathlib import Path

# tips in the game's mm (body_male, after hands.py): index, middle, ring, little finger, thumb; reach = up to which way from the tip a finger is painted as a finger: inside, outside (whole, gone)
TIPS=dict(male={-1:((-761,361,54),(-752,333,64),(-756,309,53),(-779,279,39),(-759,380,70)),1:((768,361,56),(756,331,63),(763,309,55),(781,281,40),(753,353,80))})
REACH=(((66,86),(108,134)),((76,98),(112,138)),((66,86),(106,132)),((42,56),(56,76)),((36,60),(40,66)))

def ways(P,T,seed):
    """length of the way over the surface from the point seed"""
    e=np.unique(np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); N=[[] for _ in P]; l=np.linalg.norm(P[e[:,0]]-P[e[:,1]],axis=1)
    for (a,b),d in zip(e.tolist(),l.tolist()): N[a].append((b,d)); N[b].append((a,d))
    D=np.full(len(P),np.inf); D[seed]=0; h=[(0.,seed)]
    while h:
        d,a=heapq.heappop(h)
        if d>D[a]: continue
        for b,w in N[a]:
            if d+w<D[b]: D[b]=d+w; heapq.heappush(h,(d+w,b))
    return D

def fields(gender,h):
    """per point of hands_<gender>.npz: how far it is painted as a finger (0..1), way from the tip (mm), direction across the finger and outwards (-1..1), thumb or not"""
    P=h['pos'].astype(float); T=h['tris']; out=np.zeros((len(P),5))
    if gender not in TIPS: return out
    n=normals(P,T)
    for sd,sg in((0,-1),(1,1)):
        t=T[h['part']==3+sd]; v=np.unique(t); D=np.array([ways(P,t,int(v[np.linalg.norm(P[v]-c,axis=1).argmin()])) for c in TIPS[gender][sg]]); own=D.argmin(0); s=D.min(0)
        for i in range(5):
            k=v[own[v]==i]; S=np.arange(0,130,6.); C=np.array([np.median(P[k[np.abs(s[k]-a)<9]],0) if (np.abs(s[k]-a)<9).sum()>3 else [np.nan]*3 for a in S]); C=np.stack([fill_(C[:,j]) for j in range(3)],1)
            for _ in range(2): C[1:-1]=(C[:-2]+2*C[1:-1]+C[2:])/4
            along=unit(np.gradient(C,axis=0))          # from the tip backwards
            if i<4: m=C[:15].mean(0); out_=np.cross(along,[0,1.,0]); out_*=np.where(((C-m)*out_).sum(1)[:,None]<0,-1,1); out_=unit(out_)
            else: out_=np.array([-sg*.92,.39,0]); out_=unit(out_-along*(along@out_)[:,None])                   # the nail of the thumb looks to the body and a little up
            side=unit(np.cross(along,out_)); side*=np.sign(side[:,1:2]+1e-9) if i<4 else 1; at=lambda A: np.stack([np.interp(s[k],S,A[:,j]) for j in range(3)],1); a,b=(n[k]*at(side)).sum(1),(n[k]*at(out_)).sum(1)
            end=(P[k]-C[0])@along[1]; end-=end[s[k]<25].min(); way=end+(s[k]-end)*smooth(s[k],12,30)       # at the tip straight along the finger: the way over the round end would push the nail away
            tipward=-(n[k]*at(along)).sum(1); b=b+(.8*b+.6*tipward.clip(0,1)-b)*(1-smooth(way,10,22))      # the last facet of a finger looks half forwards: it carries the nail
            m=(b>.4)&(np.abs(a)<.75)&(s[k]<30); way=way-max(way[m].min()-1.5,0)*smooth(b,-.1,.4)*(1-smooth(way,24,40)) if m.any() else way       # the end is slanted: the nail begins where the outside begins
            (p0,p1),(q0,q1)=REACH[i]; f=smooth(b,-.2,.4); lo,hi=p0+(q0-p0)*f,p1+(q1-p1)*f; out[k]=np.column_stack([1-smooth((s[k]-lo)/(hi-lo),0,1),way,a,b,np.full(len(k),i==4)])
        # where two fingers meet, neither is painted as a finger
        rim=np.unique(t[(own[t]!=own[t[:,:1]]).any(1)]); out[rim,0]=0; e=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); w=out[:,0].copy(); deg=np.bincount(e.ravel(),minlength=len(P)).clip(1)
        for _ in range(2): g=np.zeros(len(P)); np.add.at(g,e[:,0],w[e[:,1]]); np.add.at(g,e[:,1],w[e[:,0]]); w=np.where(np.bincount(e.ravel(),minlength=len(P))>0,(w+g/deg)/2,w)
        w[rim]=0; out[v,0]=np.minimum(w,1)[v]
    return out

def fill_(a): i=np.arange(len(a)); ok=np.isfinite(a); return np.interp(i,i[ok],a[ok])
def back_and_forth(x,lo,hi): x=x-lo; w=hi-lo; return lo+w-np.abs(x%(2*w)-w)
def bend(a,b): th=np.arctan2(a,np.abs(b)); return np.sin(th)*.25+th/(np.pi/2)*.75

def strip(P,p0,p1,h,mm,r,scale,most=1.):
    """picture along the line p0 -> p1, mm from p0 and r (-1..1) across; r>0 is up (or left for a line that runs up)"""
    p0,p1=np.array(p0,float),np.array(p1,float); d=(p1-p0)/np.linalg.norm(p1-p0); a=np.array([d[1],-d[0]]); a=-a if a[1]>.01 or (abs(a[1])<=.35 and a[0]>0) else a; q=p0+mm[:,None]*scale*d+(np.clip(r,-most,most)*h)[:,None]*a; return P(q[:,0],q[:,1])

def fingers(cfg,reg,o,sg,g):
    """colour of the points g=(weight, way, across, outwards, thumb) of the hand on the side sg"""
    F=cfg.fist[sg]; P=reg.body['front']; s=g[:,1]*.86; thumb=g[:,4]>.5; r=bend(g[:,2],g[:,3])*.9; k=o.s['front']; (i0,i1,h),(t0,t1,w)=F['roll'],F['thumb']; long=lambda a,b: np.linalg.norm(np.subtract(a,b))/k
    c=strip(P,i0,i1,h,back_and_forth(s,.5,long(i0,i1)-.5),r,k); L=long(t0,t1); q=np.minimum(np.maximum(s*np.where(thumb,1.,1.45),.9),L-2); nail=strip(P,t0,t1,w,q,r,k,.72)      # beside the nail lies the dark edge of the thumb
    f=smooth(g[:,3],-.1,.35)*np.where(thumb,1-smooth(s,10.5,16),1-smooth(s,7.5,11)); return mix(c,nail,f)

class Wrist:
    """one rule for the end of a bare arm (or a watch) and the hand: place around the arm -> place in the picture"""
    def __init__(self,cfg,o,b,cu,cross,gauss,fill):
        q,t,part=b['q'],b['tris'],b['part']; self.cu=cu; self.o=o; self.S={}; self.A={}; self.map=getattr(cfg,'arm_back',{})
        for sd,sg in((0,-1),(1,1)):
            wide=getattr(cfg,'sleeve_open',None)       # an open sleeve: the rule holds for the hand alone, from where the bare skin begins in the picture
            if cfg.wrist_[sg][0]<=.5 and not wide: continue
            X=np.arange(cu-90,cu+61,3.); T=t[(part==3+sd)|(part==1+sd)&~b['lining']&(not wide)]; m=q[:,0]*sg>0; y0,y1=cross(q,T,0,1,X*sg,m); z0,z1=cross(q,T,0,2,X*sg,m); self.S[sg]=(X,*(gauss(fill(a),2.) for a in((y0+y1)/2,(y1-y0)/2,(z0+z1)/2,(z1-z0)/2)))
            for v in('front','back'):
                U=np.arange(cu-110,cu+80,1.); C=o.cols(U*sg,v); C[U<(wide[sg,v]+4 if wide else -1e9)]=np.nan; f=lambda a,g: gauss(g(np.stack([np.pad(fill(a),4,mode='edge')[j:j+len(a)] for j in range(9)]),0),1.5); self.A[sg,v]=(U,f(C[:,0],np.max)+1.2,f(C[:,1],np.min)-1.2)
    def column(self,v,sg,a): return np.interp(a,*np.array(self.map[sg],float).T) if v=='back' and sg in self.map else a
    def row(self,v,sg,u,p):
        """height in the picture for the points p at its column u, and how far they face the front"""
        X,cy,hy,cz,hz=self.S[sg]; a=p[:,0]*sg; g=lambda w: np.interp(a,X,w); y=(p[:,1]-g(cy))/g(hy); z=(p[:,2]-g(cz))/g(hz); e=bend(y,np.maximum(np.abs(z),.8*np.sqrt((1-y*y).clip(0,1))))*.955; U,lo,hi=self.A[sg,v]; lo,hi=np.interp(u,U,lo),np.interp(u,U,hi); return (lo+hi)/2+(hi-lo)/2*e,z
    def arm(self,ends,p,F):
        """F = (column front, row front, column back, row back, front or back 0..1) of the arm; near the hand the common rule. ends[side,view] = (start, end) of the hand in the picture, last = end of the hand"""
        F=[np.array(f,float) for f in F]; cu=self.cu
        for sg in self.S:
            i=np.nonzero(p[:,0]*sg>cu-64)[0]
            if not len(i): continue
            a=p[i,0]*sg; k=smooth(a,cu-62,cu-46)
            for j,v in((0,'front'),(2,'back')): st,en,last=ends[sg,v]; u=np.where(a>cu,st+(a-cu)*(en-st)/(last-cu),self.column(v,sg,a)); y,z=self.row(v,sg,u,p[i]); F[j][i]=np.where(a>cu,u*sg,F[j][i]); F[j+1][i]+=(y-F[j+1][i])*k
            F[4][i]+=(smooth(z,-.14,.14)-F[4][i])*k
        return F

def light(cfg,cu,p,N,hand):
    """the end of a bare arm lies on the hand: it takes its directions, no edge in the light"""
    hp,hn=hand[1],hand[5]; ax=np.abs(p[:,0]); hug=np.where(p[:,0]>0,cfg.wrist_[1][0],cfg.wrist_[-1][0]); k=smooth(ax,cu-40,cu-14)*(hug>.5); i=np.nonzero(k>0)[0]
    if not len(i): return N
    N=N.copy(); d=((p[i][:,None]-hp[None])**2).sum(-1); j=np.argsort(d,1)[:,:6]; w=1/(np.take_along_axis(d,j,1)+4); to=unit((hn[j]*w[...,None]).sum(1)); ok=(to*N[i]).sum(1)>-.2; N[i]=unit(mix(N[i],to,k[i]*ok)); return N

def healed(cfg,reg,o,M,limit=.74):
    """pictures of the body for the skin of the hands: the small dark gaps between fist and thumb and between the fingers take the skin around them. On the model they lay as brown spots on the index finger and between the knuckles.
    M[side,view]: where the hand begins in the picture (mm). Fingers and nails (fingers()) keep the picture as it is. Use in the hand shader: H=grip.healed(cfg,reg,o,M), then H[v] instead of reg.body[v]"""
    import copy; from skin import fblur
    out={}
    for v in('front','back'):
        P=reg.body[v]; D=P.data.astype(np.float32).copy(); n=0; grow=lambda h: (lambda e: e[1:-1,1:-1]|e[:-2,1:-1]|e[2:,1:-1]|e[1:-1,:-2]|e[1:-1,2:])(np.pad(h,1))
        for sg in(-1,1):
            start,end=M[sg,v][:2]; c=sorted(int(round(float(o.px(v,sg*x)))) for x in(max(start,0)+3,end+12)); y=o.cols(np.array([start+30,start+60,end-20])*sg,v); y=sorted(int(round(float(t))) for t in o.py(v,np.array([np.nanmin(y)-25,np.nanmax(y)+25]))); I=np.s_[max(y[0],0):y[1],max(c[0],0):c[1]]; a=D[I]; m=P.mask[I]
            b=lambda w,r: np.stack([fblur(np.repeat((a[...,i]*w)[...,None],3,-1),r)[...,0] for i in range(3)],-1)/np.maximum(fblur(np.repeat(w[...,None],3,-1).astype(np.float32),r)[...,:1],1e-3)
            skin=m&(a[...,0]>a[...,2]*1.12)&(a[...,0]-a[...,2]>14)&(a.sum(-1)>120); L=a.sum(-1); hole=np.zeros(m.shape,bool)
            for _ in range(4): hole=m&(L<limit*b((skin&~grow(hole))*1.,7.).sum(-1))
            hole=grow(hole)&m; k=np.maximum(fblur(np.repeat(hole[...,None]*1.,3,-1).astype(np.float32),.8)[...,:1],hole[...,None]); D[I]=a+(b((skin&~hole)*1.,3)-a)*k; n+=int(hole.sum())
        out[v]=copy.copy(P); out[v].data=D.clip(0,255).astype(P.data.dtype); print(f'hands {v}: dark gaps between the fingers filled, {n} pixels')
    return out
