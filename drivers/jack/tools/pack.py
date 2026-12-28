"""Places the charts of the body in the space the other parts leave on the skin (4096 x 4096), as large as it goes. Grid of 8 pixels, places by correlation.
Hands lie at the same place for everybody: the shared model has one pair for all men."""
from surface import *
from project import fragments
C=8; N=4096//C
HANDS=(3200,3490,3960,4090)

def islands(uv,groups):
    """triangles that touch in the chart (uv (T,3,2)) -> list of index arrays"""
    k=np.column_stack([np.rint(uv.reshape(-1,2)*1e5),np.repeat(groups,3)]); _,i=np.unique(k,axis=0,return_inverse=True); i=i.ravel().reshape(-1,3); lab=np.arange(i.max()+1)
    while True:
        m=lab[i].min(1); new=lab.copy(); np.minimum.at(new,i.ravel(),np.repeat(m,3)); new=new[new]
        if (new==lab).all(): break
        lab=new
    r=lab[i[:,0]]; return [np.nonzero(r==v)[0] for v in np.unique(r)]

def raster(q):
    """cells a chart covers (points in pixels, from 0)"""
    h=np.ceil(q.reshape(-1,2).max(0)/C).astype(int)+3; m=np.zeros((h[1],h[0]),bool); p=q.reshape(-1,2)/C+1; T=np.arange(len(p)).reshape(-1,3)
    for x,y,*_ in fragments(p*2,T): k=(x>=0)&(y>=0)&(x<2*h[0])&(y<2*h[1]); m[y[k]//2,x[k]//2]=True
    i=np.floor(p).astype(int); m[i[:,1].clip(0,h[1]-1),i[:,0].clip(0,h[0]-1)]=True
    e=np.pad(m,1); return e[1:-1,1:-1]|e[:-2,1:-1]|e[2:,1:-1]|e[1:-1,:-2]|e[1:-1,2:]

TURN=[np.array(v,float) for v in([[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]])]

def place(busy,charts,scale):
    """charts: list of (T,3,2) in mm; scale: pixels per mm for each -> the same in atlas pixels or None"""
    occ=busy.astype(np.float32).copy(); out=[None]*len(charts); F=lambda a: np.fft.rfft2(a,(N,N)); G=lambda A,B: np.fft.irfft2(A*np.conj(B),(N,N)); order=np.argsort([-np.prod(np.ptp(q.reshape(-1,2),axis=0))*s*s for q,s in zip(charts,scale)])
    for i in order:
        O=F(occ); best=None
        for R in TURN:
            q=charts[i]@R.T*scale[i]; q=q-q.reshape(-1,2).min(0); m=raster(q); h,w=m.shape
            if h>=N or w>=N: continue
            hit=G(O,F(m.astype(np.float32)))[:N-h,:N-w]; ok=hit<.5
            if not ok.any(): continue
            e=np.pad(m,2); ring=e.copy()
            for _ in range(2): r=ring.copy(); r[1:]|=ring[:-1]; r[:-1]|=ring[1:]; r[:,1:]|=ring[:,:-1]; r[:,:-1]|=ring[:,1:]; ring=r
            touch=G(F(np.pad(occ,2,constant_values=1.)[:N,:N]),F((ring&~e).astype(np.float32)))[:N-h,:N-w]; v=np.where(ok,touch/(ring&~e).sum(),-1); j=np.unravel_index(v.argmax(),v.shape)
            if best is None or v[j]>best[0]: best=(v[j],j,q,m)
        if best is None: return None
        _,(y,x),q,m=best; occ[y:y+m.shape[0],x:x+m.shape[1]]+=m; out[i]=q+np.array([x+1,y+1])*C
    return out

def unfold(I,uvt,p,t,skip):
    """charts that lie on themselves (the fold at the hem of the jacket) are cut there: otherwise two places of the cloth share their colours. Charts without that stay as they are"""
    out=[]; todo=list(I)
    while todo:
        i=todo.pop(0); a=uvt[i]; e,f=a[:,1]-a[:,0],a[:,2]-a[:,0]; B=np.abs(e[:,0]*f[:,1]-e[:,1]*f[:,0]); A=np.linalg.norm(np.cross(p[t[i,1]]-p[t[i,0]],p[t[i,2]]-p[t[i,0]]),axis=1); a=a*np.sqrt(A.sum()/max(B.sum(),1e-12))*2; a=a-a.reshape(-1,2).min(0)+1; w,h=np.ceil(a.reshape(-1,2).max(0)).astype(int)+2; n=len(i)
        if n<2 or skip[i].any(): out.append(i); continue
        c=[(x+w*y,k[:,0]//3) for x,y,k,*_ in fragments(a.reshape(-1,2),np.arange(3*n).reshape(-1,3))]; px=np.concatenate([v[0] for v in c]); tr=np.concatenate([v[1] for v in c]); u=np.unique(px*n+tr); px,tr=u//n,u%n
        if len(px)-len(np.unique(px))<40: out.append(i); continue
        o=np.argsort(tr,kind='stable'); px=px[o]; at=np.searchsorted(tr[o],np.arange(n+1)); _,v=np.unique(np.rint(uvt[i].reshape(-1,2)*1e5),axis=0,return_inverse=True); v=v.reshape(-1,3); near={}
        for k,q in enumerate(v):
            for j in q: near.setdefault(int(j),[]).append(k)
        full=np.zeros(w*h,bool); seen=np.zeros(n,bool); kept=np.zeros(n,bool); s=int(B.argmax()); seen[s]=True; line=[s]
        while line:
            k=line.pop(0); g=px[at[k]:at[k+1]]; hit=full[g].sum()
            if hit>max(1,.06*len(g)): continue
            full[g]=True; kept[k]=True
            for j in v[k]:
                for m in near[int(j)]:
                    if not seen[m]: seen[m]=True; line.append(m)
        out.append(i[kept]); r=i[~kept]; print('chart on itself: %d of %d triangles cut off'%(len(r),n))
        if len(r): todo+=[r[x] for x in islands(uvt[r],np.zeros(len(r),int))]
    return out

def body(cfg,b,taken,boxes,want):
    """b: fitted body; taken: painted pixels; boxes: reserved places; want(part) -> weight of the density. Returns uv per triangle in pixels (nan for hidden ones)"""
    q=b['q']; t=b['tris']; part=b['part']; show=b.get('show',part)>=0; uv=np.full((len(t),3,2),np.nan); s=np.nonzero(show)[0]; I=islands(b['uvt'][s],b['reg'][s]); I=[s[i] for i in I]; mm=[]; P=[]
    I=unfold(I,b['uvt'],q,t,np.isin(part,(3,4)))
    for i in I:     # every chart in its true size (hands: that of the game's mesh, so that they get the same place for everybody)
        a=b['uvt'][i]; p=(b['pos'] if np.isin(part[i],(3,4)).mean()>.5 else q)[t[i]]; A=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1).sum()/2; e=a[:,1]-a[:,0]; f=a[:,2]-a[:,0]; B=np.abs(e[:,0]*f[:,1]-e[:,1]*f[:,0]).sum()/2; mm.append(a*np.sqrt(A/max(B,1e-12))); P.append(int(np.bincount(part[i]).argmax()))
    P=np.array(P); hand=np.isin(P,(3,4)); W=np.array([want(p)*(.5 if p in(3,4) and b['reg'][i[0]]>=40 else 1.) for p,i in zip(P,I)]); busy=taken[::1].reshape(N,C,N,C).any((1,3)); e=np.pad(busy,1); busy=e[1:-1,1:-1]|e[:-2,1:-1]|e[2:,1:-1]|e[1:-1,:-2]|e[1:-1,2:]; busy[[0,-1]]=True; busy[:,[0,-1]]=True
    for l,t_,r,b_ in list(boxes): busy[t_//C:-(-b_//C),l//C:-(-r//C)]=True
    def best(sel,busy,lo,hi,rounds=9):
        out=None; ch=[mm[i] for i in sel]; w=W[sel]
        for _ in range(rounds):
            m=np.sqrt(lo*hi); r=place(busy,ch,w*m)
            if r is None: hi=m
            else: lo=m; out=r
        return out,lo
    H=np.nonzero(hand)[0]; only=np.ones((N,N),bool); l,t_,r,b_=(v//C for v in HANDS); only[t_:b_,l:r]=False; h,sh=best(H,only,.3,4.); busy[t_:b_,l:r]=True; R=np.nonzero(~hand)[0]; o,so=best(R,busy,.5,4.); assert h is not None and o is not None,'no room for the body'
    for i,v in list(zip(H,h))+list(zip(R,o)): uv[I[i]]=v
    print(f'skin: {len(R)} charts of the body with {so:.2f} pixels per mm (hands {sh:.2f}), {100*sum((np.nan_to_num(raster(v-v.reshape(-1,2).min(0))).sum()) for v in o)/N/N:.0f}% of the picture'); return uv
