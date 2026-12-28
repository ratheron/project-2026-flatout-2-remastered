"""Last pass over a jersey, on the finished skin: driver.py: cloth=dict(...)
weave   the body pictures are laid over the shoulders and round the collar in arcs, and their mesh bends and smears with them. Here folds and shades stay (soft part of the colour), the mesh itself comes new and straight:
        holes on a regular grid as in head_back.png, laid on flat from the side the cloth faces (back and front: sideways and height; top: sideways and depth)
emblem  the front and the back picture each show half of the emblem on the sleeve, seen along the cloth where they meet: a blur. The print (cream or not) is taken from the skin, evened on the unrolled sleeve and painted again with clean edges
chain   on the chest the chain comes from the small body picture and breaks where the portraits end: links of head_front.png all along the line on which the chain lies
All settings in mm of the model."""
import numpy as np
from PIL import Image

def smooth(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def share(c): return c/np.maximum(c.sum(-1,keepdims=True),24)
def is_cloth(c): h=share(c); return (h[...,1]<.225)&(h[...,0]>.42)
def is_gold(c): h=share(c); return (h[...,0]>.39)&(c[...,1]>.665*c[...,0])&(h[...,2]<.255)&(h[...,0]<.56)&(c.sum(-1)>150)
def is_cream(c): h=share(c); return (h[...,2]<.312)&(h[...,1]>.27)&(h[...,0]<.46)&(c.sum(-1)>330)

def box(a,r):
    for ax in(0,1):
        for _ in range(3): b=np.moveaxis(a,ax,0); b=np.cumsum(np.pad(b,((r+1,r),)+((0,0),)*(b.ndim-1)),0,dtype=np.float64); a=np.moveaxis((b[2*r+1:]-b[:-2*r-1])/(2*r+1),0,ax).astype(np.float32)
    return a

def even(c,w,r):
    """blurred over about r texels, only from places with weight w"""
    q=np.concatenate([c*w[...,None],w[...,None]],-1).astype(np.float32); k=4 if r>=8 else 2 if r>=3.5 else 1; H,W=w.shape
    if k>1: q=np.pad(q,((0,-H%k),(0,-W%k),(0,0))); q=q.reshape(q.shape[0]//k,k,q.shape[1]//k,k,4).mean((1,3))      # coarser is enough and much faster
    q=box(q,max(int(round(r/k)),1)); return q[...,:3]/np.maximum(q[...,3:],1e-4),k

def look(a,x,y):
    h,w=a.shape[:2]; x=x.clip(0,w-1.001); y=y.clip(0,h-1.001); i=x.astype(int); j=y.astype(int); u,v=x-i,y-j
    if a.ndim>2: u,v=u[:,None],v[:,None]
    return (a[j,i]*(1-u)+a[j,i+1]*u)*(1-v)+(a[j+1,i]*(1-u)+a[j+1,i+1]*u)*v

class Mesh:
    """brightness of the mesh (1 = without) at places in mm: holes and threads"""
    def __init__(self,pic,o):
        x0,y0,x1,y1=o.get('patch',(500,1172,840,1250)); a=pic[y0:y1,x0:x1].sum(-1).astype(np.float32); a=np.pad(a,28,mode='reflect'); l=box(a[...,None],9)[...,0]; r=(a/np.maximum(l,1))[28:-28,28:-28]; m=box((r<.72).astype(np.float32)[...,None],1)[...,0]; self.thread=np.where(m>.06,1.,r); self.o=o; self.mm=.266
    def __call__(self,u,v,texel):
        """texel = mm per texel there: a hole is never sharper than the skin can show"""
        o=self.o; pu,pv=o.get('grid',(7.9,7.3)); hw,hh=o.get('hole',(.62,.95)); s=max(texel*.45,.22); best=np.full(len(u),9.)
        for shift in(0.,.5):
            i,j=np.rint(u/pu-shift),np.rint(v/pv-shift); k=(i*12.9898+j*78.233+shift*37.7); jx=(np.sin(k)*43758.5453)%1-.5; jy=(np.sin(k*1.7+1)*24634.63)%1-.5
            du=u-(i+shift)*pu-jx*.5; dv=v-(j+shift)*pv-jy*.5; best=np.minimum(best,np.abs(du)/hw+np.abs(dv)/hh)      # a small diamond
        d=(best-1)*min(hw,hh); hole=1-smooth(d,-s,s); rim=np.exp(-((d-.45)/.4)**2); t=self.thread; H,W=t.shape; tri=lambda q,n: np.abs(np.mod(q,2*n-2)-(n-1)); th=look(t,tri(u/self.mm,W),tri(v/self.mm,H)); return (1-o.get('dark',.58)*hole)*(1+.10*rim)*(1+(th-1)*o.get('threads',.6)*np.clip(.5/texel,.2,1))

def seam_radius(lines,nz,x,z):
    """how far a place lies outside of the seam below the collar (mm)"""
    deg=lambda q: np.degrees(np.arctan2(q[:,0],q[:,1]-nz)); r=lambda q: np.hypot(q[:,0],q[:,1]-nz); a,b=np.array(lines[-1],float),np.array(lines[-2],float); ia,ib=np.argsort(deg(a)),np.argsort(deg(b)); d=np.degrees(np.arctan2(np.abs(x),z-nz)); ra=np.interp(d,deg(a)[ia],r(a)[ia]); rb=np.interp(d,deg(b)[ib],r(b)[ib]); return np.hypot(x,z-nz)-(2*ra-rb)

def run(parts,px,fragments,front,back,o,lines=None,nz=0.,band=None):
    """parts = name -> (points mm, normals, uv in texels, triangles); px = skin (4096x4096x4), changed in place; front, back = head_front, head_back as arrays"""
    if band is not None and 'chain' in o: contact(parts,px,fragments,band,nz,o['chain'])
    G={}
    for name,(p,n,uv,t) in parts.items():
        if name=='Neck': continue
        lo=o.get('from',285.); T=t[(p[t][:,:,1].max(1)>(150 if name in('Chest','Body') else lo))]; R=[]
        for x,y,tr,s,w in fragments(uv,T):
            a,b,c=tr.T; f=lambda q: (q[a]*(1-s-w)[:,None]+q[b]*s[:,None]+q[c]*w[:,None]).astype(np.float32); R.append((x.astype(np.int32),y.astype(np.int32),f(p),f(n)))
        x,y,P,N=(np.concatenate([r[i] for r in R]) for i in range(4)); N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-6); q=p[T]; u=uv[T]; A=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1).sum(); e1,e2=u[:,1]-u[:,0],u[:,2]-u[:,0]; G[name]=dict(x=x,y=y,P=P,N=N,mm=float(np.sqrt(A/np.abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]).sum()))); print('cloth:',name,len(x),'texels of %.2f mm'%G[name]['mm'])
    col={k:px[g['y'],g['x'],:3].astype(np.float32) for k,g in G.items()}
    gold={k:is_gold(c)&(G[k]['N'][:,2]>-.2)&(np.abs(G[k]['P'][:,0])<75)&(G[k]['P'][:,1]<486) for k,c in col.items()}
    E=emblem(G,col,o['emblem']) if 'emblem' in o else {}
    if o.get('weave',1): weave(G,col,gold,E,px,Mesh(back,o.get('mesh',{})),o,lines,nz)
    for k,(cover,c) in E.items(): G_=G[k]; col[k]=col[k]*(1-cover[:,None])+c*cover[:,None]
    if 'chain' in o: chain(G,col,gold,front,o['chain'],px,band,nz)
    for k,g in G.items(): px[g['y'],g['x'],:3]=np.rint(col[k]).clip(0,255).astype('uint8')
    if E: around(G,px,('Arms','Body'))

def around(G,px,names,rings=3):
    """the pixels just outside of the pieces take the new colours of the edge, else the seam between two pieces shows as a thin line in the print"""
    M=np.zeros(px.shape[:2],bool); H,W=M.shape
    for g in G.values(): M[g['y'],g['x']]=True
    for k in names:
        if k not in G: continue
        y,x=G[k]['y'],G[k]['x']
        for _ in range(rings):
            I,C=[],[]
            for dy in(-1,0,1):
                for dx in(-1,0,1):
                    a,b=(y+dy).clip(0,H-1),(x+dx).clip(0,W-1); f=~M[a,b]; I.append(a[f].astype(np.int64)*W+b[f]); C.append(px[y[f],x[f],:3].astype(np.float32))
            I,C=np.concatenate(I),np.concatenate(C)
            if not len(I): break
            i,j=np.unique(I,return_inverse=True); n=np.bincount(j); y,x=i//W,i%W; px[y,x,:3]=np.rint(np.stack([np.bincount(j,C[:,c_])/n for c_ in range(3)],1)).astype('uint8'); M[y,x]=True

def picture(g,c,w,pad=8):
    """texels of one part as a picture: colour, weight, box"""
    x0,y0=g['x'].min()-pad,g['y'].min()-pad; H,W=g['y'].max()+pad-y0+1,g['x'].max()+pad-x0+1; a=np.zeros((H,W,3),np.float32); m=np.zeros((H,W),np.float32); a[g['y']-y0,g['x']-x0]=c; m[g['y']-y0,g['x']-x0]=w; return a,m,(x0,y0)

def weave(G,col,gold,E,px,mesh,o,lines,nz):
    for k,g in G.items():
        P,N,c=g['P'],g['N'],col[k]; x,y,z=P.T; ax=np.abs(x); cl=is_cloth(c); a,m,(x0,y0)=picture(g,c,cl*1.); near=box((picture(g,c,(~cl)*1.)[1])[...,None],1)[...,0]; m=m*(near<.02); r=max(o.get('soft',3.2)/g['mm'],2.); low,step=even(a,m,r); wide,sw=even(a,m,r*7); wide=look(wide,(g['x']-x0+.5)/sw-.5,(g['y']-y0+.5)/sw-.5); low=look(low,(g['x']-x0+.5)/step-.5,(g['y']-y0+.5)/step-.5); no=low.sum(1)<.45*wide.sum(1); low[no]=wide[no]
        top=smooth(N[:,1],.30,.55); rear=smooth(-N[:,2],-.05,.25)*smooth(y,*o.get('rear',(290,350))); fore=smooth(N[:,2],0,.3)*smooth(y,*o.get('fore',(385,425))); w=np.maximum(np.maximum(top,rear),fore)*smooth(y,o.get('from',285.),o.get('from',285.)+30)
        if k=='Yoke' and lines is not None: off=seam_radius(lines,nz,x,z); w=smooth(off,1.,3.)
        elif lines is not None: w=w*smooth(seam_radius(lines,nz,x,z),1.,3.)
        out=E[k][2] if k in E and len(E[k])>2 else np.zeros(len(x))
        flat=np.abs(N[:,1])>np.abs(N[:,2])*o.get('turn',1.15); v=np.where(flat,z+3.1,y); B=mesh(x,v,g['mm']); new=low*B[:,None]; w=w*np.maximum(cl,out>.5); col[k]=c*(1-w[:,None])+new*w[:,None]
        if k in E: col[k]=np.where((out>.5)[:,None],new,col[k]); E[k]=E[k][:2]

def emblem(G,col,o):
    """per part (share of the print, its colour, where the print is taken away)"""
    x0,x1=o.get('x',(150.,350.)); g=G['Arms']; P,c=g['P'],col['Arms']; R={k:[] for k in('Arms','Body')}; res={}
    for k in('Arms','Body'):
        if k in G: n=len(G[k]['x']); res[k]=[np.zeros(n,np.float32),np.zeros((n,3),np.float32),np.zeros(n,np.float32)]
    for sg in(-1,1):
        # axis of the sleeve
        q=np.concatenate([G[k]['P'] for k in res]); s=(q[:,0]*sg>200)&(q[:,0]*sg<x1+20)&(q[:,1]>300); X=np.arange(x0-20,x1+21,8.); lo=[]; 
        for v in X: j=s&(np.abs(q[:,0]*sg-v)<8); lo.append((np.percentile(q[j,1],99.5),np.percentile(q[j,2],1),np.percentile(q[j,2],99)) if j.any() else (np.nan,)*3)
        lo=np.array(lo); ok=np.isfinite(lo[:,0]); zc=float(np.nanmean((lo[:,1]+lo[:,2])/2)); rad=float(np.nanmean(lo[:,2]-lo[:,1])/2); topy=np.interp(X,X[ok],lo[ok,0]); print('emblem',sg,'depth of the sleeve %.0f, half %.0f mm'%(zc,rad))
        e=np.concatenate([G[k]['P'] for k in res]); e=e[(e[:,0]*sg>x0+20)&(e[:,0]*sg<x1-60)]; a_=np.arctan2(e[:,2]-zc,e[:,1]-np.interp(e[:,0]*sg,X,topy)+rad); h_=np.hypot(e[:,2]-zc,e[:,1]-np.interp(e[:,0]*sg,X,topy)+rad); K=np.radians(np.arange(-116,117,4.)); r_=np.array([np.median(h_[(np.abs(a_-k_)<.05)&(h_>rad*.55)]) if ((np.abs(a_-k_)<.05)&(h_>rad*.55)).sum()>20 else np.nan for k_ in K]); ok_=np.isfinite(r_); r_=np.interp(K,K[ok_],r_[ok_]); r_=np.convolve(np.pad(r_,2,mode='edge'),np.ones(5)/5,'valid'); arc=np.r_[0,np.cumsum(np.hypot(np.diff(r_),(r_[1:]+r_[:-1])/2*np.diff(K)))]; arc-=np.interp(0,K,arc); print('  way over the shoulder: %.0f mm back, %.0f mm in front for 90 degrees'%(-np.interp(-np.pi/2,K,arc),np.interp(np.pi/2,K,arc)))      # true length on the sleeve, else a round bowl comes out flattened
        cell=o.get('cell',.5); half=rad*1.9; W=int((x1-x0)/cell); H=int(2*half/cell); A=np.zeros((H,W,2),np.float32); C=np.zeros((H,W,4),np.float32); where={}
        for k in res:
            P=G[k]['P']; yc=np.interp(P[:,0]*sg,X,topy)-rad; th=np.arctan2(P[:,2]-zc,P[:,1]-yc); u=(P[:,0]*sg-x0)/cell; v=(np.interp(th,K,arc)+half)/cell; i=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)&(np.hypot(P[:,2]-zc,P[:,1]-yc)>rad*.55); where[k]=(np.nonzero(i)[0],u[i],v[i]); cr=is_cream(col[k][i]); a,b=np.rint(u[i]).astype(int),np.rint(v[i]).astype(int); np.add.at(A,(b,a,0),cr*1.); np.add.at(A,(b,a,1),1.)
            np.add.at(C,(b[cr],a[cr]),np.column_stack([col[k][i][cr],np.ones(cr.sum())]))
        r=max(int(round(o.get('even',1.9)/cell)),1); B=box(A,r); f=B[...,0]/np.maximum(B[...,1],1e-3); keep=blob(f>.5,int(o.get('least',500)/cell/cell)); f=np.where(box(keep.astype(np.float32)[...,None],3)[...,0]>.01,f,0); on=keep; d=eight(keep,cell,o,sg) if o.get('eight',1) and keep.any() else distance(f>.5)*cell; base=np.median(C[on&(C[...,3]>0)][:,:3]/C[on&(C[...,3]>0)][:,3:],0) if on.any() else np.array([225.,205,165]); print('  print',int(on.sum()*cell*cell),'mm2, colour',base.round())
        old=box(((A[...,0]>0)*1.).astype(np.float32)[...,None],int(3/cell))[...,0]
        for k,(i,u,v) in where.items():
            D=look(d,u,v)+look(f,u,v)*0; cov=smooth(D,-.35,.35); rim=smooth(D,.2,.6)*(1-smooth(D,1.7,2.4)); shade=np.ones(len(i)); cc=base[None]*(1+.06*np.sin(P0(G[k]['P'][i])))[:,None]; cc=cc*(1-rim[:,None])+np.array([240.,233.,214.])*rim[:,None]; edge=np.exp(-((D+.2)/.5)**2)[:,None]; cc=cc*(1-.35*edge); res[k][0][i]=cov; res[k][1][i]=cc; res[k][2][i]=((look(old,u,v)>.02)&(cov<.98))*1.
    return res

def eight(m,cell,o,sg):
    """the print is the number of the jersey, an 8 over the shoulder: front and back picture each show one bowl and never the whole. Place, width and front edge are measured on the unrolled sleeve; two equal round bowls, one even line: signed distance in mm, inside positive.
    emblem=dict(half=half width of a bowl in mm (else measured), band=width of the line as share of the bowl, points=length of the two points at the waist, spurs=length of the two on the outside of his left sleeve (0 = none))"""
    H,W=m.shape; yy,xx=np.mgrid[0:H,0:W]*cell*1.; r=np.nonzero(m.sum(1)>3)[0]; v0,v1=r[0]*cell,r[-1]*cell; R=[np.nonzero(m[i])[0] for i in r]; lo=np.array([q[0] for q in R])*cell; hi=np.array([q[-1] for q in R])*cell; y=r*cell; w=(v0+v1)/2; fore=(y>w+8)&(y<v1-8); rear=(y<w-8)&(y>v0+8)
    l_,h_=np.percentile(lo[fore],12),np.percentile(hi[fore],88); l2,h2=np.percentile(lo[rear],12),np.percentile(hi[rear],88); a=o.get('half') or (h_-l_+h2-l2)/4; cx=(l_+h_)/2; band=o.get('band',.25)*2*a; c1=v1-a; c0=c1-(2*a-band)
    q=[a-np.hypot(xx-cx,yy-c) for c in(c0,c1)]; s=o.get('waist',3.); d=np.maximum(*q)+np.maximum(s-np.abs(q[0]-q[1]),0)**2/(4*s)
    for c in(c0,c1): d=np.minimum(d,np.hypot(xx-cx,yy-c)-(a-band))
    def thorn(P,R,n=40):      # curved line through three points that ends in a point
        P=np.asarray(P,float); t=np.linspace(0,1,n); e=np.stack([np.polyval(np.polyfit([0,.5,1],P[:,k],2),t) for k in(0,1)],1); D=np.full(xx.shape,-1e3)
        for (x_,y_),e_ in zip(e,np.interp(t,(0,.5,1),R)): D=np.maximum(D,e_-np.hypot(xx-x_,yy-y_))
        return D
    at=lambda deg,rad: np.array([cx+rad*np.sin(np.radians(deg)),c1-rad*np.cos(np.radians(deg))]); L=o.get('points',3.6); b=a-band; T=[]      # degrees from the waist, clockwise
    if L: T+=[thorn([at(k*30,b+3),at(k*29,b-L*.4),at(k*27,b-L)],(3.,1.7,.2)) for k in(-1,1)]
    L=o.get('spurs',6.)
    if L and sg>0: T+=[thorn([at(62,a-3),at(63,a+L*.35),at(60,a+L)],(3.6,2.,.2)),thorn([at(112,a-3),at(117,a+L*.25),at(126,a+L*.7)],(3.4,1.8,.2))]
    for e in T: s=1.4; d=np.maximum(d,e)+np.maximum(s-np.abs(d-e),0)**2/(4*s)
    print('  an 8: measured %.0f mm long, bowls %.0f and %.0f wide -> two of %.0f, line %.1f, %.0f long, waist %.0f mm in front of the ridge'%(v1-v0,h2-l2,h_-l_,2*a,band,4*a-band,c1-a+band/2-H*cell/2)); return d

def contact(parts,px,fragments,band,nz,o):
    """the shadow of the chain on the neck: in every picture the skin gets darker towards the chain. contact=(share, mm)"""
    q,mm=o.get('contact',(.17,9.)); R,H=band['r'][:,0],band['h'][:,0]; seen=np.zeros(px.shape[:2],bool)
    for x,y,tr,s,w,p,name in((*g_,parts[k_][0],k_) for k_ in('Neck','Yoke') if k_ in parts for g_ in fragments(parts[k_][2],parts[k_][3])):
        a,b,c=tr.T; P=p[a]*(1-s-w)[:,None]+p[b]*s[:,None]+p[c]*w[:,None]; d=np.degrees(np.arctan2(np.abs(P[:,0]),P[:,2]-nz)); r=np.hypot(P[:,0],P[:,2]-nz); up=np.hypot(np.maximum(P[:,1]-np.interp(d,np.arange(181),H),0),np.minimum(r-np.interp(d,np.arange(181),R),0)*.5); f=1-q*np.exp(-up/mm)*smooth(d,50,80)*(1-.7*smooth(d,125,160)); new=~seen[y,x]; q_=px[y,x,:3].astype(np.float32); new&=(name=='Neck')|((q_[:,1]>.42*q_[:,0])&(q_[:,1]<np.where(r<np.interp(d,np.arange(181),R)+.5,.74,.69)*q_[:,0])&(share(q_)[:,2]<.27)&(r<np.interp(d,np.arange(181),R)+5)); x,y,f=x[new],y[new],f[new]; px[y,x,:3]=np.rint(px[y,x,:3]*f[:,None]).astype('uint8'); seen[y,x]=True

def P0(p): return p[:,0]*.07+p[:,2]*.05

def blob(m,least):
    """only connected areas of at least so many cells"""
    H,W=m.shape; L=np.where(m,np.arange(H*W).reshape(H,W),-1)
    while True:
        n=L.copy()
        for ax in(0,1):
            for s in(1,-1): r=np.roll(n,s,ax); r[(0 if s==1 else -1,slice(None)) if ax==0 else (slice(None),0 if s==1 else -1)]=-1; n=np.where(m,np.maximum(n,r),-1)
        n=np.where(m,n.ravel()[n.clip(0)],-1)
        if (n==L).all(): break
        L=n
    c=np.bincount(L[m],minlength=H*W); return m&(c[L.clip(0)]>=least)

def distance(m,far=14):
    """signed distance to the edge in cells, inside positive"""
    out=np.zeros(m.shape,np.float32)
    for s,a in((1,m),(-1,~m)):
        d=np.full(m.shape,1e3,np.float32); d[~a]=0
        for _ in range(far):
            for dy,dx,c in((0,1,1),(0,-1,1),(1,0,1),(-1,0,1),(1,1,1.414),(1,-1,1.414),(-1,1,1.414),(-1,-1,1.414)): d=np.minimum(d,np.roll(d,(dy,dx),(0,1))+c)
        out+=s*np.where(a,np.minimum(d,far)-.5,0)
    return out

def strip(front,side,o):
    """the chain of head_front.png laid out straight: rows along it, columns across; and its width in mm"""
    mm=.266; c0=o.get('axis',638.4); r0,r1=o.get('rows',(1010,1248)); a=front.astype(np.float32); g=is_gold(a); R=np.arange(r0,r1); X=[]
    for r in R:
        i=np.arange(int(c0+45/mm),int(c0+75/mm)) if side>0 else np.arange(int(c0-75/mm),int(c0-45/mm)); k=g[r-6:r+7][:,i].sum(0)*1.; X.append((k*i).sum()/max(k.sum(),1))
    q=np.polyfit(R,X,3); xc=np.polyval(q,R); ds=np.hypot(np.gradient(xc),1.); s=np.r_[0,np.cumsum(ds)[:-1]]; S=np.arange(0,s[-1],1.); rr=np.interp(S,s,R); cc=np.polyval(q,rr); tx=np.gradient(cc); n=np.stack([np.ones_like(tx),-np.gradient(rr)*0-tx],1); n/=np.linalg.norm(n,axis=1)[:,None]; h=19; w=np.arange(-h,h+1.); XX=cc[:,None]+n[:,:1]*w; YY=rr[:,None]+n[:,1:]*w; T=look(a,XX.ravel(),YY.ravel()).reshape(len(S),2*h+1,3)
    # whole links: the shift at which the chain repeats
    V=T[:,h-12:h+13].astype(np.float32); V=V.reshape(len(V),-1); r=9; Z=np.stack([V[a_-r:a_+r+1].ravel() for a_ in range(r,len(V)-r)]); Z=Z-Z.mean(1,keepdims=True); Z/=np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-6); K=Z@Z.T; a_,b_=np.indices(K.shape); K=np.where((b_-a_>=o.get('least',95)),K,-1); a_,b_=np.unravel_index(K.argmax(),K.shape); cut=(a_+r,b_+r); print('chain: piece of',b_-a_,'px from',len(S),'its ends alike %.2f'%K.max()); Image.fromarray(T.clip(0,255).astype('uint8')).save('strip.png') if o.get('debug') else 0; G_=is_gold(T); prof=G_.mean(0); inside=np.nonzero(prof>.25)[0]; print('  gold across from',inside.min()-h,'to',inside.max()-h,'px'); 
    # only the links themselves: between the outermost gold of every row, and no white cloth in the holes
    w_=np.abs(w)<=max(-(inside.min()-h),inside.max()-h)+2; g=G_&w_; lo=np.where(g.any(1),g.argmax(1),h-8); hi=np.where(g.any(1),2*h-g[:,::-1].argmax(1),h+8); c=np.arange(2*h+1)[None]; A=((c>=lo[:,None]-.5)&(c<=hi[:,None]+.5))*1.; b=share(T); A*=1-smooth(b[...,2],.324,.337)*smooth(T.sum(-1),330,430); # at the rim the picture mixes gold and cloth: the colour of the gold beside it, a little darker
    i=np.broadcast_to(c,G_.shape).copy(); i=np.clip(i,lo[:,None]+1,np.maximum(hi[:,None]-1,lo[:,None]+1)); rim=i!=c; T=np.take_along_axis(T,i[...,None],1)*np.where(rim,.72,1.)[...,None]; return np.concatenate([T,A[...,None]*255],-1)[cut[0]:cut[1]+1],h,mm,(inside.min()-h,inside.max()-h)

def along(P,c,kill,band,nz,other=None):
    """colours below the old chain on the collar: from the same stripe beside it. Places as (degrees from the front, across the stripes); the stretch that is missing gets the colours next to it, mirrored"""
    R=band['r']; n=R.shape[1]; d=np.degrees(np.arctan2(np.abs(P[:,0]),P[:,2]-nz)); r=np.hypot(P[:,0],P[:,2]-nz); i=d.clip(0,179.99).astype(int); g=(d-i)[:,None]; E=R[i]*(1-g)+R[i+1]*g; l=((E<=r[:,None]).sum(1)-1).clip(0,n-2); a=E[np.arange(len(r)),l]; b=E[np.arange(len(r)),l+1]; u=l+(r-a)/np.maximum(b-a,.5); inside=(u>-.3)&(u<n+1.5)
    cu,cd=.06,.3; U=((u+.5)/cu).clip(0,int((n+2.2)/cu)-1); D=d/cd; H,W=int((n+2.2)/cu),int(180/cd)+1; q=np.zeros((H,W,4),np.float32); k=inside&~kill; np.add.at(q,(U[k].astype(int),D[k].astype(int)),np.column_stack([c[k],np.ones(k.sum())])); bad=np.zeros((H,W),np.float32); k=inside&(kill if other is None else kill|other); np.add.at(bad,(U[k].astype(int),D[k].astype(int)),1.)
    bad=box((bad>0).astype(np.float32)[...,None],1)[...,0]>.02; q[bad]=0; q=box(q,1)*27; F=np.zeros((H,W,3),np.float32); have=np.zeros((H,W),bool)
    ok=q[...,3]>.4; Q=np.where(ok[...,None],q[...,:3]/np.maximum(q[...,3:],1e-4),0); x=np.arange(W); LO=np.maximum.accumulate(np.where(ok,x,-1),1); HI=np.minimum.accumulate(np.where(ok,x,W+99)[:,::-1],1)[:,::-1]; slope=[]
    # how the stripes run against the edges of the collar on either side of the gap, so that they go on without a bend
    for ed_,sd in((LO,-1),(HI,1)):
        gap=~ok&(LO>=0)&(HI<W); hh,xx=np.nonzero(gap&np.roll(ok,-sd,1)); e_=xx+sd; best=(1e9,0.)
        for sl in np.linspace(-.5,.5,41):      # cells across per cell along
            t_=0.; n_=0
            for dl in(4,7,10): a_=(e_+sd*dl).clip(0,W-1); b_=np.rint(hh+sl*sd*dl).astype(int).clip(0,H-1); g_=ok[b_,a_]; t_+=np.abs(Q[hh,e_]-Q[b_,a_]).sum(-1)[g_].sum(); n_+=g_.sum()
            best=min(best,(t_/max(n_,1)+abs(sl)*2,sl))
        slope.append(best[1])
    yy=np.arange(H)[:,None]; dl,dh=x-LO,HI-x; low_=(dl<=dh)&(LO>=0); at=np.where(low_,LO,HI).clip(0,W-1); far_=np.where(low_,dl,dh); sh=np.rint(yy-np.where(low_,slope[0]*dl,-slope[1]*dh)).astype(int).clip(0,H-1); at2=np.where(low_,LO[sh,x],HI[sh,x]).clip(0,W-1); F=np.where(ok[...,None],Q,Q[sh,at2]); have=((LO>=0)|(HI<W))&(far_<40)&(ok|ok[sh,at2]); F[~have]=0
    s=U.astype(int),D.astype(int); return look(F,D-.5,U-.5),have[s]&inside

def chain(G,col,gold,front,o,px,band=None,nz=0.):
    y0,y1=o.get('y',(182.,474.)); wide=o.get('wide',1.15); phase={}
    for sg in(-1,1):
        Y=np.arange(y1+14,y0-10,-3.); Q=np.concatenate([np.column_stack([G[k]['P'],np.abs(G[k]['P'][:,0]*0)])[gold[k]&(G[k]['P'][:,0]*sg>0)] for k in G]); pts=[]; last=61.
        for v in Y:
            k=np.abs(Q[:,1]-v)<3.2; x=Q[k,0]*sg; k2=(x>last-9)&(x<last+7); pts.append((np.percentile(x[k2],[12,88]).mean(),v,np.median(Q[k][k2,2])) if k2.sum()>5 else (np.nan,)*3); last=pts[-1][0] if k2.sum()>5 else last
        L=np.array(pts); ok=np.isfinite(L[:,0]); L=np.column_stack([np.interp(-Y,-Y[ok],L[ok,i]) for i in range(3)]); true_=np.convolve(np.pad(L[:,2],1,mode='edge'),(.25,.5,.25),'valid'); w=np.hanning(11)[1:-1]; w/=w.sum(); L=np.column_stack([np.convolve(np.pad(L[:,i],4,mode='reflect',reflect_type='odd'),w,'valid') for i in range(3)]); L[:,0]*=sg
        n_=int(np.ceil(o.get('calm',12.)*3/3.)); g_=np.exp(-(np.arange(-n_,n_+1)*3./o.get('calm',12.))**2/2); zs_=np.convolve(np.pad(L[:,2],n_,mode='reflect',reflect_type='odd'),g_/g_.sum(),'valid'); print('  chain: depth of its way evened out, most %.1f mm at %.0f mm high'%(np.abs(zs_-L[:,2]).max(),L[np.abs(zs_-L[:,2]).argmax(),1])); L[:,2]=zs_      # it hangs over the step between collar and cloth: followed into the step, two links were pressed into one
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0)*[1,1,.35],axis=1))]; S=np.arange(0,s[-1],.5); L=np.column_stack([np.interp(S,s,L[:,i]) for i in range(3)]); T=np.gradient(L,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; E_=np.column_stack([L[:,:2],np.interp(S,s,true_)]); tile,h,mm,(a0,a1)=strip(front,sg,o); s0=np.interp(-y1,-L[:,1],S); s1=np.interp(-y0,-L[:,1],S); sk=np.tan(o.get('skew',.5)*np.arctan(.59*np.maximum(T[:,2],0)/np.maximum(np.abs(T[:,1]),.05))); w=np.hanning(33)[1:-1]; sk=np.convolve(np.pad(sk,15,mode='edge'),w/w.sum(),'valid'); print('chain',sg,'from %.0f to %.0f mm high, %.0f mm long'%(y1,y0,s1-s0))
        turn=smooth(L[:,2],0,42)[:,None]; F_=np.array([sg*.80,.25,.55])*(1-turn)+np.array([sg*.30,.12,.95])*turn; F_/=np.linalg.norm(F_,axis=1)[:,None]; flat_=lambda d_,q_: d_-(d_*F_[q_]).sum(-1)[...,None]*F_[q_]; Tf=flat_(T,np.arange(len(T))); Tf/=(Tf**2).sum(1)[:,None]      # places on the chain are read along the direction of view: over the step from the collar to the cloth the links do not jump
        for k,g in G.items():
            P=g['P']; i=np.nonzero((P[:,0]*sg>-12)&(np.abs(P[:,0]-np.interp(-P[:,1],-L[:,1],L[:,0]))<26)&(np.abs(P[:,0])<78)&(P[:,1]<y1+16)&(P[:,1]>y0-12)&(g['N'][:,2]>-.3)&(P[:,2]>-30))[0]
            if not len(i): continue
            g0=np.interp(-P[i,1],-L[:,1],np.arange(len(L))).round().astype(int); win=np.arange(-26,27); j=np.concatenate([(lambda q_: q_[np.arange(len(e)),(flat_(P[e,None]-E_[q_],q_)**2).sum(-1).argmin(1)])((g_[:,None]+win).clip(0,len(L)-1)) for e,g_ in zip(np.array_split(i,max(len(i)//20000,1)),np.array_split(g0,max(len(i)//20000,1)))]); d=P[i]-E_[j]; turn=smooth(L[j,2],0,42)[:,None]; face=np.array([sg*.80,.25,.55])*(1-turn)+np.array([sg*.30,.12,.95])*turn; b=np.cross(T[j],face); b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-6); b*=np.sign(b[:,:1]+1e-9); off=(d*b).sum(1); al=S[j]+(flat_(d,j)*Tf[j]).sum(1).clip(-.6,.6); ease=1.+.16*(1-smooth(al,s0+4,s0+30)); off=off/ease; near=np.abs(off)<14; i,j,d,off,al=(q[near] for q in(i,j,d,off,al)); c=col[k][i]
            live=smooth(al,s0,s0+2.)*(1-smooth(al,s1-2.,s1)); old=(gold[k][i]|is_gold(c)|is_cream(c)|((k=='Yoke')&(np.abs(off)<4.6)))&(np.abs(off)<11)&(live>.02); live=np.where(al<s0+8,1.,live); to0=np.maximum(smooth(al,s0,s0+o.get('fade',2.5)),smooth(np.abs(off),3.8,5.)*smooth(al,s0-4,s0-2))[:,None]; was0=c
            # what is left of the old chain: the next colour that is not gold
            v=np.concatenate([i,np.nonzero((np.abs(g['x']-g['x'][i].mean())<np.ptp(g['x'][i])/2+20)&(np.abs(g['y']-g['y'][i].mean())<np.ptp(g['y'][i])/2+20))[0]]); g_={q_:g[q_][v] for q_ in('x','y')}; a,m,(x0,y0_)=picture(g_,col[k][v],1.,30); few=box((is_gold(a)&(m>0)).astype(np.float32)[...,None],3)[...,0][g['y'][i]-y0_,g['x'][i]-x0]; stray=(gold[k][i]|is_gold(c))&(few<.45)&(np.abs(off)>3.8)&(al<s0+8)&(al>s0-9); old|=stray; to0=np.maximum(to0,stray[:,None]*1.)      # single specks of the old chain beside the new one
            kill=np.zeros(m.shape,bool); kill[g['y'][i[old]]-y0_,g['x'][i[old]]-x0]=True; kill=box(kill.astype(np.float32)[...,None],2)[...,0]>.03; ok=(m>0)&~kill; f=a.copy()
            for _ in range(24):
                acc=np.zeros_like(f); cnt=np.zeros(ok.shape,np.float32)
                for dy,dx in((0,1),(0,-1),(1,0),(-1,0)): r=np.roll(ok,(dy,dx),(0,1)); acc+=np.roll(f,(dy,dx),(0,1))*r[...,None]; cnt+=r
                new=~ok&(cnt>0); f[new]=acc[new]/cnt[new][:,None]; ok|=new
            if k=='Yoke' and band is not None:
                e=v; ke=kill[g['y'][e]-y0_,g['x'][e]-x0]; got,sure=along(g['P'][e],col[k][e],ke,band,nz,gold[k][e]); e_=np.nonzero(ke&sure)[0]; f[g['y'][e][e_]-y0_,g['x'][e][e_]-x0]=got[e_]
            c=np.where((kill[g['y'][i]-y0_,g['x'][i]-x0]&(live>.02))[:,None],f[g['y'][i]-y0_,g['x'][i]-x0],c); link=lambda al_,off_,ph: look(tile,off_/mm/wide+h,np.mod((al_-s0-sg*sk[j]*off_)/mm/wide+ph,len(tile)-1))
            if k=='Yoke':
                # the first link continues the last one of the old chain, and its colour goes over
                e=np.nonzero((al>s0-10)&(al<s0+.5)&(np.abs(off)<4.5))[0]; best=(-9,0.); was=col[k][i][e]
                if len(e)>200:
                    j_=j; j=j_[e]
                    for ph in np.arange(0,len(tile)-1,1.):
                        n_=link(al[e],off[e],ph); a_,b_=n_[:,:3].sum(1)*n_[:,3]/255,was.sum(1); r_=np.corrcoef(a_,b_)[0,1]; best=max(best,(float(r_),ph))
                    n_=link(al[e],off[e],best[1]); ga=gold[k][i][e]&(n_[:,3]>200); tint=was[ga].mean(0)/n_[ga][:,:3].mean(0) if ga.sum()>50 else np.ones(3); j=j_; phase[sg]=(best[1],tint); print('  first link: alike %.2f at %d px, colour of the old chain'%best,tint.round(2))
            ph,tint=phase.get(sg,(0.,np.ones(3))); pic=link(al,off,ph); alpha=pic[:,3]/255; to=smooth(al,s0,s0+o.get('over',60.))[:,None]; pic=pic[:,:3]*(tint*(1-to)+to); half=(a1-a0)/2+1.; mid=(a0+a1)/2; e=np.abs(off/mm/wide-mid); cover=(1-smooth(e,half+.6,half+2.4))*live*alpha; shadow=np.exp(-np.maximum(e-half,0)*mm*wide/1.1)*.45*live; c=c*(1-shadow[:,None]); col[k][i]=was0*(1-to0)+(c*(1-cover[:,None])+pic*cover[:,None])*to0
