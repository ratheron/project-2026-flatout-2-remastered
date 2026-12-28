"""Ears of their own. The outline and the picture of an ear are the same thing here: the surface is laid out in the pixels of the side
picture (z = column, y = row), so every pixel of the ear lands on the ear. Depth comes from one relief, bent to each picture with landmarks.
The ear of the shared head mesh is cut out first and the hole closed flat."""
from surface import *
from PIL import Image

# landmarks in head_left.png: top, rear edge, rear edge low, lobe, lobe front, inner rim top, inner rim rear, corner of the fold, hollow rear, notch, canal, top front
POINTS=dict(
 playerman=[(497.5,532),(433,602.5),(475,710),(562.5,775.5),(597,740),(495,553),(450,602.5),(546.5,600.5),(492.5,651),(576,703),(567.5,665),(535,545)],
 jack=[(473.75,512.5),(411,580),(443.75,672),(532.5,730.75),(565.5,703.75),(475,531),(427.5,580),(519,578.75),(465,623),(546,672.5),(536,631),(507.5,523.75)],
 jason=[(500,430),(435.5,500),(471,595),(550,655.5),(579.5,625),(502.5,451.75),(453.75,500),(536.75,498),(488.75,542.5),(560,593),(548.75,552.5),(530,436)],
 ray=[(575,545),(523,605),(550,680),(625,730),(650.75,702.5),(578.75,564.5),(540,607.5),(611.75,597),(568,632.5),(631,674.5),(623.75,636),(605,555)],
 frank=[(572.5,472.5),(510.5,535),(541,617),(620,670),(647,641),(575,488),(526.75,535),(605,523),(560,572.5),(632.5,614),(622.5,572.5),(602,483)],
 playerwoman=[(517.5,533),(456,597.5),(487.5,677),(563.75,730.5),(593,700),(522.5,552),(472,595),(550.75,586.75),(502,633.75),(575.5,670.5),(567.5,632.5),(545,544)],
 sofia=[(491,488),(430,557.5),(469,659),(560,722),(590.5,695),(493,512),(446,557),(538.75,551),(488,598),(570,646.5),(558,604),(524,497)],
 sally=[(565,474),(493,545),(531,639),(611,700),(637.5,670),(571,497),(512.5,547.5),(598,540.5),(543,590),(618.75,635.75),(610,595),(595,485)])
STONES=dict(sofia=[(547,731,15.5),(578.5,730,15.5)])      # below the lobe: (column, row, radius)
import level; MODEL=list(POINTS['playerman']); level.tables(POINTS,STONES)      # rows of the straightened side picture
# the ear the relief was made on (player, man); first the free edge from the front over the top to the lobe, then the edge on the cheek
FREE=[(518,536),(497.5,532),(470,538.75),(450,556),(437.5,577.5),(433,602.5),(436,625),(445,652.5),(457.5,680),(475,710),(495,735),(520,756),(542.5,771),(562.5,775.5),(582.5,769),(594.5,755),(597,740)]
CHEEK=[(596,722),(597,700),(595,680),(589,660),(581,640),(573,620),(567,600),(561,580),(554,563),(546,552),(535,545)]
MID=(530,652)
# relief: lines (column, row, height in mm above the plane of the ear), from outside to inside
LINES=[
 [(535,548,2.2),(520,543,3.6),(497,541,4),(468,547,4),(447,570,4),(441,602,4),(446,635,3.7),(460,668,3.3),(480,698,2.9),(502,724,2.4),(525,744,2.3),(548,757,1.9),(568,759,1.8),(584,752,1.6)],     # rim
 [(553,600,1.4),(552,585,2),(542,564,2.6),(531,554,2.8)],                                                                                                                              # rim, front part
 [(521,561,.8),(497,558,.9),(473,563,.5),(459,581,0),(455,602,-.2),(459,630,-.2),(470,656,-.1),(485,683,.2),(501,704,.8),(520,718,1.6)],                                              # groove inside of the rim
 [(476,592,2.2),(474,612,3.2),(476,632,4),(482,655,4.3),(490,677,4.1),(504,694,3.9),(523,702,3.6),(546,706,3.6),(565,714,3.3)],                                                        # inner fold
 [(494,614,2.6),(508,608,2.1),(525,602,1.1),(541,597,.4)],                                                                                                                            # its upper branch
 [(530,574,-1.6),(525,584,-2.4),(512,590,-1)],
 [(533,619,-3.6),(519,624,-4.8),(506,638,-5.4),(501,655,-5)],                                                                                                                         # hollow, upper part
 [(549,633,.8),(540,647,-1.2),(526,653,-3),(513,657,-4.3)],                                                                                                                           # ridge across the hollow
 [(518,671,-7),(536,676,-8.4),(552,681,-8.4),(562,687,-7)],[(556,662,-8.8),(565,664,-9.4)],[(578,697,-3),(585,706,.6)],
 [(573,630,.5),(576,646,1.2),(580,660,2.4),(583,673,2.2),(588,686,1.3)],                                                                                                              # in front of the canal
 [(548,733,2.5),(566,741,2.4),(580,733,1.8)],[(561,725,1.9),(585,722,.8)]]

def plate_(P,Q):
    """thin plate through values Q at points P (2D); returns a function"""
    P=np.asarray(P,float); Q=np.asarray(Q,float).reshape(len(P),-1); c=P.mean(0); s=np.ptp(P,axis=0).max(); k=lambda a,b: (lambda r2: .5*r2*np.log(r2+1e-12))((((a[:,None]-b[None])/s)**2).sum(-1)); n=len(P); A=np.zeros((n+3,n+3)); A[:n,:n]=k(P,P)+1e-4*np.eye(n); A[:n,n]=1; A[:n,n+1:]=(P-c)/s; A[n:,:n]=A[:n,n:].T; w=np.linalg.solve(A,np.r_[Q,np.zeros((3,Q.shape[1]))])
    return lambda X: k(np.asarray(X,float),P)@w[:n]+w[n]+((np.asarray(X,float)-c)/s)@w[n+1:]

def even(P,n):
    P=np.asarray(P,float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; x=np.linspace(0,L[-1],n)
    m=np.gradient(P,L,axis=0); i=np.clip(np.searchsorted(L,x,side='right')-1,0,len(P)-2); h=(L[i+1]-L[i])[:,None]; u=((x-L[i])[:,None])/h; return (2*u**3-3*u**2+1)*P[i]+(u**3-2*u**2+u)*h*m[i]+(-2*u**3+3*u**2)*P[i+1]+(u**3-u**2)*h*m[i+1]

class Ear:
    def __init__(self,c):
        self.c=c; L=np.array(POINTS[c.name],float); T=np.array(MODEL,float); self.to=plate_(T,L); self.back=plate_(L,T); self.size=(L[3,1]-L[0,1])/(T[3,1]-T[0,1]); R=[even(l,2*len(l)-1) for l in LINES]+[np.column_stack([even(FREE,34),np.interp(np.arange(34),(0,26,33),(1.6,1.4,.6))]),np.column_stack([even(CHEEK,16),np.zeros(16)])]; R=np.concatenate(R); self.relief=plate_(R[:,:2],R[:,2])
        self.mid=self.to([MID])[0]; f=even(FREE,80); g=even(CHEEK,40); self.free=self.to(f); self.cheek=self.to(g); self.line=np.r_[self.free,self.cheek]
        # rows of the portrait instead of the side picture
        self.inv=lambda y: np.interp(y,*np.array(sorted((b,a) for a,b in getattr(c,'side_ear',c.side_y))).T)
        q=self.line-self.mid; a=np.arctan2(-q[:,1],q[:,0]); r=np.linalg.norm(q,axis=1); o=np.argsort(a); self.a,self.r=a[o],r[o]
    def ratio(self,z,y):
        """distance from the middle in the side picture (row y of the picture): 1 = the outline"""
        q=np.stack([z-self.mid[0],y-self.mid[1]],-1); return np.linalg.norm(q,axis=-1)/np.interp(np.arctan2(-q[...,1],q[...,0]),self.a,self.r,period=2*np.pi)

def get(c):
    if c.name not in POINTS: return None
    if not hasattr(c,'ear__'): c.ear__=Ear(c)
    return c.ear__

def earline(c):
    """for the hair around the ear: middle, length, angles, radii (portrait rows)"""
    e=get(c); B=np.radians(np.arange(-180,180,5.)); m=np.array([e.mid[0],float(e.inv(e.mid[1]))]); P=np.column_stack([e.line[:,0],e.inv(e.line[:,1])])-m; a=np.arctan2(-P[:,1],P[:,0]); o=np.argsort(a); return m,float(np.linalg.norm(e.free[1]-e.free[-10])),B,np.interp(B,a[o],np.linalg.norm(P,axis=1)[o],period=2*np.pi)

def cut(reg,d,t,uv,wide=1.22,back=.55):
    """takes the old ears off the head mesh and closes the holes flat; d = portrait points"""
    from portrait import boundary
    e=get(reg.c)
    if e is None: return d,t,uv
    c=reg.c; f=e.ratio(d[:,2],srow(c,d[:,1],d[:,2]))
    for sg in(-1,1):
        s=d[:,0]*sg; lim=np.median(s[(s>0)&(f>1.3)&(f<1.6)])*.6; ins=(f<wide+back*smooth(e.mid[0]-d[:,2],-10,45))&(s>lim); drop=ins[t].any(1); keep=t[~drop]; edge=np.unique(t[drop][~ins[t[drop]]]); loops=[l for l in boundary(t[drop]) if len(l)>8]; loop=max(loops,key=len); assert not ins[loop].any()
        # evenly round: from a jagged loop inwards
        p,q=d[loop],uv[loop]; assert np.linalg.norm(np.diff(np.r_[q,q[:1]],axis=0),axis=1).max()<160,'texture seam at the ear'
        cp,cq=p.mean(0),q.mean(0); F=[.78,.55,.3]; n=len(loop); i0=len(d); R=[cp+(p-cp)*k for k in F]; Q=[cq+(q-cq)*k for k in F]
        for k in range(len(F)):      # each ring rounder than the one before
            for _ in range(2*(k+1)): R[k]=(np.roll(R[k],1,0)+2*R[k]+np.roll(R[k],-1,0))/4; Q[k]=(np.roll(Q[k],1,0)+2*Q[k]+np.roll(Q[k],-1,0))/4
        N_=np.r_[np.concatenate(R),cp[None]]; dip=e.to([[545,664]])[0]; mm=1/abs(c.scale[0] if hasattr(c,'scale') else reg.c.scale[0]); N_[:,0]-=sg*15*mm*e.size*np.exp(-(((N_[:,2]-dip[0])/(30*e.size))**2+((srow(c,N_[:,1],N_[:,2])-dip[1])/(36*e.size))**2)**1.5)
        d=np.r_[d,N_]; uv=np.r_[uv,np.concatenate(Q),cq[None]]; f=np.r_[f,np.zeros(len(F)*n+1)]; rows=[loop]+[i0+k*n+np.arange(n) for k in range(len(F))]; T=[]
        for a,b in zip(rows[:-1],rows[1:]): a1,b1=np.roll(a,-1),np.roll(b,-1); T+=[stack(a,a1,b),stack(a1,b1,b)]
        a=rows[-1]; T.append(stack(a,np.roll(a,-1),len(d)-1)); T=np.concatenate(T); g=np.cross(d[T[:,1]]-d[T[:,0]],d[T[:,2]]-d[T[:,0]])[:,0].sum(); o=np.cross(d[keep[:,1]]-d[keep[:,0]],d[keep[:,2]]-d[keep[:,0]]); m=d[keep][:,:,0].mean(1)*sg>lim; same=np.sign(o[m][:,0].sum()*sg)==np.sign(g*sg); t=np.r_[keep,T if same else T[:,::-1]]
        print(f'ear {sg:+d}: {int(drop.sum())} triangles of the old one replaced by {len(T)}')
    return d,t,uv

def wall(face,sg):
    """how far the head reaches sideways at (z,y): 3 px grid"""
    from project import fragments; from shell import Look
    d,t=face; Z=np.full((420,420),-1e4); uv=d[:,[2,1]]/3; s=d[:,0]*sg; f=uv[t]; q=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=(np.abs(q[0][:,0]*q[1][:,1]-q[0][:,1]*q[1][:,0])>1e-3)&(s[t].min(1)>30)
    for x,y,tri,u,w in fragments(uv,t[ok]): k=(x>=0)&(x<420)&(y>=0)&(y<420); a,b,c=tri[k].T; np.maximum.at(Z,(y[k],x[k]),s[a]*(1-u[k]-w[k])+s[b]*u[k]+s[c]*w[k])
    return Look(Z)

ROUND=((1.,0.),(.985,.55),(.94,1.1),(.86,1.5),(.74,2.),(.64,3.2),(.56,None))      # back of the ear with ear=dict(round=1): (place towards the root, thickness), from the rim round to the head (after Jack's)
def covered(c,q):
    """0..1: hair over the ear in head_left"""
    from skin import matte,read,soft; return smooth(read(soft(matte(c.name,'left'),3.),q[:,0],q[:,1]),*(getattr(c,'ear_',None) or {}).get('covered',(.15,.5)))

def surface(reg,e,face,sg,around,rings,back=3,sink=2.):
    """points (portrait), triangles, places in the side picture (negative row = back side), rim weight"""
    c=reg.c; W=wall(face,sg); nf=int(round(around*.72)); nc=around-nf; at_=lambda L,n: np.stack([np.interp(np.linspace(0,len(L)-1,n),np.arange(len(L)),L[:,k]) for k in(0,1)],1); P=np.r_[at_(e.free,nf),at_(e.cheek,nc+2)[1:-1]]; is_free=np.arange(around)<nf
    f=np.asarray(rings)[:,None,None]; G=e.mid+(P-e.mid)*f; G=np.concatenate([np.broadcast_to(e.mid,(1,around,2)),G]) if rings[0]>0 else G; rows=len(G); q=G.reshape(-1,2)
    near=lambda L: np.sqrt(((q[:,None]-L[None])**2).sum(-1)); da=near(np.r_[e.free[-9:],e.cheek]).min(1); db=near(e.free[:-14]).min(1); s=da/(da+db+1e-6); y=e.inv(q[:,1])
    X=lambda z,y_: W(np.asarray(z)/3,np.asarray(y_)/3)
    # base: from the cheek out to the rim
    w_=near(e.cheek)**2; w_=1/(w_+120)**1.5; w_/=w_.sum(1,keepdims=True); ch=X(e.cheek[:,0]+3,e.inv(e.cheek[:,1])); front=w_@ch; lo,hi=e.inv(e.free[:,1].min()),e.inv(e.free[:,1].max()); v=(y-lo)/(hi-lo); mm=abs(1/reg.c.scale[0])
    st=np.interp(v,(0,.12,.35,.6,.8,.93,1),(getattr(reg.c,'ear_',None) or {}).get('width',(.62,.86,1.,.86,.55,.3,.22)))*np.clip(c.landmarks['earOuter'][0]-np.median(front)-1.5*e.size*mm,8*mm,21*mm); x=front+st*s**.92+e.relief(e.back(q))[:,0]*e.size*mm*smooth(da,0,14)-sink*(1-smooth(da,0,10)); und=(getattr(c,'ear_',None) or {}).get('under'); hid=covered(c,q)*bool(und); hid=hid*(1-smooth(q[:,1],*und)) if isinstance(und,tuple) else hid;      # under=(row,row): only above these rows of head_left. Below them the hair BEHIND the ear touches the rim and would press the outermost ring down to the head
    x=x+(np.minimum(X(q[:,0],y)-3.3*mm,x)-x)*hid; D=np.column_stack([x*sg,y,q[:,0]]); T=grid_ring(rows,around); uv=q.copy(); rim=np.zeros(len(q)); arc=np.r_[np.arange(around),0]
    # back: the edge turns round, then in to the head
    B=[]; U=[]; ed=D[(rows-1)*around+arc]; pic=P[arc]; root=e.mid+[18*e.size,-6*e.size]; th=3.6*mm*e.size
    rnd=bool((getattr(c,'ear_',None) or {}).get('round')); LS=(ROUND if back==3 else ((1.,0.),(.95,1.1),(.62,None))) if rnd else ((.975,1.),(.86,1.25),(.60,None))[:back] if back==3 else ((.95,1.1),(.62,None))
    deep=(getattr(c,'ear_',None) or {}).get('deep')      # ((share,...),(place,...)): spreads the strip on the skin over the wall that runs in to the head. Without it the whole visible hollow behind the rim lies on its last row of pixels: one flat colour
    for i,(a,b) in enumerate(LS):
        g=root+(pic-root)*a; yy=e.inv(g[:,1]); hx=X(g[:,0],yy); hx=np.where(hx<0,np.nanmedian(hx[hx>0]),hx); xx=hx-10 if b is None else ed[:,0]*sg if b==0 else np.maximum(ed[:,0]*sg-th*b,hx-4); xx=np.where(np.r_[is_free,True],xx,np.minimum(xx,hx-8)); B.append(np.column_stack([xx*sg,yy,g[:,0]])); U.append(np.column_stack([np.r_[np.linspace(0,1,nf),np.linspace(1,0,nc+2)[1:-1],0],np.full(len(arc),-(i+1.) if not rnd else -1-2*((1-a)/.44 if not deep else np.interp((1-a)/.44,*deep)))]))
    n0=len(D); m=len(arc); B=np.concatenate(B); U=np.concatenate(U); R=([] if rnd else [(rows-1)*around+arc])+[n0+i*m+np.arange(m) for i in range(len(B)//m)]; TB=[]
    for a,b in zip(R[:-1],R[1:]): TB+=[stack(a[:-1],b[:-1],a[1:]),stack(a[1:],b[:-1],b[1:])]      # wound like the front sheet (before: inside out, the light on the back came from the wrong side)
    return np.r_[D,B],np.r_[T,np.concatenate(TB)],np.r_[uv,U],n0

def grid_ring(rows,n):
    """rows of closed rings, the first one is a point"""
    i=np.arange(n); j=(i+1)%n; T=[stack(i*0,i+n,j+n)]
    for r in range(1,rows-1): a,b=i+r*n,j+r*n; T+=[stack(a,a+n,b),stack(b,a+n,b+n)]
    return np.concatenate(T)

def build(model,reg,box):
    e=get(reg.c)
    if e is None: return
    from project import inpaint; from skin import read,fblur
    c=reg.c; P=reg.head['left'].data; l,t_,r,b=box; lo=e.line.min(0)-5; hi=e.line.max(0)+5; st=STONES.get(c.name,[])
    if st: hi=np.maximum(hi,[max(s[0]+s[2] for s in st)+3,max(s[1]+s[2] for s in st)+3])
    H=b-t_-60; k=min((r-l)/(hi[0]-lo[0]),H/(hi[1]-lo[1])); at=lambda q: (np.asarray(q)-lo)*k+[l,t_]; W_,H_=int(np.ceil((hi[0]-lo[0])*k)),int(np.ceil((hi[1]-lo[1])*k))
    yy,xx=np.mgrid[0:H_,0:W_]; z,y=(xx+.5)/k+lo[0],(yy+.5)/k+lo[1]; pic=read(P,z.ravel()-.5,y.ravel()-.5).reshape(H_,W_,3); f=e.ratio(z,y); from skin import matte; hm=read(matte(c.name,'left'),z.ravel()-.5,y.ravel()-.5).reshape(H_,W_); ins=((f<(getattr(c,'ear_',None) or {}).get('edge',.985))&(hm<.3))|((hm>.8)&(f<.9)&bool((getattr(c,'ear_',None) or {}).get('under')))
    for sx,sy,sr in st: ins|=np.hypot(z-sx,y-sy)<sr
    only=(ins&(hm<.3)).astype(np.float32); bare=inpaint(pic,only)
    pic=np.where(ins[...,None],pic,inpaint(pic,ins.astype(np.float32)))
    # tone: at the cheek the ear has the colour the head was painted in
    px=model.atlas.pixels[...,:3].astype(np.float32); d,tr=model.face; q=e.cheek[2:-2]; a=[]
    for sg in(-1,1):
        s=d[:,0]*sg>0; dist=((d[None,:,2]-q[:,None,0]-7)**2+(srow(c,d[:,1],d[:,2])[None]-q[:,None,1])**2)+1e9*~s[None]*1.; dist[:,~np.isin(np.arange(len(d)),tr)]=1e9; i=dist.argmin(1); low=read(fblur(px,5),model.face_uv[i,0],model.face_uv[i,1]); own=read(fblur(P,4),d[i,2],srow(c,d[i,1],d[i,2])); a.append(low-own)
    diff=np.mean(a,0); print('ear: colour of the head minus picture along the cheek',np.round(diff.mean(0),1)); diff=np.stack([np.convolve(np.pad(diff[:,j],4,mode='edge'),np.ones(9)/9,'valid') for j in range(3)],1); w=((np.stack([z,y],-1)[:,:,None]-q[None,None])**2).sum(-1); ww=1/(w+30)**1.5; add=(ww[...,None]*diff).sum(2)/ww.sum(2)[...,None]; fade=(c.ear_.get('tone',1.) if hasattr(c,'ear_') else 1.)*(.35+.65*np.exp(-(np.sqrt(w.min(2))/45)**2)); pic=pic+add*fade[...,None]
    A=model.atlas; A.pixels[t_:t_+H_,l:l+W_,:3]=pic.clip(0,255).astype('uint8'); A.mask[t_:t_+H_,l:l+W_]=True
    q_=np.pad(pic,((0,max(b-44-t_-H_,0)),(0,max(r-l-W_,0)),(0,0)),mode='edge')[:b-44-t_,:r-l]; A.pixels[t_:b-44,l:r,:3]=q_.clip(0,255).astype('uint8'); A.mask[t_:b-44,l:r]=True      # the triangles between ear and back side cross the rest of the box: skin there too, no cloth
    # back side: colour of the rim, darker towards the head
    n=64; rim=e.free[np.linspace(0,len(e.free)-1,n).astype(int)]; g=e.mid+(rim-e.mid)*.93; col=read(fblur(bare+(pic-pic),4) if not only.any() else fblur(np.where((only>.5)[...,None],pic,bare),4),*((at(g)-[l,t_]).T)); col=np.stack([np.convolve(np.pad(col[:,j],3,mode='edge'),np.ones(7)/7,'valid') for j in range(3)],1); y0=b-44; w2=r-l; X=np.linspace(0,n-1,w2); strip=np.stack([np.interp(X,np.arange(n),col[:,j]) for j in range(3)],1)[None]*np.interp(np.linspace(0,1,44),(0,.3,1),(1.,.88,.6))[:,None,None]; A.pixels[y0:b,l:r,:3]=strip.clip(0,255).astype('uint8'); A.mask[y0:b,l:r]=True
    model.ear_strip=(l,y0,w2,44)
    def place(u): v=at(u); bk=u[:,1]<0; v[bk]=np.column_stack([l+4+u[bk,0]*(w2-8),y0+3+(-u[bk,1]-1)/2.*36+1]); return v
    model.low=[]; face0=(model.face[0]-np.column_stack([reg.ledge_x,0*reg.ledge_x,0*reg.ledge_x]),model.face[1]) if hasattr(reg,'ledge_x') and len(reg.ledge_x)==len(model.face[0]) else model.face      # the ears stand on the head, not on the hair above them
    for around,rings,back,to in((46,(.2,.38,.52,.62,.7,.77,.83,.88,.925,.965,1.),3,model),(20,(.36,.64,.82,.93,1.),2,None)):
        for sg in(-1,1):
            D,T,u,n0=surface(reg,e,face0,sg,around,rings,back,c.ear_.get('sink',2.) if hasattr(c,'ear_') else 2.); p=reg.world(D); N=normals(p,T); mid=reg.world(np.array([[0,e.inv(e.mid[1]),e.mid[0]]]))[0]
            if (N[:n0]*[sg,0,0]).sum()*np.sign(reg.c.scale[0])<0: T=T[:,::-1]; N=-N
            soft=unit(N*[1,1,1]+np.array([sg*.9,0,-.15])*(np.arange(len(N))<n0)[:,None]); v=place(u)
            if (getattr(c,'ear_',None) or {}).get('round'): m_=around+1; a_=n0-around+np.r_[np.arange(around),0]; b_=n0+np.arange(m_); s_=unit(soft[a_]+soft[b_]); soft[a_]=s_; soft[b_]=s_      # the back has its own copy of the edge: light runs on over it
            for sx,sy,sr in st:
                m=10 if back==3 else 6; a=np.linspace(0,2*np.pi,m+1)[:-1]; g=np.r_[[[sx,sy]],np.column_stack([sx+sr*np.cos(a),sy+sr*np.sin(a)])]; base=np.abs(D[np.argmin(((u-[sx,sy-14])**2).sum(1)),0]); x=base+np.r_[12,np.full(m,4.)]; q_=np.column_stack([x*sg,e.inv(g[:,1]),g[:,0]]); i=1+np.arange(m); tt=stack(0*i,i,np.roll(i,-1)); pp=reg.world(q_); nn=np.tile([sg*1.,0,0],(m+1,1)); fl=np.cross(pp[tt[:,1]]-pp[tt[:,0]],pp[tt[:,2]]-pp[tt[:,0]])[:,0].sum()*sg<0; tt=tt[:,::-1] if fl else tt; T=np.r_[T,tt+len(p)]; p=np.r_[p,pp]; soft=np.r_[soft,nn]; v=np.r_[v,at(g)]
            if to is not None: to.add('Ear',p,T,v,6,soft)
            else: model.low.append(('Ear',dict(pos=p/1000,tris=T,uv=v/4096,normal=soft,W=rigid(len(p),6))))

def behind(model,reg,k,out=None):
    """back side of the ear as head_rear.png shows it (before: one colour, streaky and flat). The strip on the skin is laid out along the rim (left to right: from the front over the top and the back down to the lobe) and from the crest inwards
    to the head (top to bottom). hood.ear=dict(rows=(top, bottom of the ear in head_rear), rim=((row, back edge of the rim, its front edge),...), root=((row, where the back of the ear ends),...), at=share of the way inwards where the back
    edge of the rim lies, tone=share by which the picture is brought to the colours of the crest)"""
    from project import inpaint; from skin import read,fblur
    c=reg.c; e=get(c)
    if 'corner' in k:      # the point where the ear comes out of the hair, seen from the front: rounded, (px from the middle, row, radius) of the circle
        cx,cy,r_=k['corner']; n_=0
        for q in [q for n,q in model.parts if n=='Ear']+[q for n,q in getattr(model,'low',[]) if n=='Ear']:
            D=reg.portrait(q['pos']*1000)
            if len(D)<60 or np.ptp(D[:,1])<150: continue
            a=np.abs(D[:,0]); dx,dy=a-cx,D[:,1]-cy; d=np.hypot(dx,dy); i=(dx>0)&(dy<0)&(d>r_)&(d<r_+25); N=D.copy(); N[i,0]=np.sign(D[i,0])*(cx+dx[i]*r_/d[i]); N[i,1]=cy+dy[i]*r_/d[i]; q['pos']=(q['pos']+(reg.world(N)-reg.world(D))/1000).astype(q['pos'].dtype); n_+=int(i.sum())
        print('ear: corner rounded,',n_,'points')
    l,y0,w2,h2=model.ear_strip; at=model.atlas; pic=reg.head['rear'].data; s_=((np.arange(w2)+.5-4)/(w2-8)).clip(0,1); t=((np.arange(h2)+.5-4)/36.).clip(0,1); fr=e.free; y=np.interp(s_*(len(fr)-1),np.arange(len(fr)),fr[:,1]); v=(y-fr[:,1].min())/np.ptp(fr[:,1]); r0,r1=k['rows']; row=r0+v*(r1-r0); a,b,d=np.array(k['rim'],float).T; L=np.interp(row,a,b); R=np.interp(row,a,d); a,b=np.array(k['root'],float).T; B=np.minimum(np.interp(row,a,b),L-1.)
    u=np.stack([np.interp(t,(0,k.get('at',.32),k.get('end',1.)),(R[j]-1.5,L[j]+1.,B[j]+1.)) for j in range(w2)],1); C=read(pic,u.ravel()-.5,np.broadcast_to(row,u.shape).ravel()-.5).reshape(h2,w2,3); old=at.pixels[y0:y0+h2,l:l+w2,:3].astype(np.float32); g=lambda q: np.stack([np.convolve(np.pad(q[:,i],12,mode='edge'),np.ones(25)/25,'valid') for i in range(3)],1); diff=g(old[4:7].mean(0))-g(C[4:9].mean(0)); print('ear: back from head_rear, colour of the crest minus picture',diff.mean(0).round(0)); C=C+diff[None]*(k.get('tone',.8)*(1-smooth(t,.15,.6)))[:,None,None]
    # the hollow: no streaks from single picture columns, and never darker than a share of the rim (the crease between ear and head is only a few pixels wide in the picture)
    G=np.stack([fblur(np.pad(C,((0,0),(30,30),(0,0)),mode='edge'),k.get('along',9.))[:,30:-30]])[0]; d_=smooth(t,.25,.5)[:,None,None]; C=C+(G-C)*d_; sh=np.interp(t,(0,.35,k.get('end',1.)),(.9,)+tuple(k.get('shade',(.78,.62))))[:,None]; sh=sh+(np.maximum(sh,.86)-sh)*smooth(v,*k.get('lobe',(.72,.95)))[None]; fl=g(old[4:7].mean(0))[None]*sh[...,None]*np.array([1.,.96,.94]); a_=(fl-C).max(-1,keepdims=True); C=C+(fl-C)*smooth(a_,-12,25)*(t[:,None,None]>.2)
    at.pixels[y0:y0+h2,l:l+w2,:3]=C.clip(0,255).astype('uint8')
