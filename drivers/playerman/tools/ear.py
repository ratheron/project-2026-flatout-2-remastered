"""Ears of their own. The outline and the picture of an ear are the same thing here: the surface is laid out in the pixels of the side
picture (z = column, y = row), so every pixel of the ear lands on the ear. Depth comes from one relief, bent to each picture with landmarks.
The ear of the shared head mesh is cut out first and the hole closed flat."""
from surface import *
from PIL import Image,ImageFilter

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
# the free edge traced in head_left.png, from the front over the top to the lobe: where the landmarks alone leave the ear or run beside it
EDGE=dict(playerwoman=[(543,539),(529.5,534.7),(518,533),(504.5,534),(491,537.5),(479.5,543.7),(469.5,553.7),(462,566.2),(457.5,579.5),(455.8,594.5),(456.5,609.5),(459.5,623.7),(464.5,638.7),(471.2,652.8),(479.5,666.2),(488.7,678.7),(499.5,690.3),(511.2,699.5),(522.8,707.8),(532.8,715.8),(544.5,723.7),(554.5,728.5),(563.7,730.2),(572.8,728.2),(582,722),(588.7,712.8),(591.5,702)])
STONES=dict(sofia=[(547,731,15.5),(578.5,730,15.5)])      # below the lobe: (column, row, radius)
REF=[tuple(q) for q in POINTS['playerman']]      # the ear the relief (FREE, CHEEK, LINES, MID) was made on: its landmarks must stay in the rows of the original picture
import level; level.tables(POINTS,STONES,EDGE)      # rows of the straightened side picture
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
        self.c=c; L=np.array(POINTS[c.name],float); T=np.array(REF,float); self.to=plate_(T,L); self.back=plate_(L,T); self.size=(L[3,1]-L[0,1])/(T[3,1]-T[0,1]); R=[even(l,2*len(l)-1) for l in LINES]+[np.column_stack([even(FREE,34),np.interp(np.arange(34),(0,26,33),(1.6,1.4,.6))]),np.column_stack([even(CHEEK,16),np.zeros(16)])]; R=np.concatenate(R); self.relief=plate_(R[:,:2],R[:,2])
        if c.name in EDGE:      # the warp also hits the traced edge
            E=even(EDGE[c.name],240); m=self.to([MID])[0]; f=even(FREE,80)[2:-2:5]; q=self.to(f)-m; ang=lambda v: np.arctan2(-v[:,1],v[:,0]); o=np.argsort(ang(E-m)); a=ang(q); r=np.interp(a,ang(E-m)[o],np.linalg.norm(E-m,axis=1)[o],period=2*np.pi); k=np.r_[4:len(L)]; T,L=np.r_[T[k],f],np.r_[L[k],m+np.column_stack([np.cos(a),-np.sin(a)])*r[:,None]]; self.to=plate_(T,L); self.back=plate_(L,T)
        self.mid=self.to([MID])[0]; f=even(FREE,80); g=even(CHEEK,40); self.free=self.to(f); self.cheek=self.to(g); self.line=np.r_[self.free,self.cheek]
        # rows of the portrait instead of the side picture
        self.inv=lambda y: np.interp(y,*np.array(sorted((b,a) for a,b in c.side_y)).T)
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
    c=reg.c; f=e.ratio(d[:,2],curve(d[:,1],c.side_y))
    for sg in(-1,1):
        s=d[:,0]*sg; lim=np.median(s[(s>0)&(f>1.3)&(f<1.6)])*.6; ins=(f<wide+back*smooth(e.mid[0]-d[:,2],-10,45))&(s>lim); drop=ins[t].any(1); keep=t[~drop]; edge=np.unique(t[drop][~ins[t[drop]]]); loops=[l for l in boundary(t[drop]) if len(l)>8]; loop=max(loops,key=len); assert not ins[loop].any()
        # evenly round: from a jagged loop inwards
        p,q=d[loop],uv[loop]; assert np.linalg.norm(np.diff(np.r_[q,q[:1]],axis=0),axis=1).max()<160,'texture seam at the ear'
        cp,cq=p.mean(0),q.mean(0); F=[.78,.55,.3]; n=len(loop); i0=len(d); R=[cp+(p-cp)*k for k in F]; Q=[cq+(q-cq)*k for k in F]
        for k in range(len(F)):      # each ring rounder than the one before
            for _ in range(2*(k+1)): R[k]=(np.roll(R[k],1,0)+2*R[k]+np.roll(R[k],-1,0))/4; Q[k]=(np.roll(Q[k],1,0)+2*Q[k]+np.roll(Q[k],-1,0))/4
        N_=np.r_[np.concatenate(R),cp[None]]; dip=e.to([[545,664]])[0]; mm=1/abs(c.scale[0] if hasattr(c,'scale') else reg.c.scale[0]); N_[:,0]-=sg*15*mm*e.size*np.exp(-(((N_[:,2]-dip[0])/(30*e.size))**2+((curve(N_[:,1],c.side_y)-dip[1])/(36*e.size))**2)**1.5)
        d=np.r_[d,N_]; uv=np.r_[uv,np.concatenate(Q),cq[None]]; f=np.r_[f,np.zeros(len(F)*n+1)]; rows=[loop]+[i0+k*n+np.arange(n) for k in range(len(F))]; T=[]
        for a,b in zip(rows[:-1],rows[1:]): a1,b1=np.roll(a,-1),np.roll(b,-1); T+=[stack(a,a1,b),stack(a1,b1,b)]
        a=rows[-1]; T.append(stack(a,np.roll(a,-1),len(d)-1)); T=np.concatenate(T); g=np.cross(d[T[:,1]]-d[T[:,0]],d[T[:,2]]-d[T[:,0]])[:,0].sum(); o=np.cross(d[keep[:,1]]-d[keep[:,0]],d[keep[:,2]]-d[keep[:,0]]); m=d[keep][:,:,0].mean(1)*sg>lim; same=np.sign(o[m][:,0].sum()*sg)==np.sign(g*sg); t=np.r_[keep,T if same else T[:,::-1]]
        print(f'ear {sg:+d}: {int(drop.sum())} triangles of the old one replaced by {len(T)}')
    return d,t,uv

def fill(reg,d,t):
    """ear=dict(fill=(first row, full from, full to, last row)): below the ear the head has a pit where the old ear was; its rear edge is seen from diagonally behind as an upright bulge between two shadows. Every row is filled up to the line
    over it, so nothing gets wider than it is, from no direction"""
    c=reg.c; o=(getattr(c,'ear_',None) or {}).get('fill')
    if not o: return d
    d=d.copy(); used=np.isin(np.arange(len(d)),t); Z=np.arange(380.,641.,6.); Y=np.arange(o[0],o[3]+1,5.); most=0
    for sg in(-1,1):
        s=used&(d[:,0]*sg>120)&(d[:,1]>o[0]-20)&(d[:,1]<o[3]+20)&(d[:,2]>360)&(d[:,2]<660); q=d[s]; a=q[:,0]*sg; L=np.zeros((len(Y),len(Z)))
        for i,y in enumerate(Y):
            w=np.exp(-((q[None,:,1]-y)/7)**2/2-((q[None,:,2]-Z[:,None])/6)**2/2)+1e-9; W=w.sum(1); P=(w@a)/W; ok=W>.4; hull=[]
            if ok.sum()<8: continue
            zz,pp=Z[ok],P[ok]
            for p in zip(zz,pp):
                while len(hull)>1 and (hull[-1][1]-hull[-2][1])*(p[0]-hull[-1][0])<=(p[1]-hull[-1][1])*(hull[-1][0]-hull[-2][0]): hull.pop()
                hull.append(p)
            L[i]=np.interp(Z,*np.array(hull).T)-np.interp(Z,zz,pp)
        for _ in range(3): K=np.pad(L,1,mode='edge'); L=((np.roll(K,1,0)+2*K+np.roll(K,-1,0))/4)[1:-1,1:-1]
        i=np.nonzero(s)[0]; fy=((q[:,1]-Y[0])/5).clip(0,len(Y)-1.001); fz=((q[:,2]-Z[0])/6).clip(0,len(Z)-1.001); iy,iz=fy.astype(int),fz.astype(int); u,v=fy-iy,fz-iz; lift=(L[iy,iz]*(1-u)*(1-v)+L[iy+1,iz]*u*(1-v)+L[iy,iz+1]*(1-u)*v+L[iy+1,iz+1]*u*v)*smooth(q[:,1],*o[:2])*(1-smooth(q[:,1],*o[2:])); d[i,0]+=sg*lift; most=max(most,lift.max())
    print(f'below the ear: pit filled by up to {most:.0f} px'); return d

def wall(face,sg):
    """how far the head reaches sideways at (z,y): 3 px grid"""
    from project import fragments; from shell import Look
    d,t=face; Z=np.full((420,420),-1e4); uv=d[:,[2,1]]/3; s=d[:,0]*sg; f=uv[t]; q=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=(np.abs(q[0][:,0]*q[1][:,1]-q[0][:,1]*q[1][:,0])>1e-3)&(s[t].min(1)>30)
    for x,y,tri,u,w in fragments(uv,t[ok]): k=(x>=0)&(x<420)&(y>=0)&(y<420); a,b,c=tri[k].T; np.maximum.at(Z,(y[k],x[k]),s[a]*(1-u[k]-w[k])+s[b]*u[k]+s[c]*w[k])
    return Look(Z)

def surface(reg,e,face,sg,around,rings,back=3,sink=2.):
    """points (portrait), triangles, places in the side picture (negative row = back side), rim weight"""
    c=reg.c; W=wall(face,sg); nf=int(round(around*.72)); nc=around-nf; at_=lambda L,n: np.stack([np.interp(np.linspace(0,len(L)-1,n),np.arange(len(L)),L[:,k]) for k in(0,1)],1); P=np.r_[at_(e.free,nf),at_(e.cheek,nc+2)[1:-1]]; is_free=np.arange(around)<nf
    f=np.asarray(rings)[:,None,None]; G=e.mid+(P-e.mid)*f; G=np.concatenate([np.broadcast_to(e.mid,(1,around,2)),G]) if rings[0]>0 else G; rows=len(G); q=G.reshape(-1,2)
    near=lambda L: np.sqrt(((q[:,None]-L[None])**2).sum(-1)); da=near(np.r_[e.free[-9:],e.cheek]).min(1); db=near(e.free[:-14]).min(1); s=da/(da+db+1e-6); y=e.inv(q[:,1])
    X=lambda z,y_: W(np.asarray(z)/3,np.asarray(y_)/3)
    # base: from the cheek out to the rim
    w_=near(e.cheek)**2; w_=1/(w_+120)**1.5; w_/=w_.sum(1,keepdims=True); ch=X(e.cheek[:,0]+3,e.inv(e.cheek[:,1])); front=w_@ch; lo,hi=e.inv(e.free[:,1].min()),e.inv(e.free[:,1].max()); v=(y-lo)/(hi-lo); mm=abs(1/reg.c.scale[0])
    st=np.interp(v,(0,.12,.35,.6,.8,.93,1),(.62,.86,1.,.86,.55,.3,.22))*np.clip(c.landmarks['earOuter'][0]-np.median(front)-1.5*e.size*mm,8*mm,21*mm); x=front+st*s**.92+e.relief(e.back(q))[:,0]*e.size*mm*smooth(da,0,14)-sink*(1-smooth(da,0,10)); D=np.column_stack([x*sg,y,q[:,0]]); T=grid_ring(rows,around); uv=q.copy(); rim=np.zeros(len(q)); arc=np.r_[np.arange(around),0]
    # back: the edge turns round, then in to the head
    B=[]; U=[]; ed=D[(rows-1)*around+arc]; pic=P[arc]; root=e.mid+[18*e.size,-6*e.size]; th=3.6*mm*e.size
    for i,(a,b) in enumerate(((.975,1.),(.86,1.25),(.60,None))[:back] if back==3 else ((.95,1.1),(.62,None))):
        g=root+(pic-root)*a; yy=e.inv(g[:,1]); hx=X(g[:,0],yy); hx=np.where(hx<0,np.nanmedian(hx[hx>0]),hx); xx=np.maximum(ed[:,0]*sg-th*b,hx-4) if b else hx-10; xx=np.where(np.r_[is_free,True],xx,np.minimum(xx,hx-8)); B.append(np.column_stack([xx*sg,yy,g[:,0]])); U.append(np.column_stack([np.r_[np.linspace(0,1,nf),np.linspace(1,0,nc+2)[1:-1],0],np.full(len(arc),-(i+1.))]))
    n0=len(D); m=len(arc); seam=(getattr(c,'ear_',None) or {}).get('seam'); nb=len(B)
    if seam: B.append(ed); U.append(np.column_stack([U[0][:,0],np.full(m,-.95)]))      # seam=1: the edge once more with a place on the strip of the back side: without it the triangles of the edge run across whatever lies between picture and strip
    B=np.concatenate(B); U=np.concatenate(U); R=[n0+nb*m+np.arange(m) if seam else (rows-1)*around+arc]+[n0+i*m+np.arange(m) for i in range(nb)]; TB=[]
    for a,b in zip(R[:-1],R[1:]): TB+=[stack(a[:-1],b[:-1],a[1:]),stack(a[1:],b[:-1],b[1:])]      # wound outwards like the front (Blender hides it when they are not, the game does not)
    return np.r_[D,B],np.r_[T,np.concatenate(TB)],np.r_[uv,U],n0

FINE=54      # points around the ear
WALL=((.6,0.),(.608,.12),(.612,.3),(.606,.5),(.588,.7),(.55,.88),(.49,1.))      # with bow: ring, share of the way from the ear to the head
RINGS=(1.,.985,.95,.9,.84,.77,.69,.6,.5,.38)      # back side: from the edge towards the root of the ear

def outline(reg,e):
    """how far the ear reaches to the side in the front picture (px from the middle of the face), by row; both sides"""
    c=reg.c; pr=(c.ear_ or {}).get('profile'); m=reg.head['front'].mask; lo,hi=e.inv(e.free[:,1].min()),e.inv(e.free[:,1].max()); a,b=(c.ear_ or {}).get('front',(lo,hi)); Y=np.arange(int(a)+3,int(b)-1); ax=c.skull_axis; H=np.array([((np.nonzero(m[y])[0].max()-ax)+(ax-np.nonzero(m[y])[0].min()))/2 for y in Y]); H=np.convolve(np.pad(H,3,mode='edge'),np.ones(7)/7,'valid'); Y,H=np.array(pr,float).T if pr else (Y,H); return lambda y: np.interp(a+(y-lo)/(hi-lo)*(b-a),Y,H)      # profile=((row, px from the middle)...): by hand, where hair sticks out further than the ear

def shell_(reg,e,face,sg,around,rings):
    """ear=dict(shell=(row of the top, row of the lobe in head_back), front=(the same in head_front)): like surface(), but its outline from the front is the one of head_front, and the back is a shell of its own: rounded rim, groove, the bulge of the
    hollow, all of it the relief of the front one cartilage deeper. Returns points, triangles, places (row of the side picture, or -1-share of the way from the edge to the root), first point of the back, grid of the back"""
    c=reg.c; W=wall(face,sg); X=lambda z,y_: W(np.asarray(z)/3,np.asarray(y_)/3); nf=int(round(around*.72)); nc=around-nf; at_=lambda L,n: np.stack([np.interp(np.linspace(0,len(L)-1,n),np.arange(len(L)),L[:,k]) for k in(0,1)],1); P=np.r_[at_(e.free,nf),at_(e.cheek,nc+2)[1:-1]]; mm=abs(1/c.scale[0])
    f=np.asarray(rings)[:,None,None]; G=e.mid+(P-e.mid)*f; G=np.concatenate([np.broadcast_to(e.mid,(1,around,2)),G]) if rings[0]>0 else G; rows=len(G); q0=G.reshape(-1,2); ch=X(e.cheek[:,0]+3,e.inv(e.cheek[:,1])); lo,hi=e.inv(e.free[:,1].min()),e.inv(e.free[:,1].max()); corr=np.zeros(nf); F=P[:nf]
    def base(q):
        near=lambda L: np.sqrt(((q[:,None]-L[None])**2).sum(-1)); da=near(np.r_[e.free[-9:],e.cheek]).min(1); db=near(e.free[:-14]).min(1); s=da/(da+db+1e-6); y=e.inv(q[:,1]); w=1/(near(e.cheek)**2+120)**1.5; w/=w.sum(1,keepdims=True); front=w@ch; v=(y-lo)/(hi-lo)
        st=np.interp(v,(0,.12,.35,.6,.8,.93,1),(.62,.86,1.,.86,.55,.3,.22))*np.clip(c.landmarks['earOuter'][0]-np.median(front0)-1.5*e.size*mm,8*mm,21*mm); k=1/(near(F)**2+9)**2; k/=k.sum(1,keepdims=True); bend=float(c.ear_.get('bend',0.)); g_=s**.92; up=np.interp(s,(0,.08,.16,.24,.32,.4,.5,.6,.7,.8,.9,1.),(0,.03,.1,.24,.42,.58,.74,.83,.885,.925,.965,1.)); g_=g_+(up-g_)*bend; wc=smooth(e.ratio(q[:,0],q[:,1]),.3,.97); wc=wc+(g_-wc)*bend
        # bend=0..1: the ear rises from the cheek like a bowl and its rear half lies nearly parallel to the head. With an even slope (0) the picture from diagonally behind looks exactly along it: only a thin strip is left
        return front+st*g_+(k@corr)*wc*smooth(near(e.cheek).min(1),0,26*e.size),da,y
    w=1/(((q0[:,None]-e.cheek[None])**2).sum(-1)+120)**1.5; front0=(w/w.sum(1,keepdims=True))@ch; hw=outline(reg,e); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(F,axis=0),axis=1))]; ends=smooth(l,0,42*e.size)*smooth(l[-1]-l,-2,6*e.size); yf=e.inv(F[:,1]); jb=int(yf.argmax()); jb=int(np.searchsorted(l,l[jb]-(c.ear_.get('turn',30))*e.size)); u_=((l-l[jb])/(l[-1]-l[jb])).clip(0,1); goal=hw(yf)      # from just above its lowest point the lobe goes round to the cheek
    for it in range(5):
        b,da,y=base(q0); x=b+e.relief(e.back(q0))[:,0]*e.size*mm*smooth(da,0,14)-2.*(1-smooth(da,0,10))
        if it==4: break
        own=x.reshape(rows,around)[-6:,:nf].max(0)
        if it==0: stay=x.reshape(rows,around)[-1,:nf]+3; goal=np.where(u_>0,goal[jb]+(stay[-1]+4-goal[jb])*(1-(1-u_)**1.5),goal); goal=np.where(u_>.55,np.maximum(goal,stay),goal); hx_=X(F[:,0],yf); goal=np.where((u_>0)&np.isfinite(hx_)&(hx_>0),np.maximum(goal,hx_+10),goal)      # its end stays on the cheek, not under it
        d=(goal-own)*ends; d=np.convolve(np.pad(d,1,mode='edge'),(.25,.5,.25),'valid')*ends**.25; corr=corr+d
    D=np.column_stack([x*sg,y,q0[:,0]]); T=grid_ring(rows,around); K=np.r_[around-1,np.arange(nf),nf]; ed=D[(rows-1)*around+K]; pic=P[K]; root=e.mid+[18*e.size,-6*e.size]; RB=RINGS[:RINGS.index(.6)]+tuple(q[0] for q in WALL) if c.ear_.get('bow') else RINGS; on=np.r_[False,np.ones(nf,bool),False]; B=[ed]; gap=[np.full(len(K),99.)]
    bow=float(c.ear_.get('bow',0.)); thick=float(c.ear_.get('thick',1.)); xt=None      # bow=1: the wall behind the hollow goes round to the head instead of straight; thick = times the thickness of the rim
    for i,a in enumerate(RB[1:]):
        g=root+(pic-root)*a; b,da,yy=base(g); hx=X(g[:,0],yy); hx=np.where(hx<0,np.nanmedian(hx[hx>0]),hx); r=e.relief(e.back(g))[:,0]; rimth=np.interp(a,(.84,.9,.95,.985),np.array((-3.,-2.5,-1.5,.2))*thick-(thick-1)*np.array((0,0,0,1.))); cart=3.*(1+(thick-1)*float(smooth(np.array([a]),.6,.8)[0])); k=smooth(np.array([.86-a]),0,.1)[0]; dx=rimth*(1-k)+(np.clip(r,-7.5,1.)-cart)*k; xx=b+dx*e.size*mm*np.clip(da/14,.35,1); xx=np.where(on,xx,np.minimum(ed[:,0]*sg,hx-8)); 
        if bow and i+1>=len(RB)-len(WALL):      # the wall: from the last ring of the back in a quarter circle to the head
            j_=i+1-(len(RB)-len(WALL)); xt=np.maximum(xx,hx-7) if j_==0 else xt; w_=WALL[j_][1]; xx=np.where(on,xt*(1-w_)+(hx-7)*w_,xx)
        xx=np.minimum(xx,hx-7) if i==len(RB)-2 else xx; B.append(np.column_stack([xx*sg,yy,g[:,0]])); gap.append(xx-hx)
    B=np.stack(B); h,m,_=B.shape; v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B[:,1:-1],axis=0),axis=-1).mean(1))]; v/=v[-1]; u=np.linspace(0,1,m); n0=len(D); U=np.column_stack([np.tile(u,h),-1-np.repeat(v,m)]); TB=[]
    for i in range(h-1): a_=n0+i*m+np.arange(m); b_=a_+m; TB+=[stack(a_[:-1],b_[:-1],a_[1:]),stack(a_[1:],b_[:-1],b_[1:])]      # wound outwards like the front
    return np.r_[D,B.reshape(-1,3)],np.r_[T,np.concatenate(TB)],np.r_[q0,U],n0,(B,v,np.stack(gap))

def back_picture(reg,e,D,T,n0,B,v,gap,rim,root_,wide,high):
    """the strip for the back side of the ear, read from head_back where that picture sees it; rim = colour of the front side along the edge"""
    from skin import classes,matte,shrink,fblur,read; from project import inpaint,fragments
    c=reg.c; P=reg.head['back']; cl=classes(c.name,'back'); hair_=np.asarray(Image.fromarray(((matte(c.name,'back')>.2)*255).astype('uint8')).filter(ImageFilter.MaxFilter(13)))>0; ok=shrink(((cl!=1)&P.mask).astype(np.float32),5)*~hair_; h,m,_=B.shape; r0,r1=c.ear_['shell']
    s=np.linspace(0,m-1,wide); i=np.minimum(s.astype(int),m-2); f=(s-i)[None,:,None]; t=np.linspace(0,1,high); j=np.clip(np.searchsorted(v,t,side='right')-1,0,h-2); g=((t-v[j])/(v[j+1]-v[j]))[:,None,None]; L=B[:,i]*(1-f)+B[:,i+1]*f; Q=L[j]*(1-g)+L[j+1]*g; x,y,z=np.abs(Q[...,0]),Q[...,1],Q[...,2]
    # what the back picture sees: nothing of the ear or in front of it nearer to the camera
    uv=np.column_stack([np.abs(D[:,0]),D[:,1]])/2; e1,e2=uv[T[:,1]]-uv[T[:,0]],uv[T[:,2]]-uv[T[:,0]]; Tt=T[np.abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])>1e-3]; Z=np.full((640,320),1e4)
    for a,b,tri,s_,w_ in fragments(uv,Tt): k=(a>=0)&(a<320)&(b>=0)&(b<640); p,q,r=tri[k].T; np.minimum.at(Z,(b[k],a[k]),D[p,2]*(1-s_[k]-w_[k])+D[q,2]*s_[k]+D[r,2]*w_[k])
    see=z<Z[np.rint(y/2-.5).astype(int).clip(0,639),np.rint(x/2-.5).astype(int).clip(0,319)]+7
    row=lambda y_: r0+(y_-D[:,1].min())/(D[:,1].max()-D[:,1].min())*(r1-r0); Y=np.arange(D[:,1].min(),D[:,1].max()+1,3.); own=np.array([np.abs(D[np.abs(D[:,1]-k)<7,0]).max() for k in Y]); x0=int(c.back_axis); end=np.array([np.nonzero(P.mask[k,x0:])[0].max() for k in np.rint(row(Y)).astype(int)]); end=np.convolve(np.pad(end,3,mode='edge'),np.ones(7)/7,'valid')
    uu=x0+np.interp(y,Y,end)-5-(np.interp(y,Y,own)-x); vv=np.clip(row(y),r0+5,r1-5); C=read(P.data,uu.ravel(),vv.ravel()).reshape(high,wide,3); w=(read(ok,uu.ravel(),vv.ravel()).reshape(high,wide)>.8)&see; print(f'back of the ear: {w.mean():.0%} of it seen in the back picture, outline of the picture minus model {np.percentile(end-own,[10,50,90]).round()} px')
    w[-high//4:]=False; low=fblur(inpaint(C,w.astype(np.float32)),6); dt_=(rim.mean(0)-low[2:14].mean((0,1)))*.25; b_=C[w&(t[:,None]>.25)]; b_=np.median(b_[b_.mean(1)>=np.percentile(b_.mean(1),50)],0) if len(b_)>50 else root_-dt_; print('root of the ear: bulge',(b_+dt_).round(),'head',root_.round()); C[-high//3:]=root_*((b_+dt_).mean()/root_.mean())*1.04-dt_;      # as light as the bulge, in the hue of the neck
    w[-high//3:]=True; w_=shrink(w.astype(np.float32),7); C=inpaint(C,(w_>.5).astype(np.float32)); L_=fblur(C,7); C=L_+(C-L_)*fblur(shrink(w_,7),3)[...,None]; d=rim[None]-C[2:14].mean(0)[None]; d=np.stack([np.convolve(np.pad(d[0,:,k],20,mode='edge'),np.ones(41)/41,'valid') for k in range(3)],1)[None]; C=C+d*(1-.75*smooth(t,.02,.45))[:,None,None]; L=gap[:,i]*(1-f[...,0])+gap[:,i+1]*f[...,0]; G=L[j]*(1-g[...,0])+L[j+1]*g[...,0]; C=C*(1-.08*(1-smooth(G,-4,26))*smooth(t,.3,.5)[:,None])[...,None]
    if c.ear_.get('bow'):      # the wall behind the hollow as in head_rear: colour of the rim, a little darker, dark in the crease at the head
        a_=v[h-len(WALL)]; q=(t-a_)/(1-a_); k=smooth(q,-.12,.12)[:,None,None]; f_=np.interp(q,(0,.15,.4,.6,.8,.92,1.),(.84,.94,1.01,1.,.93,.80,.68))[:,None,None]*np.array(c.ear_.get('wall',(1.,.985,.95))); wall_=np.broadcast_to(rim[None],C.shape); wall_=wall_*.4+rim.mean(0)*.6; low=fblur(C.astype(np.float32),7); new_=wall_*f_+(C-low); W_=c.ear_.get('wall_rear')
        if W_ and 'rear' in reg.head:      # wall_rear=[(row,left,right),...] in head_rear.png: the piece of the ear seen there between the rim and the head; it lies on the wall with its own light and the shadow in the crease
            R_=reg.head['rear'].data; r_,l_,b_=np.array(W_,float).T; row_=np.interp(row(y),(r0,r1),c.ear_.get('rear_rows',(r0,r1))); a0_,a1_=np.interp(row_,r_,b_),np.interp(row_,r_,l_); q_=q[:,None].clip(0,1); u_=a0_+(a1_-a0_)*(q_/.8).clip(0,1.12); new_=read(R_,u_.ravel(),row_.clip(r_[0],r_[-1]).ravel()).reshape(high,wide,3); rr_=np.arange(int(r_[1]),int(r_[-2])); rim_=np.mean([R_[k_,int(np.interp(k_,r_,b_))+8:int(np.interp(k_,r_,b_))+20].mean(0) for k_ in rr_],0); print('wall of the ear from head_rear, rim there',rim_.round(),'here',rim.mean(0).round()); new_=new_*(rim.mean(0)/rim_)*(1-.25*smooth(q_,.82,1.))[...,None]
            new_=new_*np.array(c.ear_.get('wall_tone',(1.,1.,1.))); u0,u1=r_[1]-8,r_[-2]; o_=c.ear_.get('wall_ends',0)*np.maximum(1-smooth(row_,u0,u0+36),smooth(row_,u1-32,u1)); new_=mix(new_,(rim.mean(0)+root_)/2+(new_-fblur(new_.astype(np.float32),7)),o_)      # wall_tone: gain of the wall (ear : neck as in head_rear); wall_ends: share of the skin around it at the upper and lower end, where its edge is seen from behind
        C=C*(1-k)+new_*k
    e_=np.minimum(np.linspace(0,1,wide),np.linspace(1,0,wide)); e_=(1-smooth(e_,.045,.1))[None,:,None]; return C*(1-e_)+rim[None]*.97*e_      # at both ends the back shows beside the cheek: colour of the rim

def grid_ring(rows,n):
    """rows of closed rings, the first one is a point"""
    i=np.arange(n); j=(i+1)%n; T=[stack(i*0,i+n,j+n)]
    for r in range(1,rows-1): a,b=i+r*n,j+r*n; T+=[stack(a,a+n,b),stack(b,a+n,b+n)]
    return np.concatenate(T)

def behind(reg,e,face,tone,wide,high=44):
    """the back side of the ear as the back picture shows it (ear=dict(...,back=1) or back=[(row, first column of the ear)...]), in the tone of the rim"""
    from skin import classes,matte,shrink,fblur,read; from project import inpaint
    c=reg.c; P=reg.head['back']; cl=classes(c.name,'back'); ok=shrink(((cl!=1)&(cl!=4)&(cl!=0)&P.mask&(matte(c.name,'back')<.3)).astype(np.float32),7); lim_=c.ear_['back']; ok=ok*(np.arange(P.w)[None]>np.interp(np.arange(P.h),*zip(*lim_))[:,None]) if isinstance(lim_,(list,tuple)) else ok; D,_,u,n0=surface(reg,e,face,-1,46,(.2,.38,.52,.62,.7,.77,.83,.88,.925,.965,1.),3); m=47; nf=int(round(46*.72)); G=D[n0:n0+3*m].reshape(3,m,3)[:,:nf]
    s=np.linspace(0,nf-1,wide-8)[np.clip(np.arange(wide)-4,0,wide-9)]; i=np.minimum(s.astype(int),nf-2); f=(s-i)[None,:,None]; q=np.clip((np.arange(high)-4)/18.,0,2); k=np.minimum(q.astype(int),1); g=(q-k)[:,None,None]; L=G[:,i]*(1-f)+G[:,i+1]*f; X=L[k]*(1-g)+L[k+1]*g
    Y=np.arange(D[:,1].min(),D[:,1].max()+1,4.); own_=np.array([np.abs(D[np.abs(D[:,1]-y_)<9,0]).max() for y_ in Y]); r=np.rint(curve(Y,c.rear_y)).astype(int).clip(0,P.h-1); x0=int(c.back_axis); end=np.array([np.nonzero(P.mask[j,x0:])[0].max() for j in r]); lim=own_.max()*1.25; end=np.where(end>lim,own_,end)
    a=np.interp(X[...,1],Y,end)-6-(np.interp(X[...,1],Y,own_)-np.abs(X[...,0])); uu,vv=(x0+a).ravel(),curve(X[...,1],c.rear_y).ravel(); w=read(ok,uu,vv).reshape(high,wide); w=(w>.9).astype(np.float32); C=read(P.data,uu,vv).reshape(high,wide,3); print(f'back of the ear from the back picture: {w.mean():.0%} seen')
    if w.mean()<.2: return inpaint(np.broadcast_to(tone,C.shape).astype(np.float32),w*0+1)
    C=inpaint(C,w); C=C*(tone/np.median(C[w>0],0))**.8*.97; return tone*.97+(C-tone*.97)*.6

def build(model,reg,box):
    e=get(reg.c)
    if e is None: return
    from project import inpaint; from skin import read,fblur
    c=reg.c; P=reg.head['left'].data; l,t_,r,b=box; lo=e.line.min(0)-5; hi=e.line.max(0)+5; st=STONES.get(c.name,[])
    if st: hi=np.maximum(hi,[max(s[0]+s[2] for s in st)+3,max(s[1]+s[2] for s in st)+3])
    H=b-t_-60; k=min((r-l)/(hi[0]-lo[0]),H/(hi[1]-lo[1])); at=lambda q: (np.asarray(q)-lo)*k+[l,t_]; W_,H_=int(np.ceil((hi[0]-lo[0])*k)),int(np.ceil((hi[1]-lo[1])*k))
    yy,xx=np.mgrid[0:H_,0:W_]; z,y=(xx+.5)/k+lo[0],(yy+.5)/k+lo[1]; pic=read(P,z.ravel()-.5,y.ravel()-.5).reshape(H_,W_,3); f=e.ratio(z,y); ins=f<(.965 if c.name in EDGE else .985)
    for sx,sy,sr in st: ins|=np.hypot(z-sx,y-sy)<sr
    pic=np.where(ins[...,None],pic,inpaint(pic,ins.astype(np.float32)))
    if (getattr(c,'ear_',None) or {}).get('lift'): g_=pic.mean(-1); lo_=np.maximum(fblur(pic,14).mean(-1),.8*np.median(g_[ins])); pic=pic*(1+(np.maximum(lo_/np.maximum(g_,1),1)-1)*c.ear_['lift'])[...,None]      # lift = share of the hollows' darkness taken away: seen from the front they lie in the light
    # tone: at the cheek the ear has the colour the head was painted in
    px=model.atlas.pixels[...,:3].astype(np.float32); d,tr=model.face; q=e.cheek[2:-2]; a=[]
    for sg in(-1,1):
        s=d[:,0]*sg>0; dist=((d[None,:,2]-q[:,None,0]-7)**2+(curve(d[:,1],c.side_y)[None]-q[:,None,1])**2)+1e9*~s[None]*1.; dist[:,~np.isin(np.arange(len(d)),tr)]=1e9; i=dist.argmin(1); low=read(fblur(px,5),model.face_uv[i,0],model.face_uv[i,1]); own=read(fblur(P,4),d[i,2],curve(d[i,1],c.side_y)); a.append(low-own)
    diff=np.mean(a,0); print('ear: colour of the head minus picture along the cheek',np.round(diff.mean(0),1)); diff=np.stack([np.convolve(np.pad(diff[:,j],4,mode='edge'),np.ones(9)/9,'valid') for j in range(3)],1); w=((np.stack([z,y],-1)[:,:,None]-q[None,None])**2).sum(-1); ww=1/(w+30)**1.5; add=(ww[...,None]*diff).sum(2)/ww.sum(2)[...,None]; fade=.35+.65*np.exp(-(np.sqrt(w.min(2))/45)**2); pic=pic+add*fade[...,None]
    A=model.atlas; A.pixels[t_:t_+H_,l:l+W_,:3]=pic.clip(0,255).astype('uint8'); A.mask[t_:t_+H_,l:l+W_]=True
    # back side: colour of the rim, darker towards the head
    n=64; rim=e.free[np.linspace(0,len(e.free)-1,n).astype(int)]; g=e.mid+(rim-e.mid)*.93; col=read(fblur(pic,4),*((at(g)-[l,t_]).T)); col=np.stack([np.convolve(np.pad(col[:,j],3,mode='edge'),np.ones(7)/7,'valid') for j in range(3)],1); y0=b-44; w2=r-l; X=np.linspace(0,n-1,w2); strip=np.stack([np.interp(X,np.arange(n),col[:,j]) for j in range(3)],1)[None]*np.interp(np.linspace(0,1,44),*getattr(c,'ear_back',((0,.3,1),(1.,.88,.6))))[:,None,None]; A.pixels[y0:b,l:r,:3]=strip.clip(0,255).astype('uint8'); A.mask[y0:b,l:r]=True
    for bx in((slice(t_+H_,y0),slice(l,r)),(slice(t_,y0),slice(l+W_,r))) if (c.shell.get('grown') or {}).get('under_ear') else(): A.pixels[bx][...,:3]=strip[0][bx[1].start-l:].clip(0,255).astype('uint8'); A.mask[bx]=True      # the edge of the ear runs across the space between picture and strip
    if (getattr(c,'ear_',None) or {}).get('back'): A.pixels[y0:b,l:r,:3]=behind(reg,e,model.face,col.mean(0),w2)
    def place(u): v=at(u); bk=u[:,1]<0; v[bk]=np.column_stack([l+4+u[bk,0]*(w2-8),y0+3+(-u[bk,1]-1)/2.*36+1]); return v
    shell=(getattr(c,'ear_',None) or {}).get('shell')
    if shell:      # strip of its own on free skin for the back side
        L0,T0,R0,B0=c.ear_.get('strip',(2250,1312,2710,1452)); D_,T_,_,m0,(Bk,vk,gk)=shell_(reg,e,model.face,-1,FINE,(.2,.38,.52,.62,.7,.77,.83,.88,.925,.965,1.)); assert not A.mask[T0:B0,L0:R0].any(),'the strip for the back of the ear is taken'
        k_=(np.abs(d[:,0])>200)&(d[:,2]>440)&(d[:,2]<485)&(d[:,1]>c.landmarks['lobe'][1]-90)&(d[:,1]<c.landmarks['lobe'][1]+15)&np.isin(np.arange(len(d)),tr); root_=read(fblur(px,5),model.face_uv[k_,0],model.face_uv[k_,1]); root_=np.median(root_[root_.mean(1)>=np.percentile(root_.mean(1),60)],0); print('skin behind the ear',root_.round())      # the root of the ear has the colour of the skin beside it
        i_=np.linspace(0,n-1,R0-L0-8).clip(2,n*.86); rc=np.stack([np.interp(i_,np.arange(n),col[:,j]) for j in range(3)],1); S_=back_picture(reg,e,D_,T_,m0,Bk,vk,gk,rc,root_,R0-L0-8,B0-T0-8); A.pixels[T0:B0,L0:R0,:3]=np.pad(S_,((4,4),(4,4),(0,0)),mode='edge').clip(0,255).astype('uint8'); A.mask[T0:B0,L0:R0]=True
        def place(u): v=at(u); bk=u[:,1]<0; v[bk]=np.column_stack([L0+4.5+u[bk,0]*(R0-L0-10),T0+4.5+np.clip(-u[bk,1]-1,0,1)*(B0-T0-10)]); return v
    model.low=[]
    for around,rings,back,to in((46,(.2,.38,.52,.62,.7,.77,.83,.88,.925,.965,1.),3,model),(20,(.36,.64,.82,.93,1.),2,None)):
        for sg in(-1,1):
            if shell and back==3: around=FINE; D,T,u,n0,_=shell_(reg,e,model.face,sg,around,rings)
            else: D,T,u,n0=surface(reg,e,model.face,sg,around,rings,back); u=np.where((u[:,1:]<0)&bool(shell),np.column_stack([u[:,0],-1-(-u[:,1]-1)*.4]),u)
            p=reg.world(D); N=normals(p,T); mid=reg.world(np.array([[0,e.inv(e.mid[1]),e.mid[0]]]))[0]
            if (N[:n0]*[sg,0,0]).sum()*np.sign(reg.c.scale[0])<0: T=T[:,::-1]; N=-N
            soft=unit(N*[1,1,1]+np.array([sg*(getattr(c,'ear_',None) or {}).get('light',(.9,0,-.15))[0],*(getattr(c,'ear_',None) or {}).get('light',(.9,0,-.15))[1:]])*(np.arange(len(N))<n0)[:,None]); v=place(u)
            if shell and back==3: K=np.r_[around-1,np.arange(int(round(around*.72))),int(round(around*.72))]; soft[n0:n0+len(K)]=soft[len(rings)*around+K]
            elif (getattr(c,'ear_',None) or {}).get('seam'): soft[-around-1:]=soft[len(rings)*around+np.r_[np.arange(around),0]]
            for sx,sy,sr in st:
                m=10 if back==3 else 6; a=np.linspace(0,2*np.pi,m+1)[:-1]; g=np.r_[[[sx,sy]],np.column_stack([sx+sr*np.cos(a),sy+sr*np.sin(a)])]; base=np.abs(D[np.argmin(((u-[sx,sy-14])**2).sum(1)),0]); x=base+np.r_[12,np.full(m,4.)]; q_=np.column_stack([x*sg,e.inv(g[:,1]),g[:,0]]); i=1+np.arange(m); tt=stack(0*i,i,np.roll(i,-1)); pp=reg.world(q_); nn=np.tile([sg*1.,0,0],(m+1,1)); fl=np.cross(pp[tt[:,1]]-pp[tt[:,0]],pp[tt[:,2]]-pp[tt[:,0]])[:,0].sum()*sg<0; tt=tt[:,::-1] if fl else tt; T=np.r_[T,tt+len(p)]; p=np.r_[p,pp]; soft=np.r_[soft,nn]; v=np.r_[v,at(g)]
            if to is not None: to.add('Ear',p,T,v,6,soft)
            else: model.low.append(('Ear',dict(pos=p/1000,tris=T,uv=v/4096,normal=soft,W=rigid(len(p),6))))
