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
STONES=dict(sofia=[(564.2,704.5,14.5),(548.5,730.5,15.3),(579.7,729,15.3),(517.8,667.5,9.5)])      # below the lobe: (column, row, radius)
REF=[tuple(q) for q in POINTS['playerman']]      # the relief of all ears was made on his: it stays where it was made
import level; level.tables(POINTS,STONES)      # rows of the straightened side picture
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
        self.mid=self.to([MID])[0]; f=even(FREE,80); g=even(CHEEK,40); self.free=self.to(f); self.cheek=self.to(g); self.line=np.r_[self.free,self.cheek]
        # rows of the portrait instead of the side picture
        self.inv=lambda y: np.interp(y,*np.array(sorted((b,a) for a,b in c.side_y)).T)
        q=self.line-self.mid; a=np.arctan2(-q[:,1],q[:,0]); r=np.linalg.norm(q,axis=1); o=np.argsort(a); self.a,self.r=a[o],r[o]
    def ratio(self,z,y):
        """distance from the middle in the side picture (row y of the picture): 1 = the outline"""
        q=np.stack([z-self.mid[0],y-self.mid[1]],-1); return np.linalg.norm(q,axis=-1)/np.interp(np.arctan2(-q[...,1],q[...,0]),self.a,self.r,period=2*np.pi)

def shell_hair(c): return bool(getattr(c,'shell',{}).get('wide'))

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

def front(reg,d,t,at=622.,slope=.15):
    """ear=dict(same=1): the cheek runs evenly up to the front edge of the ear. After cut() the rest of the old ear stood up there (15 px) and behind it the closed hole made a pit, in which the ear began: from diagonally in front the head hid the edge of the ear"""
    e=get(reg.c); c=reg.c; o=(getattr(c,'ear_',None) or {})
    if e is None or not o.get('same'): return d
    cz=e.cheek[np.argsort(e.cheek[:,1])]; yk=e.inv(cz[:,1]); d=d.copy(); used=np.isin(np.arange(len(d)),t); y0,y1=yk.min()+38*e.size,yk.max()-4*e.size; at=o.get('front_at',at)
    for sg in(-1,1):
        s=(d[:,0]*sg>150)&used&(d[:,1]>yk.min()-60)&(d[:,1]<yk.max()+90); i=np.nonzero(s)[0]; q=d[i]; Y=np.arange(yk.min()-40,yk.max()+70,6.); w=np.exp(-((q[None,:,1]-Y[:,None])/14)**2/2-((q[None,:,2]-at)/7)**2/2)+1e-12; xc=(w@np.abs(q[:,0]))/w.sum(1); xc=np.convolve(np.pad(xc,2,mode='edge'),np.ones(5)/5,'valid'); z0=np.interp(q[:,1],yk,cz[:,0]); T=np.interp(q[:,1],Y,xc)+slope*np.maximum(at-q[:,2],0)
        k=smooth(q[:,2],z0-24*e.size,z0-7*e.size)*(1-smooth(q[:,2],at-24,at))*smooth(q[:,1],y0-22,y0)*(1-smooth(q[:,1],y1,y1+34)); mv=(T-np.abs(q[:,0]))*k; d[i,0]+=sg*mv
    print('cheek in front of the ear: moved by',(mv.min().round(1),mv.max().round(1)),'px'); return d

def off_hair(reg,d):
    """1 on skin, 0 on the grown hair and right beside it"""
    if not hasattr(reg,'mane'): return np.ones(len(d))
    w=np.asarray(reg.mane[2]); h=np.nonzero(w>0)[0]; i=np.nonzero(w<=0)[0]; k=np.zeros(len(d)); H=d[h]
    for a in range(0,len(i),2000): j=i[a:a+2000]; k[j]=smooth(np.sqrt(((d[j][:,None]-H[None])**2).sum(-1).min(1)),0,16)
    return k

def wall(face,sg):
    """how far the head reaches sideways at (z,y): 3 px grid"""
    from project import fragments; from shell import Look
    d,t=face; Z=np.full((420,420),-1e4); uv=d[:,[2,1]]/3; s=d[:,0]*sg; f=uv[t]; q=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=(np.abs(q[0][:,0]*q[1][:,1]-q[0][:,1]*q[1][:,0])>1e-3)&(s[t].min(1)>30)
    for x,y,tri,u,w in fragments(uv,t[ok]): k=(x>=0)&(x<420)&(y>=0)&(y<420); a,b,c=tri[k].T; np.maximum.at(Z,(y[k],x[k]),s[a]*(1-u[k]-w[k])+s[b]*u[k]+s[c]*w[k])
    return Look(Z)

def temple(reg,d,t,z0,z1,y0,y1):
    """no hollow between forehead and hair: seen from the front it hides the fine hair at the temple. Per row the outline from above is stretched like a string between the depths z0 and z1 (portrait points)"""
    d=d.copy(); zz=np.arange(z0,z1+1,3.); yy=np.arange(y0-60,y1+61,3.)
    for sg in(-1,1):
        W=wall((d,t),sg); S=W(np.broadcast_to(zz/3,(len(yy),len(zz))).ravel(),np.repeat(yy/3,len(zz))).reshape(len(yy),len(zz)); H=S.copy()
        for r,s in enumerate(S):
            h=[]
            for i in np.nonzero(s>0)[0]:
                while len(h)>1 and (s[h[-1]]-s[h[-2]])*(i-h[-2])<=(s[i]-s[h[-2]])*(h[-1]-h[-2]): h.pop()
                h.append(i)
            if len(h)>1: H[r]=np.where(s>0,np.interp(np.arange(len(s)),h,s[h]),s)
        D=np.where(S>0,H-S,0); K=np.exp(-.5*(np.arange(-8,9)/3.)**2); K/=K.sum(); D=np.apply_along_axis(lambda v: np.convolve(np.pad(v,8,mode='edge'),K,'valid'),0,D); D=np.apply_along_axis(lambda v: np.convolve(np.pad(v,3),np.array([1,2,3,4,3,2,1])/16.,'valid'),1,D)
        k=(d[:,0]*sg>100)&(d[:,2]>z0)&(d[:,2]<z1)&(d[:,1]>y0-50)&(d[:,1]<y1+50); k&=d[:,0]*sg>W(d[:,2]/3,d[:,1]/3)-25; q=((d[k,2]-z0)/3).clip(0,len(zz)-1.001),((d[k,1]-yy[0])/3).clip(0,len(yy)-1.001); i,j=q[0].astype(int),q[1].astype(int); a,b=q[0]-i,q[1]-j
        v=(D[j,i]*(1-a)+D[j,i+1]*a)*(1-b)+(D[j+1,i]*(1-a)+D[j+1,i+1]*a)*b; v*=smooth(d[k,1],y0-50,y0)*(1-smooth(d[k,1],y1,y1+50)); d[k,0]+=sg*v; print(f'temple {sg:+d}: hollow filled by up to {v.max()*abs(reg.c.scale[0]) if hasattr(reg.c,"scale") else v.max():.1f} mm')
    return d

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
        g=root+(pic-root)*a; yy=e.inv(g[:,1]); hx=X(g[:,0],yy); hx=np.where(hx<0,np.nanmedian(hx[hx>0]),hx); xx=np.maximum(ed[:,0]*sg-th*b,hx-4) if b else hx-10; xx=np.where(np.r_[is_free,True],xx,np.minimum(xx,hx-8)); B.append(np.column_stack([xx*sg,yy,g[:,0]])); U.append(np.column_stack([np.r_[np.linspace(0,1,nf),np.linspace(1,0,nc+2)[1:-1] if not shell_hair(c) else np.ones(nc),0],np.full(len(arc),-(i+1.))]))
    n0=len(D); m=len(arc); B=np.concatenate(B); U=np.concatenate(U); R=[(rows-1)*around+arc]+[n0+i*m+np.arange(m) for i in range(len(B)//m)]; TB=[]
    for a,b in zip(R[:-1],R[1:]): TB+=[stack(a[:-1],b[:-1],a[1:]),stack(a[1:],b[:-1],b[1:])]      # wound to the outside: the game does not turn a triangle round by itself
    return np.r_[D,B],np.r_[T,np.concatenate(TB)],np.r_[uv,U],n0

FINE=54      # points around the ear
RINGS=(1.,.985,.95,.9,.84,.77,.69,.6,.5,.38)      # back side: from the edge towards the root of the ear

def outline(reg,e):
    """how far the ear reaches to the side in the front picture (px from the middle of the face), by row; both sides"""
    c=reg.c; m=reg.head['front'].mask; lo,hi=e.inv(e.free[:,1].min()),e.inv(e.free[:,1].max()); a,b=(c.ear_ or {}).get('front',(lo,hi)); Y=np.arange(int(a)+3,int(b)-1); ax=c.skull_axis; H=np.array([((np.nonzero(m[y])[0].max()-ax)+(ax-np.nonzero(m[y])[0].min()))/2 for y in Y]); H=np.convolve(np.pad(H,3,mode='edge'),np.ones(7)/7,'valid'); return lambda y: np.interp(a+(y-lo)/(hi-lo)*(b-a),Y,H)

def shell_(reg,e,face,sg,around,rings):
    """ear=dict(shell=(row of the top, row of the lobe in head_back), front=(the same in head_front)): like surface(), but its outline from the front is the one of head_front, and the back is a shell of its own: rounded rim, groove, the bulge of the
    hollow, all of it the relief of the front one cartilage deeper. Returns points, triangles, places (row of the side picture, or -1-share of the way from the edge to the root), first point of the back, grid of the back"""
    c=reg.c; W=wall(face,sg); X=lambda z,y_: W(np.asarray(z)/3,np.asarray(y_)/3); nf=int(round(around*.72)); nc=around-nf; at_=lambda L,n: np.stack([np.interp(np.linspace(0,len(L)-1,n),np.arange(len(L)),L[:,k]) for k in(0,1)],1); P=np.r_[at_(e.free,nf),at_(e.cheek,nc+2)[1:-1]]; mm=abs(1/c.scale[0])
    f=np.asarray(rings)[:,None,None]; G=e.mid+(P-e.mid)*f; G=np.concatenate([np.broadcast_to(e.mid,(1,around,2)),G]) if rings[0]>0 else G; rows=len(G); q0=G.reshape(-1,2); ch=X(e.cheek[:,0]+3,e.inv(e.cheek[:,1])); lo,hi=e.inv(e.free[:,1].min()),e.inv(e.free[:,1].max()); corr=np.zeros(nf); F=P[:nf]
    def base(q):
        near=lambda L: np.sqrt(((q[:,None]-L[None])**2).sum(-1)); da=near(np.r_[e.free[-9:],e.cheek]).min(1); db=near(e.free[:-14]).min(1); s=da/(da+db+1e-6); y=e.inv(q[:,1]); w=1/(near(e.cheek)**2+120)**1.5; w/=w.sum(1,keepdims=True); front=w@ch; v=(y-lo)/(hi-lo)
        st=np.interp(v,(0,.12,.35,.6,.8,.93,1),(.62,.86,1.,.86,.55,.3,.22))*np.clip(c.landmarks['earOuter'][0]-np.median(front0)-1.5*e.size*mm,8*mm,21*mm); k=1/(near(F)**2+9)**2; k/=k.sum(1,keepdims=True); return front+st*s**.92+(k@corr)*smooth(e.ratio(q[:,0],q[:,1]),.3,.97)*smooth(near(e.cheek).min(1),0,26*e.size),da,y
    keep=c.ear_.get('keep'); w=1/(((q0[:,None]-e.cheek[None])**2).sum(-1)+120)**1.5; front0=(w/w.sum(1,keepdims=True))@ch; hw=outline(reg,e) if not keep else e.inv; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(F,axis=0),axis=1))]; ends=smooth(l,0,42*e.size)*smooth(l[-1]-l,0,14*e.size); yf=e.inv(F[:,1]); jb=int(yf.argmax()); jb=int(np.searchsorted(l,l[jb]-30*e.size)); u_=((l-l[jb])/(l[-1]-l[jb])).clip(0,1); goal=hw(yf)      # from just above its lowest point the lobe goes round to the cheek
    for it in range(5):
        b,da,y=base(q0); x=b+e.relief(e.back(q0))[:,0]*e.size*mm*smooth(da,0,14)-getattr(c,'ear_sink',2.)*(1-smooth(da,0,10))
        if it==4 or keep: break      # keep=1: the front side stays as it is, only the back is new
        own=x.reshape(rows,around)[-6:,:nf].max(0)
        if it==0: stay=x.reshape(rows,around)[-1,:nf]+3; goal=np.where(u_>0,goal[jb]+(stay[-1]+4-goal[jb])*(1-(1-u_)**1.5),goal); goal=np.where(u_>.55,np.maximum(goal,stay),goal)      # its end stays on the cheek, not under it
        d=(goal-own)*ends; d=np.convolve(np.pad(d,1,mode='edge'),(.25,.5,.25),'valid')*ends**.25; corr=corr+d
    D=np.column_stack([x*sg,y,q0[:,0]]); T=grid_ring(rows,around); K=np.r_[around-1,np.arange(nf),nf]; ed=D[(rows-1)*around+K]; pic=P[K]; root=e.mid+[18*e.size,-6*e.size]; on=np.r_[False,np.ones(nf,bool),False]; B=[ed]; gap=[np.full(len(K),99.)]
    for i,a in enumerate(RINGS[1:]):
        g=root+(pic-root)*a; b,da,yy=base(g); hx=X(g[:,0],yy); hx=np.where(hx<0,np.nanmedian(hx[hx>0]),hx); r=e.relief(e.back(g))[:,0]; rimth=np.interp(a,(.84,.9,.95,.985),(-3.,-2.5,-1.5,.2)); k=smooth(np.array([.86-a]),0,.1)[0]; dx=rimth*(1-k)+(np.clip(r,-7.5,1.)-3.)*k; xx=b+dx*e.size*mm*np.clip(da/14,.35,1); xx=np.where(on,xx,np.minimum(ed[:,0]*sg,hx-8)); xx=np.minimum(xx,hx-7) if i==len(RINGS)-2 else xx; B.append(np.column_stack([xx*sg,yy,g[:,0]])); gap.append(xx-hx)
    B=np.stack(B); h,m,_=B.shape; v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B[:,1:-1],axis=0),axis=-1).mean(1))]; v/=v[-1]; u=np.linspace(0,1,m); n0=len(D); U=np.column_stack([np.tile(u,h),-1-np.repeat(v,m)]); TB=[]
    for i in range(h-1): a_=n0+i*m+np.arange(m); b_=a_+m; TB+=[stack(a_[:-1],b_[:-1],a_[1:]),stack(a_[1:],b_[:-1],b_[1:])]
    return np.r_[D,B.reshape(-1,3)],np.r_[T,np.concatenate(TB)],np.r_[q0,U],n0,(B,v,np.stack(gap))

def back_picture(reg,e,D,T,n0,B,v,gap,rim,root_,wide,high):
    """the strip for the back side of the ear, read from head_back where that picture sees it; rim = colour of the front side along the edge"""
    from skin import classes,matte,shrink,fblur,read,grow; from project import inpaint,fragments
    c=reg.c; P=reg.head['back']; cl=classes(c.name,'back'); hair_=np.asarray(Image.fromarray(((matte(c.name,'back')>.2)*255).astype('uint8')).filter(ImageFilter.MaxFilter(13)))>0; ok=shrink(((cl!=1)&P.mask).astype(np.float32),5)*~hair_; ok=ok*(1-grow((np.ptp(P.data,axis=-1)<40).astype(np.float32),9)) if c.name in STONES else ok; h,m,_=B.shape; r0,r1=c.ear_['shell']
    s=np.linspace(0,m-1,wide); i=np.minimum(s.astype(int),m-2); f=(s-i)[None,:,None]; t=np.linspace(0,1,high); j=np.clip(np.searchsorted(v,t,side='right')-1,0,h-2); g=((t-v[j])/(v[j+1]-v[j]))[:,None,None]; L=B[:,i]*(1-f)+B[:,i+1]*f; Q=L[j]*(1-g)+L[j+1]*g; x,y,z=np.abs(Q[...,0]),Q[...,1],Q[...,2]
    # what the back picture sees: nothing of the ear or in front of it nearer to the camera
    uv=np.column_stack([np.abs(D[:,0]),D[:,1]])/2; e1,e2=uv[T[:,1]]-uv[T[:,0]],uv[T[:,2]]-uv[T[:,0]]; Tt=T[np.abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])>1e-3]; Z=np.full((640,320),1e4)
    for a,b,tri,s_,w_ in fragments(uv,Tt): k=(a>=0)&(a<320)&(b>=0)&(b<640); p,q,r=tri[k].T; np.minimum.at(Z,(b[k],a[k]),D[p,2]*(1-s_[k]-w_[k])+D[q,2]*s_[k]+D[r,2]*w_[k])
    see=z<Z[np.rint(y/2-.5).astype(int).clip(0,639),np.rint(x/2-.5).astype(int).clip(0,319)]+7
    row=lambda y_: r0+(y_-D[:,1].min())/(D[:,1].max()-D[:,1].min())*(r1-r0); Y=np.arange(D[:,1].min(),D[:,1].max()+1,3.); own=np.array([np.abs(D[np.abs(D[:,1]-k)<7,0]).max() for k in Y]); x0=int(c.back_axis); end=np.array([np.nonzero(P.mask[k,x0:])[0].max() for k in np.rint(row(Y)).astype(int)]); end=np.convolve(np.pad(end,3,mode='edge'),np.ones(7)/7,'valid')
    uu=x0+np.interp(y,Y,end)-5-(np.interp(y,Y,own)-x); vv=np.clip(row(y),r0+5,r1-5); C=read(P.data,uu.ravel(),vv.ravel()).reshape(high,wide,3); w=(read(ok,uu.ravel(),vv.ravel()).reshape(high,wide)>.8)&see; print(f'back of the ear: {w.mean():.0%} of it seen in the back picture, outline of the picture minus model {np.percentile(end-own,[10,50,90]).round()} px')
    w[-high//4:]=False; low=fblur(inpaint(C,w.astype(np.float32)),6); dt_=(rim.mean(0)-low[2:14].mean((0,1)))*.25; b_=C[w&(t[:,None]>.25)]; b_=np.median(b_[b_.mean(1)>=np.percentile(b_.mean(1),50)],0) if len(b_)>50 else root_-dt_; print('root of the ear: bulge',(b_+dt_).round(),'head',root_.round()); C[-high//3:]=root_*(((b_+dt_).mean()/root_.mean())*1.04 if not c.ear_.get('keep') else .97)-dt_;      # as light as the bulge, in the hue of the neck
    w[-high//3:]=True; C=inpaint(C,w.astype(np.float32)); d=rim[None]-low[2:14].mean(0)[None]; d=np.stack([np.convolve(np.pad(d[0,:,k],20,mode='edge'),np.ones(41)/41,'valid') for k in range(3)],1)[None]; C=C+d*(1-.75*smooth(t,.02,.45))[:,None,None]; L=gap[:,i]*(1-f[...,0])+gap[:,i+1]*f[...,0]; G=L[j]*(1-g[...,0])+L[j+1]*g[...,0]; C=C*(1-.08*(1-smooth(G,-4,26))*smooth(t,.3,.5)[:,None])[...,None]; e_=np.minimum(np.linspace(0,1,wide),np.linspace(1,0,wide)); e_=(1-smooth(e_,.045,.1))[None,:,None]; return C*(1-e_)+rim[None]*.97*e_      # at both ends the back shows beside the cheek: colour of the rim

def grid_ring(rows,n):
    """rows of closed rings, the first one is a point"""
    i=np.arange(n); j=(i+1)%n; T=[stack(i*0,i+n,j+n)]
    for r in range(1,rows-1): a,b=i+r*n,j+r*n; T+=[stack(a,a+n,b),stack(b,a+n,b+n)]
    return np.concatenate(T)

def build(model,reg,box):
    e=get(reg.c)
    if e is None: return
    from project import inpaint; from skin import read,fblur
    face0=model.face
    if (getattr(reg.c,'ear_',None) or {}).get('pinna'):      # the hair is grown by now: only the cheek moves up to the ear, nothing else
        import pinna; d0,t0=model.face; g0=[x for x in model.parts if x[0]=='Portrait'][0][1]; d1=front(reg,d0,t0); d1=pinna.cheek(reg,d1,t0) if 'edge' in reg.c.ear_['pinna'] else d1; d1=d0+(d1-d0)*off_hair(reg,d0)[:,None]; m0=np.abs(d1-d0).max(1)>.01; n0_,n1_=(normals(reg.world(q),t0) for q in(d0,d1)); near0=np.unique(t0[m0[t0].any(1)]); fl_=np.sign((n0_[near0]*g0['normal'][near0]).sum()); g0['normal'][near0]=unit(g0['normal'][near0]+fl_*(n1_-n0_)[near0]); g0['pos'][m0]=(reg.world(d1)[m0]/1000).astype(g0['pos'].dtype); model.face=(d1,t0)
    c=reg.c; pin=(getattr(c,'ear_',None) or {}).get('pinna'); P=reg.head['left'].data; l,t_,r,b=box; lo=e.line.min(0)-5; hi=e.line.max(0)+5; st=STONES.get(c.name,[])
    if st: hi=np.maximum(hi,[max(s[0]+s[2] for s in st)+3,max(s[1]+s[2] for s in st)+3])
    H=b-t_-60; k=min((r-l-(66 if st else 0))/(hi[0]-lo[0]),H/(hi[1]-lo[1])); at=lambda q: (np.asarray(q)-lo)*k+[l,t_]; W_,H_=int(np.ceil((hi[0]-lo[0])*k)),int(np.ceil((hi[1]-lo[1])*k))
    yy,xx=np.mgrid[0:H_,0:W_]; z,y=(xx+.5)/k+lo[0],(yy+.5)/k+lo[1]; pic=read(P,z.ravel()-.5,y.ravel()-.5).reshape(H_,W_,3); f=e.ratio(z,y); ins=f<.985
    if pin: import pinna; rw=pin.get('front_rows',(470,612)); q_=pinna.contour(e,pin)[1]; q_=q_[(q_[:,1]>rw[0])&(q_[:,1]<rw[1])]; ins|=(z>e.mid[0]+20)&(np.sqrt(((np.stack([z,y],-1)[:,:,None]-q_[None,None,::2])**2).sum(-1)).min(-1)<9); q_=pinna.contour(e,pin)[1]; q_=q_[q_[:,1]>=rw[1]-4]; ins&=~((np.sqrt(((np.stack([z,y],-1)[:,:,None]-q_[None,None,::2])**2).sum(-1)).min(-1)<7)&(y>rw[1]))      # in front of the ear the picture itself; not the crease in front of the lobe
    for sx,sy,sr in st: ins&=np.hypot(z-sx,y-sy)>sr+3      # the stones are their own small domes
    if pin: from skin import grow; hair_=(pic.mean(-1)<pin.get('hairs',118))&(f>.935)&(f<1.02)&(y<e.mid[1]-38); hair_|=((fblur(pic,7)-pic).mean(-1)>pin.get('strand',7.))&(f>.86)&(f<1.02)&(y<e.mid[1]-62); ins&=~(grow(hair_.astype(np.float32),7)>.5); print('hairs on the rim of the ear taken out:',int(hair_.sum()),'px')
    pic=np.where(ins[...,None],pic,inpaint(pic,ins.astype(np.float32)))
    if (getattr(c,'ear_',None) or {}).get('lift'): g_=pic.mean(-1); lo_=np.maximum(fblur(pic,14).mean(-1),.8*np.median(g_[ins])); pic=pic*(1+(np.maximum(lo_/np.maximum(g_,1),1)-1)*c.ear_['lift'])[...,None]      # lift = share of the hollows' darkness taken away: seen from the front they lie in the light
    # tone: at the cheek the ear has the colour the head was painted in
    px=model.atlas.pixels[...,:3].astype(np.float32); d,tr=model.face; q=e.cheek[2:-2]; a=[]
    for sg in(-1,1):
        s=d[:,0]*sg>0; dist=((d[None,:,2]-q[:,None,0]-(24 if (getattr(c,'ear_',None) or {}).get('same') else 7))**2+(curve(d[:,1],c.side_y)[None]-q[:,None,1])**2)+1e9*~s[None]*1.; dist[:,~np.isin(np.arange(len(d)),tr)]=1e9; i=dist.argmin(1); low=read(fblur(px,5),model.face_uv[i,0],model.face_uv[i,1]); own=read(fblur(P,4),d[i,2],curve(d[i,1],c.side_y)); a.append(low-own)
    even_=lambda v: np.stack([np.convolve(np.pad(v[:,j],4,mode='edge'),np.ones(9)/9,'valid') for j in range(3)],1); sides=[even_(v) for v in a]; diff=np.mean(a,0); print('ear: colour of the head minus picture along the cheek',np.round(diff.mean(0),1)); diff=np.stack([np.convolve(np.pad(diff[:,j],4,mode='edge'),np.ones(9)/9,'valid') for j in range(3)],1); w=((np.stack([z,y],-1)[:,:,None]-q[None,None])**2).sum(-1); ww=1/(w+30)**1.5; add=(ww[...,None]*diff).sum(2)/ww.sum(2)[...,None]; fade=.35+.65*np.exp(-(np.sqrt(w.min(2))/45)**2); pic=pic+add*fade[...,None]
    # the head in front of the ear carries the same picture in the same tone: the two surfaces cross there, and any difference shows the crossing as a pale notch
    if (getattr(c,'ear_',None) or {}).get('same'):
        from project import fragments
        def tone_(z,y): w=(z[:,None]-q[None,:,0])**2+(y[:,None]-q[None,:,1])**2; ww=1/(w+30)**1.5; return (ww@diff)/ww.sum(1)[:,None]*(.35+.65*np.exp(-(np.sqrt(w.min(1))/45)**2))[:,None]
        fu=model.face_uv; ro=curve(d[:,1],c.side_y); dv=np.sqrt(((np.column_stack([d[:,2],ro])[:,None]-e.cheek[None,::3])**2).sum(-1)).min(1); from skin import matte,soft; sel=tr[(dv[tr].min(1)<120)&(np.abs(d[tr,0]).min(1)>150)]; cnt=0
        for x_,y_,tri,s_,w_ in fragments(fu,sel):
            f_=lambda v: v[tri[:,0]]*(1-s_-w_)+v[tri[:,1]]*s_+v[tri[:,2]]*w_; zz,rr=f_(d[:,2]),f_(ro); dc=np.sqrt(((np.column_stack([zz,rr])[:,None]-e.cheek[None])**2).sum(-1)).min(1); out_=e.ratio(zz,rr)>1; w=np.where(out_,1-smooth(dc,24*e.size,62*e.size),1-smooth(dc,26*e.size,44*e.size)); near_=np.exp(-(dc/(48*e.size))**2)*(dc<110); k_=near_>.01; Y,X_=y_[k_],x_[k_]; own_=model.atlas.pixels[Y,X_,:3].astype(np.float32); sk_=smooth(own_.mean(1),75,105)
            q2=np.column_stack([zz,rr])[k_]; ww=1/(((q2[:,None]-q[None])**2).sum(-1)+60)**1.5; ww/=ww.sum(1)[:,None]; dl=np.where((f_(d[:,0])[k_]<0)[:,None],ww@(diff-sides[0]),ww@(diff-sides[1])); model.atlas.pixels[Y,X_,:3]=(own_+dl*(near_[k_]*sk_)[:,None]).clip(0,255).astype('uint8')      # the light of this side goes over into that of the ear
            C=read(P,zz[k_],rr[k_])+tone_(zz[k_],rr[k_]); w=w[k_,None]; Y,X_=y_[k_],x_[k_]; model.atlas.pixels[Y,X_,:3]=(model.atlas.pixels[Y,X_,:3]*(1-w)+C*w).clip(0,255).astype('uint8'); cnt+=int(k_.sum())
        print('in front of the ear:',cnt,'texels of the head like the ear')
    if pin: pic=pic*(1-(1-np.array(pin.get('gain',(1.,1.,1.))))*(1-np.exp(-((((np.stack([z,y],-1)[:,:,None]-q[None,None])**2).sum(-1)).min(2)/18**2)))[...,None])
    A=model.atlas; A.pixels[t_:t_+H_,l:l+W_,:3]=pic.clip(0,255).astype('uint8'); A.mask[t_:t_+H_,l:l+W_]=True
    # back side: colour of the rim, darker towards the head
    n=64; rim=e.free[np.linspace(0,len(e.free)-1,n).astype(int)]; g=e.mid+(rim-e.mid)*.93; col=read(fblur(pic,4),*((at(g)-[l,t_]).T)); col=np.stack([np.convolve(np.pad(col[:,j],3,mode='edge'),np.ones(7)/7,'valid') for j in range(3)],1); y0=b-44; w2=W_ if st else r-l; X=np.linspace(0,n-1,w2); v_=np.linspace(0,1,44); strip=np.stack([np.interp(X,np.arange(n),col[:,j]) for j in range(3)],1)[None]*np.interp(v_,(0,.3,1),(1.,.88,.6))[:,None,None]
    if shell_hair(c): u_=(1-smooth(X/(n-1),.42,.6))[None,:,None]*smooth(v_,.3,.62)[:,None,None]; strip=strip*(1-u_)+np.array([24.,19,19])*u_      # behind the upper half of the ear there is hair
    for i,(sx,sy,sr) in enumerate(st): g_=(np.mgrid[0:60,0:60]+.5-30)/28*sr; A.pixels[t_+2+i*62:t_+62+i*62,l+W_+4:l+W_+64,:3]=read(P,(sx+g_[1]).ravel()-.5,(sy+g_[0]).ravel()-.5).reshape(60,60,3).clip(0,255).astype('uint8'); A.mask[t_+2+i*62:t_+62+i*62,l+W_+4:l+W_+64]=True; assert l+W_+64<=r and t_+62+i*62<=y0
    A.pixels[y0:b,l:l+w2,:3]=strip.clip(0,255).astype('uint8'); A.mask[y0:b,l:l+w2]=True
    shell=(getattr(c,'ear_',None) or {}).get('shell')
    if shell and not pin:      # strip of its own on free skin for the back side
        L0,T0,R0,B0=c.ear_.get('strip',(2250,1312,2710,1452)); D_,T_,_,m0,(Bk,vk,gk)=shell_(reg,e,model.face,-1,46 if c.ear_.get('keep') else FINE,(.2,.38,.52,.62,.7,.77,.83,.88,.925,.965,1.)); assert not A.mask[T0:B0,L0:R0].any(),'the strip for the back of the ear is taken'
        k_=(np.abs(d[:,0])>200)&(d[:,2]>440)&(d[:,2]<485)&(d[:,1]>c.landmarks['lobe'][1]-90)&(d[:,1]<c.landmarks['lobe'][1]+15)&np.isin(np.arange(len(d)),tr); root_=read(fblur(px,5),model.face_uv[k_,0],model.face_uv[k_,1]); root_=np.median(root_[root_.mean(1)>=np.percentile(root_.mean(1),60)],0); print('skin behind the ear',root_.round())      # the root of the ear has the colour of the skin beside it
        i_=np.linspace(0,n-1,R0-L0-8); rc=np.stack([np.interp(i_,np.arange(n),col[:,j]) for j in range(3)],1); S_=back_picture(reg,e,D_,T_,m0,Bk,vk,gk,rc,root_,R0-L0-8,B0-T0-8); A.pixels[T0:B0,L0:R0,:3]=np.pad(S_,((4,4),(4,4),(0,0)),mode='edge').clip(0,255).astype('uint8'); A.mask[T0:B0,L0:R0]=True
    def place(u):
        if shell: v=at(u); bk=u[:,1]<0; v[bk]=np.column_stack([L0+4.5+u[bk,0]*(R0-L0-10),T0+4.5+np.clip(-u[bk,1]-1,0,1)*(B0-T0-10)]); return v
        v=at(u); bk=u[:,1]<0; v[bk]=np.column_stack([l+4+u[bk,0]*(w2-8),y0+3+(-u[bk,1]-1)/2.*36+1]); return v
    def stones(p,T,soft,v,D,u,sg,fine):      # round stones that face half to the side and half forward: whole from both sides
        f_=np.radians(35); k0=np.argmin(((u-[st[0][0],st[0][1]-8])**2).sum(1)*(1+1e3*(u[:,1]<0))); base=abs(D[k0,0])
        for i_,(sx,sy,sr) in enumerate(st):
            big=sr>12; k0=np.argmin(((u-[sx,sy])**2).sum(1)+1e9*(u[:,1]<0)); b0=base+5-(sx-st[0][0])*.8 if big else abs(D[k0,0]); m,R_=(16,(1.,.62)) if fine and pin else (10,(1.,.72,.38)) if fine else (6,(1.,.5)); a=np.linspace(0,2*np.pi,m+1)[:-1]; r_=np.r_[np.zeros(m),np.repeat(R_[::-1],m)]; aa=np.tile(a,len(R_)+1); sz_=sr*1.1; e1,e2=sz_*r_*np.cos(aa),sz_*r_*np.sin(aa); hh=sr*(.6*np.sqrt(np.maximum(1-r_**2,0))+.12)
            x=b0-e1*np.sin(f_)+hh*np.cos(f_); zz=sx+e1*np.cos(f_)+hh*np.sin(f_); q_=np.column_stack([x*sg,e.inv(sy+e2),zz]); tt=grid_ring(len(R_)+1,m); pp=reg.world(q_); nn=unit(np.column_stack([sg*(np.cos(f_)-.9*r_*np.cos(aa)*np.sin(f_)),-.9*r_*np.sin(aa),np.sin(f_)+.9*r_*np.cos(aa)*np.cos(f_)])); fl=(np.cross(pp[tt[:,1]]-pp[tt[:,0]],pp[tt[:,2]]-pp[tt[:,0]])*nn[tt[:,0]]).sum()<0; tt=tt[:,::-1] if fl else tt; T=np.r_[T,tt+len(p)]; p=np.r_[p,pp]; soft=np.r_[soft,nn]; v=np.r_[v,np.column_stack([l+W_+34+e1/sz_*27,t_+32+i_*62+e2/sz_*27])]
        return p,T,soft,v
    model.low=[]
    if pin:      # the ear as a body, its back and the skin behind it from head_rear and head_back (pinna.py); the shared model gets the same ears thinned out
        import pinna; from simplify import simplify; L0,T0,R0,B0=c.ear_.get('strip',(2250,1312,2710,1452)); assert not A.mask[T0:B0,L0:R0].any(),'the strip for the back of the ear is taken'; g=[x for x in model.parts if x[0]=='Portrait'][0][1]; g['normal']=pinna.calm(d,g['pos'].astype(float)*1000,tr,g['normal'].astype(float),e,c).astype(g['normal'].dtype); hv=np.unique(tr); hv=hv[(np.abs(d[hv,0])>150)&(np.abs(d[hv,2]-e.mid[0])<200)&(np.abs(d[hv,1]-e.inv(e.mid[1]))<200)]; around=pin.get('around',FINE)
        full=A.pixels[...,:3].astype(np.float32); left=lambda q: read(full,*at(pinna.inwards(e,pin,q)).T); body={sg:pinna.shell(reg,e,model.face,sg,around) for sg in(-1,1)}; D_,T_,_,m0,(Bk,vk,gk)=body[-1]; S_,maps=pinna.strip(model,reg,e,(D_,T_,m0,Bk,vk,gk),model.face,left,R0-L0-8,B0-T0-8,around); A.pixels[T0:B0,L0:R0,:3]=np.pad(S_,((4,4),(4,4),(0,0)),mode='edge').clip(0,255).astype('uint8'); A.mask[T0:B0,L0:R0]=True; pinna.behind(model,reg,e,maps); pinna.hair_over(model,reg,e)
        def place(u): bk=u[:,1]<0; v=at(np.where(bk[:,None],u,pinna.inwards(e,pin,u))); v[bk]=np.column_stack([L0+4.5+u[bk,0]*(R0-L0-10),T0+4.5+np.clip(-u[bk,1]-1,0,1)*(B0-T0-10)]); return v
        for sg in(-1,1):
            D,T,u,n0,(B_,_,_)=body[sg]; p=reg.world(D); s_=(d[hv,0]*sg>0); soft,T=pinna.soften(p,T,n0,sg,around,len(pinna.FRONT)+1,len(B_),u[:n0],e,pin,(g['pos'][hv[s_]].astype(float)*1000,g['normal'][hv[s_]].astype(float))); v=place(u); Rg=rigid(len(p),6); wb=len(B_[0]); cost=np.ones(len(p)); cost[n0:]=.5; cost[n0:n0+wb*(len(pinna.OVER)+2)]=6.; cr_=n0+wb*len(pinna.OVER)+np.arange(wb); cost[cr_]=1e2; cost[cr_[np.arange(wb)%3!=1]]=1e7; up_=np.nonzero(B_[len(pinna.OVER),:,1]<B_[len(pinna.OVER),:,1].min()+20)[0]; [cost.__setitem__(n0+wb*r_+up_,1e7) for r_ in pin.get('roll_rows',(1,3,len(pinna.OVER)+2))]; cost[n0-2*around:n0]=4.      # the rim is what one sees against the background; at the top one looks along the roll: there its own roundness is the outline
            for n_,to in((pin.get('triangles',1578),model),(pin.get('low',330),None)):
                ke,Tn=np.unique(simplify(p,v,Rg,T,n_,cost),return_inverse=True); q=stones(p[ke],Tn.reshape(-1,3),soft[ke],v[ke],D,u,sg,to is not None) if st else (p[ke],Tn.reshape(-1,3),soft[ke],v[ke])
                if to is not None: to.add('Ear',q[0],q[1],q[3],6,q[2])
                else: model.low.append(('Ear',dict(pos=q[0]/1000,tris=q[1],uv=q[3]/4096,normal=q[2],W=rigid(len(q[0]),6))))
                print('ear',sg,'triangles',len(T),'->',len(q[1]))
        model.face=face0; return      # the hanging hair is laid onto the head as it was: it does not follow the cheek
    for around,rings,back,to in((46,(.2,.38,.52,.62,.7,.77,.83,.88,.925,.965,1.),3,model),(20,(.36,.64,.82,.93,1.),2,None)):
        for sg in(-1,1):
            if shell and back==3: around=around if c.ear_.get('keep') else FINE; D,T,u,n0,_=shell_(reg,e,model.face,sg,around,rings)
            else: D,T,u,n0=surface(reg,e,model.face,sg,around,rings,back,getattr(reg.c,'ear_sink',2.)); u=np.where((u[:,1:]<0)&bool(shell),np.column_stack([u[:,0],-1-(-u[:,1]-1)*.4]),u)
            p=reg.world(D); N=normals(p,T); mid=reg.world(np.array([[0,e.inv(e.mid[1]),e.mid[0]]]))[0]
            if (N[:n0]*[sg,0,0]).sum()*np.sign(reg.c.scale[0])<0: T=T[:,::-1]; N=-N
            soft=unit(N*[1,1,1]+np.array([sg*(getattr(c,'ear_',None) or {}).get('light',(.9,0,-.15))[0],*(getattr(c,'ear_',None) or {}).get('light',(.9,0,-.15))[1:]])*(np.arange(len(N))<n0)[:,None]); v=place(u)
            if shell and back==3: K=np.r_[around-1,np.arange(int(round(around*.72))),int(round(around*.72))]; soft[n0:n0+len(K)]=soft[len(rings)*around+K]
            if st: p,T,soft,v=stones(p,T,soft,v,D,u,sg,back==3)
            if to is not None: to.add('Ear',p,T,v,6,soft)
            else: model.low.append(('Ear',dict(pos=p/1000,tris=T,uv=v/4096,normal=soft,W=rigid(len(p),6))))
