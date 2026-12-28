"""Lower face as ONE surface. Instead of one more correction on top of depth34 / even / rounding / midline / relief34 / corner / side_face (each of them moves some points and leaves its own edge), the skin between the
cheeks and the throat is laid anew: a net over all directions from the middle of the head (1 degree), whose slopes come from the surface directions that the pictures show (Marigold, cache/maps/<name>_<view>_normal.npy: front,
34, low). What the stack before it did right stays as a hold: line of the middle (head_left), lips, nose, cheeks above, ears, neck. On top the outline from the front (jaw.picture) and of the far side in head_34.
In the logarithm of the distance the condition 'edge of the net at right angles to the direction of the picture' is linear, so every round is one sparse solve; rounds only because the pictures are read at the new place.
driver.py: sculpt=dict(top=(708,722), low=(624,640), back=(-46,-34), nose=26.) heights / depth in mm where the change fades out; further: mid, lips (hold), tol (mm the far side of head_34 may stand out: head_left is deeper
than head_34 allows), smooth, rounds. Hook: portrait.py, last of all; the skin is painted once more there, because the places in the pictures have moved."""
from surface import *
CACHE=Path(__file__).resolve().parent/'cache'
STEP=1.; TH=np.arange(-124,124.1,STEP); PH=np.arange(-68,46.1,STEP); nT,nP=len(TH),len(PH); TL=np.radians(30.); F_=np.array([0,-np.sin(TL),np.cos(TL)]); U_=np.array([0,np.cos(TL),np.sin(TL)]); ID=np.arange(nT*nP).reshape(nT,nP)
g_t,g_p=np.meshgrid(np.radians(TH),np.radians(PH),indexing='ij'); DIR=(np.cos(g_p)*np.sin(g_t))[...,None]*np.array([1,0,0])+(np.cos(g_p)*np.cos(g_t))[...,None]*F_+np.sin(g_p)[...,None]*U_

def bil(a,uv):
    u=uv.clip(0,1252.9); i=u.astype(int); f=u-i; x,y=i.T; fx,fy=f.T; fx,fy=(fx[:,None],fy[:,None]) if a.ndim==3 else (fx,fy); return a[y,x]*(1-fx)*(1-fy)+a[y,x+1]*fx*(1-fy)+a[y+1,x]*(1-fx)*fy+a[y+1,x+1]*fx*fy

def blur(d,n):
    for _ in range(n): d=(np.roll(d,1,0)+np.roll(d,-1,0)+np.roll(d,1,1)+np.roll(d,-1,1)+d*2)/6
    return d

class Net:
    def __init__(self,reg,o):
        import json,jaw,skin,depth; from PIL import Image,ImageDraw,ImageFilter
        c=self.c=reg.c; self.o=o; s=self.mm=abs(float(c.scale[0])); O=np.asarray(c.origin,float); L=c.landmarks; h=lambda k: O[1]-s*L[k][1]; self.C=np.array([0,o.get('centre',round(h('lipSeam')+18)),0.])
        # cameras: rows right, down, towards the viewer; px per mm; offset
        self.cam={'front':(np.array([[1,0,0],[0,-1,0],[0,0,1.]]),1/s,np.array([float(c.skull_axis),O[1]/s]))}; A=np.diag([1/s,-1/s,1/s])
        def camera(M):      # portrait points (x,y,z,1) @ M -> px; as an exact view
            B=(A@M[:3]).T; k=np.linalg.norm(B,axis=1); u,_,v=np.linalg.svd(np.vstack([B/k[:,None],np.cross(B[0]/k[0],-B[1]/k[1])])); X=u@v; q=np.array([0,h('lipSeam'),float(O[2])+s*L['lipSeam'][2]]); at=np.append((q-O)*[1/s,-1/s,1/s],1)@M; return X,k.mean(),at-(X[:2]@q)*k.mean()
        if hasattr(reg,'cam34'): self.cam['34']=camera(depth.affine(reg))
        lw=skin.lowview(reg)
        if lw: self.cam['low']=camera(lw.M)
        self.maps={v:unit(np.load(CACHE/f'maps/{c.name}_{v}_normal.npy').astype(np.float32)) for v in self.cam}; self.skin={}
        for v in self.cam: cl=skin.classes(c.name,v); self.skin[v]=np.asarray(Image.fromarray((np.isin(cl,(2,3))*255).astype('uint8')).filter(ImageFilter.MinFilter(5))).astype(np.float32)/255
        self.cy,self.goal=jaw.picture(reg)[:2]; im=np.asarray(Image.open(Path(c.root)/'head_34.png').convert('RGB')).astype(int); g=np.abs(im-im[4,4]).max(-1)>16; f=np.array([np.nonzero(q)[0].max() if q.any() else 0 for q in g],float); self.far=np.convolve(np.pad(f,4,mode='edge'),np.ones(9)/9,'valid')
        poly=np.array(json.load(open(CACHE/'lm.json'))[f'{c.name}_front'])[[61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185],:2]; im=Image.new('L',(1254,1254)); ImageDraw.Draw(im).polygon([tuple(q) for q in poly],fill=255); self.lip=np.asarray(im.filter(ImageFilter.MaxFilter(2*int(3/s)+1)).filter(ImageFilter.GaussianBlur(6))).astype(np.float32)/255
        self.W={'front':1.,'34':.35,'low':.15,**o.get('pictures',{})}
    def chart(self,P): q=P-self.C; r=np.linalg.norm(q,axis=1).clip(1e-6); return np.column_stack([(np.degrees(np.arctan2(q[:,0],q@F_))-TH[0])/STEP,(np.degrees(np.arcsin((q@U_/r).clip(-1,1)))-PH[0])/STEP]),r
    def outer(self,P,T):
        """outermost surface over the directions"""
        from project import fragments
        uv,r=self.chart(P); q=uv[T]; T=T[np.ptp(q[...,0],axis=1)<60]; Z=np.full((nT,nP),-1.)
        for x,y,t,s,w in fragments(uv+.5,T): k=(x>=0)&(y>=0)&(x<nT)&(y<nP); x,y=x[k],y[k]; a,b,c=t[k].T; np.maximum.at(Z,(x,y),r[a]*(1-s-w)[k]+r[b]*s[k]+r[c]*w[k])
        return Z
    def at(self,G,uv):
        u=np.column_stack([uv[:,0].clip(0,nT-1.001),uv[:,1].clip(0,nP-1.001)]); i=u.astype(int); a,b=i.T; s,t=(u-i).T; s,t=(s[:,None],t[:,None]) if G.ndim==3 else (s,t); return G[a,b]*(1-s)*(1-t)+G[a+1,b]*s*(1-t)+G[a,b+1]*(1-s)*t+G[a+1,b+1]*s*t
    def surface(self,r): X=DIR*r[...,None]; return unit(np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1))),self.C+X
    def lips(self,P): return bil(self.lip,(P@self.cam['front'][0][:2].T)*self.cam['front'][1]+self.cam['front'][2])*(P[:,2]>25)
    def pictures(self,X,N):
        """directions the pictures show at the points of the net; head_34 and head_low mirrored for the other side"""
        p,n=X.reshape(-1,3),N.reshape(-1,3); t=np.zeros_like(p); s=np.zeros(len(p))
        for v,(M,k,o) in self.cam.items():
            for mir in((False,) if v=='front' else (False,True)):
                m=np.array([-1.,1,1]) if mir else np.ones(3); uv=((p*m)@M[:2].T)*k+o; a=unit(bil(self.maps[v],uv)); b=self.W[v]*bil(self.skin[v],uv)*smooth(a[:,2],.1,.4)*a[:,2].clip(0,1)**self.o.get('power',10)*smooth((n*m)@M[2],.05,.4)*((uv>4)&(uv<1249)).all(1)
                if v=='34': b=b*(smooth(p[:,0],-6,6) if mir else 1-smooth(p[:,0],-6,6))
                if v=='low': b=b*.5
                t+=(a@np.stack([M[0],-M[1],M[2]]))*m*b[:,None]; s+=b
        return unit(t+1e-9*n),s
    def edge(self,X):
        """outline from the front: in every column of the net, going down, the first place farthest away from the middle of the face -> nodes, mm still missing, direction"""
        c=self.c; y0=float(c.origin[1])-self.cy*self.mm; x=np.abs(X[...,0]); v=y0-X[...,1]; r=np.hypot(x,v); out=[]
        for i in range(nT):
            k=np.nonzero((v[i]>3)&(X[i,:,2]>-30))[0][::-1]
            if len(k)<5: continue
            q=r[i,k]; d=np.nonzero(np.maximum.accumulate(q)-q>.25)[0]
            if len(d): out.append(i*nP+k[np.argmax(q[:d[0]+1])])
        j=np.array(out,int); p=X.reshape(-1,3)[j]; v=y0-p[:,1]; a=np.degrees(np.arctan2(v,np.abs(p[:,0]))); rr=np.hypot(p[:,0],v); w=np.interp(a,np.arange(91),self.goal)*self.mm; k=(a>6)&(rr<w+7); return j[k],(w-rr)[k],np.column_stack([p[:,0]/rr,-v/rr,0*rr])[k]
    def side(self,X):
        """far outline of head_34, row by row"""
        if '34' not in self.cam: return np.zeros(0,int),np.zeros(0),np.zeros(3)
        M,k,o=self.cam['34']; p=X.reshape(-1,3); uv=(p@M[:2].T)*k+o; ok=p[:,1]>self.low+12; J=[]; r0,r1=((self.C+[25,y,65])@M[1]*k+o[1] for y in(30,-45))
        for r in np.arange(r0,r1,7.):
            q=ok&(np.abs(uv[:,1]-r)<4.5)
            if q.any(): J.append(np.argmax(np.where(q,uv[:,0],-1)))
        J=np.array(J,int); return J,(self.far[np.rint(uv[J,1]).astype(int).clip(0,1253)]-uv[J,0])/k,M[0]
    def solve(self,rows):
        from scipy.sparse import coo_matrix; from scipy.sparse.linalg import spsolve
        N=nT*nP; I=[np.arange(N)]; J=[np.arange(N)]; V=[np.full(N,1e-9)]; b=np.zeros(N)
        for idx,co,rhs,w in rows:
            co=np.broadcast_to(co,idx.shape)
            for i in range(idx.shape[1]):
                b+=np.bincount(idx[:,i],w*co[:,i]*rhs,N)
                for j in range(idx.shape[1]): I.append(idx[:,i]); J.append(idx[:,j]); V.append(w*co[:,i]*co[:,j])
        return spsolve(coo_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),(N,N)).tocsc(),b).reshape(nT,nP)
    def run(self,P,T,own):
        o=self.o; O=self.outer(P,T); On=self.outer(P,T[own[T[:,0]]]); O=np.where(O<0,np.median(O[O>0]),O); self.low=o.get('low',(624,640))[0]; N0,X0=self.surface(O); nk=((On>O-.4)&(N0[...,1]>-.75)).astype(np.float32); nk=blur(blur((blur(nk,2)>.6)*1.,1),1); self.neck=nk; self.under=blur((On>O-.4)*1.,2); x,y,z=np.abs(X0[...,0]),X0[...,1],X0[...,2]; lip=self.lips(X0.reshape(-1,3)).reshape(x.shape)
        ta,tb=o.get('top',(708,722)); la,lb=o.get('low',(624,640)); ba,bb=o.get('back',(-46,-34)); nw=o.get('nose',26.); top=smooth(y,ta,tb)
        yn=self.wing=float(self.c.origin[1])-self.mm*self.c.landmarks['subnasal'][1]-6.; nose=(1-smooth(x,nw-6,nw))*smooth(y,yn-3,yn+3)*(z>20); hold=np.maximum.reduce([top*3,nose*30,3*(1-smooth(z,ba-2,bb)),3*(1-smooth(y,la+8,lb+2)),3*smooth(y,yn+2,yn+14)*(1-smooth(z,-6,6))*(x>50),(1-smooth(x,1.,2.6))*(z>10)*o.get('mid',200.),lip*o.get('lips',2.),3*nk,(On>O-.4)*o.get('under',.6)])+3e-4
        u0=np.log(O); u=u0.copy(); D=DIR.reshape(-1,3); ed=np.concatenate([np.column_stack([ID[:-1].ravel(),ID[1:].ravel()]),np.column_stack([ID[:,:-1].ravel(),ID[:,1:].ravel()])]); tri=[np.column_stack([ID[:-2].ravel(),ID[1:-1].ravel(),ID[2:].ravel()]),np.column_stack([ID[:,:-2].ravel(),ID[:,1:-1].ravel(),ID[:,2:].ravel()])]; cr=np.column_stack([ID[:-1,:-1].ravel(),ID[1:,:-1].ravel(),ID[:-1,1:].ravel(),ID[1:,1:].ravel()]); sm=o.get('smooth',.05); n=o.get('rounds',14)
        def pull(j,want_mm,ax,N,r,w):       # nodes of an outline: so far along their own direction that the outline moves by want_mm
            nn=N.reshape(-1,3)[j]; k=(nn*ax).sum(1)/np.maximum((nn*D[j]).sum(1),.3); return j[:,None],np.ones(1),u.ravel()[j]+(want_mm*k).clip(-4,4)/r.ravel()[j]*.8,w
        for it in range(n):
            r=np.exp(u); N,X=self.surface(r); t,s=self.pictures(X,N); s=s*(1-.97*lip.ravel())*(1-top.ravel()); a,b=ed.T; m=unit(t[a]*s[a,None]+t[b]*s[b,None]+1e-9); di,dj=(m*D[a]).sum(1),(m*D[b]).sum(1); w=np.minimum(s[a],s[b])*smooth(np.minimum(di,dj),.05,.25)
            rows=[(ed,np.array([-1.,1.]),np.log(di.clip(.03)/dj.clip(.03)).clip(-.12,.12),6*w)]; loose=.15+1/(1+4*s); rows+=[(q,np.array([1.,-2.,1.]),np.zeros(len(q)),sm*8*loose[q[:,1]]) for q in tri]+[(cr,np.array([1.,-1.,-1.,1.]),np.zeros(len(cr)),sm*16*loose[cr[:,0]]),(ID.reshape(-1,1),np.ones(1),u0.ravel(),hold.ravel()*.05)]
            j,d1,ax=self.edge(X); rows.append(pull(j,d1,ax,N,r,np.full(len(j),.5))); j,d2,ax=self.side(X)
            if len(j): d2=d2+o.get('tol',1.); rows.append(pull(j,d2,ax,N,r,.3*smooth(N.reshape(-1,3)[j]@ax,.4,.8)))
            new=self.solve(rows); u=u+(new-u)*(1. if it<4 else .7)
            if it in(0,n-1): k=(s>.05)&(hold.ravel()<.01); ang=np.degrees(np.arccos((N.reshape(-1,3)*t).sum(1).clip(-1,1)))[k]; print(f"lower face as one surface, round {it}: angle to the pictures {ang.mean():.1f} degrees, outline from the front off by {np.abs(d1).mean():.2f} mm (largest {np.abs(d1).max():.1f}), far side of head_34 {np.abs(d2).mean() if len(d2) else 0:.2f} mm")
        self.O,self.G=O,np.exp(u); self.N,X=self.surface(self.G); t,s=self.pictures(X,self.N); k=(o.get('light',.7)*blur((smooth(s,.02,.3)*(1-lip.ravel())).reshape(x.shape),2))[...,None]; self.Nl=unit(self.N*(1-k)+blur(t.reshape(X.shape),1)*k); return self      # the light follows the directions of the pictures
    def carry(self,P):
        """points of the mesh onto the new surface; what lies behind it and the lips only move along -> points, share of the new direction, new direction"""
        o=self.o; ta,tb=o.get('top',(708,722)); la,lb=o.get('low',(624,640)); ba,bb=o.get('back',(-46,-34)); nw=o.get('nose',26.); uv,r=self.chart(P); f=smooth(P[:,1],la,lb)*(1-smooth(P[:,1],ta+4,tb+2))*smooth(P[:,2],ba,bb)*(1-(1-smooth(np.abs(P[:,0]),nw-6,nw))*smooth(P[:,1],self.wing-2,self.wing+3)*(P[:,2]>20))*(1-smooth(P[:,1],self.wing+2,self.wing+14)*(1-smooth(P[:,2],-6,8))*smooth(np.abs(P[:,0]),44,52))*((uv>0)&(uv<[nT-1,nP-1])).all(1); lip=self.lips(P); deep=self.at(self.O,uv)-r; snap=(1-smooth(deep,3.,6.))*(1-lip); d=blur(self.G-self.O,3); f=f*(1-smooth(self.at(blur(self.neck,6),uv),.05,.6)); e=self.at((self.N*DIR).sum(-1),uv); un=smooth(self.at(self.under,uv),.2,.8); snap=snap*smooth(e,.12,.4)*(1-un); f=f*(1-un*(1-smooth(e,.4,.7)))      # in the bend between chin and throat nothing moves
        mv=(snap*(self.at(self.G,uv)-r)+(1-snap)*self.at(d,uv))*f*(1-smooth(deep,15,25)); return P+(P-self.C)/r[:,None]*mv[:,None],snap*f,unit(self.at(self.Nl,uv)),f

def hook(model,reg):
    o=reg.c.sculpt if isinstance(reg.c.sculpt,dict) else {}; use=[(n,q) for n,q in model.parts if n in('Portrait','Neck')]; P=np.concatenate([q['pos'] for _,q in use])*1000; T=np.concatenate([use[0][1]['tris'],use[1][1]['tris']+len(use[0][1]['pos'])]); own=np.arange(len(P))>=len(use[0][1]['pos']); net=Net(reg,o).run(P,T,own); rep=[]
    for n,q in use:
        A=q['pos']*1000; B,w,nn,f=net.carry(A); mv=np.linalg.norm(B-A,axis=1); N=unit(q['normal']+(normals(B,q['tris'])-normals(A,q['tris']))*smooth(mv,.01,.2)[:,None]); N=unit(N*(1-w)[:,None]+nn*w[:,None]); q.update(pos=np.where(mv[:,None]>1e-6,B,A)/1000,normal=N); rep.append(f'{n} moved by up to {mv.max():.1f} mm at {A[mv.argmax()].round(0)}')
        if n=='Portrait': face=(q,f)
    q,f=face; A=q['pos']*1000; K=use[1][1]['pos']*1000; near=np.nonzero(f>0)[0]; ds=np.full(len(A),1e3); [ds.__setitem__(near[i:i+3000],np.sqrt(((A[near[i:i+3000],None]-K[None])**2).sum(-1)).min(1)) for i in range(0,len(near),3000)]; f=f*smooth(ds,1.5,14.)      # at the seam to the neck the paint stays: the neck was matched to it
    print('lower face as one surface:',', '.join(rep)); repaint(model,reg,q,f)
    if o.get('beside'): beside(q,**o['beside'])

def beside(q,z,y,x,at,n,by):
    """light of the cheek right in front of the lobe: ear and lower face meet there in a ridge of under 1 mm, its directions tilt up to 15 degrees backwards, the cheek got 3.6 % darker and the ear looked lighter than it. A calm field instead: n=(ny,nz) at the place at=(y,z), changing by=(per mm y, per mm z)"""
    P=q['pos']*1000; N=q['normal'].astype(float); w=smooth(P[:,2],*z[:2])*(1-smooth(P[:,2],*z[2:]))*smooth(P[:,1],*y[:2])*(1-smooth(P[:,1],*y[2:]))*smooth(np.abs(P[:,0]),*x)
    t=unit(np.stack([np.sign(P[:,0]),n[0]+(P[:,1]-at[0])*by[0],n[1]+(P[:,2]-at[1])*by[1]],1)); q['normal']=unit(N*(1-w[:,None])+t*w[:,None]).astype(q['normal'].dtype); print('cheek beside the lobe: calm light at',int((w>0).sum()),'points')

def repaint(model,reg,q,f,box=(20,20,2240,1410)):
    """the skin once more from the pictures, at the new places; only where the shape has changed"""
    import skin; from shell import relief; from project import fragments
    P=q['pos']*1000; uv,t=q['uv']*4096,q['tris']; l,tp,r,b=box; old=model.atlas.pixels[tp:b,l:r].copy(); keep={k:getattr(model,k) for k in('hairline','face','face_uv') if hasattr(model,k)}; w=np.zeros((b-tp,r-l),np.float32)
    for x,y,tri,s,v in fragments(uv-[l,tp],t): k=(x>=0)&(x<r-l)&(y>=0)&(y<b-tp); a,c,d=tri[k].T; w[y[k],x[k]]=f[a]*(1-s-v)[k]+f[c]*s[k]+f[d]*v[k]
    m=w>0; w=skin.fblur(np.maximum(w,skin.grow(w,9)*(~m)),1.)[...,None]
    skin.paint(model,reg,P,q['normal'],uv,t,relief((reg.portrait(P),t)),box); new=model.atlas.pixels[tp:b,l:r]; new[...,:3]=(old[...,:3]*(1-w)+new[...,:3]*w+.5).clip(0,255).astype('uint8')
    for k,v in keep.items(): setattr(model,k,v)
