"""Hanging braids as shape: every braid is a rounded strip of its own that comes out of the hair above and hangs to its real end, with the beads of the pictures.
Colours: the braids of head_back straightened one by one (they lie side by side there without covering each other), beads from the enlarged body pictures.

driver.py: braided=dict(until=row where the painted hair ends, tracks=[(left,right column at row 1033)...], back=[...], front=[...], ...)"""
from surface import *
from PIL import Image,ImageFilter
CACHE=Path(__file__).resolve().parent/'cache/bodyup'
R0,R1,MID=660,1246,1033      # rows of head_back that are read

def box(v,k): return np.convolve(np.pad(v,k,mode='edge'),np.ones(2*k+1)/(2*k+1),'valid')

class Strips:
    """the braids of head_back, straightened: rows x 56 columns over -1.3 .. 1.3 half widths, and how far each reaches to both sides"""
    S=np.linspace(-1.3,1.3,56)
    def __init__(self,c,o):
        a=np.asarray(Image.open(c.root/'head_back.png').convert('RGB'),np.float32); L=a.max(-1); B=np.asarray(Image.fromarray(L.clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(1.5)),np.float32); m=np.stack([B[max(r-14,0):r+15].mean(0) for r in range(1254)]); R=np.arange(R0,R1)
        def track(x0):      # the dark line between two braids, followed up and down
            x={MID:x0}
            for d in(1,-1):
                p=x0
                for r in range(MID+d,R1 if d>0 else R0-1,d): q=np.arange(int(p)-3,int(p)+5); p=.8*p+.2*q[(m[r,q]+.35*(q-p)**2).argmin()]; x[r]=p
            return box(np.array([x[r] for r in R]),12)
        self.c=[]; self.w=[]; self.pic=[]; self.reach=[]; self.loop=[]
        for l,r in o['tracks']:
            e0,e1=track(l),track(r); cc=(e0+e1)/2; w=float(np.median(e1-e0))/2; X=cc[:,None]+self.S[None]*w; i=X.astype(int); f=(X-i)[...,None]; J=np.repeat(R[:,None],56,1); q=a[J,i]*(1-f)+a[J,i+1]*f; b=B[J,i]
            out=[]
            for sg in(-1,1):        # outline: from the middle outwards to the first dark gap
                k=np.nonzero(self.S*sg>.45)[0][::sg]; k=k[np.argsort(self.S[k]*sg)]; dark=b[:,k]<o.get('dark',21.); n=np.where(dark.any(1),dark.argmax(1),len(k)-1); out.append(box((self.S[k]*sg)[n],o.get('even',4)).clip(.7,1.16))
            g=q.mean(-1); g=g-g.mean(); cor=[((g[n:]*g[:-n]).sum()/np.sqrt((g[n:]**2).sum()*(g[:-n]**2).sum()),n) for n in range(240,min(460,len(g)-90))]; self.c.append(cc); self.w.append(w); self.pic.append(q); self.reach.append(out); self.loop.append(max(cor)[1])
    def read(self,k,row,s):
        """row: rows of the picture, may go on below its end; s: -1..1 across. -> colour, reach left, reach right"""
        n=self.loop[k]; r=np.asarray(row,float)-R0; H=R1-R0-1; over=np.maximum(np.ceil((r-H)/n),0); r=np.clip(r-over*n,0,H-.01); P=self.pic[k]; u=np.clip((s+1.3)/2.6*55,0,54.99); j=u.astype(int); fu=(u-j)[...,None]
        def at(r_):
            i=np.clip(r_,0,H-.01).astype(int); f=(np.clip(r_,0,H-.01)-i); f3=f[...,None]; q=lambda i_: P[i_,j]*(1-fu)+P[i_,j+1]*fu; a,b=self.reach[k]; return np.concatenate([q(i)*(1-f3)+q(i+1)*f3,(a[i]*(1-f)+a[i+1]*f)[...,None],(b[i]*(1-f)+b[i+1]*f)[...,None]],-1)
        o=at(r); t=smooth(r,H-22,H-2)*(r>=n)       # the last rows before the jump back already fade into the place it goes to
        return o*(1-t[...,None])+at(r-n)*t[...,None]

class Beads:
    def __init__(self,o,scale): self.lib=o['beads']; self.s=scale; self.pic={}
    def radii(self,b): v,_,_,rx,ry=self.lib[b]; return rx/self.s[v]/3,ry/self.s[v]/3
    def colour(self,b,x,y):
        """x, y in mm from the middle of the bead"""
        v,cx,cy,_,_=self.lib[b]
        if v not in self.pic: self.pic[v]=np.asarray(Image.open(CACHE/f'{self.name}_{v}.png').convert('RGB'),np.float32)
        a=self.pic[v]; X=(cx+x*self.s[v]*3).clip(0,a.shape[1]-1.01); Y=(cy+y*self.s[v]*3).clip(0,a.shape[0]-1.01); i,j=X.astype(int),Y.astype(int); u,w=(X-i)[...,None],(Y-j)[...,None]; return (a[j,i]*(1-u)+a[j,i+1]*u)*(1-w)+(a[j+1,i]*(1-u)+a[j+1,i+1]*u)*w

class Ground:
    """what the braids lie on, as heights: front and back (z over x,y) and from above (y over x,z)"""
    def __init__(self,reg):
        import costume; from project import fragments
        o,b=costume.fitted(reg.c,reg); q=b['q']; t=b['tris'][np.isin(b['part'],(0,1,2,5,6))]
        if hasattr(reg.c,'collar3d'): import collar; g,r=collar.shape(reg.c,reg,o,b); t=np.r_[t,grid(*g[:r,:,0].shape)+len(q)]; q=np.r_[q,g[:r,:,:3].reshape(-1,3)]
        if 'yoke' in b: y=np.asarray(b['yoke'][0]); t=np.r_[t,grid(*y.shape[:2])+len(q)]; q=np.r_[q,y.reshape(-1,3)]
        def height(a,b_,d,a0,b0,n):
            Z=np.full(n,-1e4); uv=np.column_stack([(q[:,a]-a0)/2,(q[:,b_]-b0)/2]); f=uv[t]; e,g_=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=np.abs(e[:,0]*g_[:,1]-e[:,1]*g_[:,0])>1e-3
            for x,y,tri,s,w in fragments(uv,t[ok]): k=(x>=0)&(x<n[1])&(y>=0)&(y<n[0]); i,j,l=tri[k].T; np.maximum.at(Z,(y[k],x[k]),d[i]*(1-s[k]-w[k])+d[j]*s[k]+d[l]*w[k])
            return Z
        self.f=height(0,1,q[:,2],-200,330,(200,200)); self.b=height(0,1,-q[:,2],-200,330,(200,200)); self.t=height(0,2,q[:,1],-200,-160,(180,200))
    def look(self,G,u,v,v0):
        u=(np.asarray(u)+200)/2-.5; v=(np.asarray(v)-v0)/2-.5; o=np.full(np.broadcast(u,v).shape,-1e4)
        for du in(0,1):
            for dv in(0,1): i=(np.floor(v).astype(int)+dv).clip(0,G.shape[0]-1); j=(np.floor(u).astype(int)+du).clip(0,G.shape[1]-1); o=np.maximum(o,G[i,j])
        return o
    def front(self,x,y): return self.look(self.f,x,y,330)
    def back(self,x,y): return self.look(self.b,x,y,330)        # -z
    def top(self,x,z): return self.look(self.t,x,z,-160)

def resample(P,step=None,n=None):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; n=n or max(int(round(d[-1]/step)),2)+1; s=np.linspace(0,d[-1],n); return np.column_stack([np.interp(s,d,P[:,i]) for i in range(P.shape[1])]),s

def ease(P,times,keep=1):
    P=P.copy()
    for _ in range(times): P[keep:-1]=(P[keep-1:-2]+2*P[keep:-1]+P[keep+1:])/4 if keep>0 else P[keep:-1]
    return P

CLOSED=lambda f: np.interp(np.abs(f),(0,.3,.62,1.),(1.,.78,.1,0.))      # section of a braid seen from all sides: front and back meet before the jagged outline begins

LYING=lambda f: np.interp(np.abs(f),(0,.25,.62,1.),(1.,.95,.6,0.))      # lying on cloth: broad and low, beads stay round

class Maker:
    def __init__(self,model,reg,S,path):
        c=reg.c; o=c.shell['braided']; self.o=o; self.m=model; self.c=c; self.S=S; self.reg=reg; self.path=path; self.str=Strips(c,o); import costume; ol=costume.fitted(c,reg)[0]; self.ol=ol; self.beads=Beads(o,ol.s); self.beads.name=c.name; self.G=Ground(reg); self.slot=0; self.n=0; self.tri=0; self.rng=np.random.RandomState(5); print('body pictures: px per mm',{k:round(v,3) for k,v in ol.s.items()})
    def weights(self,p):
        """the head carries the hair, what lies on the shoulders goes along with them"""
        lo,hi=self.o.get('hold',(612.,692.)); k=smooth(p[:,1],lo,hi); w=np.zeros((len(p),11)); w[:,6]=k; w[:,5]=1-k; return w
    def texture(self,k,s,L,d,wm,hw,beads,tail,row0,rows,flip,dim,H,shade=0.,slope=None):
        """picture of the piece s=(from,to) mm of a braid that is L long; wm, hw: half width of the braid and of its strip in mm, at the places d"""
        W=self.W; sy=s[0]+((np.arange(H)+.5-1)/(H-2))*(s[1]-s[0]); f=((np.arange(W)+.5-1)/(W-2))*2-1; sy,f=np.meshgrid(sy,f,indexing='ij'); f=-f if flip else f; x=f*np.interp(sy,d,hw); a=x/np.interp(sy,d,wm); row=np.interp(sy,*rows) if rows is not None else row0+sy/.21927/1.08
        c=self.str.read(k,row,a); lr=c[...,3:]; e=L-sy; thin=np.interp(e,[0,tail*.5,tail,tail+4],[.62,.7,.78,1.]); r=self.o.get('round',7.); cap=np.sqrt(np.clip(1-((r-e)/r).clip(0,1)**2,0,1)); reach=np.where(a<0,lr[...,0],lr[...,1])*thin*cap; reach=np.where(e<0,-1,reach); a2=np.clip(a/thin,-lr[...,0]*.93,lr[...,1]*.93); col=self.str.read(k,row,a2)[...,:3]; al=smooth(reach-np.abs(a),-.035,.035); edge=np.clip(np.abs(a)/np.maximum(reach,.1),0,1); col=col*dim*(1-.18*smooth(edge,.6,1.))[...,None]*(1-shade*(1-smooth(sy,*getattr(self,'fade_',(4,30)))))[...,None]
        if flip: x=-x
        run=np.zeros_like(x); less=1.
        if slope is not None:      # on the slope of the chest: the raised middle of the strip moves up and its tilt slants a bead when seen from the front, so the bead is drawn against that
            wy,ny,cs,dp=slope; g_=lambda v: np.interp(sy,d,v); cs_=np.maximum(g_(cs),.5); run=(-x*g_(wy)-LYING(x/np.interp(sy,d,hw))*g_(dp)*g_(ny))/cs_; run=run+(g_(dp)*g_(ny))/cs_*.55; less=np.maximum(cs_,.84)
        for b,at in beads:
            rx,ry=self.beads.radii(b); y_=(sy-at+run)*less; q=np.hypot(x/rx,y_/ry); near=q<1.6
            if not near.any(): continue
            m=1-smooth(q,.93,1.03); sh=1-.35*(1-smooth(q,1.,1.35)); cc=col*sh[...,None]; g=np.minimum(1,.97/np.maximum(q,1e-6)); cc_=self.beads.colour(b,x*g,y_*g); w=(1-smooth(q,.98,1.12))[...,None]; col=np.where(near[...,None],cc*(1-w)+cc_*w,col); al=np.maximum(al,m)
        return np.concatenate([col,255*al[...,None]],-1)
    def piece(self,P,N,W,hw,dep,lift,s,off,T,uvbox,back=False,prof=None):
        """one strip as a grid: rows along the braid, columns across"""
        off=np.asarray(off,float); pr=np.broadcast_to((1-1.25*off**2) if prof is None else prof,(len(P),len(off))); q=P[:,None]+W[:,None]*(off[None]*hw[:,None])[...,None]+N[:,None]*((lift[:,None]+pr*dep[:,None])*(-1 if back else 1))[...,None]; h,b=q.shape[:2]; l,t,r,bt=uvbox; u=(off+1)/2; v=(s-s[0])/(s[-1]-s[0]); uv=np.stack([np.broadcast_to(l+1+u[None]*(r-l-2),(h,b)),np.broadcast_to(t+1+v[:,None]*(bt-t-2),(h,b))],-1).reshape(-1,2); tr=grid(h,b); p=q.reshape(-1,3); n=normals(p,tr); out=np.repeat(N*(-1 if back else 1),b,0)
        if (n*out).sum(1).mean()<0: tr=tr[:,::-1]; n=normals(p,tr)
        self.m.add('Hair',p,tr,uv,self.weights(p),n); self.tri+=len(tr)
    def place(self,H=None):
        l,t,r,b=self.box; k=self.slot; self.slot+=1; x=l+k*self.W; assert x+self.W<=r,'no room left for the braids'; return (x,t,x+self.W,b)
    def paint(self,bx,A): l,t,r,b=bx; at=self.m.atlas; at.pixels[t:b,l:r]=A.clip(0,255).astype('uint8'); at.mask[t:b,l:r]=True
    def braid(self,P,N,W,strip,wm,hw,dep,lift,beads=(),tail=12.,rows=None,row0=700.,parts=2,cols=(-1,-.5,0,.5,1),lens=None,flip=False,dim=1.,step=13.,share=None,shade=0.,slope=False):
        """P,N,W along the braid (dense); beads: (name, mm from the start)"""
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; L=d[-1]; g=lambda A,s: np.column_stack([np.interp(s,d,A[:,i]) for i in range(3)]); one=lambda A,s: np.interp(s,d,A); cuts=np.linspace(0,L,parts+1); boxes=[]
        for i in range(parts):
            a,b=cuts[i],cuts[i+1]; s=np.linspace(a,b,max(int(round((b-a)/step)),2)+1); bx=share[i] if share else self.place(); boxes.append(bx)
            if not share: self.paint(bx,self.texture(strip,(a,b),L,d,wm,hw,beads,tail,row0,rows,flip,dim,bx[3]-bx[1],shade,(W[:,1],N[:,1],-np.gradient(P[:,1])/np.maximum(np.linalg.norm(np.gradient(P,axis=0),axis=1),1e-6),dep) if slope else None))
            n=unit(g(N,s)); w=unit(g(W,s)); self.piece(g(P,s),n,w,one(hw,s),one(dep,s),one(lift,s),s,cols,None,bx,prof=None if lens is None else (lambda k: CLOSED(np.asarray(cols))[None]*(1-k)+LYING(np.asarray(cols))[None]*k)(smooth(s,lens-22,lens+12)[:,None]))
            if lens is not None and a<lens-1: k=s<=max(lens,s[2])+.1; k[:3]=True; self.piece(g(P,s)[k],n[k],w[k],one(hw,s)[k],one(dep,s)[k]*np.clip((s[k][-1]-s[k])/18.,0,1),0*s[k],s[k],cols,None,(bx[0],bx[1],bx[2],int(bx[1]+(bx[3]-bx[1])*(s[k][-1]-a)/(b-a))),back=True,prof=CLOSED(np.asarray(cols))[None])
        self.n+=1; return boxes

def hanging(M):
    """the hair at the back: every braid goes on where the picture from behind has it"""
    S,c,o,reg=M.S,M.c,M.o,M.reg; Y,th,P,Nn=M.path; mm=.21927; rear=np.cos(th)<0; row_of=lambda y: (reg.portrait(np.column_stack([0*y,y,0*y])))[:,1]; until=o['until']
    order=np.argsort(np.where(th<0,th+2*np.pi,th)[rear]); I=np.nonzero(rear)[0][order]; X=P[:,I,0]; I=I if X[0,0]<X[0,-1] else I[::-1]
    lo=o.get('spread',1.1); start=o.get('start',690.); xs=np.linspace(-300,300,1201); rows=np.arange(start,Y[-1],6.); ub=np.stack([S.back_u(xs,np.full(1201,min(r,1250.))) for r in rows])       # rows x columns -> column in the picture
    def surface(x,r):
        """point and direction outwards on the hanging hair"""
        i=np.interp(r,Y,np.arange(len(Y))); a=i.astype(int).clip(0,len(Y)-2); f=i-a; out=np.zeros((len(r),6))
        for k in range(len(r)):
            for j,w in((a[k],1-f[k]),(a[k]+1,f[k])): q=np.column_stack([P[j,I],Nn[j,I]]); out[k]+=w*np.array([np.interp(x[k],q[:,0],q[:,m]) for m in range(6)])
        out[:,0]=x; return out[:,:3],unit(out[:,3:]*[1,.0,1])
    for k,(end,beads,tail) in enumerate(o['back']):
        col=S.c.back_axis-0; R=curve(rows,c.rear_y); cc=np.interp(R,np.arange(R0,R1),M.str.c[k]); up=np.array([np.interp(-cc[i],-ub[i],xs) if ub[i][0]>ub[i][-1] else np.interp(cc[i],ub[i],xs) for i in range(len(rows))]); st=np.array([(np.interp(-(cc[i]-9),-ub[i],xs)-np.interp(-(cc[i]+9),-ub[i],xs))/18 for i in range(len(rows))]); e=smooth(rows,*o.get('settle',(790.,1090.))); up=up-o.get('nudge',[0]*99)[k]/mm; x=up*(1-e)+(c.back_axis-cc)*lo*e; st=np.abs(st)*(1-e)+lo*e
        ph=M.rng.rand(3)*6.28; free=smooth(rows,900,1250); x=x+free*(4.*np.sin(rows/95.+ph[0])+2.5*np.sin(rows/41.+ph[1])); q,n=surface(x*mm,rows); W_=np.interp(rows,Y,np.abs(P[:,I,0]).max(1)); q2,_=surface(np.clip(x*mm,-.72*W_,.72*W_),rows); low=smooth(rows,start+70,start+230); q=np.column_stack([x*mm,q[:,1],q[:,2]*(1-low)+q2[:,2]*low]); n=unit(n*(1-low)[:,None]+np.column_stack([x*mm/110.,0*x,0*x-1])*low[:,None]); y=q[:,1]; z=q[:,2]; close=smooth(-y,-(end+75.),-(end+12.)); lie=-(M.G.back(q[:,0],y)+o.get('gap',1.6)); ok=lie>-9e3; z=np.where(ok&(lie<9e3),z*(1-close)+np.minimum(z+30,lie)*close,z); z=z-free*o.get('uneven',1.2)*(1+np.sin(rows/60.+ph[2]))/2*(1-close); D=np.column_stack([q[:,0],y,z]); m=(y>=end-8)&(rows>=start+M.rng.rand()*o.get('stagger',30.)); D=D[m]; n=n[m]; D=np.column_stack([D[:,0],D[:,1],box(D[:,2],3)]); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(D,axis=0),axis=1))]
        T=unit(np.gradient(D,axis=0)); n=unit(n-(n*T).sum(1,keepdims=True)*T); W=np.cross(n,T); W=W*np.where(W[:,0]>0,-1,1)[:,None]      # to the right in the picture = her right
        wm=M.str.w[k]*mm*st[m]; big=max([M.beads.radii(b)[0] for b in beads]+[0])+.5; hw=wm*o.get('edge',1.25); hw=hw+np.maximum(big-hw,0)*smooth(d,d[-1]-85,d[-1]-60); out=smooth(d,0,14); dep=o.get('thick',3.2)*out*np.interp(d[-1]-d,[0,14],[.55,1]); lift=-.7+1.4*out; rr=R[m]; j=int(np.nonzero(rr>1180)[0][0]) if (rr>1180).any() else len(rr)-1; rr=np.where(np.arange(len(rr))<=j,rr,rr[j]+(d-d[j])/mm/lo)
        s=d[-1]-tail; B=[]
        for b in beads[::-1]: ry=M.beads.radii(b)[1]; s-=ry; B.append((b,s)); s-=ry+.3
        M.braid(D,n,W,k,wm,hw,dep,lift,B,tail,rows=(d,rr),step=o.get('step',13.))

def falling(M):
    """the braids beside the neck: from behind the ear down and over the shoulder onto the chest, as in the body picture from the front"""
    o,c,ol=M.o,M.c,M.ol; M.fade_=o.get('front_fade',(16,42))       # out of the dark of the painted hair
    for b in o['front']:
        gap=lambda y,b=b: b.get('gap',o.get('gap_front',3.4))+b.get('more',(0,1,0))[2]*np.exp(-((y-b.get('more',(0,1,0))[0])/b.get('more',(0,1,0))[1])**2)       # more=(height, half length, mm): further off the cloth there
        K=np.array(b['hang'],float); sg=np.sign(K[-1,0]); H,_=resample(K,3.); p=np.array(b['chest'],float)/3; X=ol.h('front',p[:,0]); Yc=M.reg.inv('front','body',p[:,1]); r=np.argsort(Yc); y=np.arange(min(Yc.max(),K[-1,1]-14),Yc.min(),-3.); x=np.interp(y,Yc[r],X[r]); z=M.G.front(x,y)+gap(y); D=np.r_[H,np.column_stack([x,y,z])]; D,_=resample(D,3.)
        for _ in range(8):
            D=ease(D,6); F=M.G.front(D[:,0],D[:,1])+gap(D[:,1]); U=M.G.top(D[:,0],D[:,2])+gap(D[:,1]); inside=(D[:,2]<F)&(D[:,1]<U)&(np.arange(len(D))>6); dz,dy=F-D[:,2],U-D[:,1]; D[:,2]+=np.where(inside&(dz<=dy),dz,0); D[:,1]+=np.where(inside&(dz>dy),dy,0)
        D=ease(D,3); D,_=resample(D,3.); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(D,axis=0),axis=1))]; T=unit(np.gradient(D,axis=0)); a=np.radians(np.interp(d,[0,60,130],[b.get('turn',35)*sg,b.get('turn',35)*sg,0])); g_=M.G.front(D[:,0]+5,D[:,1])-M.G.front(D[:,0]-5,D[:,1]); on_=int(np.argmax(D[:,1]<K[-1,1]-16)); g_=box(np.where(np.abs(g_)<14,g_/10,0.),4)*smooth(d,d[on_]+5,d[on_]+40); W=np.column_stack([np.cos(a),0*a,-np.sin(a)+g_]); W=unit(W-(W*T).sum(1,keepdims=True)*T); N=np.cross(T,W); on=int(np.argmax(D[:,1]<K[-1,1]-16)); wm=np.full(len(D),M.str.w[b['strip']]*.21927*b.get('wide',1.12)); hw=np.maximum(wm*o.get('edge',1.25),max([M.beads.radii(n if isinstance(n,str) else n[0])[0] for n in b.get('beads',())]+[0])+.5); dep=o.get('thick',3.2)*np.interp(d[-1]-d,[0,14],[.6,1.])*b.get('round',1.2)*np.interp(d,[d[on_],d[on_]+40],[1.,.68]); lift=np.interp(d,[max(d[on]-10,0),d[on]+25],[0,.4]); B=[]
        for n in b.get('beads',()): yb=float(M.reg.inv('front','body',np.array([M.beads.lib[n][2]/3 if isinstance(n,str) else 0]))[0]) if isinstance(n,str) else n[1]; n=n if isinstance(n,str) else n[0]; k=np.arange(len(D))>=on; B.append((n,float(np.interp(-yb,-D[k,1],d[k]))))
        print('braid over the shoulder: x at top/shoulder/end',D[0,0].round(),D[on].round(),D[-1].round(),'length',d[-1].round(),'beads at',[(n,round(s)) for n,s in B]); M.braid(D,N,W,b['strip'],wm,hw,dep,lift,B,b.get('tail',12.),row0=b.get('row',690.),cols=(-1,-.62,-.22,.22,.62,1),lens=d[on]+10,flip=b.get('flip',sg<0),shade=.72,slope=True,step=o.get('step_front',10.5))

def sides(M):
    """behind the ear, between the back and the front ones: down behind the shoulder"""
    o=M.o; kept={}
    for b in o.get('sides',()):
        K=np.array(b['hang'],float); D,_=resample(K,3.)
        for _ in range(6): D=ease(D,6); B_=-(M.G.back(D[:,0],D[:,1])+o.get('gap',1.6)); U=M.G.top(D[:,0],D[:,2])+o.get('gap',1.6); inside=(D[:,2]>B_)&(B_<9e3)&(D[:,1]<U)&(np.arange(len(D))>6); D[:,2]=np.where(inside,B_,D[:,2])
        D=ease(D,4); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(D,axis=0),axis=1))]; T=unit(np.gradient(D,axis=0)); sg=np.sign(K[0,0]); a=np.radians(np.interp(d,[0,110,170],b.get('turn',(60,40,10)))); N=np.column_stack([np.sin(a)*sg,0*a,-np.cos(a)]); N=unit(N-(N*T).sum(1,keepdims=True)*T); W=np.cross(N,T); W=W*np.where(W[:,0]*-1+W[:,2]*.3>0,1,-1)[:,None]; wm=np.full(len(D),M.str.w[b['strip']]*.21927*b.get('wide',1.12)); hw=np.maximum(wm*o.get('edge',1.25),max([M.beads.radii(n)[0] for n in b.get('beads',())]+[0])+.5); free=int(np.argmax(-(M.G.back(D[:,0],D[:,1])+7.)<D[:,2])) or len(D)-1; out=smooth(d,0,14); dep=o.get('thick',3.2)*out*np.interp(d[-1]-d,[0,14],[.55,1]); s=d[-1]-b.get('tail',13.); B=[]
        for n in b.get('beads',())[::-1]: ry=M.beads.radii(n)[1]; s-=ry; B.append((n,s)); s-=ry+.3
        kept[b.get('name')]=M.braid(D,N,W,b['strip'],wm,hw,dep,0*out,B,b.get('tail',13.),lens=d[free],cols=(-1,-.62,0,.62,1),row0=b.get('row',690.),flip=sg<0,shade=.4,share=kept.get(b.get('like')),step=o.get('step',13.))

def core(M):
    """the dark inside of the hanging hair, seen between the braids"""
    o=M.o; Y,th,P,_=M.path; a,b=o.get('core',(690.,1560.)); mm=.21927; q=np.linspace(a,b,o.get('core_rows',17)); J=np.unique(np.linspace(0,len(th)-1,o.get('core_cols',33)).round().astype(int)); i=np.interp(q,Y,np.arange(len(Y))); k=i.astype(int).clip(0,len(Y)-2); f=(i-k)[:,None,None]; D=P[k][:,J]*(1-f)+P[k+1][:,J]*f; zc=M.reg.world(np.column_stack([0*q,q,M.S.at(np.minimum(q,1250.))[4]]))[:,2]; C=np.stack([0*q,D[:,:,1].mean(1),zc],-1)[:,None]; v=(D-C)*[1,0,1]; r=np.linalg.norm(v,axis=-1,keepdims=True); D=D-v/np.maximum(r,1)*o.get('inside',5.); D[0]=C[0]+(D[0]-C[0])*[.45,1,.45]+[0,3,0]
    lie=-(M.G.back(D[...,0],D[...,1])+2.5); rear=(np.cos(th[J])<-.2)[None]&(lie<9e3)&(np.abs(D[...,0])<75); D[...,2]=np.where(rear,np.minimum(D[...,2],lie),D[...,2]); h,n=D.shape[:2]; bx=o['core_box']; l,t,r_,bt=bx; H,Wd=bt-t,r_-l
    ring=np.r_[0,np.cumsum(np.linalg.norm(np.diff(D[h//3],axis=0),axis=1))]; ring-=ring[-1]/2; L=np.linalg.norm(np.diff(D,axis=0),axis=-1).max(1); vv=np.r_[0,np.cumsum(L)]/L.sum(); u=np.linspace(0,1,n); uv=np.stack([np.broadcast_to(l+1+u[None]*(Wd-2),(h,n)),np.broadcast_to(t+1+vv[:,None]*(H-2),(h,n))],-1)
    py,px=np.meshgrid((np.arange(H)+.5-1)/(H-2),(np.arange(Wd)+.5-1)/(Wd-2),indexing='ij'); row=np.interp(py,vv,q); ar=np.interp(px,u,ring); th_=np.interp(px,u,th[J]); half=ring[-1]; back=half-np.abs(ar); g=np.where(ar>0,ar-half,ar+half)/9.2+.5; j=np.floor(g).astype(int); s=(g-j-.5)*2*1.12; col=np.zeros((H,Wd,3)); reach=np.ones((H,Wd)); ends=np.zeros((H,Wd)); rs=np.random.RandomState(3); no=[0,1,2,4,5,6,8]
    for v_ in np.unique(j):
        m=j==v_; c_=M.str.read(no[(v_*3)%len(no)],row[m]+37*(v_%5),s[m]); col[m]=c_[...,:3]; reach[m]=np.where(s[m]<0,c_[...,3],c_[...,4]); ends[m]=b-4-rs.rand()*55
    col*=o.get('core_dim',.45); fin=smooth(row,b-240,b-70)*(back<72); reach=reach+(1.35-reach)*(1-fin); cap=np.sqrt(np.clip(1-((30-(ends-row))/30).clip(0,1)**2,0,1)); al=np.where(row>ends,0,smooth(reach*cap-np.abs(s),-.06,.06)); al=np.where(back<72,al,1.); M.paint(bx,np.concatenate([col,255*al[...,None]],-1)); tr=grid(h,n); p=D.reshape(-1,3); nn=normals(p,tr); outw=(D-C).reshape(-1,3)*[1,0,1]
    if (nn*outw).sum(1).mean()<0: tr=tr[:,::-1]; nn=normals(p,tr)
    M.m.add('Hair',p,tr,uv.reshape(-1,2),M.weights(p),nn); M.tri+=len(tr)

def skirt(M):
    """beside the neck, behind the single braids: a dark braided layer that closes the hair between ear, neck and shoulder, joins the hair at the back and starts under the painted hair (so its end is not seen)"""
    o=M.o; S=[(y,np.array(p,float)) for y,p in o['skirt']]; Yk=np.array([y for y,_ in S]); Q=np.stack([p for _,p in S]); n=o.get('skirt_cols',11); rows=o.get('skirt_rows',9); e=3; k=np.arange(-30,31); g=np.exp(-(k/9.)**2/2); g/=g.sum()
    def ring(y):
        """x, z of the columns at the height y; the edge furthest out keeps its place in the picture"""
        i=np.clip(np.interp(-y,-Yk,np.arange(len(Yk))),0,len(Yk)-1.001); a=int(i); p=Q[a]*(1-(i-a))+Q[a+1]*(i-a); q,_=resample(p,n=121); q=np.pad(q,((30,30),(0,0)),mode='edge'); q[:30]=2*q[30]-q[60:30:-1]; q[-30:]=2*q[-31]-q[-32:-62:-1]; return np.column_stack([np.convolve(q[:,j],g,'valid') for j in(0,1)])
    top=ring(Yk[0]); base=ring(Yk[-1]); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(base,axis=0),axis=1))]; ie=int(base[:,0].argmax()); nf=n//2+1; pick=np.r_[np.interp(np.linspace(0,d[ie],nf),d,np.arange(121)),np.interp(np.linspace(d[ie],d[-1],n-nf+1),d,np.arange(121))[1:]]; u=np.r_[np.linspace(0,1,nf),np.linspace(0,1,n-nf+1)[1:]]
    at=lambda y: np.stack([np.interp(pick,np.arange(121),ring(y)[:,j]) for j in(0,1)],-1); b=at(Yk[-1]); b2=at(645.); end=M.G.top(b[:,0],b[:,1])-7.; front=np.arange(n)<nf; end=np.where(front&(b2[:,0]<61),640.,np.clip(end,o.get('skirt_end',604.),646.)); t=np.linspace(0,1,rows); H=Yk[0]-end; P=np.zeros((rows,n,3))
    for j in range(n):
        for i in range(rows): y=Yk[0]-H[j]*t[i]; q=at(y)[j]; P[i,j]=(q[0],y,q[1])
    assert M.slot*M.W<=M.box[2]-M.box[0]-150,'no room for the layer beside the neck'; l=M.box[0]+M.slot*M.W; bx=(l,M.box[1],M.box[2],M.box[3]); Hp,Wp=bx[3]-bx[1],bx[2]-bx[0]; long=float(H.mean()); wide=float(d[ie]); num=max(int(round(wide/o.get('skirt_pitch',8.4))),2)
    py,px=np.meshgrid((np.arange(Hp)+.5-1)/(Hp-2),(np.arange(Wp)+.5-1)/(Wp-2),indexing='ij'); v=np.clip(px,0,1)*(num-.5); j=v.astype(int); s=(v-j-.5)*2*o.get('skirt_close',.95); col=np.zeros((Hp,Wp,3)); no=o.get('skirt_strips',[4,2,8,0,5,6]); al=np.ones((Hp,Wp))
    for w in range(num):       # the last braid is the first one again
        m=j==w; w_=w%(num-1); row=690+py[m]*long/.21927/1.08+61*w_; c=M.str.read(no[w_%len(no)],row,s[m]); a=np.clip(s[m],-c[...,3]*.93,c[...,4]*.93); c2=M.str.read(no[w_%len(no)],row,a); r_=np.where(s[m]<0,c[...,3],c[...,4]); gap=smooth(np.abs(s[m])/np.maximum(r_,.1),.8,1.12); col[m]=c2[...,:3]*(1-.7*gap)[...,None]
    col*=(o.get('skirt_dim',.66)*(1-.4*(1-smooth(px,.0,.5/(num-.5)))))[...,None]; M.paint(bx,np.concatenate([col,255*al[...,None]],-1)); M.slot=o['slots']
    uv=lambda u: np.stack([np.broadcast_to(l+1+u[None]*(Wp-2),(rows,len(u))),np.broadcast_to(bx[1]+1+t[:,None]*(Hp-2),(rows,len(u)))],-1).reshape(-1,2); half=.5/(num-.5)
    for sg in(-1,1):
        p=(P*[sg,1,1]).reshape(-1,3); tr=grid(rows,n); nn=normals(p,tr); c=np.stack([0*P[...,0]+58*sg,P[...,1],0*P[...,2]-72],-1).reshape(-1,3); outw=((p-c)*[1,0,1]*nn).sum(1).mean()
        if outw<0: tr=tr[:,::-1]; nn=normals(p,tr)
        # two sheets that meet at the outer edge in the middle of the same braid: the one behind goes on from there, not mirrored
        for J_,u_ in((np.arange(nf),u[:nf]),(np.arange(nf-1,n),half+(1-half)*np.r_[0,u[nf:]])): I=(np.arange(rows)[:,None]*n+J_).ravel(); tr_=grid(rows,len(J_)); tr_=tr_[:,::-1] if outw<0 else tr_; M.m.add('Hair',p[I],tr_,uv(u_),M.weights(p[I]),nn[I]); M.tri+=len(tr_)
    print('layer beside the neck: ends at',end.round(),'mm, length of the edge',round(wide),'mm,',num,'braids')

def build(model,reg,S,path):
    M=Maker(model,reg,S,path); o=M.o; M.box=o['box']; M.W=(M.box[2]-M.box[0])//o['slots']; core(M); hanging(M); sides(M); falling(M); 'skirt' in o and skirt(M); model.spare_=M.tri-o.get('was',M.tri); print(f'braids: {M.n}, {M.tri} triangles, {M.slot} of {o["slots"]} places on the skin, {M.W} px wide',flush=True)
