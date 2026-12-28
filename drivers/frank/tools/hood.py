"""One hood of hair: crown, sides and back of the head as a single smooth surface with a single place on the skin (long hair, driver shell.grown.hood=dict(...)).

Before, the crown belonged to the head (grown hair), sides and back to a free shell in front of it: where the shell came out of the head there was a step in the outline, and which picture painted a place depended on
the normal there: over every bump it changed back and forth, strands zigzagged. Here one envelope is laid around both, and which picture speaks depends on the PLACE only: every region from one picture, the seams run
where both pictures agree best (smallest difference), the neighbour is pulled along so that the strands meet."""
from surface import *
from project import fragments,inpaint
from skin import read,matte,classes,strands,fblur,soft,shrink,grow

class Frame:
    """coordinates around the head: th = angle (0 front, + his left), v = px down along the hair from the crown (a sphere above row Y, straight below)"""
    def __init__(self,reg,Y=400.):
        self.reg=reg; c=self.c=reg.c; S=self.S=reg.mane[0].S; self.Y=Y; self.zc=float(S.at(np.array([Y]))[4][0]); self.V=1.; r=np.array([S.point(np.array([a]),np.array([Y+1]))[0] for a in(np.pi/2,-np.pi/2,np.pi)]); self.V=float(np.pi/2*np.mean([np.hypot(q[0],q[2]-self.zc) for q in r]))
    def axis(self,row): return self.S.at(np.clip(np.maximum(row,self.Y),0,self.S.bottom))[4]
    def of(self,D):
        """portrait points -> th, v, r"""
        x,y,z=D.T; up=np.maximum(self.Y-y,0); zc=self.axis(y); q=np.hypot(x,z-zc); r=np.hypot(q,up); return np.arctan2(x,z-zc),np.where(y<self.Y,np.arctan2(q,up)/(np.pi/2)*self.V,self.V+y-self.Y),r
    def at(self,th,v,r):
        p=np.minimum(v/self.V,1)*np.pi/2; row=np.where(v<self.V,self.Y-r*np.cos(p),self.Y+v-self.V); q=r*np.sin(p); return np.stack([q*np.sin(th),row,self.axis(row)+q*np.cos(th)],-1)

def reach(F,parts,nth=720,step=2.,fill=True):
    """outermost hair in every direction (th, v), from the finished parts"""
    H=int((F.V+F.S.bottom-F.Y)/step)+2; Z=np.zeros((H,nth))
    for D,t in parts:
        a,b,c=D[t[:,0]],D[t[:,1]],D[t[:,2]]; L=np.maximum(np.maximum(np.linalg.norm(a-b,axis=1),np.linalg.norm(b-c,axis=1)),np.linalg.norm(c-a,axis=1)); K=np.clip(np.ceil(L/2.).astype(int),1,40)
        for k in np.unique(K):
            i=np.nonzero(K==k)[0]; u,w=[q.ravel() for q in np.meshgrid(np.arange(k+1)/k,np.arange(k+1)/k)]; on=u+w<=1.0001; u,w=u[on],w[on]; p=(a[i,None]*(1-u-w)[None,:,None]+b[i,None]*u[None,:,None]+c[i,None]*w[None,:,None]).reshape(-1,3)
            th,v,r=F.of(p); j=np.floor((th+np.pi)/(2*np.pi)*nth).astype(int)%nth; l=np.clip(np.rint(v/step).astype(int),0,H-1); np.maximum.at(Z,(l,j),r)
    if not fill: return Z,step
    m=(Z>0).astype(np.float32); W=lambda a: np.concatenate([a[:,-60:],a,a[:,:60]],1); A,B=W(Z).astype(np.float32),W(m)
    for s in(1,2,4,8,16): a,b=fblur(A*B,s),fblur(B,s); A=np.where(B>.5,A,a/np.maximum(b,1e-6)); B=np.maximum(B,(b>.02)*1.)
    return A[:,60:-60],step

def pictures(reg):
    """hair colours of every picture and where a point of the surface lies in it"""
    import rear; c=reg.c; h=reg.head; rv=rear.get(reg); V={}
    from scipy.ndimage import distance_transform_edt as edt
    def fill(d,m):
        """behind the ear and below the edge the hair goes on: mirrored at its border"""
        m=m>.5; q,(iy,ix)=edt(~m,return_indices=True); yy,xx=np.mgrid[0:m.shape[0],0:m.shape[1]]; ry,rx=(2*iy-yy).clip(0,m.shape[0]-1),(2*ix-xx).clip(0,m.shape[1]-1); good=m[ry,rx]&(q<70); full=m|good; a=np.where(m[...,None],d,d[ry,rx]); return inpaint(a.astype(np.float32),full.astype(np.float32))
    G={v:shrink(strands(c,v,h[v].data),3) for v in('front','left','back','34')}; G['rear']=shrink(((matte(c.name,'rear')>.75)&(rv.ok>.5)).astype(np.float32),11)
    for v in G: V[v]=fill(h[v].data,G[v])
    M={v:matte(c.name,v) for v in V}; P={'front':lambda D:(D[:,0]+c.skull_axis,D[:,1]),'left':lambda D:(D[:,2],srow(c,D[:,1],D[:,2])),'back':lambda D:(c.back_axis-D[:,0],curve(D[:,1],c.rear_y)),'34':lambda D:tuple(np.asarray(reg.ob34(-np.abs(D[:,0]),D[:,1],D[:,2])).T[:2]),'rear':lambda D: rv(D)}
    return V,M,P,{v:g.astype(np.float32) for v,g in G.items()}

def cut(cost):
    """cheapest way from top to bottom through a table (row, place), one step sideways per row at most"""
    H,W=cost.shape; A=cost.copy(); B=np.zeros((H,W),int)
    for i in range(1,H):
        p=np.pad(A[i-1],1,constant_values=1e18); c=np.stack([p[:-2],p[1:-1],p[2:]]); k=c.argmin(0); B[i]=k-1; A[i]+=c[k,np.arange(W)]
    j=np.zeros(H,int); j[-1]=int(A[-1].argmin())
    for i in range(H-1,0,-1): j[i-1]=np.clip(j[i]+B[i,j[i]],0,W-1)
    return j

def panorama(F,S,step,reg,o,W=2160,out=None):
    """colours of the hair over direction and height: each region from ONE picture, neighbours pulled together at the seams"""
    import cv2
    c=reg.c; H=int(F.V+F.S.bottom-F.Y); nth=S.shape[1]; th=(np.arange(W)+.5)/W*2*np.pi-np.pi; g=np.meshgrid(th,np.arange(H)+.5); sr=lambda t,v: read(np.concatenate([S,S[:,:1]],1).astype(np.float32),np.mod(t+np.pi,2*np.pi)/(2*np.pi)*nth-.5,v/step); X=F.at(g[0].ravel(),g[1].ravel(),sr(g[0].ravel(),g[1].ravel())); V,M,P,G_=pictures(reg); x,y,z=X.T; real={}
    # towards the crown every picture runs out of rows (it sees the top edge-on): from phi=66 degrees upwards its rows are spread evenly over the arc up to the top
    p1=np.radians(o.get('phi',66.)); up=np.maximum(F.Y-y,1e-3); zr=z-F.zc; I={}
    for v,(dx,dz) in dict(left=(-1.,0.),rear=(-.616,-.788),back=(0.,-1.),front=(0.,1.)).items():
        u,w=P[v](X); d=np.abs(x) if v=='left' else np.maximum(x*dx+zr*dz,0.); m=matte(c.name,v)>.5; top=np.where(m.any(0),m.argmax(0),500); n0,n1=np.nonzero(top<(330 if v!='front' else 200))[0][[0,-1]]; top=np.interp(np.arange(len(top)),np.arange(n0,n1+1),top[n0:n1+1]); top=fblur(np.repeat(top[:,None].astype(np.float32),3,1),8)[:,1]; ph=np.where(y<F.Y,np.arctan2(d,up),np.pi/2); rad=np.hypot(d,up); t_=np.interp(np.clip(u,0,1253),np.arange(1254),top)+o.get('edge',7.)
        side=X.copy(); q1=rad*np.sin(p1)-d; side[:,1]=F.Y-rad*np.cos(p1); side[:,0]=x+(-np.sign(-x)*0 if v!='left' else np.where(x<0,-1,1)*q1)+(dx*q1 if v!='left' else 0); side[:,2]=z+(dz*q1 if v!='left' else 0); w1=P[v](side)[1]; t=np.clip(ph/p1,0,1); a=o.get('even',.62); nn=1+max((np.sin(p1)*p1*350/200-1),0)/(1-a); g=a*t+(1-a)*t**nn; rw=np.where(ph<p1,t_+np.maximum(w1-t_,1)*g,w); I[v]=read(V[v],u,rw).reshape(H,W,3); real[v]=read(G_[v],u,rw).reshape(H,W)
    pole=(1-smooth(np.arange(H,dtype=float),*[f_*F.V for f_ in o.get('pole',(.42,.5))]))[:,None,None].astype(np.float32); I['left']=I['left']*(1-pole)+I['rear']*pole      # around the top the side picture has nothing to say (edge-on)
    q=np.hypot(x,z-F.axis(y)).reshape(H,W)[:,:W//2].mean(1); half=W//2; deg=(np.arange(half)+.5)/W*360-180; rows=np.arange(H,dtype=np.float32)[:,None]
    fine=lambda a,s_: fblur(np.repeat(a[:,None].astype(np.float32),3,1),s_)[:,1]
    fine3=lambda a,s_: cv2.GaussianBlur(a.astype(np.float32),(1,0),sigmaX=1e-3,sigmaY=s_,borderType=cv2.BORDER_REPLICATE) if 0 else np.stack([fine(a[:,i_],s_) for i_ in range(a.shape[1])],1)
    # his right side (th -180..0): where the pictures change
    e1,e2,e3=[fine(np.interp(np.arange(H),*zip(*[(F.V+r_-F.Y,v) for r_,v in a_])),12) if isinstance(a_,(list,tuple)) else np.full(H,float(a_)) for a_ in(*o.get('at',(-115.,-160.)),o.get('front_at',-46.))]      # an angle, or [(row,angle),...]
    def meet(pa,pb,D,lam):
        """rows of both profiles (row, feature) that belong together: shift per row, half taken by either side, changing slowly (dynamic programming)"""
        H_=len(pa); r=np.arange(H_); off=np.arange(-D,D+1); cost=np.stack([np.abs(pa[np.clip(r-o_//2,0,H_-1)]-pb[np.clip(r-o_//2+o_,0,H_-1)]).mean(1) for o_ in off],1)+.02*np.abs(off)[None]; A=cost.copy(); B=np.zeros(A.shape,int)
        for k in range(1,H_):
            p=np.pad(A[k-1],1,constant_values=1e18); c_=np.stack([p[:-2]+lam,p[1:-1],p[2:]+lam]); q_=c_.argmin(0); B[k]=q_-1; A[k]+=c_[q_,np.arange(len(off))]
        o_=np.zeros(H_,int); o_[-1]=A[-1].argmin()
        for k in range(H_-1,0,-1): o_[k-1]=np.clip(o_[k]+B[k,o_[k]],0,len(off)-1)
        return off[o_],cost[r,o_].mean()
    def seam(name,a,b,e,hw):
        """left of e picture a, right of it picture b; the rows of both are pulled so far that light and dark strands meet on the seam"""
        n=int(hw/360*W); G=lambda i,s_: cv2.GaussianBlur(i,(0,0),s_); wrap=lambda i: np.concatenate([i[:,-W//4:],i,i[:,:W//4]],1); A,B=wrap(a).astype(np.float32),wrap(b).astype(np.float32); f=[]
        for i in(A,B): l=i.mean(-1); l1=G(l,1.6); m_=G(l,28); s_=np.sqrt(G((l1-m_)**2,28))+5; f.append(np.stack([(l1-m_)/s_,(G(l,5)-m_)/s_],-1))
        best=None
        for q in np.arange(-o.get('search',9.),o.get('search',9.)+.1,1.):
            k=np.rint((e+q+180)/360*W-.5).astype(int)+W//4; ha,hb=[np.stack([g_[np.arange(H),k+i_] for i_ in range(-2,3)]).mean(0) for g_ in f]; d,cst=meet(ha,hb,int(o.get('pull',44)),o.get('stiff',.35)); cst+=.004*abs(q)
            if best is None or cst<best[0]: best=(cst,q,k,d)
        cst,q,k,d=best; d=fine(d.astype(float),o.get('even_rows',5.)); off=np.arange(-n,n+1,dtype=np.float32); t=1-smooth(np.abs(off)/n,.08,1.); yy=np.repeat(rows,2*n+1,1); kf=((e+q+180)/360*W-.5+W//4).astype(np.float32); xx=kf[:,None]+off[None]; take=lambda i,sh: cv2.remap(i,xx,(yy+sh).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a2=take(A,-d[:,None]/2*t[None]); b2=take(B,d[:,None]/2*t[None]); g_=o.get('feather',3.)+(o.get('top_feather',28.)*(1-smooth(rows,.5*F.V,.85*F.V)) if name.endswith('front') else 0*rows); print(f'hood: seam {name}: {q:+.0f} degrees, profiles differ by {cst:.2f}, rows pulled by {np.abs(d).mean():.0f} px, at most {np.abs(d).max():.0f}'); return mix(a2,b2,smooth(off[None]/g_,-1,1)),e+q,n
    def level(front):
        """the front picture sees the crown in another light: up there it is as bright as its neighbour at the seam, towards the middle of the front it keeps its own brightness"""
        f_=front[:,:half]; k=np.rint((e3+180)/360*W-.5).astype(int); n=int(9/360*W); take=lambda a,lo: fine3(np.stack([a[np.arange(H),np.clip(k+i_,0,half-1)] for i_ in range(lo,lo+n)]).mean(0),30); r_=(take(I['rear'],-n)/np.maximum(take(f_,0),4)).clip(.55,1.6); v_=np.arange(H,dtype=float)
        w_=(1-smooth(deg[None]-e3[:,None],0,55)*smooth(v_,20,130)[:,None])*(1-smooth(v_,.75*F.V,.95*F.V))[:,None]; out_=front.copy(); out_[:,:half]=f_*(1+(r_[:,None]-1)*w_[...,None]); return out_
    def side(back,front,name):
        front=level(front); q1=seam(name+' rear|left',I['rear'],I['left'],e1,o.get('band',(20.,16.))[0]); q2=seam(name+' back|rear',back,I['rear'],e2,o.get('band',(20.,16.))[1]); q3=seam(name+' left|front',I['left'],front,e3,14.); D_=np.broadcast_to(deg[None],(H,half)); R=np.where((D_<=q2[1][:,None])[...,None],back[:,:half],np.where((D_<=q1[1][:,None])[...,None],I['rear'][:,:half],np.where((D_<=q3[1][:,None])[...,None],I['left'][:,:half],front[:,:half]))).astype(np.float32)
        for m_,e,n in(q1,q2,q3):
            u=(np.arange(half)[None]-((e+180)/360*W-.5)[:,None]+n).astype(np.float32); v_=cv2.remap(m_,u,np.repeat(rows,half,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); on=(u>=0)&(u<=2*n); R[on]=v_[on]
        return R
    C=np.concatenate([side(I['back'],I['front'],'right'),side(I['back'][:,::-1],I['front'][:,::-1],'left')[:,::-1]],1); return C,X,dict(I=I,e=(e1,e2,e3),left=V['left'],real=real)

def above(C,F,n,arc):
    """view of the crown from above, laid out by arc length: n px wide, arc = px of the head from the middle to the edge"""
    g=(np.arange(n)+.5)/n*2-1; a,b=np.meshgrid(g,g); v=np.hypot(a,b)*arc; th=np.arctan2(a,b); H,W=C.shape[:2]; return read(np.concatenate([C,C[:,:1]],1),np.mod(th+np.pi,2*np.pi)/(2*np.pi)*W-.5,np.clip(v-.5,0,H-1))

def waves(reg,part,size,strip=42.,shade=.45,start=440):
    """hair behind the ear straight from head_left, laid out like the picture: columns and rows of part=((column,row),(column,row)). Where ear or neck begin in the picture the strands beside them go on, mirrored and darker"""
    c=reg.c; d=reg.head['left'].data; (c0,r0),(c1,r1)=part; h=(strands(c,'left',d)>.5)&(matte(c.name,'left')>.8); from scipy.ndimage import minimum_filter1d as mn,uniform_filter1d as un
    R=np.arange(r0-30,r1+31); rim=np.full(len(R),1100.)
    for i,r in enumerate(R):
        off=un((~h[r]).astype(float),7)>.7; j=np.nonzero(off[start:1100])[0]; rim[i]=start+j[0]-3 if len(j) else 1100
    rim=np.minimum(rim,c1+60.); lo=mn(rim,9); s=fblur(np.repeat(lo[:,None].astype(np.float32),3,1),5.)[:,1]; rim=np.minimum(s,lo)-2.; W0,H0=size; u,v=np.meshgrid(c0+(np.arange(W0)+.5-2)/(W0-4)*(c1-c0),r0+(np.arange(H0)+.5-2)/(H0-4)*(r1-r0)); e=np.interp(v,R,rim); q=np.maximum(u-e,0); t=np.mod(q,2*strip); t=strip-np.abs(t-strip); print('hood: behind the ear from head_left, ear and neck begin at column',dict(zip(R[30::50].tolist(),rim[30::50].round().tolist()))); return read(d,np.where(q>0,e-t,u).ravel(),v.ravel()).reshape(H0,W0,3)*(1-shade*smooth(q,0,strip))[...,None],u,v

def tips(model,reg,F,D,t,k):
    """The outline of the hair as the pictures draw it, along the whole lower half: narrow upright plates with the picture on them, cut out along its own outline. hood.tips=dict(cards=[dict(v=picture, a=direction in degrees where the
    plate stands out: 0 front, 90 his left, 180 back, at=(x,y) place on the skin, size=(w,h), rows=(from,to), inn=, out= mm inwards/outwards, plate=1 it also covers the strip of the shell that this picture sees edge-on: it stands
    just in front of it; two=1 seen from both sides; twin=1 the same mirrored on the other side)])"""
    c=reg.c; mm=.27476; V,M,P,G=pictures(reg); Z,step=reach(F,[(D,t)],fill=False); H,nth=Z.shape; tg=(np.arange(nth)+.5)/nth*2*np.pi-np.pi; A=model.atlas; h=reg.head; yaw=dict(front=0.,back=180.,left=-90.,rear=-142.); yaw['34']=-float(getattr(c,'turn34',34.)); flood=lambda con,a: np.asarray(Image.fromarray((con*255).astype('uint8')).filter(ImageFilter.MaxFilter(3)))>0
    from PIL import Image,ImageFilter
    import rear; rv=rear.get(reg); N_=0
    for q in k['cards']:
        v=q['v']; (X0,Y0),(W0,H0)=q['at'],q['size']; r0,r1=q.get('rows',(430,955)); inn,out=q.get('inn',9.),q.get('out',13.); fine_=np.arange(r0,r1+1,5.); assert not A.mask[Y0:Y0+H0,X0:X0+W0].any(),f'the place of the tips ({v}) is taken'
        def line(a,mir):
            """by row: how far the hair reaches in this direction, and where the plate stands across it"""
            w=np.radians(a); d=np.array([np.sin(w),0,np.cos(w)]); e=[];l=[]; cam=np.radians(yaw[v]*(-1 if mir else 1)); view=np.array([np.sin(cam),0,np.cos(cam)]); near=np.abs(np.angle(np.exp(1j*(tg-w))))<np.radians(62)
            for y in fine_:
                r=Z[int(np.clip(round((F.V+y-F.Y)/step),0,H-1))]; ok=(r>0)&near
                if not ok.any(): e.append(np.nan); l.append(np.nan); continue
                X=F.at(tg[ok],np.full(ok.sum(),F.V+y-F.Y),r[ok]); pr=X[:,0]*d[0]+X[:,2]*d[2]; la=X[:,0]*view[0]+X[:,2]*view[2]; e.append(pr.max()); l.append(la[pr>pr.max()-(q.get('near',inn-1.5))/mm].max()+q.get('ahead',.8)/mm if q.get('plate') else la[pr.argmax()])
            e,l=np.array(e),np.array(l); ok=np.isfinite(e); s_=lambda a_: fblur(np.repeat(np.interp(fine_,fine_[ok],a_[ok])[:,None].astype(np.float32),3,1),q.get('even',5.))[:,1]; return d,view,s_(e),s_(l)
        if 'z' in q:      # a small lock at a fixed place: x=(from,to) px from the middle, z = column of head_left
            w=np.radians(q['a']); d=np.array([np.sin(w),0,np.cos(w)]); cam=np.radians(yaw[v]); view=np.array([np.sin(cam),0,np.cos(cam)]); inn,out=0.,(q['x'][1]-q['x'][0])*mm; e=np.full(len(fine_),float(q['x'][0])); l=np.full(len(fine_),float(q['z']))
        else:
            d,view,e,l=line(q['a'],0)
            if 'behind' in q: print('hood: plate',v,q['a'],'stands at column',l[::12].round(),'reaches',e[::12].round()); l=np.minimum(l,np.interp(fine_,*np.array(q['behind'],float).T))      # not further forward than this column of head_left: behind the ear
        mm_=(inn+out)/W0; s=(np.arange(W0)+.5)*mm_-inn; yy=np.linspace(r0,r1,H0); E=np.interp(yy,fine_,e)[:,None]+s[None]/mm; L=np.interp(yy,fine_,l)[:,None]*np.ones((1,W0)); Dp=np.stack([E*d[0]+L*view[0],np.repeat(yy[:,None],W0,1),E*d[2]+L*view[2]],-1).reshape(-1,3); u_,w_=P[v](Dp)
        if v=='rear' and q.get('edge',1):      # the fitted camera is squeezed at the far outline (a few pixels drawn out to centimetres, like wood grain): the plate hangs on the outline of the picture itself, s mm in or out of it
            from scipy.ndimage import percentile_filter as pf_
            on_=M[v]>.5; r_=np.nonzero(on_.sum(1)>40)[0]; col_=pf_(on_[r_].argmax(1).astype(np.float32),q.get('body',75),101,mode='nearest'); col_=fblur(np.repeat(col_[:,None].astype(np.float32),3,1),12)[:,1]; w_=np.repeat(np.median(w_.reshape(H0,W0),1)[:,None],W0,1).ravel(); print('hood: plate rear: rows of the picture',w_.min().round(),w_.max().round(),'outline',col_[::60].round()); u_=np.interp(w_,r_,col_)-np.tile(s,H0)/mm
        dat=rv.plate.data if v=='rear' else h[v].data; m=M[v]; hair=strands(c,v,dat)>.5 if v!='rear' else m>.9; solid=(m>.9)&hair; base=inpaint(dat,solid.astype(np.float32)); un=np.where((m>.3)[...,None],((dat-128.*(1-m[...,None]))/np.maximum(m[...,None],.3)).clip(0,235),base); un=base+(un-base)*np.clip((m[...,None]-.45)/.4,0,1); sat=(un[...,0]-un[...,2])/(un.mean(-1)+8.); un=base+(un-base)*np.where(m<k.get('sure',.995),smooth(sat,*k.get('grey',(.28,.48))),1.)[...,None]; un=np.where((grow(hair.astype(np.float32),7)>.5)[...,None]|(m<.9)[...,None],un,base)
        g_=lambda a_: read(a_,u_,w_).reshape(H0,W0,*a_.shape[2:]); al=(g_(m)>k.get('from',.4))&(g_(grow(hair.astype(np.float32),23))>.5); v_=np.linspace(0,1,H0)[:,None]; al=al&('z' in q)|al&(s[None]<-inn*.3+(out+inn*.3)*smooth(v_,0.,q.get('rise',.12))*(1-((v_-q.get('low',.72)).clip(0)/(1.02-q.get('low',.72)))**2)); al=al|((s[None]<-1.5)&(not q.get('plate'))&(v_<.93)&(g_(m)>.3)); lim_=q.get('reach'); al=al&(s[None]<np.interp(yy,*np.array(lim_,float).T)[:,None]) if lim_ else al; con=al&((s[None]<-2.) if 'z' not in q else (v_<.15))
        if q.get('fray'):      # the inner edge follows the strands: light ones reach further in than dark ones, no straight cut lies on the hair
            lu=g_(un.astype(np.float32)).mean(-1); b_=lambda a_,s_: fblur(np.repeat(a_[...,None].astype(np.float32),3,2),s_)[...,1]; n_=b_(lu,1.2)-b_(lu,9.); al=al&(s[None]+inn>q['fray']*(.5-n_/(2.2*np.sqrt(b_(n_*n_,14.))+1)).clip(0,1))
        for _ in range(260): con=al&flood(con,al)
        A.pixels[Y0:Y0+H0,X0:X0+W0,:3]=g_(un.astype(np.float32)).clip(0,255); A.pixels[Y0:Y0+H0,X0:X0+W0,3]=np.where(con,255,0); A.mask[Y0:Y0+H0,X0:X0+W0]=True; nr=q.get('points',14); yr=np.linspace(r0,r1,nr); sc=np.array([-inn,0,out]); uvp=np.stack(np.meshgrid(X0+.8+(sc+inn)/(inn+out)*(W0-1.6),Y0+.8+np.linspace(0,1,nr)*(H0-1.6)),-1).reshape(-1,2)
        for mir in range(1+int(bool(q.get('twin')))):
            if mir: d,view,e,l=line(-q['a'],1)
            E=np.interp(yr,fine_,e)[:,None]+sc[None]/mm; L=np.interp(yr,fine_,l)[:,None]-np.array([1.,.4,0] if q.get('lean') else [0,.35,1.])*q.get('bend',4.)/mm*(1 if q.get('plate') or q.get('lean') else 0); Q=np.stack([E*d[0]+L*view[0],np.repeat(yr[:,None],3,1),E*d[2]+L*view[2]],-1).reshape(-1,3); a_=np.arange(nr-1)[:,None]*3+np.arange(2); T=np.concatenate([np.stack([a_,a_+1,a_+3],-1).reshape(-1,3),np.stack([a_+1,a_+4,a_+3],-1).reshape(-1,3)]); W_=reg.world(Q); fn=np.cross(W_[T[:,1]]-W_[T[:,0]],W_[T[:,2]]-W_[T[:,0]]).sum(0); T=T if fn@view>0 else T[:,::-1]; n_=np.tile(unit((view*.55+d*.6+np.array([0,.2,0]))[None]),(len(Q),1))
            T=np.r_[T,T[:,::-1]] if q.get('two') else T; model.add('Ear',W_,T,uvp,c.shell.get('weights',6),n=n_); N_+=len(T); model.low.append(('Ear',{k_:np.array(model.parts[-1][1][k_]) for k_ in('pos','tris','uv','normal','W')}))      # shared.py takes everything called Ear from the low version
    print('hood: tips',len(k['cards']),'plates,',N_,'triangles')

def build(model,reg,out=None):
    c=reg.c; o=c.shell['grown']['hood']
    if o.get('nose'): import nose,importlib; importlib.reload(nose); c.nose_flank=o['nose']; nose.build(model,reg,out)
    if o.get('only'): return
    from scipy.ndimage import gaussian_filter as gf
    import cv2
    F=Frame(reg); idx={n:i for i,(n,_) in enumerate(model.parts)}; parts={n:model.parts[idx[n]][1] for n in('Portrait','Hair')}; D={n:reg.portrait(q['pos']*1000) for n,q in parts.items()}; Z,step=reach(F,[(D[n],parts[n]['tris']) for n in parts]); Hg,nth=Z.shape; pad=lambda a: np.concatenate([a[:,-90:],a,a[:,:90]],1); mm=.27476
    val=lambda A,t,v: read(np.concatenate([A,A[:,:1]],1).astype(np.float32),np.mod(t+np.pi,2*np.pi)/(2*np.pi)*A.shape[1]-.5,v*(A.shape[0]/(Hg*step))-.0)
    # where hair is, seen on the shell
    g=np.meshgrid((np.arange(nth)+.5)/nth*2*np.pi-np.pi,np.arange(Hg)*step); t0,v0=g[0].ravel(),g[1].ravel(); X=F.at(t0,v0,Z.ravel()); hl=strands(c,'left',reg.head['left'].data).astype(np.float32); hf=strands(c,'front',reg.head['front'].data).astype(np.float32); a0=np.abs(np.degrees(t0)); left=read(fblur(hl,2),X[:,2],srow(c,X[:,1],X[:,2])); front=read(fblur(hf,2),X[:,0]+c.skull_axis,X[:,1]); Mh=np.where(a0>112,1.,np.where(a0>50,np.maximum(left,X[:,1]<150),np.maximum(front,X[:,1]<110))).reshape(Hg,nth); sg=o.get('sigma',(8.,8.)); sg=(sg[1]/mm/step,sg[0]/95*57.3/360*nth); blur=lambda a,s_=sg: gf(pad(a).astype(np.float64),s_)[:,90:-90]
    k=blur(Mh); S=np.where(k>.02,blur(Z*Mh)/np.maximum(k,.02),Z)
    # width and back of the shell from the outlines of the pictures
    ys=np.arange(120,900,6.); bk=matte(c.name,'back')>.5; ff=matte(c.name,'front')>.5; lf=matte(c.name,'left')>.5
    def ends(m,rows,to): return np.array([(lambda q: (to(q[0]),to(q[-1])) if len(q) else (np.nan,np.nan))(np.nonzero(m[int(np.clip(round(r_),0,1253))])[0]) for r_ in rows])
    pb=ends(bk,curve(ys,c.rear_y),lambda q: c.back_axis-q); pf=ends(ff,ys,lambda q: q-c.skull_axis); pl=ends(lf,srow(c,ys,np.full(len(ys),300.)),lambda q: q)[:,0]
    def fit(S):
        q=F.at(t0,v0,S.ravel()); i=np.rint((q[:,1]-ys[0])/6).astype(int); k_=(i>=0)&(i<len(ys))&(Mh.ravel()>.5); A=np.full((3,len(ys)),-1e9); np.maximum.at(A[0],i[k_],q[k_,0]); np.maximum.at(A[1],i[k_],-q[k_,0]); np.maximum.at(A[2],i[k_],-q[k_,2]); return A[0],-A[1],-A[2]
    for turn in range(o.get('turns',4)):
        xl,xr,zb=fit(S)
        if turn==0:
            for i in range(20,len(ys),10): print('row',int(ys[i]),'his left: back %.1f front %.1f model %.1f'%(pb[i,0]*mm,pf[i,1]*mm,xl[i]*mm),'| his right: back %.1f front %.1f model %.1f'%(pb[i,1]*mm,pf[i,0]*mm,xr[i]*mm),'| back: left %.1f model %.1f'%(pl[i]*mm,zb[i]*mm))
        by=o.get('by_back',.7); wl_=by*pb[:,0]+(1-by)*pf[:,1]; wr_=by*pb[:,1]+(1-by)*pf[:,0]; go=lambda a: fblur(np.repeat(np.nan_to_num(a,nan=1.).astype(np.float32)[:,None],3,1),o.get('wave_mm',5.)/mm/6)[:,1]; kl=go(np.clip(wl_/xl,.85,1.15)); kr=go(np.clip(wr_/xr,.85,1.15)); kb=go(np.clip((F.zc-pl)/(F.zc-zb),.85,1.15))
        q=F.at(t0,v0,S.ravel()); f=lambda k: np.interp(q[:,1],ys,k)-1; s2=np.sin(t0)**2; K=1+np.where(t0>0,f(kl),f(kr))*s2+np.where(np.cos(t0)<0,f(kb),0)*(1-s2); S=S*mix(np.ones((K.size,1)),K[:,None],smooth(q[:,1],130,200)*(Mh.ravel()>.3))[:,0].reshape(S.shape); S=np.where(Mh>.3,blur(S,(1.5,2.)),S)
    xl,xr,zb=fit(S); ok_=slice(12,125); print('hood: outline after fitting, mm mean/worst: his left %.1f/%.1f, his right %.1f/%.1f, back %.1f/%.1f'%sum(((np.nanmean(np.abs(a-b)[ok_])*mm,np.nanmax(np.abs(a-b)[ok_])*mm) for a,b in((xl,pb[:,0]),(xr,pb[:,1]),(zb,pl))),()))
    C,XC,inf=panorama(F,S,step,reg,o)
    ch,_=reach(F,[(D['Hair'],parts['Hair']['tris'])],fill=False); from scipy.ndimage import distance_transform_edt as edt; ed=edt(pad(ch>0),sampling=(step*mm,360/nth/57.3*95))[:,90:-90]      # mm to the edge of the free hair
    # relief: light strands lie higher
    H,W=C.shape[:2]; L=C.mean(-1); w3=np.concatenate([L[:,-200:],L,L[:,:200]],1); b1,b2=o.get('band_mm',(2.,9.)); e=(cv2.GaussianBlur(w3,(0,0),b1/mm)-cv2.GaussianBlur(w3,(0,0),b2/mm)); e/=np.sqrt(cv2.GaussianBlur(e*e,(0,0),60))+2; E=(np.clip(e,-2,2)*o.get('relief',.8)/mm)[:,200:-200]; E*=smooth(np.arange(H),60,160)[:,None]
    fr=np.array(o.get('front',[(0,850),(60,850),(150,790),(250,755),(330,730),(400,690),(480,655),(560,620),(700,640),(960,680)]),float); lim=lambda y: np.interp(y,fr[:,0],fr[:,1])
    def weight(P_,soft_,shift=0.):
        """1 = belongs to the hood: behind the front line (column of head_left by row); 0 = stays as it is"""
        x,y,z=P_.T; return 1-smooth(z-lim(y)-shift,-soft_,0.)
    # shape: both layers move with the outermost one, so nothing stands out any more where the free hair begins
    AL={}; z_front=lambda P_: smooth(P_[:,2],o.get('neck',470.),o.get('neck',470.)+40)
    Rz=S+cv2.resize(E.astype(np.float32),(nth,Hg),interpolation=cv2.INTER_AREA); GX=F.at(t0,v0,Rz.ravel()).reshape(Hg,nth,3); wide=np.concatenate([GX[:,-2:],GX,GX[:,:2]],1); nrm=np.cross(np.gradient(wide,axis=1),np.gradient(wide,axis=0))[:,2:-2]; nrm/=np.maximum(np.linalg.norm(nrm,axis=2,keepdims=True),1e-6); nrm*=np.sign((nrm*(GX-np.array([0,F.Y,F.zc]))).sum(-1,keepdims=True)); nrm=nrm*np.array([1,-1,1])
    for n,q in parts.items():
        th,v,r=F.of(D[n]); zz=val(Z,th,v); ss=val(S,th,v); ee=val(E,th,v); d=np.maximum(zz-r,0)*mm; y=D[n][:,1]
        w=weight(D[n],o.get('soft_mm',14.)/mm,-o.get('shape_back',6.)/mm)*smooth(val(blur(Mh,(3,3)),th,v),.45,.85)*((d<o.get('deep',16.))|(val(ed,th,v)<14)&(d<26))
        # below the ear the free hair turns inwards to the neck at its front edge: that edge stays, or a gap opens behind the ear
        w=w*np.isin(np.arange(len(w)),q['tris']); e_=val(ed,th,v); low=smooth(y,o.get('dive',(470.,520.))[0],o.get('dive',(470.,520.))[1]); w=w*(1-low*(1-smooth(e_,*o.get('dive_mm',(3.,14.))))) if n=='Hair' else w*(1-low*(z_front(D[n])))
        rad_=unit(np.column_stack([D[n][:,0],np.minimum(D[n][:,1]-F.Y,0),D[n][:,2]-F.axis(y)])*np.array([1,-1,1])); AL[n]=np.column_stack([(unit(q['normal'])*rad_).sum(1),np.abs(unit(q['normal'])[:,0]),unit(q['normal'])[:,2]])
        if n=='Portrait': up_=1-smooth(y,*o.get('lift_to',(415.,450.))); d2=np.minimum(d,o.get('under',.7)+np.maximum(e_-o.get('lap',5.),0)*1.2)*up_+np.maximum(d,np.where(e_>1.5,o.get('deeper',2.),0))*(1-up_)      # above the ear it comes up to the edge of the free hair, below it stays well behind
        else: d2=np.minimum(d,3.)
        r2=r+w*(ss+ee-d2/mm-r); P2=F.at(th,v,np.maximum(r2,1.)); P2=np.where(w[:,None]>0,P2,D[n]); move=(P2-D[n])*np.array([1,-1,1])*mm/1000; print(f'hood: {n}: {int((w>.01).sum())} points, moved by {np.abs(r2-r)[w>.01].mean()*mm:.1f} mm, at most {np.abs(r2-r).max()*mm:.1f}, there',D[n][np.abs(r2-r).argmax()].round(0),'depth',d[np.abs(r2-r).argmax()].round(1)); q['pos']=(q['pos']+move).astype(q['pos'].dtype); k=(w*(d<1.5))[:,None]; nn=np.stack([val(nrm[...,i],th,v) for i in range(3)],-1); q['normal']=unit(mix(q['normal'],unit(nn),k[:,0])).astype(q['normal'].dtype); D[n]=np.where(w[:,None]>0,P2,D[n])
    # the inner side of the free hair stays inside of it
    if 'HairIn' in idx:
        from scipy.ndimage import minimum_filter as mf
        q=model.parts[idx['HairIn']][1]; Di=reg.portrait(q['pos']*1000); nz,_=reach(F,[(D['Hair'],parts['Hair']['tris'])],fill=False); nz=mf(np.where(nz>0,nz,9e3),(5,5),mode=('nearest','wrap')); th,v,r=F.of(Di); lim_=val(np.minimum(nz,2e3),th,v)-o.get('inside',2.)/mm; r2=np.minimum(r,np.maximum(lim_,1.)); P2=F.at(th,v,r2); print(f'hood: HairIn: {int((r2<r-.01).sum())} points moved in by up to {(r-r2).max()*mm:.1f} mm'); q['pos']=(q['pos']+(P2-Di)*np.array([1,-1,1])*mm/1000).astype(q['pos'].dtype)
    if 'tuck' in o:      # behind the ear the skin lay a millimetre in front of the hair (a smooth brown patch between ear and hair) and on his left it stood out 12 mm further than on the right: it goes under the hair there. mm in the model: z=(full,none), y=(full,none), gap=
        g_=o['tuck']; hp=parts['Hair']['pos']*1000; q=parts['Portrait']; p_=q['pos']*1000; cell=lambda a: np.column_stack([(a[:,2]+80)*2,(640-a[:,1])*2])
        for sg in(-1,1):
            t=parts['Hair']['tris']; t=t[((hp[t,0]*sg>30)&(hp[t,2]>-79)&(hp[t,2]<18)&(hp[t,1]>545)&(hp[t,1]<638)).all(1)]; e1_=hp[t[:,1]]-hp[t[:,0]]; e2_=hp[t[:,2]]-hp[t[:,0]]; t=t[np.cross(e1_,e2_)[:,0]*sg>0]; X_=np.full((200,200),-1e9)
            for fx,fy,tri,s1,w1 in fragments(cell(hp),t): np.maximum.at(X_,(fy,fx),(hp[tri[:,0],0]*(1-s1-w1)+hp[tri[:,1],0]*s1+hp[tri[:,2],0]*w1)*sg)
            on=X_>0; from scipy.ndimage import distance_transform_edt as edt_; X_=X_[tuple(edt_(~on,return_distances=False,return_indices=True))]; lim_=gf(X_,2.)[((640-p_[:,1])*2).astype(int).clip(0,199),((p_[:,2]+80)*2).astype(int).clip(0,199)]-g_.get('gap',1.5)
            w=(1-smooth(p_[:,2],*g_['z']))*(1-smooth(p_[:,1],*g_['y']))*smooth(p_[:,1],560,575)*smooth(p_[:,2],-40,-32)*(p_[:,0]*sg>30); dx=np.minimum(lim_-p_[:,0]*sg,0)*w; print('hood: tuck, side',sg,int((dx<-.1).sum()),'points, at most %.1f mm'%-dx.min()); q['pos']=(q['pos']+np.column_stack([dx*sg,0*dx,0*dx])/1000).astype(q['pos'].dtype); D['Portrait'][:,0]+=dx*sg/mm; p_=q['pos']*1000
    # colour: every pixel of both layers from the same panorama
    at=model.atlas
    VL=inf['left']; hl2=fblur(shrink(hl,3),1.5)
    hl3=fblur(grow(hl,9),1.5)
    def colour(P_,old,al,part=None):
        th,v,r=F.of(P_); a0_=np.abs(np.degrees(th)); radial=smooth(al[:,0],*o.get('facing',(.3,.6)))*smooth(val(blur(Mh,(1.2,1.2)),th,v),.35,.7)*(1-smooth(P_[:,1],500,560)*smooth(val(nrm[...,2],th,v),.3,.55)); row=srow(c,P_[:,1],P_[:,2])
        # where head_left speaks (beyond the band of the seam) every pixel below the bend of the head reads it straight on: deeper than the shell, behind the ear, over the edge of the layers the strands run on
        dg=-a0_; vi=np.clip(v,0,H-1); s1_=np.interp(vi,np.arange(H),inf['e'][0]); s3_=np.interp(vi,np.arange(H),inf['e'][2]); bd=o.get('band',(20.,16.))[0]; mask_=read(hl2,P_[:,2],row); near_ear=(1-smooth(P_[:,2],625,640))*(1-smooth(row,520,560)); mask_=np.maximum(mask_,read(hl3,P_[:,2],row)*near_ear)
        k_=smooth(al[:,1],.25,.45)*smooth(mask_,.3,.7)*smooth(P_[:,1],425,465)*smooth(dg-s1_,bd*.6,bd)*(1-smooth(dg-s3_,-20,-14)); ff_=1-smooth(P_[:,1],*o.get('front_from',(420.,470.)))*smooth(al[:,2],*o.get('front_facing',(.15,.45))); radial=(np.maximum(radial,part) if part is not None else radial)*ff_; k_=k_*ff_      # below the ears what faces forwards keeps the front picture
        q=mix(read(np.concatenate([C,C[:,:1]],1),np.mod(th+np.pi,2*np.pi)/(2*np.pi)*W-.5,np.clip(v-.5,0,H-1)),read(VL,P_[:,2],row),k_); w=weight(P_,o.get('fade_mm',3.)/mm)*(k_+(1-k_)*radial)
        if o.get('debug'): return np.column_stack([w*255,k_*255,np.full(len(w),60.)]),np.ones(len(w))
        return mix(old,q,w),w
    if 'crown' in o:       # the top of the head gets a place of its own, laid out by arc length from the middle (before: a few pixels per centimetre)
        X0,Y0,W0,H0=o['crown']; assert not at.mask[Y0:Y0+H0,X0:X0+W0].any(),'the place of the crown is taken'; q=parts['Portrait']; t=q['tris']; th,v,r_=F.of(D['Portrait']); vm=o.get('crown_to',66.)/90*F.V; bf=o.get('crown_front',230.); px,py=v*np.sin(th),v*np.cos(th); d=(val(S,th,v)-r_)*mm; ok=(v<vm)&(py<bf)&(d<4)&(np.abs(px)<vm); nz_=np.stack([val(nrm[...,i],th,v) for i in range(3)],-1); e1_=q['pos'][t[:,1]]-q['pos'][t[:,0]]; e2_=q['pos'][t[:,2]]-q['pos'][t[:,0]]; fn=np.cross(e1_,e2_); m=np.nonzero(ok[t].all(1)&((fn*nz_[t].mean(1)).sum(1)>0))[0]; j,k=np.unique(t[m],return_inverse=True); n0=len(q['pos']); uvn=np.column_stack([X0+2+(px[j]+vm)/(2*vm)*(W0-4),Y0+2+(bf-py[j])/(bf+vm)*(H0-4)]); tt=k.reshape(-1,3)
        I_=np.zeros((H0,W0,3),np.float32); V_=np.zeros((H0,W0),np.float32); Q_=np.column_stack([q['uv'][j]*4096,D['Portrait'][j]]); olds=at.pixels[...,:3].astype(np.float32)
        for fx,fy,tri,s1,w1 in fragments(uvn,tt):
            a_=Q_[tri[:,0]]*(1-s1-w1)[:,None]+Q_[tri[:,1]]*s1[:,None]+Q_[tri[:,2]]*w1[:,None]; col,_w=colour(a_[:,2:5],read(olds,a_[:,0]-.5,a_[:,1]-.5),np.column_stack([np.ones(len(a_)),np.zeros(len(a_)),np.zeros(len(a_))])); I_[fy-Y0,fx-X0]=col; V_[fy-Y0,fx-X0]=1
        at.pixels[Y0:Y0+H0,X0:X0+W0,:3]=inpaint(I_,V_).clip(0,255); at.pixels[Y0:Y0+H0,X0:X0+W0,3]=255; at.mask[Y0:Y0+H0,X0:X0+W0]=True; t=t.copy(); t[m]=n0+tt; keep_=t; q.update(tris=t,pos=np.concatenate([q['pos'],q['pos'][j]]),normal=np.concatenate([q['normal'],q['normal'][j]]),W=np.concatenate([q['W'],q['W'][j]]),uv=np.concatenate([q['uv'],(uvn/4096).astype(q['uv'].dtype)])); D['Portrait']=np.concatenate([D['Portrait'],D['Portrait'][j]]); AL['Portrait']=np.concatenate([AL['Portrait'],AL['Portrait'][j]]); print('hood: crown',len(m),'triangles with a place of their own'); own_=m
    else: own_=np.zeros(0,int)
    own2=np.zeros(0,int)
    if 'behind_ear' in o:  # the free hair behind the ear is folded together on its skin (a few pixels per cm): a place of its own, laid out as seen from the side
        g_=o['behind_ear']; (c0_,r0_),(c1_,r1_)=g_['part']; q=parts['Hair']; got=[]; gone=[]
        for sg,(X0,Y0) in zip((-1,1),g_['at']):
            W0,H0=g_['size']; p_=D['Hair']; t=q['tris']; row=srow(c,p_[:,1],p_[:,2]); in_=(p_[:,2]>c0_)&(p_[:,2]<c1_)&(row>r0_)&(row<r1_)&(p_[:,0]*sg>0); e1_=q['pos'][t[:,1]]-q['pos'][t[:,0]]; e2_=q['pos'][t[:,2]]-q['pos'][t[:,0]]; fn=unit(np.cross(e1_,e2_)); m=np.nonzero(in_[t].all(1)&(fn[:,0]*sg>.2))[0]; assert not at.mask[Y0:Y0+H0,X0:X0+W0].any(),'the place behind the ear is taken'
            uvs=np.column_stack([X0+2+(p_[:,2]-c0_)/(c1_-c0_)*(W0-4),Y0+2+(row-r0_)/(r1_-r0_)*(H0-4)]); j,k=np.unique(t[m],return_inverse=True); tt=k.reshape(-1,3); I_=np.zeros((H0,W0,3),np.float32); V_=np.zeros((H0,W0),np.float32); hid=np.full((H0,W0),-1e9); nz2=np.zeros((H0,W0,3),np.float32); olds=at.pixels[...,:3].astype(np.float32); Q_=np.column_stack([q['uv'][j]*4096,p_[j],AL['Hair'][j]])
            for fx,fy,tri,s1,w1 in fragments(uvs[j],tt):
                a_=Q_[tri[:,0]]*(1-s1-w1)[:,None]+Q_[tri[:,1]]*s1[:,None]+Q_[tri[:,2]]*w1[:,None]; z_=a_[:,2]*sg; np.maximum.at(hid,(fy-Y0,fx-X0),z_); on=z_>hid[fy-Y0,fx-X0]-1e-6; col,_w=colour(a_[:,2:5],read(olds,a_[:,0]-.5,a_[:,1]-.5),a_[:,5:8],1.); I_[fy[on]-Y0,fx[on]-X0]=col[on]; nz2[fy[on]-Y0,fx[on]-X0]=a_[on,7:8]; V_[fy[on]-Y0,fx[on]-X0]=1
            nz2=fblur(inpaint(nz2,V_),2.)[...,0]; I_=inpaint(I_,V_)
            if 'waves' in g_:      # straight from the side picture; at the outer border as painted around it
                T_,u_,v_=waves(reg,g_['part'],g_['size'],**g_['waves']); I_=mix(I_,T_,smooth(u_-c0_,4,g_.get('join',22.))*smooth(v_-r0_,2,12)*(1-smooth(v_-r1_,-g_.get('join',22.),-4))*(1-smooth(nz2,*g_.get('forward',(.55,.8)))*smooth(v_,*g_.get('lobe',(625,655)))))      # below the lobe what faces forwards keeps the front picture
            at.pixels[Y0:Y0+H0,X0:X0+W0,:3]=I_.clip(0,255); at.pixels[Y0:Y0+H0,X0:X0+W0,3]=255; at.mask[Y0:Y0+H0,X0:X0+W0]=True; model.parts.append(('Ear',dict(tris=tt,pos=q['pos'][j].copy(),normal=q['normal'][j].copy(),W=q['W'][j].copy(),uv=(uvs[j]/4096).astype(q['uv'].dtype)))); gone.append(m);      # a part of its own and no points added to Hair: shared.py thins Hair as a regular grid (there it covers this area itself, parts called Ear are left out)
            print('hood: behind the ear',len(m),'triangles with a place of their own')
        own2=np.concatenate(gone); full_=q['tris']; q['tris']=np.delete(q['tris'],own2,0)
    for n,q in parts.items():
        uv=q['uv']*4096; t=np.delete(q['tris'],own_,0) if n=='Portrait' else full_ if n=='Hair' and len(own2) else q['tris']; w=weight(D[n],3/mm); t=t[(w[t].max(1)>0)]; new=at.pixels[...,:3].copy(); cnt=0
        for fx,fy,tri,s1,w1 in fragments(uv,t):
            P_=D[n][tri[:,0]]*(1-s1-w1)[:,None]+D[n][tri[:,1]]*s1[:,None]+D[n][tri[:,2]]*w1[:,None]; col,ww=colour(P_,at.pixels[fy,fx,:3].astype(np.float32),AL[n][tri[:,0]]*(1-s1-w1)[:,None]+AL[n][tri[:,1]]*s1[:,None]+AL[n][tri[:,2]]*w1[:,None],1. if n=='Hair' else None); i=ww>0; new[fy[i],fx[i]]=col[i].clip(0,255); cnt+=int(i.sum())
        at.pixels[...,:3]=new; print('hood:',n,cnt,'pixels painted')
    if 'waves' in o.get('behind_ear',{}):      # the head behind the ear carried the ear of the side picture: a skin-coloured fleck between ear and hair
        g_=o['behind_ear']; (c0_,r0_),(c1_,r1_)=g_['part']; W0,H0=g_['size']; T_,*_u=waves(reg,g_['part'],g_['size'],**g_['waves']); q=parts['Portrait']; p_=D['Portrait']; row=srow(c,p_[:,1],p_[:,2]); k0,k1=g_.get('head_to',(548,562)); t=q['tris']; t=t[((np.abs(p_[:,0])*mm>45)&(p_[:,2]<k1+8)&(p_[:,2]>c0_-20)&(row>r0_-5)&(row<625))[t].all(1)]; new=at.pixels[...,:3].copy()
        for fx,fy,tri,s1,w1 in fragments(q['uv']*4096,t):
            f_=lambda a: a[tri[:,0]]*(1-s1-w1)+a[tri[:,1]]*s1+a[tri[:,2]]*w1; z_,r_=f_(p_[:,2]),f_(row); w=(1-smooth(z_,k0,k1))*smooth(r_,r0_,r0_+10)*(1-smooth(r_,585,615)); col=read(T_.astype(np.float32),2+(z_-c0_)/(c1_-c0_)*(W0-4)-.5,2+(r_-r0_)/(r1_-r0_)*(H0-4)-.5); new[fy,fx]=mix(at.pixels[fy,fx,:3].astype(np.float32),col,w).clip(0,255)
        at.pixels[...,:3]=new
    if 'ear' in o:
        import ear,importlib; out is None or importlib.reload(ear); ear.behind(model,reg,o['ear'],out)
    if 'tips' in o: tips(model,reg,F,D['Hair'],full_ if len(own2) else parts['Hair']['tris'],o['tips'])
    if out is not None:
        from PIL import Image
        half=W//2; ov=lambda a,m: np.where((m<.5)[...,None],a*.45+np.array([110,0,110]),a)       # every picture on the panorama of his right side; violet = not real hair there (mirrored fill)
        sheet=np.concatenate([ov(inf['I'][v][:,:half],inf['real'][v][:,:half]) for v in('rear','left')]+[C[:,:half]],1).copy()
        for i,e in enumerate(inf['e']):
            for r_ in range(0,H,2): j=int((e[r_]+180)/360*W); [sheet.__setitem__((r_,slice(max(j+b_*half,0),j+b_*half+2)),(0,255,255)) for b_ in range(3) if 0<=j<half]
        Image.fromarray(sheet.clip(0,255).astype('uint8')).save(out/'out_sheet.png')
        for k,a in dict(C=C,top=above(C,F,900,450.)).items(): Image.fromarray(a.clip(0,255).astype('uint8')).save(out/f'out_{k}.png')
        np.savez_compressed(out/'out_map.npz',Z=Z.astype(np.float32),S=S.astype(np.float32),Mh=Mh,E=E.astype(np.float32))
