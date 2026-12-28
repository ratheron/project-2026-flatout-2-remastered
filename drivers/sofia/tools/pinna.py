"""The ear as a body (ear=dict(..., pinna=dict(...))). shell_() in ear.py gives a thin leaf: its rim is 1 mm thick, its front arm above the cheek is sunk into the head, its back gets no picture of its own.
Here: rim = a roll of radius `roll` px; the front arm of the rim stands out as far as head_front shows (`limb` = (column, row in head_left, distance from the middle in head_front)) and runs down onto the head; behind the rim the
bulge of the hollow = the relief of the front one cartilage (`thick` px) deeper; the lobe hangs free. The back of the ear and the skin behind it are painted from head_rear, the only picture that sees them: `camera` = affine camera of
that picture (B, o, t; mm to px), `rear` = outline of the back of the ear there: (row, edge towards the head, groove behind the rim, edge towards the face).
`edge` = (row, right, left): how far the head in front of the ears reaches to the side in head_front; what stands further out hides the front of the ear from diagonally in front"""
from surface import *
from ear import plate_,wall,outline as outline_,grid_ring,get
FRONT=(.2,.38,.52,.62,.7,.77,.83,.88,.93); OVER=(.95,.968,.982,.993,1.)      # rings of the front up to the crest; from there over the edge
BACK=(1.,.985,.96,.93,.895,.855,.81,.76,.70,.63,.54,.42)

def outline(reg,e):
    """how far the ear reaches to the side in head_front, by row. pinna=dict(sides=((row, right, left)...)): columns of its outer edge there (Sofia: braids stand out further than the ears, the mask of the picture does not know the ear)"""
    S=reg.c.ear_['pinna'].get('sides')
    if S is None: return outline_(reg,e)
    S=np.array(S,float); return lambda y: np.interp(y,S[:,0],(S[:,2]-S[:,1])/2)

def cheek(reg,d,t):
    """the head in front of the ears no wider than head_front shows it between the ears"""
    c=reg.c; Y,A,B=np.array(c.ear_['pinna']['edge'],float).T; used=np.isin(np.arange(len(d)),t); d=d.copy(); e=get(c); mv=[]
    for sg,E in((-1,A),(1,B)):
        k=used&(d[:,0]*sg>170)&(d[:,1]>Y[0]-30)&(d[:,1]<Y[-1]+30)&(d[:,2]>e.mid[0]-40)&(d[:,2]<730); a=np.abs(d[k,0]); y,z=d[k,1],d[k,2]; h=a-np.interp(y,Y,E); s=2.; new=a-h-s*np.log1p(np.exp(-h/s)); w=smooth(y,Y[0]-18,Y[0]+6)*(1-smooth(y,Y[-1]-6,Y[-1]+26))*smooth(z,e.mid[0]-30,e.mid[0]); m=(new-a)*w; d[k,0]+=sg*m; mv.append(m.min())
    for y_,z_,m_,r_ in c.ear_['pinna'].get('tuck',()): g=m_*np.exp(-((d[:,1]-y_)**2+(d[:,2]-z_)**2)/2/r_**2)*(np.abs(d[:,0])>200)*used; d[:,0]-=np.sign(d[:,0])*g      # tuck=((row, column, px, radius)...): a corner of the head in front of the ear goes in
    print('head in front of the ears taken in to head_front, right and left by at most',np.round(mv,1),'px'); return d

def contour(e,o):
    """edge of the ear: free part from the foot of the front arm over the top and the back to the front of the lobe, then the part on the cheek"""
    z,y,_=o['limb'][-1]; j=int(np.hypot(*(e.cheek-[z,y]).T).argmin()); q=e.cheek-e.mid; ch=e.mid+q*(1+o.get('forward',9.)*smooth(e.cheek[:,1],*o.get('forward_rows',(456,480)))*(1-smooth(e.cheek[:,1],*o.get('forward_end',(590,625))))/np.linalg.norm(q,axis=1))[:,None]; F=np.r_[ch[j:],e.free]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(F,axis=0),axis=1))]; n=len(e.cheek)-j; w=np.exp(-((l[:,None]-l[None])/o.get('round',7.))**2/2); w/=w.sum(1,keepdims=True); k=(1-smooth(np.abs(l-l[n]),18,40))*smooth(l,0,14); F=F+(w@F-F)*k[:,None]; return F,ch[:j+1]      # the part on the cheek reaches a little further forward, where the skin is smooth

def shell(reg,e,face,sg,around,rings=FRONT):
    """points, triangles, places, first point of the back, (grid of the back, share of the way from the seam to the root, places of its first rows in head_left). The seam runs along the crest of the rim: up to there head_left sees the ear, beyond it head_rear"""
    c=reg.c; o=c.ear_['pinna']; W=wall(face,sg); X=lambda z,y_: W(np.asarray(z)/3,np.asarray(y_)/3); mm=abs(1/c.scale[0]); s_=e.size*mm; R=o.get('roll',13.); th=o.get('thick',9.); free,chk=contour(e,o); nf=int(round(around*.72)); nc=around-nf
    def at_(L,n): l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]; x=np.linspace(0,l[-1],n); return np.stack([np.interp(x,l,L[:,k]) for k in(0,1)],1)
    P=np.r_[at_(free,nf),at_(chk,nc+2)[1:-1]]; full=np.where(np.arange(around)<nf,rings[-1],1.); f=np.asarray(rings)[:,None,None]/rings[-1]*full[None,:,None]; G=np.concatenate([np.broadcast_to(e.mid,(1,around,2)),e.mid+(P-e.mid)*f]); rows=len(G); q0=G.reshape(-1,2); dist=lambda q,L: np.sqrt(((q[:,None]-L[None])**2).sum(-1)); near=lambda q,L: dist(q,L).min(1)
    F,C=free[::2],chk[::2]; nF=len(F); hw=outline(reg,e); hF,hC=(X(L[:,0]+k,e.inv(L[:,1])) for L,k in((F,2),(C,4))); fill=lambda h: np.where(h<0,np.nanmedian(h[h>0]),h); hF,hC=fill(hF),fill(hC)
    # crest of the rim: from head_front, the front arm by its own heights there (points `limb` on its crest); the lobe ends on the cheek
    L=np.array(o['limb'],float); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(F,axis=0),axis=1))]; arm=l<=l[np.hypot(*(F-np.array(o.get('arm_end',(524,434)))).T).argmin()]; down=np.where(arm,1-smooth(-F[:,1],-o.get('arm_rows',(438,462))[1],-o.get('arm_rows',(438,462))[0]),0.); tail=smooth(l[-1]-l,0,o.get('lobe_run',14.)); cr=hw(e.inv(F[:,1])); cr=cr*tail+(hF+o.get('lobe_end',8.))*(1-tail); i=np.argsort(L[:,1]); cr=np.where(arm,np.interp(F[:,1],L[i,1],L[i,2]),cr); cr=np.convolve(np.pad(cr,4,mode='edge'),np.ones(9)/9,'valid')
    # how deep the rim turns down at its edge: everywhere the roll, at the front arm down onto the head
    lobe=smooth(F[:,1],*o.get('lobe_rows',(596,630))); Rr=R+(o.get('lobe_roll',R)-R)*lobe; Rd=Rr+down*np.maximum(cr-hF+3-Rr,0); Rw=Rr+down*(o.get('arm',24.)-Rr); edge=cr-Rd; keep=down<.4; inner=e.mid+(F-e.mid)*.9; A=np.r_[F[keep],L[:,:2],C]; level=np.r_[(cr-e.relief(e.back(inner))[:,0]*s_)[keep],L[:,2]-e.relief(e.back(L[:,:2]))[:,0]*s_,hC+1.5]; corr=np.zeros(int(keep.sum()))
    def base(q): return plate_(A,level+np.r_[corr,np.zeros(len(L)+len(C))])(q)[:,0]
    def front(q): D_=dist(q,F); j=D_.argmin(1); df=D_.min(1); dc=near(q,chk); s=np.minimum(df/Rw[j],1); s=np.sqrt(np.maximum(1-(1-s)**2,0))*(1-down[j])+s*s*(3-2*s)*down[j]; s=1-(1-s)*smooth(dc,0,8*e.size); I=base(q)+e.relief(e.back(q))[:,0]*s_*smooth(dc,0,16*e.size)-4.5*(1-smooth(dc,0,5*e.size)); return edge[j]+(I-edge[j])*s
    # silhouette from the front, row by row, the same as in head_front: along the lobe the rim runs aslant and its highest line lies further up than its edge
    ra=np.array((1.,.97,.94,.91,.88,.84,.8,.75,.7)); ring=np.concatenate([e.mid+(F-e.mid)*a for a in ra]); yr=e.inv(ring[:,1]); Y=np.arange(yr.min()+5,yr.max()-3,3.); goal=hw(Y); ed0=edge.copy(); jr=np.repeat(np.arange(len(ra)),nF); jc=np.tile(np.arange(nF),len(ra)); fr=np.tile(F[:,0]<o.get('sil_to',572.),len(ra)); at=e.inv((e.mid+(F-e.mid)*.93)[:,1])[keep]; free_=(keep&~arm)[keep]*tail[keep]
    def sil(): v=np.where(fr,front(ring),-1e3); return np.array([v[np.abs(yr-y)<3.5].max() for y in Y])
    for _ in range(8): own=sil(); g_=np.interp(at,Y,goal-own)*.7*free_; corr+=np.convolve(np.pad(g_,3,mode='edge'),(.05,.1,.2,.3,.2,.1,.05),'valid'); full_=np.zeros(nF); full_[keep]=corr; edge=ed0+.6*full_
    own=sil(); print('ear from the front, silhouette by row, model minus head_front, px',[(int(a),round(float(b),1)) for a,b in zip(Y[::6],(own-goal)[::6])])
    x=front(q0); D=np.column_stack([x*sg,e.inv(q0[:,1]),q0[:,0]]); T=grid_ring(rows,around); K=np.r_[around-1,np.arange(nf),nf]; pic=P[K]; root=e.mid+[18*e.size,-6*e.size]; on=np.r_[False,np.ones(nf,bool),False]; B=[]; Q=[]
    for a in(rings[-1],*OVER): g=e.mid+(pic-e.mid)*np.maximum(a,full[K])[:,None]; B.append(np.column_stack([front(g)*sg,e.inv(g[:,1]),g[:,0]])); Q.append(g)
    ed=B[-1]; Rk=np.interp(np.arange(len(K)),np.arange(len(K))[1:-1],Rr[dist(P[:nf],F).argmin(1)])
    for i,a in enumerate(BACK[1:]):
        g=root+(pic-root)*a; yy=e.inv(g[:,1]); hx=X(g[:,0],yy); hx=np.where(hx<0,np.nanmedian(hx[hx>0]),hx); df=near(g,F); dc=near(g,chk); r=e.relief(e.back(g))[:,0]*s_*smooth(dc,0,16*e.size); u=1-np.minimum(df/Rk,1); rim=ed[:,0]*sg-Rk*np.sqrt(np.maximum(1-u*u,0))
        leaf=base(g)+np.clip(r,-o.get('bulge',30.),o.get('groove',0.))-th-sum(h_*np.exp(-((g[:,0]-z_)**2+(g[:,1]-y_)**2)/2/r_**2) for z_,y_,h_,r_ in o.get('root',())); k=smooth(df,R*.8,R*1.9); xx=rim*(1-k)+np.minimum(leaf,rim+6)*k; xx=np.where(on,xx,np.minimum(ed[:,0]*sg,hx-8)); xx=np.minimum(xx,hx-7) if i==len(BACK)-2 else xx; B.append(np.column_stack([xx*sg,yy,g[:,0]]))
    B=np.stack(B); z=len(OVER)+2; B[z:-1,1:-1,0]=(B[z:-1,:-2,0]+2*B[z:-1,1:-1,0]+B[z:-1,2:,0])/4; h,m,_=B.shape; v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B[:,1:-1],axis=0),axis=-1).mean(1))]; v/=v[-1]; n0=len(D); U=np.column_stack([np.tile(np.linspace(0,1,m),h),-1-np.repeat(v,m)]); TB=[]
    for i in range(h-1): a_=n0+i*m+np.arange(m); b_=a_+m; TB+=[stack(a_[:-1],b_[:-1],a_[1:]),stack(a_[1:],b_[:-1],b_[1:])]      # wound like the front sheet: the other way round its normals point into the ear and the seam shows as a hard line of light
    d=np.abs(own-goal); print('ear as a body: against head_front, px, median %.1f, largest %.1f'%(np.median(d),d.max())); return np.r_[D,B.reshape(-1,3)],np.r_[T,np.concatenate(TB)],np.r_[q0,U],n0,(B,v,np.stack(Q))

def inwards(e,o,u,by=.35,at=.88):
    """places in the side picture near the edge a little further in, so that no hair behind the ear gets onto the rim"""
    q=u-e.mid; f=e.ratio(u[:,0],u[:,1]); chk=contour(e,o)[1]; dc=np.sqrt(((u[:,None]-chk[None])**2).sum(-1)).min(1); w=smooth(dc,0,14)*(1-smooth(u[:,1],*o.get('in_rows',(462,482)))*(u[:,0]>e.mid[0])); n=np.where(f>at,at+(f-at)*by,f); return e.mid+q*(np.where(f>0,n/np.maximum(f,1e-6),1)*w+1-w)[:,None]

def calm(P,pos,t,N,e,c):
    """normals of the head in front of the ears: a few folded points there threw a pale stripe; they take the direction of their surroundings"""
    n=np.cross(pos[t[:,1]]-pos[t[:,0]],pos[t[:,2]]-pos[t[:,0]]); m=P[t].mean(1); N=N.copy(); cnt=0; used=np.unique(t); ro=curve(P[:,1],c.side_y)
    for sg in(-1,1):
        near=lambda q,a: (q[:,0]*sg>150)&(np.abs(q[:,1]-e.inv(e.mid[1]))<190+a)&(np.abs(q[:,2]-e.mid[0]-60)<110+a); k=near(m,30); v=used[near(P[used],0)&(e.ratio(P[used,2],ro[used])>1.02)]; n_=n[k]; n_=n_*np.where((n_*N[t[k]].mean(1)).sum(1)<0,-1,1)[:,None]; w=np.exp(-((P[v][:,None]-m[k][None])**2).sum(-1)/2/9.**2); S=unit(w@n_); a=(S*unit(N[v])).sum(1); g=smooth(-a,-np.cos(np.radians(10)),-np.cos(np.radians(26)))[:,None]; N[v]=unit(unit(N[v])*(1-g)+S*g); cnt+=int((g>.5).sum())
    print('normals beside the ears calmed at',cnt,'points'); return N

def soften(p,T,n0,sg,around,rows,h,q0,e,o,head):
    """normals of the ear: over the seam as one surface, the front a little towards the side (as on the head), at the cheek those of the head"""
    N=normals(p,T); flip=N[:n0,0].sum()*sg<0      # outwards on both sides (Blender lights back faces too and does not show a mistake here: r/s/cull.py)
    if flip: N=-N
    f_=np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]])*(-1 if flip else 1); m_=p[T].mean(1); u_=unit(f_); W=np.exp(-((p[:,None]-m_[None])**2).sum(-1)/2/o.get('calm',1.3)**2)*np.maximum(N@u_.T+.35,0); N=unit(W@f_)      # evened over a good millimetre: every step from ring to ring was seen as a line
    K=np.r_[around-1,np.arange(int(round(around*.72))),int(round(around*.72))]; m=len(K); a=(rows-1)*around+K; s_=unit(N[a]+N[n0:n0+m]); N[a[1:-1]]=s_[1:-1]; N[n0:n0+m]=N[a]; b=np.ones(len(p)); r=np.repeat(np.arange((len(p)-n0)//m),m); b[n0:]=1-smooth(r,2,len(OVER)+6); N=unit(N+np.array([sg*o.get('side',1.),0,o.get('ahead',-.15)])*b[:,None]); D,M=head; chk=contour(e,o)[1]; dc=np.sqrt(((q0[:,None]-chk[None])**2).sum(-1)).min(1); w=1-smooth(dc,3,20*e.size); i=np.nonzero(w>0)[0]; H=M[((p[i][:,None]-D[None])**2).sum(-1).argmin(1)]; N[i]=unit(N[i]*(1-w[i,None])+H*w[i,None]); Hf=np.zeros((n0,3)); Hf[i]=H; wc=(np.tile(np.where(w>0,w,0)[a],len(r)//m)*(1-smooth(r,len(OVER)-1,len(OVER)+4)))[:,None]; N[n0:]=unit(N[n0:]*(1-wc)+np.tile(Hf[a],(len(r)//m,1))*wc)      # the same over the rim: else a facet of light stands beside the lobe and the top of the ear
    return N,(T[:,::-1] if flip else T)

def free_of_metal(pic,u,v,o):
    """pinna=dict(metal=1): the studs in the lobe are models of their own; the skin of the ear is not read from them"""
    if not o.get('metal'): return np.ones(len(u),bool)
    from skin import grow,read; return read((grow((np.ptp(pic,axis=-1)<44).astype(np.float32)*(pic.mean(-1)>60),7)>.5).astype(np.float32),u,v)<.3

def camera(reg):
    """camera of head_rear out of the one tools/rear.py fits to ear, outline and hairline of this head"""
    import rear; M=rear.get(reg).M; d=np.array([[-a,b,c] for a in(100,350) for b in(400,750) for c in(300,600)],float); P=np.column_stack([d,np.ones(len(d))])@M.T; W=np.column_stack([reg.world(d),np.ones(len(d))]); X=np.linalg.lstsq(W,P,rcond=None)[0].T; assert np.abs(W@X.T-P).max()<.1; return dict(B=X[:,:3],o=np.zeros(3),t=X[:,3])

class Rear:
    """head_rear through its camera; what lies nearest to it"""
    def __init__(self,reg,e,meshes,o):
        from project import fragments
        c=o.get('camera') or camera(reg); self.reg=reg; self.B=np.array(c['B'],float); self.o=np.array(c['o'],float); self.t=np.array(c['t'],float); r=self.B[0]/np.linalg.norm(self.B[0]); u=-self.B[1]; u=u-r*(u@r); self.d=np.cross(r,u/np.linalg.norm(u)); self.pic=reg.head['rear'].data; self.Z=np.full((1254,1254),-1e4)
        for d,t in meshes:
            uv,w=self(d); a=uv[t]; e1,e2=a[:,1]-a[:,0],a[:,2]-a[:,0]; det=np.abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]); t=t[det>1e-3]
            for x,y,q,s1,s2 in fragments(uv,t): k=(x>=0)&(x<1254)&(y>=0)&(y<1254); i,j,l=q[k].T; np.maximum.at(self.Z,(y[k],x[k]),w[i]*(1-s1[k]-s2[k])+w[j]*s1[k]+w[l]*s2[k])
        z=np.pad(self.Z,1,mode='edge'); self.near=np.min([z[1+a:1255+a,1+b:1255+b] for a in(-1,0,1) for b in(-1,0,1)],0)      # steep faces: the farthest of the neighbours
    def __call__(self,d): p=self.reg.world(d); return (p-self.o)@self.B.T+self.t,p@self.d
    def seen(self,uv,w,tol): x,y=np.rint(uv-.5).astype(int).clip(0,1253).T; return w>self.near[y,x]-tol

def from_back(reg,e,ear_,face,Q,high,wide,t):
    """back of the ear as head_back shows it (straight from behind the whole of it is seen, in head_rear only the rim and the wall of the hollow). pinna=dict(back=((row, edge at the head, groove, outer edge)...)) in px of head_back, his right ear"""
    from skin import read; from project import fragments
    o=reg.c.ear_['pinna']; c=reg.c; D,T,n0,B,v,Ql=ear_; ne=len(Ql); r=np.array(o['back'],float); ry=r[:,0]; mm=abs(float(c.scale[0])); pic=reg.head['back'].data
    to2=lambda d: (np.column_stack([c.back_axis-d[:,0],curve(d[:,1],c.rear_y)]),-d[:,2]*mm); Z=np.full((1254,1254),-1e9)
    for d,tr in((D,T),face):
        uv,w=to2(d)
        for x,y,q,s1,s2 in fragments(uv,tr): k=(x>=0)&(x<1254)&(y>=0)&(y<1254); i,j,l=q[k].T; np.maximum.at(Z,(y[k],x[k]),w[i]*(1-s1[k]-s2[k])+w[j]*s1[k]+w[l]*s2[k])
    P_=np.pad(Z,1,mode='edge'); near=np.min([P_[1+a:1255+a,1+b:1255+b] for a in(-1,0,1) for b in(-1,0,1)],0); uv,w=to2(Q); x,y=np.rint(uv-.5).astype(int).clip(0,1253).T; see=w>near[y,x]-1.4
    G=Q.reshape(high,wide,3); N=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-9); f=N[...,2]; f=f*np.sign(np.median(f[(t>.35)&(t<.7)]))      # share of the surface that faces the back camera
    dp=np.repeat(t,wide); top,low=uv[see,1].min(),uv[see,1].max(); row=lambda y: ry[0]+(y-top)/(low-top)*(ry[-1]-ry[0]); Y=np.arange(top,low+1,4.); K=[]
    for y_ in Y:
        k=see&(np.abs(uv[:,1]-y_)<5); q=k&(np.abs(dp-v[ne+4])<.03); K.append((uv[k,0].min(),np.median(uv[q,0]) if q.any() else np.nan,uv[k,0].max()) if k.any() else (np.nan,)*3)
    K=np.array(K); K=np.stack([np.interp(Y,Y[np.isfinite(K[:,a])],K[np.isfinite(K[:,a]),a]) for a in range(3)],1); K=np.stack([np.convolve(np.pad(K[:,a],2,mode='edge'),np.ones(5)/5,'valid') for a in range(3)],1); K[:,1]=np.clip(K[:,1],K[:,0]+1,K[:,2]-1)
    print('ear in head_back: model minus picture in mm, by row (edge at the head, groove, outer edge):',[(int(row(y_)),*[round(float(K[n,a]-np.interp(row(y_),ry,r[:,a+1]))*mm,1) for a in range(3)]) for n,y_ in enumerate(Y) if n%8==0])
    a=np.stack([np.interp(uv[:,1],Y,K[:,k]) for k in range(3)],1); R=row(uv[:,1]); b=np.stack([np.interp(R,ry,r[:,k+1]) for k in range(3)],1); u=uv[:,0]; g=((u-a[:,0])/(a[:,1]-a[:,0])).clip(0,1); h=((u-a[:,1])/(a[:,2]-a[:,1])).clip(0,1); uu=np.where(u<a[:,1],b[:,0]+g*(b[:,1]-b[:,0]),b[:,1]+h*(b[:,2]-b[:,1])); uu=np.minimum(np.maximum(uu,b[:,0]+1.5),b[:,2]-2.); vv=R.clip(ry[0]+2.5,ry[-1]-3)
    return read(pic,uu,vv).reshape(high,wide,3),(see&free_of_metal(pic,uu,vv,o)).reshape(high,wide)&(uv[:,1]>top+1).reshape(high,wide),f

def strip(model,reg,e,ear_,face,left,wide,high,around):
    """picture for the back of the ear (rows from the edge to the root) and colours of the head behind the ear, both from head_rear"""
    from skin import fblur,read; from project import inpaint
    o=reg.c.ear_['pinna']; D,T,n0,B,v,Ql=ear_; ne=len(Ql); cam=Rear(reg,e,[(D,T),face],o); h,m,_=B.shape; s=np.linspace(0,m-1,wide); i=np.minimum(s.astype(int),m-2); f=(s-i)[None,:,None]; t=np.linspace(0,1,high); j=np.clip(np.searchsorted(v,t,side='right')-1,0,h-2); g=((t-v[j])/(v[j+1]-v[j]))[:,None,None]; L=B[:,i]*(1-f)+B[:,i+1]*f; Q=(L[j]*(1-g)+L[j+1]*g).reshape(-1,3)
    uv,w=cam(Q); see=cam.seen(uv,w,1.6)&(np.tile((s>1)&(s<m-2),high)); N=np.cross(np.gradient(Q.reshape(high,wide,3),axis=0),np.gradient(Q.reshape(high,wide,3),axis=1)).reshape(-1,3); r,gr,ri=np.array(o['rear'],float)[:,1:].T; ry=np.array(o['rear'],float)[:,0]
    # outline of the model there, row by row, against that of the picture
    top,low=uv[see,1].min(),uv[see,1].max(); row=lambda y: ry[0]+(y-top)/(low-top)*(ry[-1]-ry[0]); Y=np.arange(top,low+1,4.); depth=np.repeat(t,wide); K=[]
    for y in Y:
        k=see&(np.abs(uv[:,1]-y)<5); z=uv[k,0]; q=k&(np.abs(depth-v[ne+4])<.03); K.append((z.min(),np.median(uv[q,0]) if q.any() else (z.min()+z.max())/2,z.max()) if k.any() else (np.nan,)*3)
    I=np.arange(n0); free,chk=contour(e,o); I=I[(e.ratio(D[I,2],curve(D[I,1],reg.c.side_y))>.8)&(D[I,2]<e.mid[0]+15)]; fu,fw=cam(D[I]); fs=cam.seen(fu,fw,2.5); own=np.array([fu[fs&(np.abs(fu[:,1]-y)<7),0].max(initial=0) for y in Y])      # edge towards the face: the front side belongs to it too
    K=np.array(K); ok=np.isfinite(K); K=np.stack([np.interp(Y,Y[ok[:,a]],K[ok[:,a],a]) for a in range(3)],1); K=np.stack([np.convolve(np.pad(K[:,a],2,mode='edge'),np.ones(5)/5,'valid') for a in range(3)],1); K[:,1]=np.clip(K[:,1],K[:,0]+1,K[:,2]-1); own=np.maximum(np.convolve(np.pad(own,2,mode='edge'),np.ones(5)/5,'valid'),K[:,2]); K[:,2]=own; s_=1/np.linalg.norm(cam.B[0]); print('ear in head_rear: model minus picture in mm, top %.1f, bottom %.1f; by row (edge at the head, groove, edge at the face):'%((top-ry[0])*s_,(low-ry[-1])*s_),[(int(row(y)),*[round(float(K[n,a]-np.interp(row(y),ry,(r,gr,ri)[a]))*s_,1) for a in range(3)]) for n,y in enumerate(Y) if n%8==0])
    def to(uv):
        y=uv[:,1]; R_=row(np.clip(y,top,low))+(y-np.clip(y,top,low)); a=np.stack([np.interp(y,Y,K[:,k]) for k in range(3)],1); b=np.stack([np.interp(R_,ry,k) for k in(r,gr,ri)],1); b[:,1]=np.clip(b[:,1],b[:,0]+1,b[:,2]-1); u=uv[:,0]
        out=np.where(u<a[:,0],u+(b[:,0]-a[:,0])*np.exp(-(np.maximum(a[:,0]-u,0)/45)**2),np.where(u<a[:,1],b[:,0]+(u-a[:,0])/(a[:,1]-a[:,0])*(b[:,1]-b[:,0]),b[:,1]+(u-a[:,1])/(a[:,2]-a[:,1])*(b[:,2]-b[:,1]))); w_=np.exp(-(np.maximum(np.maximum(a[:,0]-u,0),0)/45)**2); return out,y+(R_-y)*w_
    uu,vv=to(uv); C=read(cam.pic,uu,vv).reshape(high,wide,3); M=(see&free_of_metal(cam.pic,uu,vv,o)&(uu>np.interp(vv,ry,r)+2)&(uu<np.interp(vv,ry,ri)-1)).reshape(high,wide); print(f'back of the ear: {M.mean():.0%} of it seen in head_rear')
    # up to the edge head_left sees the ear too: from one picture into the other over the outer quarter of the roll. The front arm and the front of the lobe come from head_left alone (in head_rear hair and cheek lie there)
    ql=np.stack([np.stack([np.interp(s,np.arange(m),q_[:,k]) for k in(0,1)],1) for q_ in Ql]); jl=np.clip(np.searchsorted(v[:ne],t,side='right')-1,0,ne-2); gl=np.clip((t-v[jl])/(v[jl+1]-v[jl]),0,1)[:,None,None]; Pl=left((ql[jl]*(1-gl)+ql[jl+1]*gl).reshape(-1,2)).reshape(high,wide,3); te=v[ne-1]; pz,py=ql[-1].T; own_=1-smooth(pz,*np.where(py<e.mid[1],e.mid[0]+2,e.mid[0]+28)+np.array([[0],[16]])); M&=(own_>.02)[None]; a_=(M*own_[None]*np.where(t<te,smooth(t,te*.1,te*.95),1)[:,None]).astype(np.float32); a_=np.minimum(a_,fblur(M.astype(np.float32)[...,None].repeat(3,2),3)[...,0]**2); on=(t<te)[:,None]      # not one row more: that row showed the back picture before its colour was matched, a dark hairline along the whole rim
   
    good=M&(t>te*.3)[:,None]&(t<te*2.2)[:,None]; lC=fblur(inpaint(C,M.astype(np.float32)),5); ref=np.stack([np.convolve(np.pad(Pl[t<te].mean(0)[:,a],16,mode='edge'),np.ones(33)/33,'valid') for a in range(3)],1); n_=good.sum(0); dt=np.where((n_>2)[:,None],ref-(lC*good[...,None]).sum(0)/np.maximum(n_,1)[:,None],np.nan); k=np.isfinite(dt[:,0]); dt=np.stack([np.interp(np.arange(wide),np.nonzero(k)[0],dt[k,a]) for a in range(3)],1); dt=np.stack([np.convolve(np.pad(dt[:,a],20,mode='edge'),np.ones(41)/41,'valid') for a in range(3)],1); print('back of the ear: head_left minus head_rear along the rim',dt[k].mean(0).round(1)); C=C+dt[None]*(1-.6*smooth(t,te,te+.4))[:,None,None]
    if 'back' in o:
        Cb,Mb,fb=from_back(reg,e,ear_,face,Q,high,wide,t); m_=(Mb*smooth(fb,.12,.4)).astype(np.float32); m_=np.minimum(m_,fblur((m_>.5).astype(np.float32)[...,None].repeat(3,2),2.5)[...,0]**2); wb=m_*(np.where(t<te,smooth(t,te*.25,te*.95),1)[:,None])*own_[None]; wb=np.where((t>=te)[:,None],1.,wb).astype(np.float32)
        sel=(m_>.6)&(t>te*.3)[:,None]&(t<te*1.5)[:,None]; off=(np.median(Pl[(t>te*.3)&(t<te)].reshape(-1,3),0)-np.median(Cb[sel],0)).clip(-22,22)*.6 if sel.sum()>50 else 0.; print('back of the ear: seen in head_back %.0f%%, tone'%(100*(m_>.5).mean()),np.round(off,1)); Cb=Cb+off
        sk=smooth(C[...,0]-C[...,2],38,60)*smooth(C.mean(-1),75,110); a_=a_*sk*np.where((t<te*2)[:,None],1-smooth(fb,.12,.4),1.); a_=np.minimum(a_,fblur((a_>.5).astype(np.float32)[...,None].repeat(3,2),4)[...,0]**1.5)*(t>=te)[:,None]; a3=a_[...,None].repeat(3,2).astype(np.float32); C=C+fblur((Cb-C)*a3,14)/np.maximum(fblur(a3,14),1e-3)*.85; C=Cb*(1-a3)+C*a3; M=M&(t<te)[:,None]; a_=wb      # head_rear only where head_back does not look and where it shows skin, not hair
    W_=np.maximum(a_,on*1.); C=np.where(on[...,None],Pl*(1-a_[...,None])+C*a_[...,None],C); keep=on|(a_>.3); C=inpaint(C,keep.astype(np.float32)); hid=fblur((~keep).astype(np.float32)[...,None].repeat(3,2),5); C=C*(1-.25*(hid*smooth(t,te+.3,.9)[:,None,None])*np.array([.6,1.,1.15])); sh=(1-M.astype(np.float32))*(1-(wb if 'back' in o else 0.))*smooth(t,te+.16,te+.42)[:,None]*smooth(curve(Q[:,1],reg.c.side_y).reshape(high,wide),e.mid[1]+26,e.mid[1]+58); C=C*(1-fblur(sh[...,None].repeat(3,2),2)*np.array([.3,.4,.46]))      # shade under the hollow, as in head_rear
    if o.get('seam'):      # the back starts in the colours the front ends with (row by row out to the head it takes its own): at both ends, where the picture shows shade or hair, there was a dark edge right behind the rim
        k1=int(np.nonzero(on[:,0])[0][-1]); lo_=lambda q: np.stack([np.convolve(np.pad(q[:,a],24,mode='edge'),np.ones(49)/49,'valid') for a in range(3)],1); df=lo_(C[max(k1-3,0):k1+1].mean(0))-lo_(C[k1+1:k1+5].mean(0)); run=te+o['seam']; x_=np.abs(np.linspace(-1,1,wide))[:,None]; ends=smooth(x_,.72,.9); rim_=lo_(C[max(k1-3,0):k1+1].mean(0)); w_=(1-smooth(t,te,run))[:,None,None]*~on[...,None]; C=C+df[None]*w_*(1-ends[None])
        w2_=(~on[...,None]*ends[None])*(1-smooth(t,te+.2,te+.75))[:,None,None]; C=C*(1-w2_)+(rim_[None]*(1-.18*smooth(t,te,te+.6))[:,None,None])*w2_
    # head behind the ear, by place in the side picture
    Zz,Rr=np.arange(e.line[:,0].min()-70,e.mid[0]+70),np.arange(e.line[:,1].min()-40,e.line[:,1].max()+60); zz,rr=np.meshgrid(Zz,Rr); x=wall(face,-1)(zz.ravel()/3,e.inv(rr.ravel())/3); q=np.column_stack([-x,e.inv(rr.ravel()),zz.ravel()]); uv,w=cam(q); s2=cam.seen(uv,w,2.2)&(x>0); uu,vv=to(uv); H=read(cam.pic,uu,vv).reshape(*zz.shape,3); s2&=~((uu>np.interp(vv,ry,r)-1)&(vv>ry[0]-3)&(vv<ry[-1]+4)); s2=s2.reshape(zz.shape); sk=s2&(H[...,0]-H[...,2]>62)&(H.mean(-1)>105)&(zz<e.mid[0]-10); fill=inpaint(H,sk.astype(np.float32)); H=np.where(s2[...,None],H,fill); k=(1-smooth(H.mean(-1),70,125))*(rr>e.mid[1]+20)*(zz>e.line[:,0].min()-5); H=H+(fill*.86-H)*(.55*k)[...,None]; return C,(Zz,Rr,H,s2)

def behind(model,reg,e,maps):
    """paints the head behind and under both ears with these colours, in the tone the head has beside it"""
    from project import fragments,inpaint; from skin import read,fblur
    Zz,Rr,H,see=maps; d,tr=model.face; c=reg.c; ro=curve(d[:,1],c.side_y); px=model.atlas.pixels; low=fblur(H,6); sm=fblur((~see).astype(np.float32)[...,None].repeat(3,2),6)[...,0]; rat=e.ratio(*np.meshgrid(Zz,Rr)); n=0
    for sg in(-1,1):
        sel=tr[(d[tr,0]*sg>120).all(1)&(np.abs(d[tr,2]-e.mid[0])<150).all(1)&(np.abs(ro[tr]-e.mid[1])<190).all(1)]; R=[]
        for x_,y_,tri,a,b in fragments(model.face_uv,sel):
            f=lambda w: w[tri[:,0]]*(1-a-b)+w[tri[:,1]]*a+w[tri[:,2]]*b; R.append(np.column_stack([x_,y_,f(d[:,2]),f(ro)]))
        R=np.concatenate(R); X_,Y_=R[:,:2].astype(int).T; z,r=R[:,2],R[:,3]; q=e.ratio(z,r)
        # under the hollow and beside the lobe: plain skin of the surroundings with a soft shade. head_left has the print of the lobe there, head_rear a hard shadow; from straight behind both stood beside the lobe as a pale and a dark stripe
        ft=c.ear_['pinna'].get('shade_to'); ahead=smooth(z-ft[2]*smooth(r,ft[3],ft[3]+18),*ft[:2]) if ft else np.zeros(len(z))      # shade_to=(column, column, columns more below, row of the levelled picture): beside the stones the print of the picture stays covered; in front of the lobe the cheek keeps its own colour, the shade under the ear ends there
        o0=px[Y_,X_,:3].astype(np.float32); ok_=(q>1.1)&(o0[:,0]-o0[:,2]>45)&(o0.mean(1)>98); zi,ri=(np.rint(z-Zz[0]).astype(int).clip(0,len(Zz)-1),np.rint(r-Rr[0]).astype(int).clip(0,len(Rr)-1)); S0=np.zeros((*H.shape[:2],3),np.float32); V0=np.zeros(H.shape[:2],np.float32); np.add.at(S0,(ri[ok_],zi[ok_]),o0[ok_]); np.add.at(V0,(ri[ok_],zi[ok_]),1.); B0=inpaint(S0/np.maximum(V0,1)[...,None],(V0>0).astype(np.float32)); Bl=fblur(B0,7); rm=e.line[:,1].max(); sh0=.36*np.exp(-((z-e.mid[0]+4)/22.)**2)*smooth(r,e.mid[1]+2,e.mid[1]+24)*(1-smooth(r,rm-44,rm-8)); clean=(read(Bl,z-Zz[0],r-Rr[0])+(read(B0,z-Zz[0]-34,r-Rr[0]+52)-read(Bl,z-Zz[0]-34,r-Rr[0]+52))*.9)*(1-sh0[:,None]*np.array([.8,1.,1.1])); lw=(smooth(r,e.mid[1]+4,e.mid[1]+28)*(1-smooth(q,1.08,1.24))*(1-ahead))[:,None]
        u,v_=z-Zz[0],r-Rr[0]; old=px[Y_,X_,:3].astype(np.float32); L=read(low,u,v_); k=(q>1.12)&(q<1.4)&(z<e.mid[0])&(L[:,0]-L[:,2]>60)&(old[:,0]-old[:,2]>50)&(np.interp(0,(0,1),(0,1))==0); dt=np.median(old[k]-L[k],0) if k.sum()>200 else np.zeros(3); print('skin behind the ear: head minus head_rear',dt.round(1),int(k.sum()))
        dn=smooth(r,e.mid[1]+12,e.mid[1]+40); w=(1-smooth(q,1.06,1.24))*(1-smooth(z-46*dn,e.mid[0]+4,e.mid[0]+30))*(1-dn*(1-smooth(-q,-1.08,-.98)*smooth(-z,-e.mid[0]-60,-e.mid[0]-10))*(z>e.mid[0]+30)); C=read(H,u,v_)+dt; hid=read(sm[...,None].repeat(3,2),u,v_)[:,:1]; w=w*(1-hid[:,0]*(1-smooth(r,e.mid[1]-34,e.mid[1]-6))) if c.ear_['pinna'].get('seen_only') else w; w=w*(1-ahead); C=C*(1-(.25+.3*dn[:,None])*hid*(1-smooth(q,.7,1.05))[:,None]*np.array([.75,1.,1.1])); px[Y_,X_,:3]=((old*(1-w[:,None])+C*w[:,None])*(1-lw)+clean*lw).clip(0,255).astype('uint8'); n+=int((w>0).sum())
    print('head behind the ears from head_rear:',n,'texels')

def hair_over(model,reg,e):
    """pinna=dict(hair_over=(first column, last column, last row) in head_left): between the top of the ear and the hair no skin of the head looks through, the hair above the ear goes on there"""
    o=reg.c.ear_['pinna'].get('hair_over')
    if not o: return
    from project import fragments; from skin import read
    d,tr=model.face; ro=curve(d[:,1],reg.c.side_y); px=model.atlas.pixels; pic=reg.head['left'].data; n=0
    for sg in(-1,1):
        sel=tr[(d[tr,0]*sg>120).all(1)&(np.abs(d[tr,2]-(o[0]+o[1])/2)<160).all(1)&(np.abs(ro[tr]-o[2])<160).all(1)]
        for x_,y_,tri,a,b in fragments(model.face_uv,sel):
            f=lambda w: w[tri[:,0]]*(1-a-b)+w[tri[:,1]]*a+w[tri[:,2]]*b; z,r=f(d[:,2]),f(ro); X_,Y_=x_.astype(int),y_.astype(int); old=px[Y_,X_,:3].astype(np.float32); w=smooth(z,o[0]-10,o[0])*(1-smooth(z,o[1],o[1]+8))*(1-smooth(r,o[2],o[2]+12))*smooth(r,o[2]-80,o[2]-70)*smooth(old[:,0]-old[:,2],22,42); C=read(pic,z,r-48)*.8; dark=C.mean(1)<95; w=w*dark; px[Y_,X_,:3]=(old*(1-w[:,None])+C*w[:,None]).clip(0,255).astype('uint8'); n+=int((w>.5).sum())
    print('skin between ear and hair covered with hair:',n,'texels')
