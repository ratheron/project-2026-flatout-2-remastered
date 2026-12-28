"""Long hair that falls behind the shoulders and, as a layer of its own, in front of them (used by onward.py with shell=dict(...,fall=dict(...))).

1. Hull: horizontal section of the hair from ALL pictures. Front and back picture say how wide it is, the side picture how deep, and the picture from diagonally
   behind says that ear and neck stay free: from the widest place the hair runs straight to the neck. The ups and downs of the outlines (waves) are put into the shape.
2. Seams: every place of the hull belongs to one picture (front | 3/4 | side | rear | back). Where one ends and the next begins is a line from the crown to the ends,
   searched where both pictures look alike, so it runs along the strands. Head and free hair use the same lines, so nothing shows where one becomes the other.
3. build(): the hull hangs behind the shoulders; what head_front shows in front of them is a sheet of its own that follows the chest."""
from surface import *
from PIL import Image,ImageFilter

def blur(a,s):
    from skin import fblur
    return fblur(np.asarray(a).astype(np.float32),s)
def soft1(a,s):
    r=int(3*s)+1; k=np.exp(-.5*(np.arange(-r,r+1)/s)**2); return np.convolve(np.pad(a,r,mode='edge'),k/k.sum(),'valid')
RD=(.777,.629)      # sideways / forwards share of the picture from diagonally behind

class Hull:
    def __init__(self,S,reg):
        from skin import matte
        c=S.c; o=c.shell['fall']; self.S=S; self.o=o; n=c.name; L=c.landmarks; Y=self.Y=np.arange(S.top,S.bottom+1,4.); th=self.th=np.radians(np.arange(-180.,180.5,1.)); g=lambda k: np.interp(Y,S.Y,k)
        z0=g(S.zc).copy(); e0,e1=o.get('centre',(520,680)); zc=z0+(o.get('deep',300.)-z0)*smooth(Y,e0,e1); self.zc_=zc
        # the section as it was, around the new middle
        p=S.p; xl,xr,zb,zf=(g(k) for k in(S.xl,S.xr,S.zb,S.zf)); fine=np.radians(np.linspace(-180,180,1441)); R0=np.zeros((len(Y),len(th)))
        for i in range(len(Y)):
            s_,c_=np.sin(fine),np.cos(fine); W=np.where(s_>0,xr[i],-xl[i]); q=np.where(c_>0,zf[i]-z0[i],z0[i]-zb[i]); r=((np.abs(s_)/np.maximum(W,4))**p+(np.abs(c_)/np.maximum(q,4))**p)**(-1/p); x,z=r*s_,z0[i]+r*c_-zc[i]; a=np.arctan2(x,z); j=np.argsort(a); R0[i]=np.interp(th,a[j],np.hypot(x,z)[j],period=2*np.pi)
        # limits from the pictures, per direction
        E=len(S.H['front']); op=lambda m,k: np.asarray(Image.fromarray(((m>.5)*255).astype('uint8')).filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k)))>0
        def edge(m,rows,ax=0.,k=9):
            m=op(m,k); out=np.full((len(Y),2),np.nan)
            for i,r in enumerate(np.rint(rows).astype(int)):
                if 0<=r<len(m):
                    q=np.nonzero(m[r])[0]
                    if len(q)>8: out[i]=q[0]-ax,q[-1]-ax
            i=np.arange(len(Y)); return np.stack([np.interp(i,i[np.isfinite(q)],q[np.isfinite(q)]) for q in out.T],1)
        F=edge(S.H['front'],Y,c.skull_axis); B=edge(S.H['back'],curve(Y,c.rear_y),c.back_axis); Z=edge(S.H['left'],curve(np.minimum(Y,1150.),c.side_y)); A=edge(matte(n,'34'),Y); H=edge(matte(n,'rear'),Y); T=edge(np.where(np.arange(1254)[None]<int(L['tragus'][2])-70,matte(n,'left'),0),curve(np.minimum(Y,1000.),c.side_y))
        sm=lambda a,s=14.: soft1(a,s); lo=smooth(Y,*o.get('behind',(1080,1220))); back=np.stack([sm(-B[:,1]),sm(-B[:,0])],1); wl=-(sm(xl)*(1-lo)+back[:,0]*lo)+o.get('wide',-6.); wr=(sm(xr)*(1-lo)+back[:,1]*lo)+o.get('wide',-6.)
        U=np.interp(Y,*np.array(o['rear']).T); s_=smooth(Y,450,530); front=sm(zf)*(1-s_)+np.minimum(sm(T[:,1]),o.get('front',542.))*s_; far=sm(326.-H[:,0])+o.get('rearleft',12.); lim=np.stack([front-zc,U-RD[1]*zc,0.*zc,zc-sm(zb)],1); ex=o.get('power',10.); R1=np.zeros_like(R0)
        for i in range(len(Y)):
            for sg,w in((-1,wl[i]),(1,wr[i])):
                k=(th*sg>=0)&(th*sg<=np.pi+1e-6); a=th[k]*sg; dirs=np.array([(0.,1.),RD,(1.,0.),(RD[0],-RD[1]),(0.,-1.)]); l=np.array([max(lim[i,0],8),max(lim[i,1],20),w,far[i]+RD[1]*zc[i],lim[i,3]]); m=l.copy(); d=np.stack([np.sin(a),np.cos(a)],1); dp=np.maximum(d@dirs.T,0)
                for _ in range(12):
                    r=((dp/m)**ex).sum(1)**(-1/ex); P=d*r[:,None]; sup=(P@dirs.T).max(0); m*=np.clip(l/np.maximum(sup,1),.9,1.12)
                    m=np.minimum(m,l*1.35)
                R1[i,k]=r
        h0,h1=o.get('rows',(330,500)); f=smooth(Y,h0,h1)[:,None]; R=R0*(1-f)+R1*f
        for _ in range(3): R=(np.roll(R,1,1)+np.roll(R,-1,1)+2*R)/4; R[:,-1]=R[:,0]
        for _ in range(4): R[1:-1]=(R[:-2]+R[2:]+2*R[1:-1])/4
        # changing over from the old section to the new one must not make a waist: as wide as both say
        for i in range(len(Y)):
            if Y[i]>h0-60:
                for sg,w0,w1 in((-1,-xl[i],wl[i]),(1,xr[i],wr[i])): k=th*sg>=0; q=R[i,k]*np.sin(th[k]*sg); u=1+((w0*(1-f[i,0])+w1*f[i,0])/q.max()-1)*float(smooth(Y[i],h0-60,h0)); X_=q*u; Z_=R[i,k]*np.cos(th[k]); a=np.arctan2(X_,Z_); j=np.argsort(a); R[i,k]=np.interp(th[k]*sg,a[j],np.hypot(X_,Z_)[j])
        self.R=R
        # direction the hull faces, evened
        P=np.stack([R*np.sin(th),np.broadcast_to(Y[:,None],R.shape),zc[:,None]+R*np.cos(th)],-1); a=np.gradient(P,axis=0); b=np.roll(P,-3,1)-np.roll(P,3,1); b[:,:3]=P[:,3:6]-P[:,-4:-1]; b[:,-3:]=P[:,1:4]-P[:,-6:-3]; N=np.cross(b,a); N=unit(N*np.sign((N*(P-np.stack([0*Y,Y,zc],-1)[:,None])).sum(-1,keepdims=True)))
        for _ in range(5): N=(np.roll(N,2,1)+np.roll(N,-2,1)+2*N)/4
        self.N=unit(N); self.psi=np.degrees(np.arctan2(self.N[...,0],self.N[...,2]))
        # waves: what the outlines do around their even course, given on to the directions between them
        s0,s1=o.get('wave',(1.2,14.)); dev=lambda a: (soft1(a,s0)-soft1(a,s1)).clip(-15,15); up=smooth(Y,360,480)
        dF=(dev(-F[:,0]),dev(F[:,1])); dB=(dev(B[:,1]),dev(-B[:,0])); dA=dev(-A[:,0])*(1-smooth(Y,1080,1140)); dR=dev(H[:,1])*smooth(Y,L['lobe'][1]-60,L['lobe'][1])*(1-smooth(Y,1150,1240)); dQ=dev(-H[:,0])*(1-smooth(Y,1180,1240)); dZ=dev(-Z[:,0]); D=np.zeros_like(R)
        for sg in(-1,1):
            j=0 if sg<0 else 1; k=(th*sg>=0) if sg>0 else th<0; kn=np.array([20.,51.,86.,122.,135.,180.]); V=np.stack([dR*.6,dR,.7*dF[j]+.3*dB[j],dA,dQ,dZ],1)
            for i in range(len(Y)):      # the back is flat: the same wave right across it would shift whole rows as seen from diagonally behind (corrugated sheet), so only the middle, which is the outline from the side, keeps it
                D[i,k]=np.interp(np.abs(self.psi[i,k]),kn,V[i])-np.interp(np.abs(self.psi[i,k]),kn,V[i]*(np.arange(6)==5))*smooth(np.abs(R[i,k]*np.sin(th[k])),*o.get('flat_back',(9e3,9e4)))
        self.D=D*up[:,None]*o.get('waves',1.); print('waves of the outline (px)',np.percentile(self.D[80:],[2,50,98]).round(1),'hull: half width',[(int(y),int(-(R[i]*np.sin(th)).min()),int((R[i]*np.sin(th)).max())) for i,y in list(enumerate(Y))[40:260:40]])
        S.zc=np.interp(S.Y,Y,zc)
    def _g(self,T,th,y):
        i=np.clip((np.asarray(y,float)-self.Y[0])/4.,0,len(self.Y)-1.001); j=np.clip((np.degrees(th)+180.),0,360-.001); k,l=i.astype(int),j.astype(int); u,v=i-k,j-l; return (T[k,l]*(1-v)+T[k,l+1]*v)*(1-u)+(T[k+1,l]*(1-v)+T[k+1,l+1]*v)*u
    def zc(self,y): return np.interp(y,self.Y,self.zc_)
    def radius(self,th,y,waves=False): return self._g(self.R,th,y)+(self._g(self.D,th,y) if waves else 0)
    def point(self,th,y,waves=False,more=0.):
        th,y=np.broadcast_arrays(th,y); r=self.radius(th,y,waves)+more; return np.stack([r*np.sin(th),y,self.zc(y)+r*np.cos(th)],-1)
    def normal(self,th,y): return unit(np.stack([self._g(self.N[...,i],th,y) for i in range(3)],-1))
    def push(self,th,y):
        """her left as head_34 shows it from the far side: below the ear the hair there hangs further forward, beside cheek and neck. Only the depth changes, so from the front nothing moves (fall=dict(far=dict(most=px, rows=(from, all, until, gone), angles=(all, none))))"""
        o=self.o.get('far')
        if not o: return 0*np.asarray(th,float)
        r=o['rows']; a=np.degrees(th); return o['most']*(a>0)*(1-smooth(a,*o['angles']))*smooth(y,r[0],r[1])*(1-smooth(y,r[2],r[3]))
    def flank(self,x,y,pushed=False):
        """depth of the front side of the hair at x"""
        a=np.radians(np.arange(8.,100.,1.)); y=np.asarray(y,float); out=np.zeros(np.broadcast(x,y).shape); x,y=np.broadcast_arrays(x,y)
        for r in np.unique(y):
            for sg in(-1,1):
                k=(y==r)&(np.sign(x+1e-9)==sg)
                if k.any(): p=self.point(a*sg,np.full(len(a),r)); p[:,2]+=self.push(a*sg,np.full(len(a),r)) if pushed else 0; q=np.abs(p[:,0]); j=int(q.argmax())+1; o=np.argsort(q[:j]); out[k]=np.interp(np.abs(x[k]),q[:j][o],p[:j,2][o])
        return out

def hull(reg,S=None):
    if not hasattr(reg,'hull_'):
        from shell import Shell
        S=S or Shell(reg)
        if not hasattr(reg,'hull_'): reg.hull_=Hull(S,reg)
    return reg.hull_

ORDER=('front','34','left','rear','back')

def wide(reg,x,y):
    """the hair of head_back is a little narrower than the hull (which head_front makes as wide as it is): per side one even factor, so that the picture reaches right to the outline"""
    if not hasattr(reg,'wide_'):
        from onward import plates
        c=reg.c; h=hull(reg); m=plates(reg)[0]['back'][2]>.5; Y=np.arange(200.,1240.,8.); th=np.radians(np.arange(-180.,181.,2.)); W=[]
        for y in Y: q=np.nonzero(m[int(curve(np.array([y]),c.rear_y)[0].clip(0,len(m)-1))])[0]; e=h.point(th,np.full(len(th),y))[:,0]; W.append(((q[-1]-c.back_axis)/-e.min(),(c.back_axis-q[0])/e.max()))
        reg.wide_=(Y,[soft1(np.clip(w,.8,1.),12.) for w in np.array(W).T]); print('head_back against the width of the hair (right, left)',[w[10:120:20].round(2).tolist() for w in reg.wide_[1]])
    Y,W=reg.wide_; return np.where(x<0,np.interp(y,Y,W[0]),np.interp(y,Y,W[1]))
def where(reg,x,y,z,folded=None):
    """place of a point in every picture: (column, row)"""
    import rear
    from onward import plates
    c=reg.c; P,rv,top,dep=plates(reg); a=np.abs(x); q=np.column_stack([-a,y,z,np.ones(len(a))])@reg.ob34.M; M=reg.ob34.M; tilt=np.radians(c.shell['fall'].get('yaw',32.)); z1=c.landmarks['tragus'][2]-60; m_=np.minimum(z-z1,0); q[:,0]+=m_*(np.sin(tilt)*np.hypot(M[0,0],M[2,0])-M[2,0])      # behind the ear the camera of head_34 really stands at 32 degrees; fitted to the face it comes out at 25
    tz=np.interp(z,np.arange(len(top)),top); m0=c.shell['fall'].get('left_to',1185.); row=curve(m0-np.abs(y-m0),c.side_y); dy=np.maximum(row-tz,0); row=np.maximum(row,tz+3)+48*(1-np.exp(-a/80))*(1-smooth(dy,20,150))*(1-smooth(tz-top.min(),25,90))
    V={'front':(x+c.skull_axis,y),'34':(q[:,0],q[:,1]),'left':(z,row),'back':(c.back_axis-x*wide(reg,x,y),curve(y,c.rear_y))}
    if rv: V['rear']=rv(np.column_stack([x,y,z]))
    if not hasattr(reg,'edges_'):       # where the hair ends beside ear and neck in the three pictures: what lies behind that is read mirrored at the edge
        from skin import matte
        r_=np.arange(1254); out=[]
        for v,row,col,sg in(('front',560,int(c.skull_axis)-300,1),('front',560,int(c.skull_axis)+300,-1),('34',560,250,1),('left',580,430,1),('left',580,430,-1)):
            m=blur(matte(c.name,v),2.)>.5; e=np.full(1254,np.nan); u=col
            for i in list(range(row,1250))+list(range(row,440,-1)):
                if i==row: u=col
                q=m[i] if sg>0 else m[i][::-1]; k=int(u if sg>0 else 1253-u)
                if not q[max(k-60,0):k+1].any(): continue
                k=max(k-60,0)+int(np.nonzero(q[max(k-60,0):k+1])[0].max()); f=np.nonzero(~q[k:])[0]; k=k+int(f[0])-1 if len(f) else 1253; e[i]=k if sg>0 else 1253-k; u=e[i]-6*sg
            i=np.nonzero(np.isfinite(e))[0]; j=i[(np.abs(np.gradient(e[i]))<25)]; e=soft1(np.interp(r_,j,e[j]),12.); e[:int(j.min())+6]=9e3*sg; out.append(e-5*sg)
        reg.edges_=out; print('hair beside ear and neck ends at (rows 480..960)',[e[480:961:80].round().astype(int).tolist() for e in out])
    if not hasattr(reg,'mattes_'): from skin import matte; reg.mattes_={v:blur(matte(c.name,v),1.5) for v in('front','34','left')}
    from skin import read
    E=reg.edges_; at=lambda e,r: np.interp(r,np.arange(1254),e); behind=z<c.landmarks['tragus'][2]-10; fold=lambda u,e,sg,v: np.where(((u-e)*sg>0)&behind&(read(reg.mattes_[v],V[v][0],V[v][1])<.75),2*e-u,u); mark=lambda v,a: folded.update({v:np.abs(a-V[v][0])>.5,'far '+v:np.abs(a-V[v][0])}) if folded is not None else None
    u,r=V['front']; u=np.where(x<0,fold(u,at(E[0],r),1,'front'),fold(u,at(E[1],r),-1,'front')); u=np.where(y<1200,u,V['front'][0]); mark('front',u); V['front']=(u,r); u,r=V['34']; u=fold(u,at(E[2],r),1,'34'); mark('34',u); V['34']=(u,r); u,r=V['left']; u=np.where((y>450)&(y<1100),fold(u,at(E[3],r),1,'left'),u); u=np.where(y>480,fold(u,at(E[4],r),-1,'left'),u); mark('left',u); V['left']=(u,r)
    return V

def sample(a,i,j):
    h,w=a.shape[:2]; i=np.clip(i,0,h-1.001); j=np.clip(j,0,w-1.001); y=i.astype(int); x=j.astype(int); fy,fx=i-y,j-x
    if a.ndim==3: fy,fx=fy[...,None],fx[...,None]
    return (a[y,x]*(1-fx)+a[y,x+1]*fx)*(1-fy)+(a[y+1,x]*(1-fx)+a[y+1,x+1]*fx)*fy

def meet(a,b,m,sizes=(10,6,3.5,2.),lim=14.):
    """where the locks of picture b lie as seen from picture a: b(p+f) ~ a(p), smooth, only where both show hair (m); a, b = brightness on the same grid"""
    I,J=np.mgrid[0:a.shape[0],0:a.shape[1]].astype(float); f=np.zeros(a.shape+(2,)); norm=lambda q: (q-blur(q,18.))/np.sqrt(blur((q-blur(q,18.))**2,18.)+30.)*25; a,b=norm(a),norm(b)
    for s in sizes:
        A,B=blur(a,s),blur(b,s); gy,gx=np.gradient(B); w=2.2*s+5
        for it in range(8):
            i,j=I+f[...,0],J+f[...,1]; e=A-sample(B,i,j); Gy,Gx=sample(gy,i,j),sample(gx,i,j); q=m/(1+(e/12)**2); S=[blur(q*v,w) for v in(Gy*Gy,Gx*Gx,Gy*Gx,Gy*e,Gx*e)]; r=.12*(S[0]+S[1])+.04*(blur(m,w)+1e-3); d=(S[0]+r)*(S[1]+r)-S[2]**2
            f[...,0]+=((S[1]+r)*S[3]-S[2]*S[4])/d; f[...,1]+=((S[0]+r)*S[4]-S[2]*S[3])/d; f=np.stack([blur(f[...,k],w*.35) for k in(0,1)],-1); l=np.hypot(f[...,0],f[...,1]); f*=(np.minimum(l,lim)/np.maximum(l,1e-6))[...,None]
    return f

def seams(reg):
    """per side (right = her right, x<0, first) and row: the angles at which one picture gives way to the next"""
    if hasattr(reg,'seams_'): return reg.seams_
    from onward import plates; from skin import read
    c=reg.c; h=hull(reg); o=c.shell['fall']; P=plates(reg)[0]; Y=np.arange(h.Y[0]+4,h.S.bottom-4,3.); A=np.arange(0,180.5,.5); dbg=[]; dbg2=[]; out=[]; moved={}; low_=[]
    for sg in(-1,1):
        T,YY=np.meshgrid(np.radians(A)*sg,Y); p=h.point(T,YY).reshape(-1,3); fd={}; V=where(reg,*p.T,folded=fd); C={}; M={}
        for v in ORDER:
            u,r=V[v]; hh,ww=P[v][2].shape[:2]; inn=(u>1)&(u<ww-2)&(r>0)&(r<hh-2); C[v]=(read(P[v][0],u,r)+read(P[v][1],u,r)).reshape(*T.shape,3); M[v]=(read(P[v][2],u,r)*inn*(1-fd.get(v,0*u)*(1. if v!='left' else 1-smooth(p[:,1],440,460)*(1-smooth(p[:,1],700,760))*(np.abs(np.degrees(T.ravel()))<100)))).reshape(T.shape)
        for v in('front','34'): sw=(fd[v]*smooth(p[:,1],470,490)*(1-smooth(p[:,1],690,720))).reshape(T.shape)>.5; C[v]=np.where(sw[...,None],C['left'],C[v]); M[v]=np.where(sw,M['left'],M[v])      # there the side picture stands in, see locks
        nn=h.normal(T,YY); nn[...,0]*=sg; view=dict(front=(0.,0,1.),left=(1.,0,0),back=(0,0,-1.)); view['34']=(np.sin(np.radians(32)),0,np.cos(np.radians(32))); view['rear']=(np.sin(np.radians(141)),0,np.cos(np.radians(141))); px_=h.radius(T,YY)*np.radians(.5); bad={v:(np.minimum((1/np.maximum(nn@np.array(view[v]),.1)-1.15).clip(0,None)**2,9.)+25.*(1-smooth(M[v],.5,.95)))*px_*o.get('stretch',.05) for v in ORDER}
        psi=np.abs(h._g(h.psi,T,YY)); at=lambda a: np.array([A[60:][np.argmax(q[60:]>a)] for q in psi]); lowf=smooth(Y,440,600)
        w=o.get('wedge',(800,1050)); f2=soft1(at(o.get('side_at',60.)),8.); up=1-smooth(Y,240,330); b2=o.get('temple',63.)*(1-up)+f2*up; b2=np.where(Y<430,b2,b2+(o.get('lobe',57.)-b2)*smooth(Y,430,560)); lk=np.array(o.get('lock',((560,72),(640,73),(700,73.5),(760,72),(830,79),(900,85)))).T; b2=b2+(np.interp(Y,*lk)-b2)*smooth(Y,500,560); b2=b2+(f2+3-b2)*smooth(Y,860,940); b1=o.get('front_top',35.)*(1-up)+soft1(at(o.get('front_psi',48.)),8.)*up; b1=b1+(soft1(np.array([A[np.argmax(~q)] for q in fd['34'].reshape(T.shape)]),4.)-b1)*smooth(Y,470,500); wf=o.get('front_row',600); b1=np.where(Y<wf-90,np.minimum(b1,b2-3),b1); b1=b1+(b2-1-b1)*smooth(Y,wf-90,wf); b1=b1+(b2-b1)*np.maximum(ramp(Y,w[0]-60,w[1]),0)**.8*(Y>w[0]-60) if sg>0 or not o.get('uneven',0) else b1
        if sg<0 and o.get('part'):      # her right side: the strands run crosswise from the parting, so head_34 covers them from there on; part = ((row, px beside the middle), ...) of the parting, part_to = rows where it goes over into the usual border
            xp=np.interp(Y,*np.array(o['part']).T); q_=h.point(T,YY); bp=np.array([A[np.argmax(np.abs(q_[i,:,0])>xp[i])] for i in range(len(Y))]); g_=1-smooth(Y,*o.get('part_to',(330,400))); b1=b1+(np.minimum(soft1(bp,2.),b1)-b1)*g_
            if o.get('part_side'): b2=b2+(np.maximum(soft1(at(o['part_side']),8.),b2)-b2)*(1-smooth(Y,*o.get('side_to',(380,470))))
        across=np.abs(h.radius(T,YY)*np.sin(T)); cr=smooth(Y,*o.get('crown',(200,300))); c0=o.get('crown_at',134.); b3=c0-1+(o.get('rear_from',(114.,110.))[0]-c0+1)*cr; b3=b3+(o.get('rear_from',(118.,110.))[1]-b3)*smooth(Y,430,560); b4=c0+(o.get('rear_until',139.)-c0)*cr; e=smooth(Y,*o.get('rear_ends',(980,1140))); corner=np.array([A[::-1][np.argmax(q[::-1]>.93*q.max())] for q in across]); m=np.minimum(soft1(corner,6.),o.get('corner',121.)); b3=b3+(m-b3)*e; b4=b4+(m-b4)*e
        tb=lambda k,b: soft1(np.interp(Y,*np.array(o[k]).T),5.) if k in o else b
        b3=tb('rear_a',b3); b4=tb('rear_b',b4); p_=p.reshape(*T.shape,3)
        if 'rear_z' in o:      # borders given by the place on the hull: depth on the flank, distance from the middle at the back (an angle jumps where the middle of the section moves)
            zt=np.interp(Y,*np.array(o['rear_z']).T); xt=np.interp(Y,*np.array(o['rear_x']).T); b3=soft1(np.array([A[120:][np.argmax(p_[i,120:,2]<zt[i])] for i in range(len(Y))]),4.); b4=soft1(np.array([A[-1-np.argmax(np.abs(p_[i,::-1,0])>xt[i])] for i in range(len(Y))]),4.)
        if '--preview' in sys.argv: np.savez_compressed(c.root/f'work/dbg_maps{sg}.npz',Y=Y,A=A,rad=h.radius(T,YY),**{f'C{v}':C[v].astype('f2') for v in ORDER},**{f'M{v}':M[v].astype('f2') for v in ORDER},**{f'bad{v}':bad[v].astype('f2') for v in ORDER},b=np.stack([b1,b2,b3,b4]))
        # the pictures do not agree to the pixel: on both sides of a seam they are shifted by half the difference until the locks meet
        I,J=np.mgrid[0:len(Y),0:len(A)].astype(float); W={v:np.zeros(I.shape+(2,)) for v in ORDER}; re=o.get('rear_ends',(980,1140)); note=[]
        for k,(a,b,ce) in enumerate((('front','34',b1),('34','left',b2),('left','rear',b3),('rear','back',b4))):
            alt=dict([(1,(wf,'front')),(3,(re[1],'left'))]).get(k); a_=np.array([a if alt is None or y<alt[0] else alt[1] for y in Y]); Ca=np.stack([C[v][i] for i,v in enumerate(a_)]); Ma=np.stack([M[v][i] for i,v in enumerate(a_)]); mm=Ma.clip(0,1)*M[b].clip(0,1); f=meet(Ca.mean(-1),C[b].mean(-1),mm,sizes=o.get('meet',(10,6,3.5,2.)),lim=o.get('meet_most',14.)); mf_=o.get('meet_fine') if k==0 else None; f=f if not mf_ else f+(meet(Ca.mean(-1),C[b].mean(-1),mm,sizes=mf_[0],lim=o.get('meet_most',14.))-f)*(smooth(Y,*mf_[1])*(1-smooth(Y,*mf_[2])))[:,None,None]      # meet_fine=(sizes, rows in, rows out): on top of the head the locks are brought together more exactly
            f=f*(1. if k<2 else o.get('rear_shift',1.))
            c_=soft1(ce/(A[1]-A[0]),6.)[:,None]; wt=np.exp(-((J-c_)/(o.get('reach',30.)*(1+.5*smooth(Y,540,600)[:,None]*(k==1))))**2)*smooth(I,0,8); wt=wt*(1-smooth(Y,*((wf-40,wf) if k==0 else (re[1]-40,re[1])))[:,None]) if k in(0,2) else wt; near=(np.abs(J-c_)<8)&(mm>.8); e0=np.abs(Ca-C[b]).mean(-1)[near].mean() if near.any() else 0
            cs_=[None if q is None else soft1(q/(A[1]-A[0]),6.)[:,None] for q in(None if k==0 else (b1,b2,b3)[k-1],(b2,b3,b4,None)[k])]; wa=wt if cs_[0] is None else wt*((J-cs_[0])/np.maximum(c_-cs_[0],4)).clip(0,1); wb=wt if cs_[1] is None else wt*((cs_[1]-J)/np.maximum(cs_[1]-c_,4)).clip(0,1)      # towards the next seam the shift of this one fades out
            sh_=np.full((len(Y),1),.5)      # with the border on the parting head_front stays as it is (a shift there would break off in the middle of the head), head_34 takes the whole way
            if k==0 and sg<0 and o.get('part'): sh_=.5*smooth(Y,*o.get('part_to',(330,400)))[:,None]
            for v in np.unique(a_): W[v]-=f*(sh_*wa*(a_==v)[:,None])[...,None]
            W[b]+=f*((1-sh_)*wb)[...,None]; e1=np.abs(sample(Ca,I-.5*f[...,0],J-.5*f[...,1])-sample(C[b],I+.5*f[...,0],J+.5*f[...,1])).mean(-1)[near].mean() if near.any() else 0; note.append(f'{e0:.0f}->{e1:.0f}')
        if 'rear_low' in o:      # head_rear ends at the shoulders: below it head_back goes on, its locks led up to those above; the shift fades out over a long way so that nothing breaks
            r0,r1,r2=o['rear_low']; f=meet(C['rear'].mean(-1),C['back'].mean(-1),M['rear'].clip(0,1)*M['back'].clip(0,1),lim=o.get('low_lim',16.)); k=(Y>r0)&(Y<r1); wt=(M['rear']*M['back'])[k].clip(0,1)+1e-3; s_=soft1((f[k][...,1]*wt).sum(0)/wt.sum(0),3.); mid_=np.interp(np.arange(len(A))*.5,(np.median(b3[k])-8,np.median(b3[k]),np.median(b4[k])-12,np.median(b4[k])),(0,1,1,0)); g=smooth(Y,r0-160,r0)*(1-smooth(Y,r1,r2)); W['back'][...,1]+=s_[None]*mid_[None]*g[:,None]
            e_=np.abs(C['rear']-sample(C['back'],I+W['back'][...,0],J+W['back'][...,1])).mean(-1); dk=blur(C['rear'].mean(-1),1.); e_=(blur(e_,1.2)/13.)**2+o.get('low_dark',.5)*((dk-blur(dk,14.)+25)/12).clip(0,6)+30*(1-M['rear'].clip(0,1))+30*(1-M['back'].clip(0,1)); q=np.nonzero(k)[0]; E_=np.full(len(A),Y[q[-1]]); j=np.arange(len(A)); E_=Y[q[0]]+3*path(e_[q].T,np.full((len(A),len(q)),o.get('low_step',3.)),steep=np.zeros(len(A),bool)); low_.append(E_); print('head_rear gives way to head_back at row',E_[220:340:20].astype(int),'shift (cells)',s_[220:340:20].round(1))
        for v in ORDER:
            g_=np.stack(V[v],-1).reshape(*T.shape,2).astype(float); q_=sample(g_,I+W[v][...,0],J+W[v][...,1])-g_; q_*=np.hypot(q_[...,0],q_[...,1])[...,None]<np.abs(W[v]).sum(-1,keepdims=True)*4.5+2; moved.setdefault(v,[]).append(q_.astype(np.float32)); C[v]=sample(C[v],I+W[v][...,0],J+W[v][...,1]); M[v]=sample(M[v],I+W[v][...,0],J+W[v][...,1])
        print('locks of neighbouring pictures brought together, difference at the seams',', '.join(note))
        Q=[]
        for k,(a,b,ce,tol) in enumerate((('front','34',b1,o.get('front_free',12.)),('34','left',b2,14.),('left','rear',b3,12.),('rear','back',b4,o.get('rear_free',12.)))):
            tl=np.full(len(Y),tol)
            if k<2: tl=np.where((Y>w[1]-10),8. if k==1 else 1.,np.where(Y>450,np.where((Y>560)&(Y<900),7.,14.),tl)); tl=np.where(Y>wf-10,1.,tl) if k==0 else tl; tl=np.where(Y<o.get('part_to',(330,400))[0],o.get('part_free',5.),tl) if k==0 and sg<0 and o.get('part') else tl; a_=[a if y<wf else 'front' for y in Y] if k==1 else None
            else: tl=np.where(Y>o.get('rear_ends',(980,1140))[1]-10,8. if k==3 else 1.,tl); a_=[a if y<o.get('rear_ends',(980,1140))[1] else 'left' for y in Y] if k==3 else None
            Ca=C[a] if a_ is None else np.stack([C[v][i] for i,v in enumerate(a_)]); Ma=M[a] if a_ is None else np.stack([M[v][i] for i,v in enumerate(a_)])
            bA=bad[a] if a_ is None else np.stack([bad[v][i] for i,v in enumerate(a_)]); cs=np.cumsum(bA-bad[b],1); cs-=cs.min(1,keepdims=True); gp=o.get({0:'gaps0',1:'gaps1'}.get(k,'gaps'),0.)*((np.maximum(blur(Ca.mean(-1),1.)-blur(Ca.mean(-1),14.),blur(C[b].mean(-1),1.)-blur(C[b].mean(-1),14.))+25)/12.).clip(0,6); d=gp+np.minimum((blur(np.abs(Ca-C[b]).mean(-1),1.2)/o.get('contrast',13.))**2,40.)+cs+1.*((A[None]-ce[:,None])/tl[:,None])**2+30*np.maximum(np.abs(A[None]-ce[:,None])/tl[:,None]-1.7,0)**2; Q.append(path(d,h.radius(T,YY)*np.radians(.5),1+(2.5 if k>1 else 0)*smooth(Y,380,560),Y>o.get('steep_from',560)))
        B=np.stack(Q,-1)*.5; B[:,0]=np.where(Y>500,B[:,1],B[:,0]); B=np.maximum.accumulate(B,-1); out.append(B); lab=(A[None,:,None]>=B[:,None,:]).sum(-1); lab=np.where((lab==3)&(Y[:,None]>low_[-1][None]),4,lab) if low_ else lab; dbg.append(np.take_along_axis(np.stack([C[v] for v in ORDER],2),lab[...,None,None],2)[:,:,0]); dbg2.append(np.array([(230,60,60),(60,200,60),(60,90,240),(200,60,220),(230,210,60)])[lab])
    reg.seams_=(Y,out); reg.moved_=moved; reg.last_=low_ if low_ else None
    if '--preview' in sys.argv: Image.fromarray(np.concatenate([np.concatenate([q[0][:,::-1],q[1]],1) for q in(dbg,dbg2)],0).clip(0,255).astype('uint8')).save(c.root/'work/dbg_seams.jpg',quality=90)
    return reg.seams_

def even_flank(reg,d,t):
    """from the temple to the widest place the head gets wider steadily: a hollow there hides a strip of the locks from the front camera, and the locks break off at its edge. Outlines stay (nothing goes beyond the widest place)"""
    c=reg.c; o=c.shell['fall']; r0,r1,e0,e1=o.get('even',(300,345,440,476)); use=np.zeros(len(d),bool); use[np.unique(t)]=True; Y=np.arange(r0-6,e1+7,6.); Z=np.arange(-340.,121.,8.); mv=np.zeros(len(d)); P=d[t]; q=np.concatenate([P.reshape(-1,3)]+[(P*np.array(w)[None,:,None]).sum(1) for w in((.5,.5,0),(0,.5,.5),(.5,0,.5),(1/3,1/3,1/3))]); most=[]
    z0=c.landmarks['tragus'][2]; from temple import lines; rh,_,zh=lines(c); end=np.interp(Y,rh,zh)-z0-o.get('even_from',40.)
    for sg in(-1,1):
        s=q[q[:,0]*sg>60]; i=np.rint((s[:,1]-Y[0])/6).astype(int); j=np.rint((s[:,2]-(z0+Z[0]))/8).astype(int); k=(i>=0)&(i<len(Y))&(j>=0)&(j<len(Z)); W=np.zeros((len(Y),len(Z))); np.maximum.at(W,(i[k],j[k]),s[k,0]*sg)
        for a in range(len(Y)): ok=W[a]>0; W[a]=np.interp(Z,Z[ok],W[a][ok]) if ok.sum()>3 else 0
        W=np.stack([soft1(x,1.) for x in W]); H=W.copy()
        for a in range(len(Y)):
            m=int(W[a].argmax()); h=[m]      # upper convex line from the widest place forwards
            n=max(int((end[a]-Z[0])/8),m+1)
            while h[-1]<n:
                f=h[-1]; sl=(W[a][f+1:n+1]-W[a][f])/(Z[f+1:n+1]-Z[f]); h.append(f+1+int(sl.argmax()))
            H[a,m:n+1]=np.interp(Z[m:n+1],Z[h],W[a][h])
        D=np.maximum(H-W,0); D=np.stack([soft1(x,1.5) for x in D]); D=np.stack([soft1(x,2.) for x in D.T],1)*(smooth(Y,r0,r1)*(1-smooth(Y,e0,e1)))[:,None]
        at=lambda F: sample(F,((d[:,1]-Y[0])/6).clip(0,len(Y)-1.01),((d[:,2]-z0-Z[0])/8).clip(0,len(Z)-1.01)); near=smooth(d[:,0]*sg-at(W),-26,-10)*(d[:,0]*sg>60)*use*((d[:,1]>Y[0])&(d[:,1]<Y[-1])); mv+=sg*at(D)*near; most.append(float(np.abs(at(D)*near).max()))
    d=d.copy(); d[:,0]+=mv; print('flank evened from the temple to the widest place, px (right, left)',np.round(most,1)); return d

def path(e,px,firm=None,steep=None):
    """from the first to the last row through e, sideways as far as it likes, where the sum along the way is smallest"""
    h,w=e.shape; E=e*np.clip(px,.3,None)/3.*(1. if firm is None else firm[:,None]); C=e[0]*1.; F=np.zeros((h,w),int); i=np.arange(w)
    for y in range(h):
        if steep is not None and steep[y] and y:      # hanging hair: at most one cell sideways per row (45 degrees), so the line never cuts across the locks
            q=E[y]+.5*np.clip(px[y],.3,None); Z=np.stack([np.r_[1e9,C[:-1]]+q,C,np.r_[C[1:],1e9]+q]); k=Z.argmin(0); F[y]=(i+k-1).clip(0,w-1); C=Z.min(0)+e[y]; continue
        s=np.cumsum(E[y]+.5*np.clip(px[y],.3,None)); a=C-s; m=np.minimum.accumulate(a); j=np.maximum.accumulate(np.where(a<=m,i,0)); r=m+s; b=(C+np.r_[0,s[:-1]])[::-1]; m2=np.minimum.accumulate(b); k=w-1-np.maximum.accumulate(np.where(b<=m2,i,0)); l=m2[::-1]-np.r_[0,s[:-1]]; k=k[::-1]; F[y]=np.where(r<=l,j,k); C=np.minimum(r,l)+e[y]
    q=np.zeros(h,int); x=int(C.argmin())
    for y in range(h-1,-1,-1): q[y]=x; x=F[y][x]
    return q

def locks(reg,D,N,zl=None,head=False,only=None):
    """colour of the hair at portrait points D: every place from one picture (seams), the tone goes over softly"""
    from onward import plates; from skin import read
    c=reg.c; h=hull(reg); P,rv,top,dep=plates(reg); x,y,z=D[:,:3].T; Y,B=seams(reg); th=np.degrees(np.arctan2(x,z-h.zc(y))); a=np.abs(th); r=np.maximum(np.hypot(x,z-h.zc(y)),30.); fd={}; V=where(reg,x,y,z if zl is None else zl,folded=fd); b=np.stack([np.where(x<0,np.interp(y,Y,B[0][:,k]),np.interp(y,Y,B[1][:,k])) for k in range(4)],1); px=r*np.pi/180; a0=a
    f_=smooth(z,c.landmarks['tragus'][2]-15,c.landmarks['tragus'][2]+15)*smooth(y,390,500)
    if not only:
        i,j=(y-Y[0])/(Y[1]-Y[0]),a0*2; on=smooth(i,-1,3)
        for v in ORDER: q=np.where((x<0)[:,None],sample(reg.moved_[v][0],i,j),sample(reg.moved_[v][1],i,j))*on[:,None]; V[v]=(V[v][0]+q[:,0],V[v][1]+q[:,1])
    def share(w): s=[smooth((a-b[:,k])*w[0],-w[1],w[1]) for k in range(4)]; return np.stack([1-s[0],s[0]*(1-s[1]),s[1]*(1-s[2]),s[2]*(1-s[3]),s[3]],1)
    hard=share((px,3.)); slow=share((1.,10.))
    mid=share((px,14.))
    if not only and getattr(reg,'last_',None):
        E_=np.where(x<0,np.interp(a,np.arange(len(reg.last_[0]))*.5,reg.last_[0]),np.interp(a,np.arange(len(reg.last_[1]))*.5,reg.last_[1]))
        for q,wd in((hard,3.),(mid,14.),(slow,60.)): t_=q[:,3]*smooth(y-E_,-wd,wd); q[:,4]+=t_; q[:,3]-=t_
    dark=0.*y
    if not only:      # behind the ear head_front and head_34 show the ear and not the hair: the side picture stands in
        for k,v in((0,'front'),(1,'34')):
            for q,wd in((hard,10.),(mid,60.),(slow,160.)): t_=q[:,k]*np.clip(fd['far '+v]/wd,0,1)*smooth(y,470,490)*(1-smooth(y,690,720)); q[:,2]+=t_; q[:,k]-=t_; dark=dark+t_ if wd==60. else dark
    if only: k=ORDER.index(only); hard=hard*0+np.eye(5)[k]; slow=mid=hard
    if not hasattr(reg,'tones_'): reg.tones_={v:blur(P[v][0],28.) for v in ORDER}
    K=[];L=[];F=[];O=[]
    for v in ORDER: u,rr=V[v]; hh,ww=P[v][2].shape[:2]; inn=(u>1)&(u<ww-2)&(rr>0)&(rr<hh-2); m=read(P[v][2],u,rr); K.append(m*inn); O.append(read(reg.tones_[v],u,rr)); L.append(read(P[v][0],u,rr)-O[-1]); F.append(read(P[v][1],u,rr))
    K=np.stack(K,1); q=.0004+smooth(K,.3,.85); w0=(slow+3e-3)*q; w0/=w0.sum(1,keepdims=True); w1=(mid+1e-3)*q; w1/=w1.sum(1,keepdims=True); w8=(hard+1e-3)*q; w8=(w8/w8.max(1,keepdims=True))**6; w8/=w8.sum(1,keepdims=True)
    if getattr(c,'pick',0): col=w8@np.array([(230,60,60),(60,200,60),(60,90,240),(200,60,220),(230,210,60)],float)
    else: col=(np.stack(O,1)*w0[...,None]).sum(1)+(np.stack(L,1)*w1[...,None]).sum(1)+(np.stack(F,1)*w8[...,None]).sum(1)
    fo=c.shell['fall'].get('fade_out')
    if fo and not only and not getattr(c,'pick',0):      # a bright strand that the next picture does not have must not end cut off: at the border both sides show the darker of the two pictures, within some px back to their own. fade_out=((border, px), ...), border 0..3 as in seams, 4 = head_rear above head_back
        dt=[(l_+f_1) for l_,f_1 in zip(L,F)]; lu_=[q.mean(-1) for q in dt]; pairs_=((0,1),(1,2),(2,3),(3,4),(3,4)); own=(np.stack(L,1)*w1[...,None]).sum(1)+(np.stack(F,1)*w8[...,None]).sum(1)
        for k,wd in fo:
            i,j=pairs_[int(k)]; dist=(a-b[:,int(k)])*px if k<4 else (y-E_ if getattr(reg,'last_',None) else 1e9+0*y); g_=np.exp(-(dist/wd)**2)*smooth(np.minimum(K[:,i],K[:,j]),.6,.9)
            if k==4: g_=g_*np.clip(slow[:,3]+slow[:,4],0,1)*(a>b[:,2])*(a<b[:,3])
            if k==3 and getattr(reg,'last_',None): g_=g_*(1-smooth(y-E_,-10,10))
            dm=np.where((lu_[i]<lu_[j])[:,None],dt[i],dt[j]); dm=np.where((dm.mean(-1)<own.mean(-1))[:,None],dm,own); col=col+(dm-own)*g_[:,None]; own=own+(dm-own)*g_[:,None]
    if c.shell['fall'].get('ear_shade'): col=col*(1-(c.shell['fall']['ear_shade']*dark*smooth(y,540,610)*(1-smooth(y,700,760)))[:,None]*np.array([.8,1.,1.2]))      # in the shade of the lobe, as in head_34
    if not head: return col
    f,l,bk=(read(dep[v],V[v][0],V[v][1]) for v in('front','left','back')); m1,m2=np.maximum(smooth(a0,45,62),smooth(np.abs(N[:,0]),.62,.8)),smooth(a0,125,150); fr_=c.shell['fall'].get('front_shows')      # front_shows=(rows from, to): above them hair is wherever head_front shows it and the front camera sees it, not only where the side picture agrees
    if fr_: m1=np.where(f>l,m1*(1-smooth(N[:,2],.12,.32)*(1-smooth(y,*fr_))),m1)
    return col,((f*(1-m1)+l*m1)*(1-m2)+bk*m2)*smooth((K*w8).sum(1),.75,.95)*(1-f_*m1*(1-smooth(K[:,2],.45,.9)))

def ease(m,rows,a):
    """a strand does not break: what it has to give way at a row it begins to give way above, a = px sideways per px of height (per column)"""
    out=m.copy(); step=np.diff(rows)
    for i in range(len(rows)-2,-1,-1): out[i]=np.maximum(m[i],out[i+1]-a*step[i])
    e=out.copy()
    for _ in range(4): e=np.pad(e,((1,1),(0,0)),mode='edge'); e=(e[:-2]+e[2:]+2*e[1:-1])/4
    return np.maximum(e,m)

def even_rows(a,e):
    """rows of the layer in front of the shoulders: close together over the shoulder, further apart above and below, going over little by little. A jump of the distance shows as a line across the strands, because the picture is sharper on one side of it"""
    o=[a]
    while o[-1]<e: y=o[-1]+5; o.append(o[-1]+9+11*(1-smooth(y,985,1085))+13*smooth(y,1105,1290))
    return np.array(o[:-1])

def tips(x,y,lum,lo,hi,s=22.):
    """1 above, 0 below: ends of strands of different length instead of a cut; x = across the strands"""
    k=x/s; i=np.floor(k); r=np.mod(np.sin(i*127.1+11.7)*43758.5,1.); q=np.abs(2*(k-i)-1); return smooth(lo+(hi-lo)*(.65*r+.35)*(1-.8*q**1.3)-y+.35*np.clip(lum,-45,45),-5,5)

def build(model,reg):
    import mane; from shell import Shell,Look,regions; from onward import ground,pictures
    c=reg.c; o=c.shell; g=o['grown']; G=o['fall']; L=c.landmarks; H,hair=pictures(reg); S=Shell(reg); h=hull(reg,S); hang=g['hang']; mm=float(np.abs(np.asarray(c.scale)).mean()); look={q:Look(H[q]) for q in H}; px=model.atlas.pixels
    l,t_,r_,b_=o.get('box',(2280,30,4070,1230)); split=l+int((r_-l)*.793); box=(l,t_,split,b_); lum=lambda col: col.mean(-1)
    # ---- behind the shoulders
    nt=G.get('around',84); a0=G.get('from',33.); fine=np.radians(np.linspace(a0,360-a0,4001)); fine=np.where(fine>np.pi,fine-2*np.pi,fine); q=h.point(fine,np.full(4001,900.)); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; i_=np.interp(np.linspace(0,s[-1],nt+1),s,np.arange(4001.)).round().astype(int); th=fine[i_]
    ends=lambda v,f: max(i for i in range(0,len(H[v])) if (H[v][i]>.5).sum()>3); bottom=min(S.bottom,float(np.interp(ends('back',0),curve(np.arange(0,2400.),c.rear_y),np.arange(0,2400.)))+10)
    Y=np.arange(hang-170.,bottom+16,G.get('step',20.)); TH,YY=np.meshgrid(th,Y); g_=np.radians(np.arange(-180.,180.,2.)); G_,Yg=np.meshgrid(g_,Y); R=mane.radial(model.face,S)(G_,Yg); k_=int(G.get('span',20)/2); roll=lambda f,q: f(np.stack([np.roll(q,i,1) for i in range(-k_,k_+1)]),0); near_=smooth(np.abs(np.degrees(G_)),74,88); full=roll(np.min,roll(np.max,R)); f_=np.pad(full,((0,0),(12,12)),mode='wrap'); full=np.maximum(blur(f_,1.5)[:,12:-12],R); R=R+(full-R)*near_; R=np.stack([np.interp(th,np.r_[g_,np.pi],np.r_[q,q[0]]) for q in R])      # the skull falls in behind the ear, the hair lies over it
    r=h.radius(TH,YY,True); y0=hang-25.; at_=lambda T,v: np.array([np.interp(v,Y,T[:,j]) for j in range(T.shape[1])]); q=(at_(R,y0)/at_(r,y0)).clip(.4,1.15); f=smooth(YY,y0,hang+140); r=np.where(YY<y0,R,r*(q+(1-q)*f))+3;      # as long as the head carries the hair the layer lies right on it
    D=np.stack([r*np.sin(TH),YY,h.zc(YY)+r*np.cos(TH)],-1); P0=reg.world(D+h.push(TH,YY)[...,None]*[0,0,1]); F,B=ground(model,reg,P0); x,y,z=P0[...,0],P0[...,1],P0[...,2]
    low=(YY>L['lobe'][1]+60); g0,g1=G.get('gap',(8.,4.)); gap=g0+(g1-g0)*smooth(YY,1130,1600); d=B(x,y); k_=int(np.argmin(np.abs(Y-1000.))); sunk=np.broadcast_to((D[k_,:,2]>G.get('divide',355.))[None]*1.,YY.shape); front=smooth(D[...,2],330.,380.); front=front+(sunk-front)*smooth(YY,1000,1110); m=np.maximum(ease(np.where((d>-300)&low,d+gap,-9e3)/mm,Y,G.get('lean',.9))+z/mm,0)*(1-front)
    for _ in range(2): m[:,1:-1]+=(np.maximum((m[:,:-2]+m[:,2:]+2*m[:,1:-1])/4,m[:,1:-1]*.999)-m[:,1:-1])*(1-smooth(YY,1000,1110))[:,1:-1]
    P=P0.copy(); P[...,2]-=m*mm; T=grid(len(D),nt+1); T=T[~((np.ptp(sunk.ravel()[T],axis=1)>0)&(YY.ravel()[T].min(1)>G.get('shoulder_gap',1115.))&(np.abs(np.ptp(m.ravel()[T],axis=1))>25))]; n=normals(P.reshape(-1,3),T)      # between the two the shoulder shows
    j_=np.arange(nt+1); rim_=np.array([np.abs(j_-j)[sunk[0]>0].min() if sunk[0,j]==0 else 9 for j in j_]); rimpx=np.broadcast_to((rim_*s[-1]/nt)[None],YY.shape)
    if (n*unit(P-reg.world(np.stack([0*YY,YY,h.zc(YY)],-1))).reshape(-1,3)).sum(1).mean()<0: T=T[:,::-1]; n=normals(P.reshape(-1,3),T)
    uv=rect(box,griduv(len(Y),nt+1)).reshape(-1,2); base=float(np.median(lum(hair['front'][300:900][H['front'][300:900]>.8]))); n0=h.normal(TH,YY)
    ir=np.arange(560,1100,4); fs=blur(H['front'],2.)>.5; ax_=int(round(c.skull_axis)); inn_=[]
    for y_ in ir: q=[np.nonzero(v)[0] for v in(fs[y_,ax_:],fs[y_,ax_::-1])]; inn_.append(max(q[0][0] if len(q[0]) else 0,q[1][0] if len(q[1]) else 0))
    inner=(ir,soft1(np.array(inn_,float),6.))      # where the hair beside the neck begins in head_front: up to there it goes on behind neck and ear
    def shade(p,nn,a):
        x,y,z=p.T; T_=L['tragus'][2]; lob=L['lobe'][1]+G.get('behind_lobe',0.); col=locks(reg,p,nn); lu=lum(blurred(a))-base; ps=np.abs(np.degrees(np.arctan2(nn[:,0],nn[:,2]))); xb=x*np.clip(.985-0*x,.8,1); mb=look['back'](c.back_axis-xb,curve(y,c.rear_y)); mf=look['front'](c.skull_axis+x,y); mf=np.maximum(mf,(1-smooth(np.abs(x)-np.interp(y,*inner),-14,6))*(1-smooth(y,*G.get('neck_cover',(880,960))))); fr=1-smooth(ps,70,95)
        ub=np.abs(np.arctan2(x,z-h.zc(y)))*400/16.; ui=np.floor(ub); yy=y-G.get('uneven_ends',0.)*((np.mod(np.sin(ui*91.7+3.1)*43758.5,1.)-.5)*(1-np.abs(2*(ub-ui)-1)**2)+.012*lu.clip(-40,40))      # strands of different length below the ear instead of a step
        al=mf*fr+(1-smooth(y,1130,1230)*(1-mb))*(1-fr); behind=smooth(T_-20-z,0,14)*np.maximum(smooth(look['left'](z,curve(np.minimum(y,1100.),c.side_y)),.3,.6),smooth(T_-150-z,0,40)); al=al*smooth(yy,lob-20,lob+5)+behind*(1-smooth(yy,lob+5,lob+45))*(1-al*smooth(yy,lob-20,lob+5))
        ac=np.abs(np.degrees(np.arctan2(x,z-h.zc(y))))*np.pi/180*400
        if G.get('hung'): in_=np.interp(y,*inner)-np.abs(x); al=al*(1-fr*smooth(yy+3.*(in_+14).clip(0,70),905,945)*(1-smooth(-in_,2,14)))      # beside the neck the front strands lie over the edge of this layer
        al=al*(1-smooth(y,1040,1110)*(1-smooth(a[:,2]+.5*lu.clip(-30,30),6,16))*(a[:,3]<.5))*(1-(a[:,3]>.5)*smooth(y,1190,1200)); r_=curve(y,c.side_y); e3=reg.edges_[3]; k0=int(np.argmax(e3<5e3))+3; zl=np.interp(r_,np.arange(1254),e3); zl=np.where(r_<k0,e3[k0]-.6*(k0-r_),zl); s_=smooth(yy,lob-20,lob+10); al=al*(smooth(zl-z,2,14)*(1-s_)+s_)      # beside the ear the hair that lies on the head is seen, as in head_left
        top=hang+G.get('top',-122.); al=al*(1-tips(ac+7,y,-lu,top-34,top+34)); return np.column_stack([col,255*np.clip((al-.5)*2.6+.5,0,1)])
    def blurred(a):      # brightness of the strand at a texel, from the first pass
        return bl[np.rint(a[:,1]-.5).astype(int).clip(0,4095)-t_,np.rint(a[:,0]-.5).astype(int).clip(0,4095)-l]
    model.atlas.paint(uv,T,np.column_stack([D.reshape(-1,3),n0.reshape(-1,3),uv]),lambda p,nn,a: locks(reg,p,nn)); bl=blur(px[t_:b_+1,l:r_+1,:3],3.); model.atlas.paint(uv,T,np.column_stack([D.reshape(-1,3),n0.reshape(-1,3),uv,rimpx.ravel(),sunk.ravel()]),shade)
    if '--preview' in sys.argv:      # everything the colours need, to try seams without a build (r/hair.py)
        import pickle; C_={}
        for k in dir(c):
            try:
                if not k.startswith('_'): pickle.dumps(getattr(c,k)); C_[k]=getattr(c,k)
            except Exception: pass
        P_,rv_,top_,dep_=reg.plates_; R_=mane.radial(model.face,S); ga=np.radians(np.arange(-180.,180.5,1.)); gy=np.arange(100.,1100.,4.)
        pickle.dump(dict(c=C_,plates={k:tuple(np.asarray(q,np.float16) for q in v) for k,v in P_.items()},top=top_,dep={k:np.asarray(v,np.float16) for k,v in dep_.items()},M34=reg.ob34.M,edges=reg.edges_,hull={k:getattr(h,k) for k in('Y','th','zc_','R','N','D','psi')},ends=(S.top,S.bottom),rear=dict(M=rv_.M,lim=rv_.lim,dir=rv_.dir,S=rv_.S,shape=(rv_.plate.h,rv_.plate.w)),head=(ga,gy,R_(*np.meshgrid(ga,gy))),face=model.face[:2],world=[reg.world(np.array([[0,0,0.],[1,0,0],[0,1,0],[0,0,1]])),reg.portrait(np.array([[0,0,0.],[1,0,0],[0,1,0],[0,0,1]]))],seams=reg.seams_,moved=reg.moved_),open(c.root/'work/hair.pkl','wb'))
    # ---- in front of the shoulders
    sheets=[]; e_=float(ends('front',0))+22; rows=np.unique(np.r_[np.arange(G.get('front_from',820.),1040.,20.),np.arange(1040.,1150.,9.),np.arange(1150.,e_,21.)]) if not G.get('even_rows') else even_rows(G.get('front_from',820.),e_); nc=G.get('front_columns',20); mf=blur(H['front'],2.); solid=np.asarray(Image.fromarray(((H['front']>.5)*255).astype('uint8')).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9)))>0; thick=Look(blur(H['front'],15.)); ax=int(round(c.skull_axis))
    for sg in(-1,1):
        w=solid[:,ax::-1] if sg<0 else solid[:,ax:]; e=np.full((len(rows),2),np.nan)
        for i,y_ in enumerate(rows):
            q=np.nonzero(w[int(min(y_,len(w)-1))])[0]
            if len(q)>14: e[i]=q[0],q[-1]
        i=np.arange(len(rows)); ok=np.isfinite(e[:,0]); e=np.stack([soft1(np.interp(i,i[ok],q[ok]),1.5) for q in e.T],1); e+=[-16,18]; wide=np.array([np.abs(h.point(np.radians(np.arange(40.,130.,2.))*sg,np.full(45,y_))[:,0]).max() for y_ in rows]); e[:,1]=np.minimum(e[:,1],wide*G.get('share',.94)+np.maximum(rows-G.get('spread_from',1100.),0)*G.get('spread',1.1)); X=sg*(e[:,:1]+(e[:,1:]-e[:,:1])*np.linspace(0,1,nc+1)[None]); YF=np.broadcast_to(rows[:,None],X.shape); hung=G.get('hung'); Z=h.flank(X,YF,bool(hung))+4; Q=np.stack([X,YF,Z],-1)
        if hung and sg>0 and 'lock' in G.get('far',{}):      # and one lock further forward still, up to the outline head_34 shows on the far side: ((row, px forwards),...) for its outer part
            wq=((np.abs(X)-e[:,:1])/np.maximum(e[:,1:]-e[:,:1],20)).clip(0,1); Z=np.maximum(Z,h.flank(X,YF)+4+np.interp(rows,*np.array(G['far']['lock'],float).T)[:,None]*smooth(wq,.05,.75)); Q[...,2]=Z
        W=reg.world(Q); d=F(W[...,0],W[...,1]); has=d>-300; first=np.where(has.any(0),rows[has.argmax(0)],rows[-1]);
        gp=G.get('front_gap',(2.5,8.)); bulk=thick(c.skull_axis+X,YF); out=ramp(rows[:,None]-first,0,G.get('emerge',60.)); gap=gp[0]+gp[1]*smooth(bulk,.35,1.)*out; m=ease(np.where(has,d+gap,-9e3)/mm,rows,G.get('front_lean',3.2))-W[...,2]/mm
        jj=np.arange(nc+1); i0=np.minimum(has.argmax(0)+1,len(rows)-1); crest=soft1(rows[i0]*1.,1.2); zc_=soft1((Z+m)[i0,jj],1.2); over=soft1(np.clip(zc_-Z[i0,jj]+G.get('under',85.),G.get('least',130.),215.),1.2); up_=(crest[None]-rows[:,None]); k_=(up_/over).clip(0,1); on_=up_>0; Q[...,2]=np.where(on_,zc_-up_.clip(0,None),Z+m); Q[...,1]=np.where(on_,crest-gp[0]/mm+(gp[0]+3.+(over*mm)**2/(2*G.get('round',110.)))/mm*k_**2,YF-gp[0]/mm*(1-(-up_/40).clip(0,1)))
        if hung:      # one piece from the hair behind the ear down to the chest, as head_34 shows it on both sides: on the hull above, then forwards in time to clear the shoulder. hung=(row where it begins on her right, on her left)
            z_=ease(np.where(has,d+gap,-9e3)/mm,rows,G.get('hang_lean',1.1)); z_=np.where(z_>-5e3,z_,-9e3)-reg.world(np.zeros((1,3)))[0,2]/mm; z_=np.maximum(Z,z_); k1=np.exp(-.5*(np.arange(-3,4)/1.4)**2); k1/=k1.sum(); soft=np.stack([np.convolve(np.pad(np.interp(np.arange(rows[0],rows[-1]+1,7.),rows,q),3,mode='edge'),k1,'valid') for q in z_.T],1); soft=np.stack([np.interp(rows,np.arange(rows[0],rows[-1]+1,7.),q) for q in soft.T],1); Q=np.stack([X,YF,np.maximum(soft,z_)],-1)
            bu=G.get('bulge')
            if bu: hb=bu[0]*np.sin(np.pi*np.linspace(0,1,nc+1))[None]**.8*(smooth(rows,*bu[1])*(1-smooth(rows,*bu[2])))[:,None]; Q[...,1]-=hb; Q[...,2]+=bu[3]*hb      # a round strand over the shoulder instead of a flat band: bulge=(px, (rows in), (rows out), share forwards); both edges stay where they are
        W=reg.world(Q)      # over the crest of the shoulder every strand goes on backwards for as long as the picture is read upwards, and dives into the skin there
        T2=grid(len(rows),nc+1); nf=normals(W.reshape(-1,3),T2); T2,nf=(T2[:,::-1],-nf) if nf[:,2].mean()*np.sign(np.asarray(c.scale)[2])<0 else (T2,nf)
        bx=(split+12,t_,r_,(t_+b_)//2-6) if sg<0 else (split+12,(t_+b_)//2+6,r_,b_); u2=rect(bx,griduv(len(rows),nc+1)).reshape(-1,2); start=np.broadcast_to(crest-over+14,X.shape) if not hung else np.full(X.shape,hung[0 if sg<0 else 1],float); outer=0*X; rim=np.broadcast_to(np.abs(X[:,-1:])-6,X.shape)
        # as bright at the crest of the shoulder as the hair that hangs down above it, back to the picture within a hand's breadth
        yc=crest[None]-np.arange(6.,60.,6.)[:,None]; xc=np.broadcast_to(X[i0,jj],yc.shape); above=locks(reg,np.stack([xc,yc,h.flank(xc,yc)],-1).reshape(-1,3),n0.reshape(-1,3)[:xc.size]).reshape(*yc.shape,3).mean(0); yc=2*crest[None]-yc; below=locks(reg,np.stack([xc,yc,h.flank(xc,yc)],-1).reshape(-1,3),n0.reshape(-1,3)[:xc.size],only='front').reshape(*yc.shape,3).mean(0); jump=np.stack([soft1(q,1.) for q in (above-below).T],1).clip(-45,45)*(0 if hung else 1); print('in front of the shoulder: tone brought to the hair above by up to',np.abs(jump).max(0).round())
        more=np.concatenate([np.broadcast_to(jump[None],(*X.shape,3)),np.broadcast_to(crest[None,:,None],(*X.shape,1)),np.broadcast_to(np.abs(X[:,:1])[...,None],(*X.shape,1))],-1).reshape(-1,5)
        def shade2(p,nn,a):
            col=locks(reg,p,nn,only='front'); col=col+a[:,3:6]*np.exp(-np.maximum(p[:,1]-a[:,6],0)/G.get('fade',45.))[:,None]; m_=look['front'](c.skull_axis+p[:,0],p[:,1]); lu=lum(col)-base; al=m_*(1-np.where(a[:,2]>.5,smooth(a[:,0]-p[:,1],-3,3),tips(np.abs(p[:,0])+5,p[:,1],-lu,a[:,0]-(60 if hung else 26),a[:,0]+(60 if hung else 26),18.)))*np.where(p[:,1]<1330,smooth(a[:,1]-np.abs(p[:,0])+.7*lu.clip(-40,40),-4,8),1); up=a[:,6]-p[:,1]; al=al*np.where((up>0)&(not hung),smooth(np.abs(p[:,0])-a[:,7]-10-.9*up+.6*lu.clip(-30,30),-4,8),1)      # behind the crest the strands beside the neck come to a point away from it
            if hung: k_=smooth(p[:,1],795,990)*(1-smooth(p[:,1],1010,1120)); al=al*(1-(k_>0)*(1-smooth(np.abs(p[:,0])-a[:,7]+12-(sum(G.get('neck_free',(12.,30.)))+12)*k_+.6*lu.clip(-30,30)*k_,-4,8)))      # beside the neck, where it widens into the shoulder, the strand keeps away from the skin
            return np.column_stack([col,255*np.clip((al-.5)*2.6+.5,0,1)])
        model.atlas.paint(u2,T2,np.column_stack([np.stack([X,YF,Z],-1).reshape(-1,3),nf,start.ravel(),rim.ravel(),outer.ravel(),more]),shade2); sheets.append((W,T2,nf,u2,YF,first))
    # ---- even edges, no crumbs; only triangles that show something
    a_=px[t_:b_,l:r_,3]; a_[:]=((blur(a_,1.6)-127)*3+127).clip(0,255).astype('uint8'); on=a_>127; lab=regions(on); size=np.bincount(lab[on],minlength=lab.max()+1); a_[on&(size[lab]<700)]=90
    hole=~on; lab=regions(hole); size=np.bincount(lab[hole],minlength=lab.max()+1); a_[hole&(size[lab]<900)]=255
    al=np.asarray(Image.fromarray(px[...,3]).filter(ImageFilter.MaxFilter(5)))>127; bc=np.array([[i,j,8-i-j] for i in range(9) for j in range(9-i)])/8.
    def shown(T,uv): q=(uv[T][:,None]*bc[None,:,:,None]).sum(2); return T[al[q[...,1].astype(int).clip(0,4095),q[...,0].astype(int).clip(0,4095)].any(1)]
    w=o.get('weights',6)
    def put(name,q,t,nn,uv): i,j=np.unique(t,return_inverse=True); model.add(name,q.reshape(-1,3)[i],j.reshape(-1,3),uv[i],w,nn.reshape(-1,3)[i])
    T1=shown(T,uv); put('Hair',P,T1,n,uv); n_f=0
    for W,T2,nf,u2,YF,first in sheets: T3=shown(T2,u2); n_f+=len(T3); put('Hair',W,T3,nf,u2)
    # inside=mm by which the inner layer lies behind the outer one: with 3 the thinned model showed it through the hair
    r2=np.unique(np.r_[np.arange(0,len(Y),3),len(Y)-1]); c2=np.arange(0,nt+1,3); I=(r2[:,None]*(nt+1)+c2).ravel(); T2=grid(len(r2),len(c2)); T2=T2 if (T[0]==grid(len(D),nt+1)[0]).all() else T2[:,::-1]; T2=shown(I[T2],uv); q_=D.reshape(-1,3)[T2].mean(1); T2=T2[(q_[:,1]>L['lobe'][1]+15)&(YY.ravel()[T2].max(1)<G.get('inside_to',1110.))]; put('HairIn',P-G.get('inside',5.)*n.reshape(P.shape),T2[:,::-1],-n,uv); n_i=len(T2)
    for W,T2,nf,u2,YF,first in sheets: k=(YF.ravel()[T2].min(1)<1150); T3=shown(T2[k],u2); n_i+=len(T3); jn=np.arange(W.shape[1]); jn=np.broadcast_to(np.minimum(jn,jn[::-1])[None],W.shape[:2]).ravel(); e_in=.4+(G.get('inside',5.)-1.9)*smooth(jn,0,1.5); put('HairIn',W-e_in.reshape(*W.shape[:2],1)*nf.reshape(W.shape),T3[:,::-1],-nf,u2)      # close to the outer layer at the outermost column only: else it shows as a dark rim beside the strand; closer further in as well and the thinned model shows it through the hair
    model.save_as=dict(Hair='Body',HairIn='Body')      # shared.py expects 'Hair' as a full grid of points to leave rows out of; these sheets only have the points they need and are thinned like the body
    model.hair_ends=float(min(P[...,1].min(),min(s[0][...,1].min() for s in sheets))); print(f'hair hangs down to {model.hair_ends:.0f} mm, behind the shoulders by up to {m.max():.0f} px, triangles {len(T1)} behind, {n_f} in front, {n_i} inside'); return S
