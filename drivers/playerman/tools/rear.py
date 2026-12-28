"""The picture from diagonally behind (head_rear.png): fills the gap between side and back picture, where both are seen edge-on:
hair behind the ears, skin behind the ears, nape. An affine camera is fitted to three things: the ear, the outline of the finished head
and the hairline behind the ear and at the nape; what is left over is evened out by a smooth field."""
from surface import *
from PIL import Image
# in head_rear.png: top of the ear, lobe, root of the ear at the back
EAR=dict(playerman=[(906,511),(898,748),(842,610)],ray=[(872,536),(868,718),(826,620)],frank=[(882,483),(887,671),(843,590)],jack=[(850,496),(841,705),(792,610)],jason=[(864,412),(843,639),(793,535)],playerwoman=[(840,521),(831,719),(790,625)],sofia=[(867,471),(865,712),(819,565)],sally=[(891,452),(879,679),(828,560)])

def hairline(reg,d,t):
    """points of the finished head (near side) where hair meets skin, behind the ear and at the nape"""
    from skin import matte,classes,read; import ear as own
    c=reg.c; e=own.get(c); x,y,z=d.T; g=np.cross(d[t[:,1]]-d[t[:,0]],d[t[:,2]]-d[t[:,0]]); m=d[t].mean(1); s=np.sign((g*(m-[0,520,540])).sum(1).mean()); g=unit(g*s); out=[]
    for v,face,u,r in(('left',-g[:,0],z,curve(y,c.side_y)),('back',-g[:,2],c.back_axis-x,curve(y,c.rear_y))):
        a=read(matte(c.name,v),u,r); cl=classes(c.name,v); sk=read(((cl==2)|(cl==3)).astype(np.float32),u,r); k=(face>.62)&(m[:,0]<5)&(m[:,2]<c.landmarks['tragus'][2]-25)&(m[:,1]>420)
        if e is not None: k&=e.ratio(m[:,2],curve(m[:,1],c.side_y))>1.12
        q=a[t]; k&=(q.max(1)>.5)&(q.min(1)<.5)&(sk[t].max(1)>.3)
        for i,j in((0,1),(1,2),(2,0)): f=(q[:,i]-.5)*(q[:,j]-.5)<0; f&=k; w=((.5-q[f,i])/(q[f,j]-q[f,i]))[:,None]; out.append(d[t[f,i]]*(1-w)+d[t[f,j]]*w)
    return np.concatenate(out)

class Rear:
    def __init__(self,reg,d,t):
        """d, t = the finished head (hair included), portrait points"""
        from skin import matte,classes,grow,shrink,soft,Spline; import ear as own
        c=self.c=reg.c; n=c.name; self.plate=reg.head['rear']; self.cl=cl=classes(n,'rear'); m=matte(n,'rear'); sk=((cl==2)|(cl==3))&self.plate.mask; h=(m>.5)|sk; L=c.landmarks; e=own.get(c); yy,xx=np.mgrid[0:self.plate.h,0:self.plate.w].astype(np.float32); ok=((cl==1)|sk|(m>.3))&self.plate.mask; near=d[(d[:,0]<=5)&np.isin(np.arange(len(d)),t)]; every=d[np.unique(t)]
        if n in EAR:
            P=np.array(EAR[n],float); f0,f1=e.free[e.free[:,1].argmin()],e.free[e.free[:,1].argmax()]; A=np.array([(-L['earTop'][0]-10,float(e.inv(f0[1])),f0[0]),(-L['lobe'][0]-6,float(e.inv(f1[1])),f1[0])]); X=P[:2]
            (tx,ty),(lx,ly),(bx,by)=P; line=np.interp(yy,(ty-14,ty,ty+(by-ty)*.4,by,by+(ly-by)*.6,ly,ly+16),(tx-10,tx-32,bx+2,bx-9,bx,lx-34,lx-20)); ok&=~((xx>line)&(yy>ty-14)&(yy<ly+16)); self.edge=(line[:,0],int(ty-14),int(ly+16)); far=(xx>line-12)&(yy<ly+10)
        else: A=np.zeros((0,3)); X=np.zeros((0,2)); far=xx>1254
        f=np.radians(45); M=np.array([[-np.cos(f),0,np.sin(f),0],[0,1.,0,0]]); hull=lambda q: np.column_stack([q,np.ones(len(q))])@M.T; T_=hull(every); r=np.nonzero(h.any(0))[0]; top=float(np.nonzero((m>.5).sum(1)>12)[0][0]); M[0,3]=(r.min()+r.max())/2-(T_[:,0].min()+T_[:,0].max())/2 if not len(A) else (X-hull(A))[:,0].mean(); M[1,3]=(X-hull(A))[:,1].mean() if len(A) else top-T_[:,1].min()
        # hairline of the picture
        b=(grow((m>.5).astype(np.float32),5)>.5)&(m<.5)&sk&~far&(yy>380); B=np.column_stack(np.nonzero(b))[:,::-1].astype(float); B=B[::max(len(B)//1500,1)]; H=hairline(reg,d,t); H=H[::max(len(H)//400,1)]
        fix=every[::max(len(every)//60,1)]; U=[];
        for it in range(40):
            h_=hull(H) if len(H) else np.zeros((0,2)); q=hull(every); S,Tg=[],[]
            if len(H) and len(B): D=np.linalg.norm(h_[:,None]-B[None],axis=-1); j=D.argmin(1); dist=D.min(1); wn=np.where(dist<90,1/np.maximum(dist,6),0)
            Ru=[(np.column_stack([A,np.ones(len(A))]),X[:,0],np.full(len(A),6.))] if len(A) else []; Rv=[(np.column_stack([A,np.ones(len(A))]),X[:,1],np.full(len(A),6.))] if len(A) else []
            if len(H) and len(B): h1=np.column_stack([H,np.ones(len(H))]); g=wn*12*12/len(H); Ru.append((h1,B[j,0],g)); Rv.append((h1,B[j,1],g))
            su,sv,sw=[],[],[]
            for row in range(int(top)+30,(int(X[1,1]) if len(A) else 720),12):
                k=np.abs(q[:,1]-row)<8; x_=np.nonzero(h[row])[0]
                if k.sum()<4 or len(x_)<9: continue
                i=np.nonzero(k)[0]; su+=[every[i[q[i,0].argmin()]],every[i[q[i,0].argmax()]]]; sv+=[x_.min(),x_.max()]
            if su: su=np.array(su); sv=np.array(sv,float); h1=np.column_stack([su,np.ones(len(su))]); res=np.abs(h1@M[0]-sv); Ru.append((h1,sv,4.*8/np.maximum(res,8)*20/len(sv)))
            i=np.argsort(q[:,1])[:12]; h1=np.column_stack([every[i],np.ones(12)]); Rv.append((h1,np.full(12,top),np.full(12,.7)))
            if it==0: M0=M.copy()
            h1=np.column_stack([fix,np.ones(len(fix))]); f_=[.10,.25]
            for ax,R in((0,Ru),(1,Rv)):
                R=R+[(h1,h1@M0[ax]+np.mean((h1@M[ax]-h1@M0[ax])),np.full(len(fix),f_[ax]))]; a=np.concatenate([r_[0]*r_[2][:,None] for r_ in R]); b_=np.concatenate([r_[1]*r_[2] for r_ in R]); M[ax]=np.linalg.lstsq(a,b_,rcond=None)[0]
        self.M=M; h_=hull(H); k=np.zeros(0,bool); src,mov=[A],[X-hull(A)] if len(A) else []
        if len(H) and len(B): D=np.linalg.norm(h_[:,None]-B[None],axis=-1); k=D.min(1)<60; src.append(H[k][::3]); mov.append((B[D.argmin(1)]-h_)[k][::3]*.9)
        q=every[every[:,1]<A[0,1]-60][::40] if len(A) else every[::60]; src.append(q); mov.append(np.zeros((len(q),2))); src=np.concatenate(src); mov=np.concatenate(mov); self.S=Spline(src,mov,120.); self.lim=float(np.abs(mov).max())
        self.dir=unit(np.cross(M[1,:3],M[0,:3])[None])[0]; self.dir*=-np.sign(self.dir[2]); left=np.linalg.norm(mov[len(A):len(A)+int(np.ceil(k.sum()/3))],axis=1) if k.any() else np.zeros(1)
        print(f'rear picture: from {np.degrees(np.arctan2(-self.dir[0],-self.dir[2])):.0f} degrees beside straight behind, {np.degrees(np.arcsin(-self.dir[1])):.0f} from above; ear off by {np.linalg.norm(X-hull(A),axis=1).round() if len(A) else "-"} px, hairline {k.sum()} of {len(H)} points off by {np.median(left):.0f} px (90%: {np.percentile(left,90):.0f})')
        self.ok=soft(shrink(ok.astype(np.float32),9),2.)
    def beside(self,u,v):
        """columns behind the ear of the picture: folded back into the strip between ear and hairline (or the hair above it), at true size"""
        if not hasattr(self,'edge'): return u
        if not hasattr(self,'strip'):
            from skin import matte; from costume import gauss
            l,r0,r1=self.edge; m=matte(self.c.name,'rear'); w=np.zeros(len(l))
            for r in range(r0,r1): b=int(l[r])-14; h=np.nonzero(m[r,b-140:b][::-1]>.4)[0]; w[r]=(h[0] if len(h) else 140)-6
            self.strip=np.where(w<8,60.,gauss(w,3).clip(6,70))
        l,r0,r1=self.edge; i=np.rint(v).astype(int).clip(0,len(l)-1); b=l[i]-14; w=self.strip[i]; d=np.maximum(u-b,0)%(2*w); return np.where((u>b)&(i>=r0)&(i<r1),b-np.minimum(d,2*w-d),u)
    def __call__(self,D):
        D=np.column_stack([-np.abs(D[:,0]),D[:,1],D[:,2]])
        if len(D)>60000:
            from skin import LowView; self.lim_=self.lim; r=LowView.grid(self,D)
        else: r=self.S(D)
        return tuple((np.column_stack([D,np.ones(len(D))])@self.M.T+r.clip(-self.lim,self.lim)).T)
    def face(self,D,n): return (n*np.column_stack([np.where(D[:,0]>0,-1.,1.),np.ones(len(D)),np.ones(len(D))]))@self.dir

def get(reg,face=None):
    if not hasattr(reg,'rear_'):
        from skin import CACHE; reg.rear_=Rear(reg,*face) if 'rear' in reg.head and (CACHE/f'maps/{reg.c.name}_rear_matte.png').exists() else None
    return reg.rear_
