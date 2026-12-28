"""Longer hair: a shell around the head with the outlines of the hair in the front, side and back portraits.
Colour and transparency come from the hair masks (cache/masks), so parting, fringe and ragged ends are those of the pictures.
Portrait pixels: X from the middle (person's left = +), Y down, Z towards the face.

driver.py: shell = dict(centre=(Y,Z) of the skull, gap=px the shell stands off, box=...)"""
from surface import *
from haircut import polar,wrap
from auto import hairmask,figure
from skin import matte,read,earshape

def blur(a,k):
    k=max(k,.3); r=int(3*k)+1; g=np.exp(-.5*(np.arange(-r,r+1)/k)**2); g/=g.sum(); return np.convolve(np.pad(a,r,mode='edge'),g,'valid')

class Look:
    """bilinear reading of a mask"""
    def __init__(self,m): self.m=m.astype(np.float32); self.h,self.w=m.shape
    def __call__(self,x,y):
        ok=(x>=0)&(y>=0)&(x<self.w-1)&(y<self.h-1); x=np.clip(x,0,self.w-1.01); y=np.clip(y,0,self.h-1.01); i,j=x.astype(int),y.astype(int); u,v=x-i,y-j; m=self.m; return ((m[j,i]*(1-u)+m[j,i+1]*u)*(1-v)+(m[j+1,i]*(1-u)+m[j+1,i+1]*u)*v)*ok

class Shell:
    """horizontal sections: superellipses between the outlines of the hair in the front, back and side portraits"""
    def __init__(self,reg):
        c=reg.c; S=c.shell; self.c=c; self.reg=reg; n=c.name; self.H={v:matte(n,v) for v in('front','left','back')}; self.F={v:figure(c.root/f'head_{v}.png') for v in('front','left','back')}
        self.Y0,self.Z0=S['centre']; self.gap=S.get('gap',7); self.p=S.get('round',2.25); ax=c.skull_axis; self.ax=ax; hf,hs,hb=(self.H[v]>.5 for v in('front','left','back'))
        def ext(m,r):
            q=np.nonzero(m[int(np.clip(r,0,1253))])[0]; return (q.min(),q.max()) if len(q)>6 else (np.nan,np.nan)
        sol=lambda m: np.array(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9)))>0     # single strands belong to the cards
        hf,hs,hb,sf,ss=map(sol,(hf,hs,hb,self.F['front'],self.F['left'])); first=lambda m: int(np.nonzero(m.sum(1)>8)[0][0]); self.top=float(first(sf))
        Y=np.arange(self.top,1254,3.); f=np.array([ext(hf,y) for y in Y]); g=np.array([ext(hb,curve(y,c.rear_y)) for y in Y]); s=np.array([ext(hs,curve(y,c.side_y)) for y in Y]); fs=np.array([ext(ss,curve(y,c.side_y)) for y in Y])
        ends=lambda q: Y[np.isfinite(q[:,0])].max(); raw=lambda v,m: Y[np.isin(np.arange(len(Y)),[i for i,y in enumerate(Y) if (self.H[v][int(np.clip(m(y),0,1253))]>.5).sum()>3])].max()
        self.bottom=float(max(raw('front',lambda y:y),raw('left',lambda y:curve(y,c.side_y)),raw('back',lambda y:curve(y,c.rear_y))))+4
        def line(a,sign,k=S.get('smooth',6)):
            """outline, smoothed; where the hair has ended (ragged tips) the last full width goes on, slowly narrower"""
            i=np.arange(len(a)); ok=np.isfinite(a); a=np.interp(i,i[ok],a[ok])*sign; e=int(np.nonzero(ok)[0].max()); w=S.get('tips',30); j0=max(e-w,1); full=np.median(a[max(j0-12,0):j0+1]); t=i>j0; a[t]=np.maximum(a[t],full-(i[t]-j0)*S.get('narrow',.5)); return blur(a,k)*sign
        n0=lambda q,r: np.where(np.isfinite(q),q,r)
        self.Y=Y; self.xl=line(np.fmin(f[:,0]-ax,c.back_axis-g[:,1]),-1); self.xr=line(np.fmax(f[:,1]-ax,c.back_axis-g[:,0]),1); self.zb=line(s[:,0],-1); hz=line(s[:,1],1); fz=line(fs[:,1],1)
        if hasattr(c,'ear_'):       # hair hidden behind the ears is as wide as above and below them
            e=(Y>c.landmarks['earTop'][1]-45)&(Y<c.landmarks['lobe'][1]+15); i=np.nonzero(e)[0]
            for k in(self.xl,self.xr): k[e]=np.where(np.abs(np.interp(i,[i[0],i[-1]],[k[i[0]],k[i[-1]]]))>np.abs(k[e]),np.interp(i,[i[0],i[-1]],[k[i[0]],k[i[-1]]]),k[e])
        # front edge: hair in the side picture, the whole head where the hair lies on the forehead; going down it recedes only gradually
        lim=S.get('recede',2.2)*3; self.zf=np.where(Y<self.Y0-S.get('brow',230),np.fmax(fz,hz),hz)
        for i in range(1,len(Y)): self.zf[i]=max(self.zf[i],self.zf[i-1]-lim)
        self.zf=blur(self.zf,4)
        # the crown is round, also between the first rows
        h=S.get('cap',45); k=Y<self.top+h; q=np.sqrt(np.clip((Y[k]-self.top)/h,0,1)); j=np.nonzero(~k)[0][0]; m0=(self.zb[j]+self.zf[j])/2
        self.xl[k]=self.xl[j]*q; self.xr[k]=self.xr[j]*q; self.zb[k]=m0+(self.zb[j]-m0)*q; self.zf[k]=m0+(self.zf[j]-m0)*q
        mid=np.minimum(self.Z0,self.zf-np.maximum(.3*(self.zf-self.zb),40)); self.zc=np.where(k,m0,blur(np.where(k,m0,np.maximum(mid,self.zb+60)),8))
        if hasattr(reg,'cam34') and (S.get('grown') or {}).get('corners') and S['grown'].get('corner_shell'): self.corners(float(S['grown']['corners']))
        from skin import inner; self.look={v:Look(self.H[v] if S.get('grown') or S.get('five') else inner(c,v)) for v in self.H}; self.lum=float(np.median(reg.head['front'].data.mean(-1)[self.H['front']>.8])); self.wide=Look(np.array(Image.fromarray((self.H['left']*255).astype('uint8')).filter(ImageFilter.MaxFilter(S.get('reach',45))).filter(ImageFilter.GaussianBlur(4)))/255.)
    def lower(self,k=None):
        """back view, a little widened: below the ears nothing hangs down where the back view shows no hair"""
        if not hasattr(self,'back_'): self.back_=Look(np.array(Image.fromarray((self.H['back']*255).astype('uint8')).filter(ImageFilter.MaxFilter(k or self.c.shell.get('back_reach',21))).filter(ImageFilter.GaussianBlur(3)))/255.)
        return self.back_
    def lift(self,y,z):
        """short hair ends `lift` pixels higher at the back: the neck of the skeleton stands further forward than the one in the picture"""
        k=self.c.shell.get('lift',0); return y+k*smooth(y,self.Y0,self.Y0+200)*(z<self.zc_(y)+40)
    def zc_(self,y): return np.interp(y,self.Y,self.zc)
    def at(self,Y): g=lambda k: np.interp(Y,self.Y,k); return g(self.xl),g(self.xr),g(self.zb),g(self.zf),g(self.zc)
    def rows(self,n=46):
        """heights, dense at the crown"""
        H=self.Y0-self.top; e=np.linspace(0,1,int(n*.55)); up=self.top+1+(H-1)*(1-np.cos(e*np.pi/2)); return np.r_[up,np.linspace(self.Y0,self.bottom,n-len(up)+1)[1:]]
    def point(self,th,Y):
        th,Y=np.broadcast_arrays(th,Y); xl,xr,zb,zf,zc=self.at(Y); s_,c_=np.sin(th),np.cos(th); p=self.p; W=np.where(s_>0,xr,-xl)+self.gap; q=np.where(c_>0,zf-zc,zc-zb)+self.gap; r=((np.abs(s_)/np.maximum(W,4))**p+(np.abs(c_)/np.maximum(q,4))**p)**(-1/p)
        if hasattr(self,'flat'):      # full width over a longer stretch: straight from the widest place to the back and to the front, round only from there
            L=np.where(c_>0,np.interp(Y,self.Y,self.flat[1]),np.interp(Y,self.Y,self.flat[0]))*np.maximum(q,4); lo,hi=r,np.maximum(W,4)/np.maximum(np.abs(s_),1e-3)
            for _ in range(16): m=(lo+hi)/2; inn=(m*np.abs(s_)/np.maximum(W,4))**p+(np.maximum(m*np.abs(c_)-L,0)/np.maximum(q-L,2))**p<=1; lo=np.where(inn,m,lo); hi=np.where(inn,hi,m)
            r=np.where(L>.5,lo,r)
        return np.stack([r*s_,Y,zc+r*c_],-1)
    def corners(self,share=1.,most=.62):
        """the corners of the hair, seen by no straight view: how long the full width lasts to the back and to the front, from the near and the far outline of the hair in head_34 (camera of depth.py)"""
        import depth; c=self.c; m=matte(c.name,'34'); f=figure(c.root/'head_34.png'); im=Image.fromarray(((m>.5)*255).astype('uint8')); s=np.array(im.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9)))>0; mm=lambda P: np.column_stack([P[:,0]*c.scale[0],-P[:,1]*c.scale[1],P[:,2]*c.scale[0]]); n=len(self.Y); T=c.landmarks; self.flat=np.zeros((2,n)); K=np.linspace(0,most,12)
        for side,(a0,a1,r1) in enumerate(((-np.pi*.98,-np.pi*.5,T['lobe'][1]-10),(np.pi*.03,np.pi*.5,T['browPeak'][1]-25))):
            th=np.linspace(a0,a1,60); rows=np.nonzero((self.Y>self.top+45)&(self.Y<r1))[0][::3]; D=np.full((len(K),len(rows)),np.nan)
            for i,k in enumerate(K):
                self.flat[side]=k
                for j,q in enumerate(rows):
                    uv=depth.cam(mm(self.point(th,np.full(60,self.Y[q]))),self.reg.cam34); e=uv[:,0].argmin() if side==0 else uv[:,0].argmax(); v=int(np.clip(uv[e,1],1,1252)); x=np.nonzero(s[v-1:v+2].any(0))[0]
                    if len(x)>20: D[i,j]=(uv[e,0]-x.min()) if side==0 else (x.max()-uv[e,0])
            want=np.full(len(rows),np.nan)
            for j in range(len(rows)):
                if np.isfinite(D[:,j]).all(): want[j]=np.interp(0,-D[:,j]+D[0,j]*(1-share),K) if D[0,j]>0 else 0.
            ok=np.isfinite(want); w=np.interp(np.arange(n),rows[ok],want[ok]) if ok.any() else np.zeros(n); w=blur(w,8); w=w*(1-smooth(self.Y,r1-10,r1+90)); self.flat[side]=w; print('corners of the hair,','back' if side==0 else 'front',': missing before (px)',np.round(D[0][::6]),'full width goes on for',np.round(w[rows][::6],2),'of the way')
    def shade(self,reg):
        c=self.c; h=reg.head
        from project import inpaint
        hair={v:inpaint(h[v].data,(self.H[v]>.75).astype(np.float32)) for v in self.H}; pic=lambda v,x_,y_: read(hair[v],x_,y_)       # only hair colours, neither skin nor cloth nor background at the ends
        def f(p,n,a):
            x,y,z=reg.portrait(p).T; yl=self.lift(y,z); ry,sy=curve(yl,c.rear_y),curve(yl,c.side_y); u,ub=self.ax+x,c.back_axis-x; k=c.shell.get('sharp',3.)
            w=np.stack([np.maximum(n[:,2],0)**k,np.abs(n[:,0])**k*c.shell.get('sidew',1.),np.maximum(-n[:,2],0)**k],-1); w[:,1]*=1-smooth(x,20,60)*smooth(n[:,2],.12,.35)*self.look['front'](u,yl); pn=c.shell.get('paint',0)>0; w[:,0]*=1-.98*pn*smooth(np.abs(n[:,0]),.3,.6)*(z<c.landmarks['temple'][2]+140); w/=w.sum(1,keepdims=True)+1e-6     # the side picture shows the right side: on the left hair in the front picture comes first
            if hasattr(c,'ear_'):       # around the ear the side picture knows best, whatever way the surface is turned there
                fe,_,Le=earshape(c,z,y); by=smooth(-(fe-1)*Le*.4,-170 if pn else -85,-60 if pn else -25)*(np.abs(x)>110)*(z<c.landmarks['tragus'][2]+(90 if pn else 40)); w=mix(w,np.array([0,1.,0]),by)
            # straight up nothing faces a picture: front half from the front, back half from the back, no side
            top=smooth(n[:,1],.7,.92); f2=smooth(z,self.Z0-90,self.Z0+60); w=w*(1-top)[:,None]+np.stack([f2,0*f2,1-f2],-1)*top[:,None]
            # at the crown the pictures are seen edge-on: read a little further down, where the strands are
            dn=c.shell.get('crown',26)*top; yf,yb=y+dn,ry+dn; m=np.stack([self.look['front'](u,yf),self.look['left'](z,sy),self.look['back'](ub,yb)],-1); m=np.maximum(m,smooth(n[:,1],.5,.8)[:,None]*(z<self.Z0+140)[:,None]); C=np.stack([pic('front',u,yf),pic('left',z,sy),pic('back',ub,yb)],1); wm=w*(m+.02); col=(C*wm[...,None]).sum(1)/(wm.sum(1)[:,None]+1e-6)
            al=(w*m).sum(1); rear=smooth(-z,-self.zc_(y)-40,-self.zc_(y)+10)*(y<c.landmarks['lobe'][1]); al=np.maximum(al,rear*(m*(w>.1)).max(1)); sh=smooth(-n[:,1],.3,.55)*(z>self.zc_(y)); brow=c.shell.get('free_to',c.landmarks['browPeak'][1]); ax=curve(np.abs(x),c.like['x']); jaw=c.landmarks['jawCorner'][1]; high=np.maximum(smooth(y,brow+15,brow-45),(1-smooth(ax,215,238))*smooth(y,jaw,jaw-60)); lum=C[:,0].mean(1); near=np.maximum(self.wide(z,sy),high); near=np.where((near>.25)&(near<.97),np.clip(near+(lum-self.lum)/110,0,1),near); al=al*(1-sh)+np.maximum(np.minimum(m[:,0],m[:,1]),m[:,0]*high)*sh; on=smooth(a[:,1],1,12); new=c.shell.get('burn','beside' in c.shell); ns=smooth(np.abs(n[:,0]),.3 if pn else .5,.55 if pn else .8)*new; mo=m[:,0]*(1-ns)+m[:,1]*ns; al=np.maximum(al,m[:,1]*smooth(np.abs(n[:,0]),.2,.45)*(z<self.zc_(y)+30)*('long' in c.shell)); al=al*(1-on)+mo*near*on; col=mix(col,mix(C[:,0],C[:,1],ns),on); ny=c.shell.get('nape',9e3); low=smooth(y,ny,ny+30)*(z<self.zc_(y)+60); al=al*(1-low)+np.minimum(al,self.lower()(ub,ry))*low; T=c.landmarks['tragus']; al=al*(1-(z>T[2]+15)*(y>T[1]+10)*(y<c.landmarks['jawCorner'][1]+90)) if 'beside' in c.shell else al; 
            if self.under is not None:
                am,co,(l,t,_,_)=self.under; D=np.column_stack([x,y,z]); k=np.nonzero(a[:,2]>0)[0]
                if len(k): q=footing(self.model,D[k],c,(38.,70.)) if pn else footing(self.model,D[k],c); g=q[:,2]*(q[:,0]>0); al[k]=al[k]*(1-g)+read(am,q[:,0]-l,q[:,1]-t)*g; col[k]=mix(col[k],read(co,q[:,0]-l,q[:,1]-t),g)
            if c.shell.get('strict_front'): y_=a[:,6] if a.shape[1]>6 else y; al=al*np.where((y_>c.landmarks['lobe'][1]+15)&(z>self.zc_(y_)+10),np.clip(np.minimum(self.look['front'](u,y_),self.look['front'](u,y))*2.4-.4,0,1),1.)       # hair in front of the neck is seen from the front or it is not there
            if c.shell.get('strict_side'): al=al*np.where((y>c.landmarks['lobe'][1]+10)&(z>self.zc_(y)),np.clip(self.look['left'](z,sy)*2,0,1),1.)     # in front of the neck only what the side picture shows there
            if c.shell.get('strict_nape'): T_=c.landmarks['lobe'][1]; k_=smooth(y,T_-95,T_-65)*(z<self.zc_(y)+90); al=al*(1-k_)+np.minimum(al,np.clip(self.look['left'](z+3,sy)*2,0,1))*k_     # behind the ear too: the front picture shows the far hair there
            if c.shell.get('rim'):      # behind the ear the shell itself is the hairline: its forward edge reads a little inside of the hair
                T_=c.landmarks['tragus'][1]; zi=np.interp(y,self.Y,blur(self.zf,5))-c.shell['rim']; k_=smooth(y,T_+5,T_+35)*smooth(z,self.zc_(y)-40,self.zc_(y)+20)*(np.abs(x)>60); z_=np.minimum(z,zi-.35*np.maximum(z-zi,0)); al=al*(1-k_)+np.clip(self.look['left'](z_,sy)*2,0,1)*k_*smooth(zi+c.shell['rim']+22-z,-9,9); col=mix(col,pic('left',z_,sy),k_)
            if 'long' in c.shell:       # the portraits end before the hair does: pointed tips instead of a straight cut, the painted hair on the back goes on below
                L=c.shell.get('tiplen',190.); s_=np.arctan2(x,z-self.zc_(y))*260/c.shell.get('clump',44.)+.35*np.sin(y/37.); i_=np.floor(s_); r_=np.mod(np.sin(i_*127.1+11.7)*43758.5,1.); c_=np.abs(2*(s_-i_)-1); al=al*smooth(self.bottom-L*(.62*r_+.55*c_**1.4)+.5*((C[:,0]*.5+C[:,2]*.5).mean(1)-self.lum).clip(-60,60)-(a[:,6] if a.shape[1]>6 else y),-8,8)
            if hasattr(c,'ear_'): al=al*(1-smooth(-fe,*((-1.12,-1.02) if (c.shell.get('grown') or {}).get('hang') else (-1.02,-.94)))*(np.abs(x)>150)*(z<c.landmarks['tragus'][2]+40))
            if (c.shell.get('grown') or {}).get('hang'): T_=c.landmarks; al=al*(1-smooth(z,T_['tragus'][2]-30,T_['tragus'][2]-10)*(1-smooth(y,T_['lobe'][1]+5,T_['lobe'][1]+40)))      # in front of the ears the hair belongs to the head
            if c.shell.get('grown') or c.shell.get('five'): import mane; col=mane.colours(reg,p,n,hair)
            if a.shape[1]>5: l_=col.mean(1); al=al*(1-smooth(a[:,5]-.0022*(l_-self.lum),.3,.5))
            return np.column_stack([col*a[:,:1],255*np.clip((al-.5)*c.shell.get('edge',2.2)+.5,0,1)])
        return f

def relief(face):
    """height map of the face seen from the front (2 px grid, X from -400, Y from 0)"""
    from project import fragments
    d,t=face; Z=np.full((640,401),-1e4); uv=np.column_stack([(d[:,0]+400)/2,d[:,1]/2]); f=uv[t]; q=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=np.abs(q[0][:,0]*q[1][:,1]-q[0][:,1]*q[1][:,0])>1e-3
    for x,y,tri,s,w in fragments(uv,t[ok]):
        k=(x>=0)&(x<401)&(y>=0)&(y<640); a,b,c=tri[k].T; np.maximum.at(Z,(y[k],x[k]),d[a,2]*(1-s[k]-w[k])+d[b,2]*s[k]+d[c,2]*w[k])
    i=Image.fromarray(np.where(Z<0,-1e4,Z).astype(np.float32)); return Look(np.asarray(i))

def lay(D,face,S,gap=9.,side=1e9):
    """in front of the face the hair lies on the skin: returns the points and how far they were moved (not beside the face: there are the ears)"""
    Z=relief(face); x,y,z=D[...,0],D[...,1],D[...,2]; q=np.stack([Z((x+dx+400)/2,(y+dy)/2) for dx,dy in((0,0),(10,0),(-10,0),(0,10),(0,-10))],-1); f=q.max(-1); front=(z>S.at(y)[4]-5)&(np.abs(x)<side); move=np.where(front&(f>0),np.maximum(f+gap-z,0),0); b=move.copy()
    for _ in range(3): b=(np.pad(b,1,mode='edge')[2:,1:-1]+np.pad(b,1,mode='edge')[:-2,1:-1]+np.pad(b,1,mode='edge')[1:-1,2:]+np.pad(b,1,mode='edge')[1:-1,:-2]+2*b)/6; b=np.where(move>0,np.maximum(b,move),b)
    move=np.where(front,b,move); out=D.copy(); out[...,2]+=move; return out,move

def tuckback(D,model,S,c):
    """around an ear that is free in the pictures the hair starts at the head and swells out behind it"""
    e=getattr(c,'ear_',None)
    if e is None: return D
    d,t=model.face; T=c.landmarks['tragus']; like=[curve(np.abs(d[:,i]) if i==0 else d[:,i],c.like[k]) for i,k in enumerate('xyz')]; ear=(like[0]>250)&(like[1]>480)&(like[1]<760)&(like[2]>375)&(like[2]<620)
    # width of the head without its ears, 6 px grid over (z,y)
    W=np.zeros((210,230)); k=~ear&(np.abs(d[:,0])>40); i=np.clip((d[k,1]/6).astype(int),0,209); j=np.clip((d[k,2]/6).astype(int),0,229); np.maximum.at(W,(i,j),np.abs(d[k,0])); m=(W>0).astype(float); a,b=W*m,m.copy()
    for r in(1,2,4,8,16,30):
        a2=fbl(a,r); b2=fbl(b,r); hole=b<.3; a=np.where(hole,a2/np.maximum(b2,1e-6),a/np.maximum(b,1e-6)); b=np.where(hole,(b2>.02)*1.,1.); a*=b
    last=np.nonzero(b.any(1))[0].max(); a[last+1:]=a[last]; b[last+1:]=b[last]; g=fbl(a*b,14)/np.maximum(fbl(b,14),1e-6); a=np.where(b>0,a,g)
    X=Look(fbl(a,1.2)); x,y,z=D[...,0],D[...,1],D[...,2]; f,_,L=earshape(c,z,y); dist=(f-1)*L*.4
    far=c.shell.get('ear_in',95.); w=smooth(-dist,-far,-6.); to=X(z/6,y/6)+c.shell.get('ear_gap',5.); ax_=np.where((w>0)&(to>60),np.minimum(np.abs(x),np.abs(x)*(1-w)+to*w),np.abs(x)); out=D.copy(); out[...,0]=np.sign(x)*ax_; return out

def fbl(a,k):
    from skin import fblur
    return fblur(a,k).astype(np.float64)

def rest(P,th,reg,gap=9.):
    """long hair lies on chest, shoulders and back instead of going through them (world millimetres)"""
    import costume; from project import fragments
    o,b=costume.fitted(reg.c,reg); q=b['q']; t=b['tris'][np.isin(b['part'],(0,1,2,5,6))]
    if hasattr(reg.c,'collar3d'): import collar; g_,r_=collar.shape(reg.c,reg,o,b); t=np.r_[t,grid(*g_[:r_,:,0].shape)+len(q)]; q=np.r_[q,g_[:r_,:,:3].reshape(-1,3)]
    y1=P[...,1].min()-60; G=[]
    for sg in(1,-1):
        Z=np.full((260,261),-1e4); uv=np.column_stack([(q[:,0]+390)/3,(q[:,1]-y1)/3]); f=uv[t]; c=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=np.abs(c[0][:,0]*c[1][:,1]-c[0][:,1]*c[1][:,0])>1e-3
        for x,y,tri,s,w in fragments(uv,t[ok]): k=(x>=0)&(x<261)&(y>=0)&(y<260); i,j,l=tri[k].T; d=q[:,2]*sg; np.maximum.at(Z,(y[k],x[k]),d[i]*(1-s[k]-w[k])+d[j]*s[k]+d[l]*w[k])
        G.append(Look(np.where(Z<-9e3,-1e4,Z)))
    x,y,z=P[...,0],P[...,1],P[...,2]; front=np.cos(th)>=0; m=np.zeros_like(z)
    for g,sg,k in((G[0],1,front),(G[1],-1,~front)):
        h=np.stack([g((x+dx+390)/3,(y+dy-y1)/3) for dx,dy in((0,0),(9,0),(-9,0),(0,9),(0,-9))],-1).max(-1); on=k&(h>-300)&((y-y1)/3>1); m=np.where(on,np.maximum(h+gap-z*sg,0)*sg,m)
    a=np.abs(m)
    for _ in range(4): b_=(np.pad(a,1,mode='edge')[2:,1:-1]+np.pad(a,1,mode='edge')[:-2,1:-1]+np.pad(a,1,mode='edge')[1:-1,2:]+np.pad(a,1,mode='edge')[1:-1,:-2]+2*a)/6; a=np.maximum(np.abs(m),b_)
    for _ in range(16): a=np.maximum(np.abs(m),(np.pad(a,((0,1),(0,0)),mode='edge')[1:]+np.pad(a,((1,0),(0,0)),mode='edge')[:-1]+a)/3)      # it leans over from further up
    out=P.copy(); out[...,2]+=a*np.where(front,1,-1); return out

def tuck(reg,d):
    """skull points (portrait pixels) that lie under the hair in the side picture stay below the shell"""
    S=Shell(reg); c0=reg.c; deep=Look(np.array(Image.fromarray((S.H['left']*255).astype('uint8')).filter(ImageFilter.MinFilter(15)))/255.); like=c0.like['z']; hid=deep(d[:,2],curve(d[:,1],c0.side_y))>.5; hid=hid|((d[:,2]<S.at(d[:,1])[2]+70)&(d[:,1]<S.Y0+120)); keep=(hid|(d[:,1]<S.top+90))&(curve(d[:,2],like)<800)&(d[:,1]<S.bottom-60)
    q=S.point(np.arctan2(d[:,0],d[:,2]-S.at(d[:,1])[4]),np.clip(d[:,1],S.top+30,S.bottom)); c=np.column_stack([0*q[:,0],q[:,1],S.at(q[:,1])[4]]); g3=[curve(np.abs(d[:,i]) if i==0 else d[:,i],c0.like[k]) for i,k in enumerate('xyz')]; keep=keep&~((g3[0]>258)&(g3[1]>488)&(g3[1]<750)&(g3[2]>385)&(g3[2]<610)); v=d-c; v[:,1]=0; r=np.linalg.norm(v,axis=1); R=np.linalg.norm(q-c,axis=1)-24; f=np.where(keep,np.minimum(1,np.maximum(R,5)/np.maximum(r,1)),1); out=c+v*f[:,None]; out[:,1]=np.maximum(d[:,1],np.where(keep,S.top+26,-1e9)); return np.where(keep[:,None],out,d)

def cards(model,reg,S,box):
    """loose strands beyond the outline: strips standing in the outline of the front and the side view"""
    c=reg.c; h=reg.head; Y=S.rows(56); l,t,r,b=box; k=0; bh=(b-t-20*3)//4
    xl,xr,zb,zf,zc=S.at(Y)
    def strip(P2,plane,look,plate,pix):
        nonlocal k
        d=np.gradient(P2,axis=0); n=unit(np.stack([d[:,1],-d[:,0]],-1)); m=P2-P2.mean(0); n*=np.where((n*m).sum(1)<0,-1,1)[:,None]; f=np.linspace(-34,62,5)[:,None,None]; Q=P2[None]+n[None]*f; Q[...,1]=np.maximum(Q[...,1],14); D=plane(Q); bx=(l,t+k*(bh+20),r,t+k*(bh+20)+bh); k+=1
        L_=c.landmarks; front_=look is S.look['front']
        def sh(p,nn,a): x,y=pix(a[:,0],a[:,1]); free=1-smooth(a[:,1],L_['earTop'][1]-110,L_['earTop'][1]-70)*(a[:,1]<L_['lobe'][1]+60)*front_*hasattr(c,'ear_'); return np.column_stack([plate(x,y),255*np.clip((look(x,y)*free-.5)*2.2+.5,0,1)])     # none beside the ears
        nn=unit((D-[0,S.Y0,S.Z0])*[1,-1,1]).reshape(-1,3); P=reg.world(D); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P2,axis=0),axis=1))]; model.patch('Strands',P,bx,sh,6,u=L/L[-1],n=nn,attr=Q)
        i=len(model.parts)-1; q=model.parts[i][1]; model.add('Strands',q['pos']*1000,q['tris'][:,::-1],q['uv']*4096,6,-q['normal'])
    z=lambda Q: np.interp(Q[...,1],Y,zc)
    strip(np.r_[np.column_stack([xl,Y])[::-1],np.column_stack([xr,Y])],lambda Q: np.stack([Q[...,0],Q[...,1],z(Q)],-1),S.look['front'],h['front'],lambda x,y:(S.ax+x,y))
    up=Y<S.top+130; dn=Y<c.shell.get('nape',9e3)+30; strip(np.r_[np.column_stack([zb,Y])[dn][::-1],np.column_stack([zf,Y])[up]],lambda Q: np.stack([0*Q[...,0],Q[...,1],Q[...,0]],-1),S.look['left'],h['left'],lambda x,y:(x,curve(S.lift(y,x),c.side_y)))

def lone(model,box,lo=.3,hi=.52):
    """strands thinner than a texel of the game's skin would only be loose bright dots: gone, the thicker ones stay"""
    l,t,r,b=(int(v) for v in box); a=model.atlas.pixels[t:b,l:r,3].astype(np.float32); g=np.asarray(Image.fromarray(a.clip(0,255).astype('uint8')).filter(ImageFilter.BoxBlur(5))).astype(np.float32); model.atlas.pixels[t:b,l:r,3]=(a*smooth(g/255,lo,hi)).clip(0,255)

def footing(model,D,c,near=(16.,34.),cell=26.):
    """for points of the hair layer: atlas place of the skin below, and how much it counts (close to the face, in front of the ears)"""
    d,t=model.face; uv=model.face_uv; out=np.zeros((len(D),3)); T=c.landmarks['tragus']; C=d[t].mean(1); k=np.nonzero((C[:,2]>T[2]-10)&(np.abs(C[:,0])<T[0]*1.12))[0]; F=C[k]; todo=np.nonzero(D[:,2]>T[2])[0]
    if not len(todo): return out
    G=np.floor(D[todo]/cell).astype(int); G-=G.min(0); key=(G[:,0]*4096+G[:,1])*4096+G[:,2]; order=np.argsort(key,kind='stable'); todo=todo[order]; key=key[order]; cut=np.r_[0,np.nonzero(np.diff(key))[0]+1,len(key)]; size=np.linalg.norm(d[t[k]]-F[:,None],axis=-1).max()
    for a,b in zip(cut[:-1],cut[1:]):       # cell by cell: only the triangles around it
        I=todo[a:b]; q=D[I]; m=(q.min(0)+q.max(0))/2; R=np.linalg.norm(q.max(0)-q.min(0))/2; j=np.nonzero(((F-m)**2).sum(1)<(R+near[1]+size)**2)[0]
        if not len(j): continue
        f=F[j].astype(np.float32); tr=t[k[j]]
        for e in range(0,len(I),4000):
            i=I[e:e+4000]; q=D[i].astype(np.float32); r2=(q*q).sum(1)[:,None]+(f*f).sum(1)[None]-2*q@f.T; ok=r2.min(1)<(near[1]+size)**2
            if not ok.any(): continue
            i=i[ok]; q=q[ok]; r2=r2[ok]; m_=min(8,len(j)); g=np.argpartition(r2,m_-1,axis=1)[:,:m_] if m_<len(j) else np.broadcast_to(np.arange(len(j)),r2.shape); tg=tr[g]; p,w=closest(q[:,None],d[tg]); r=np.linalg.norm(p-q[:,None],axis=-1); h=r.argmin(1); z=np.arange(len(i)); u=(uv[tg[z,h]]*w[z,h][...,None]).sum(1); out[i]=np.column_stack([u,smooth(-r[z,h],-near[1],-near[0])*smooth(D[i,2],T[2]+6,T[2]+46)])
    return out

def closest(p,T):
    """nearest point of triangles T(...,3,3) to p(...,3) and its barycentric weights"""
    p,T=np.asarray(p,np.float32),np.asarray(T,np.float32); a,b,c=T[...,0,:],T[...,1,:],T[...,2,:]; dot=lambda x,y:(x*y).sum(-1); ab,ac=b-a,c-a; ap=p-a; d1,d2=dot(ab,ap),dot(ac,ap); aa,bb,cc=dot(ab,ab),dot(ac,ac),dot(ab,ac); den=np.maximum(aa*bb-cc*cc,1e-12); v=(bb*d1-cc*d2)/den; w=(aa*d2-cc*d1)/den; W=[np.stack([1-v-w,v,w],-1)]; inside=(W[0]>=0).all(-1)
    def edge(s,e,i,j):
        f=np.clip(dot(p-s,e-s)/np.maximum(dot(e-s,e-s),1e-12),0,1); o=np.zeros(f.shape+(3,),np.float32); o[...,i]=1-f; o[...,j]=f; return o
    E=np.stack([edge(a,b,0,1),edge(a,c,0,2),edge(b,c,1,2)],0); P=(E[...,None]*T[None]).sum(-2); r=np.linalg.norm(P-p[None],axis=-1); m=r.argmin(0); best=np.take_along_axis(E,m[None,...,None],0)[0]; best=np.where(inside[...,None],W[0],best); return (best[...,None]*T).sum(-2),best

def heal(model,box,S,c,most=5000,side=.23):
    """no pinholes in the hair and no crumbs beside it"""
    from project import inpaint
    l,t,r,b=box; px=model.atlas.pixels[t:b,l:r]; al=px[...,3].astype(np.float32); free=al<128; hole=free&~outside(np.pad(free,((0,0),(0,0))))
    if hole.any():
        lab=regions(hole); n=np.bincount(lab[hole]); u=np.abs(np.arange(al.shape[1])/al.shape[1]-.5)[None]; small=hole&(n[np.where(hole,lab,0)]<np.where(u>side,most,12)); g=np.array(Image.fromarray(small.astype('uint8')*255).filter(ImageFilter.MaxFilter(5)))>0; col=inpaint(px[...,:3].astype(np.float32),(~g).astype(np.float32)); px[g,:3]=col[g].clip(0,255).astype('uint8'); px[g,3]=255; print('hair: closed',len(np.unique(lab[small])),'holes')
    al=px[...,3].astype(np.float32); on=al>=128; lab=regions(on); n=np.bincount(lab[on]); crumb=on&(n[np.where(on,lab,0)]<1500); g=np.array(Image.fromarray(crumb.astype('uint8')*255).filter(ImageFilter.MaxFilter(5)))>0; px[g,3]=np.minimum(px[g,3],90)

def regions(m):
    """connected regions: every pixel gets the smallest index of its region"""
    h,w=m.shape; lab=np.where(m,np.arange(h*w).reshape(h,w),h*w)
    def run(L,M):
        # smallest label of every unbroken run along the rows
        s=M&~np.pad(M,((0,0),(1,0)))[:,:-1]; i=np.cumsum(s.ravel())-1; v=np.full(max(int(i.max())+1,1),h*w); ok=M.ravel(); np.minimum.at(v,i[ok],L.ravel()[ok]); o=L.copy().ravel(); o[ok]=v[i[ok]]; return o.reshape(L.shape)
    for _ in range(200):
        n=run(run(lab,m).T,m.T).T
        if (n==lab).all(): break
        lab=n
    return np.unique(lab,return_inverse=True)[1].reshape(h,w)

def g_hang(o): return o['grown'].get('widen',90.)

def build(model,reg):
    c=reg.c; S=Shell(reg); o=c.shell; nt=o.get('around',104 if (o.get('grown') or {}).get('hang') else 120); hang=(o.get('grown') or {}).get('hang'); Y=S.rows(o.get('rows',64)) if not hang else np.linspace(hang-90,S.bottom,o.get('rows',46)); th=np.linspace(-np.pi,np.pi,nt+1); D=S.point(th[None],Y[:,None])
    if hang:        # it comes out of the grown head and widens to its own outline
        import mane; k=np.stack([0*Y,Y,S.at(Y)[4]],-1)[:,None]; v=D-k; r=np.linalg.norm(v,axis=-1,keepdims=True); R=mane.radial(model.face,S)(th[None],Y[:,None])[...,None]; f=smooth(Y,hang-60,hang+g_hang(o))[:,None,None]; f=f*np.maximum(smooth(c.landmarks['tragus'][2]-35-D[...,2:],0,70),smooth(Y,c.landmarks['lobe'][1]-10,c.landmarks['lobe'][1]+50)[:,None,None]); D=k+v/np.maximum(r,1)*np.maximum(np.minimum(R-14+40*f,r)*(1-f)+r*f,20)
    else: pole=D[:1].copy(); pole[...,0]=0; pole[...,2]=S.at(Y[:1])[4]; pole[...,1]-=2; D=np.concatenate([pole,D])
    D[...,1]-=S.gap*smooth(D[...,1],S.Y0,S.top); D,move=lay(D,model.face,S,side=c.landmarks['tragus'][0]*o.get('beside',1.) if hasattr(c,'ear_') or 'beside' in o else 1e9); D=tuckback(D,model,S,c); P=reg.world(D); P=rest(P,np.broadcast_to(th[None],D.shape[:2]),reg,o.get('rest',9.)) if o.get('rest',9.) and S.bottom>1200 else P; model.hair_ends=float(P[...,1].min()); l,t,r,b=o.get('box',(2280,30,4070,1230))
    L=np.linalg.norm(np.diff(D,axis=0),axis=-1).max(1); vv=np.r_[0,np.cumsum(L)]; vv/=vv[-1]; h=len(D); T=grid(h,nt+1); n=normals(P.reshape(-1,3),T)
    if (n*unit(P-reg.world(np.array([0,S.Y0,S.Z0]))).reshape(-1,3)).sum(1).mean()<0: T=T[:,::-1]; n=normals(P.reshape(-1,3),T)
    q=n.reshape(h,nt+1,3); q[:,0]=q[:,-1]=unit(q[:,0]+q[:,-1]); q[0]=q[0] if hang else [0,1,0]; n=q.reshape(-1,3); uv=rect((l,t,r,b),griduv(h,nt+1,v=vv)).reshape(-1,2); w=o.get('weights',6)
    model.add('Hair',P,T,uv,w,n)
    # on the shoulders the shell is drawn out flat: there the hair ends in tips instead (0 hanging .. 1 lying)
    W0=reg.world(D); s0=np.linalg.norm(np.diff(W0,axis=0),axis=-1); s1=np.linalg.norm(np.diff(P,axis=0),axis=-1); st_=s1/np.maximum(s0,.5); st_=np.r_[st_[:1],(st_[1:]+st_[:-1])/2,st_[-1:]]; lying=smooth(np.abs(n.reshape(h,nt+1,3)[...,1]),.42,.8)*smooth(st_,1.25,1.9)*(D[...,1]>c.landmarks['lobe'][1]); lying=np.maximum.accumulate(lying,0) if hang else 0*lying; read_P,read_n=P.reshape(-1,3),n
    if o.get('unroll'):     # wavy hair runs on over the shoulders: its colours are read along the surface, at the lower end of the pictures mirrored
        lying=0*lying; dy=np.diff(D[...,1],axis=0); grow_=1+(st_[1:]/1.2-1).clip(0,6)*smooth(st_[1:],1.5,2.3); Yr=np.concatenate([D[:1,:,1],D[:1,:,1]+np.cumsum(dy*grow_,0)]); E=S.bottom-30.; Yr=np.where(Yr>E,2*E-Yr,Yr).clip(c.landmarks['lobe'][1],None); Dr=D.copy(); Dr[...,1]=np.where(D[...,1]>c.landmarks['lobe'][1],Yr,D[...,1]); f_=smooth(D[...,1],c.landmarks['lobe'][1],c.landmarks['lobe'][1]+80)[...,None]; tn=np.broadcast_to(np.stack([np.sin(th),0*th,np.cos(th)],-1)[None],D.shape); read_P=reg.world(Dr).reshape(-1,3); read_n=unit(n.reshape(D.shape)*(1-f_)+tn*f_).reshape(-1,3)
    S.under=getattr(model,'hairline',None) if not hang else None; S.model=model; foot=np.zeros((len(n),3)); foot[:,0]=1.; model.atlas.paint(uv,T,np.column_stack([read_P,read_n,np.ones(len(n)),move.ravel(),foot,lying.ravel(),D[...,1].ravel()]),S.shade(reg)); heal(model,(l,t,r,b),S,c)
    # inner side: the same hair seen from the face, a little further in
    D2=D.copy(); k=np.stack([0*Y,Y,S.at(Y)[4]],-1); k=(k if hang else np.r_[k[:1],k])[:,None]; D2=k+(D-k)*[.965,1,.965]; D2[...,2]-=np.minimum(move,1)*(D2[...,2]-S.at(D[...,1])[4])*.12; P2=reg.world(D2); P2[...,2]+=(P-reg.world(D))[...,2]; r_=np.unique(np.r_[np.arange(0,h,2),h-1]); c_=np.arange(0,nt+1,2); I=(r_[:,None]*(nt+1)+c_).ravel(); T2=grid(len(r_),len(c_)); T2=T2 if ((T[0]==grid(h,nt+1)[0]).all()) else T2[:,::-1]; model.add('HairIn',P2.reshape(-1,3)[I],T2[:,::-1],uv[I],w,-n[I])
    if o.get('strands',not hang): cards(model,reg,S,o.get('box2',(2280,1250,4070,1740))); lone(model,o.get('box2',(2280,1250,4070,1740)))
    return S
from PIL import Image,ImageFilter
