"""Hair in one piece with the head: the head mesh itself grows out to the outlines of the hair in the portraits, starting at the hairline.
Hairline, sideburns and nape are then simply the picture on the skin: no layer, no edge. Only hair that hangs free of the head stays a layer of its own (shell.py).

driver.py: shell=dict(...,grown=dict(rise=px from the hairline to the full volume, hang=row from which the hair hangs free (None = nowhere)))"""
from surface import *
from PIL import Image,ImageFilter
from skin import matte,classes,shrink,soft,fblur,finer

def depth(c,v,far=300,step=4,g=6):
    """how far every pixel of a picture lies inside of the hair, measured from the skin (not from the background)"""
    m=matte(c.name,v); cl=classes(c.name,v); s=((cl==2)|(cl==3)|(cl==4))&(m<.5); s=shrink(s.astype(np.float32),5)>.5; i=Image.fromarray(s.astype('uint8')*255); a=np.zeros(m.shape,np.float32)
    for k in range(far//step): a+=(np.asarray(i)<128)*step; i=i.filter(ImageFilter.MaxFilter(2*step+1) if k%3 else ImageFilter.MaxFilter(2*step-1))
    return fblur(a*(m>.02),g)

class Outline:
    """the closed surface of the hair, from the outlines in front, side and back picture"""
    def __init__(self,reg):
        from shell import Shell
        self.S=Shell(reg); self.S.gap=0.; g=reg.c.shell['grown']
        if 'hull' in g: S=self.S; S.gap=-g['hull'][0]; S.Y=S.Y+g['hull'][1]*(1-(S.Y-S.top)/(S.Y0-S.top)).clip(0,1); S.top+=g['hull'][1]      # (px at the sides, px at the top) the closed surface stays inside of the outline: single curls stand out of it
    def centre(self,d):
        S=self.S; y=np.maximum(d[:,1],S.Y0); return np.column_stack([0*y,y,S.at(y)[4]])
    def reach(self,d):
        """factor by which a point has to move away from the centre to lie on the hair"""
        S=self.S; C=self.centre(d); v=d-C; lo=np.full(len(d),.2); hi=np.full(len(d),4.)
        for _ in range(18):
            k=(lo+hi)/2; p=C+v*k[:,None]; Y=np.clip(p[:,1],S.top,S.bottom); zc=S.at(Y)[4]; q=S.point(np.arctan2(p[:,0],p[:,2]-zc),Y); r=np.hypot(q[:,0],q[:,2]-zc); on=(np.hypot(p[:,0],p[:,2]-zc)<=r)&(p[:,1]>S.top); lo=np.where(on,k,lo); hi=np.where(on,hi,k)
        return (lo+hi)/2,C,v

def inside(reg,d,n):
    """depth in the hair of points of the head"""
    c=reg.c; from skin import read; D={v:depth(c,v) for v in('front','left','back')}; x,y,z=d.T; F=read(D['front'],x+c.skull_axis,y); L=read(D['left'],z,curve(y,c.side_y)); B=read(D['back'],c.back_axis-x,curve(y,c.rear_y)); w=np.stack([np.maximum(n[:,2],0)**2,n[:,0]**2,np.maximum(-n[:,2],0)**2],-1)+1e-3
    return (np.stack([F,L,B],-1)*w).sum(1)/w.sum(1)

def grow(reg,d,t,uv):
    import ear; c=reg.c; er=ear.get(c); g=c.shell['grown']; o=Outline(reg); N=lambda: (lambda n: n*np.sign((n*(d-[0,o.S.Y0,o.S.Z0])).sum(1).mean()))(normals(d,t)*1.); h=inside(reg,d,N()); use=np.zeros(len(d),bool); use[np.unique(t)]=True
    def out_(d):
        n=N(); h=inside(reg,d,n); k,C,v=o.reach(d); L=c.landmarks; k=np.maximum(k,.94); r_=g.get('rise',55.); r_=r_+(g.get('nape',150.)-r_)*smooth(-n[:,2],.0,.6)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1]+80); r_=np.maximum(r_,g.get('slope',1.7)*np.linalg.norm(v,axis=1)*np.maximum(k-1,0)); import temple; tm=temple.opts(c); early=tm['early'] if tm else 0; w=(smooth(h,0,r_)*(1-early)+(1-(1-np.clip(h/r_,0,1))**2)*early)*(1-smooth(d[:,2],L['tragus'][2]+70,L['tragus'][2]+120)*smooth(d[:,1],L['browPeak'][1]-70,L['browPeak'][1]-25))
        if g.get('hang'): w=w*(1-smooth(d[:,1],g['hang']+10,g['hang']+90)*smooth(L['tragus'][2]-45-d[:,2],0,60))
        if er is not None: w=w*np.where(np.abs(d[:,0])>120,smooth(er.ratio(d[:,2],curve(d[:,1],c.side_y)),1.15,1.2+g.get('ear',.45)),1)
        return C+v*(1+(k-1)*w)[:,None],w
    n0=len(t); cell=g.get('cell',13.)
    for _ in range(4):      # split where the edges of the grown surface are long
        out,w=out_(d); d,t,uv=finer(d,t,uv,(w>0)&use,1,out,cell); use=np.r_[use,np.ones(len(d)-len(use),bool)]
    out,w=out_(d); moved=np.linalg.norm(out-d,axis=1)*use; h=w
    # even: the outline is only known in three directions
    E=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); E=np.unique(E,axis=0); cnt=np.bincount(E.ravel(),minlength=len(d))[:,None]; _,first,same=np.unique(d.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel(); m=out-d
    for _ in range(g.get('smooth',6)):
        s=np.zeros_like(m); np.add.at(s,E[:,0],m[E[:,1]]); np.add.at(s,E[:,1],m[E[:,0]]); a=np.zeros((len(first),3)); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); q=(a/np.maximum(b,1))[same]; m=np.where((w>.02)[:,None],.5*m+.5*q,m)
    if g.get('trim'):      # ((sideways, depth), (heights in mm), (mm)): where a picture from diagonally behind has the outline further in than the volume made of front, side and back, both sides alike
        p=d+m; Y=744.35-.26106*p[:,1]
        for (ux,uz),hh,mmm in g['trim']:
            u=np.array([ux,uz])/np.hypot(ux,uz); s_=np.abs(p[:,0])*u[0]+p[:,2]*u[1]; hs=np.arange(500.,750.,6.); S_=np.array([s_[(np.abs(Y-v)<7)&(w>.5)&use].max() if ((np.abs(Y-v)<7)&(w>.5)&use).any() else np.nan for v in hs]); ok=np.isfinite(S_); S_=np.interp(hs,hs[ok],S_[ok]); S_=np.convolve(np.pad(S_,2,mode='edge'),np.ones(5)/5,'valid'); cut=np.interp(Y,hh,mmm)/.26106; soft_=22.; lim=np.interp(Y,hs,S_)-cut-soft_; over_=np.maximum(s_-lim,0); full=np.maximum(cut+soft_,1.); f_=over_/full; new_=lim+soft_*(1-(1-np.minimum(f_,1))**(full/soft_)); mv=np.where(over_>0,new_-s_,0)*smooth(w,.15,.6)*(cut>.5); m[:,0]+=np.sign(p[:,0])*mv*u[0]; m[:,2]+=mv*u[1]; print('hair taken back diagonally behind by up to %.1f mm'%(-mv.min()*.26106))
    print(f'hair grown out of the head: {n0} -> {len(t)} triangles, up to {moved.max():.0f} px, median {np.median(moved[w>.9]) if (w>.9).any() else 0:.0f}'); reg.mane=(o,g,w); reg.bald_=d.copy(); return d+m,t,uv

class Free:
    """where the pictures from behind show ear, skin or background instead of hair (carve)"""
    def __init__(self,reg,d,t):
        import rear,ear as own; self.reg=reg; c=self.c=reg.c; k=self.k=c.shell['grown']['carve']; big=lambda m,n: np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MaxFilter(n)))>0; small=lambda m,n: np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MinFilter(n)))>0
        self.rv=rear.Rear(reg,d,t); r=np.arange(1254)[:,None]; tol=k.get('tol',5); q=2*tol+1; hair=lambda v: big(small((matte(c.name,v)>.5)&~np.isin(classes(c.name,v),(2,3,5)),9),9)      # without single curls; the matte alone takes ears in the shade for hair
        B=hair('back'); r0,r1=k.get('rows',(600,660)); self.back=~big(B,2*k.get('low',1)+1)&(r>=r1)|~big(B,q)&(r>=(r0+r1)//2)&(r<r1)|~big(B,6*tol+1)&(r>=r0)&(r<r1)
        cl=classes(c.name,'rear'); R=np.isin(cl,(2,3,5))&(matte(c.name,'rear')<.4); R=big(small(R,5),5); self.rear=small(R,q)
        pk=k.get('peak'); self.peak=None      # peak=(px allowed, first row, last row of head_rear): in front of the ear the hair does not stand out over the forehead either
        if pk:
            K=big(hair('rear'),2*pk[0]+1); self.peak=~K&(r>=pk[1])&(r<pk[2])
        L=hair('left'); a,b=k.get('fringe',(230,560)); self.left=~big(L,2*k.get('front',4)+1)&(r>=a)&(r<b)&(np.arange(1254)[None]>k.get('from',800)); self.z=own.get(c).mid[0]+k.get('ahead',20)
    def __call__(self,D):
        """portrait points -> True where hair must not be"""
        c=self.c; x,y,z=D.T; at=lambda m,u,v: m[np.rint(v).astype(int).clip(0,1253),np.rint(u).astype(int).clip(0,1253)]; a=np.abs(x); dx,dy=(c.ear_ or {}).get('shift',(0,0)); g=smooth(y,612,655)*(1-smooth(y,742,775)); row=curve(y,c.rear_y)+dy*g; u,v=self.rv(D); B=at(self.back,c.back_axis-a-dx*g,row)|at(self.back,c.back_axis+a+dx*g,row); R=at(self.rear,u,v)
        if self.k.get('round'):      # round=((heights in mm),(half widths)): above the first height the outline from the front and from behind is this curve instead of the mask, behind=((heights),(mm)): how far the hair behind the ear reaches towards the ear from diagonally behind. The pictures contradict each other there: free ears from behind would take the round outline from the front
            P=self.reg.world(D); X,Y,Z=np.abs(P[:,0]),P[:,1],P[:,2]; q=self.k['round']; e=self.k['behind']; up=Y>q[0][0]; B=np.where(up,X>np.interp(Y,*q,right=1e3),B); f=np.radians(146-90); R=np.where(up&(Z<self.k.get('ear_z',-5.)),X*np.sin(f)+Z*np.cos(f)>np.interp(Y,*e,right=1e3),R)
        return B&(z<self.z),R&(a>40)|((at(self.peak,u,v)&(a>40)&(z>self.z)) if self.peak is not None else False),at(self.left,z,curve(y,c.side_y))

def carve(reg,d,t,bald):
    """The volume comes from the outlines in front, side and back picture; what lies inside of them (the free ears and the skin behind them, seen from behind) no outline tells. So every point of the grown hair that covers ear, skin or
    background in the back, rear or side picture goes back towards the skin until it does not any more, and the hair rises from there with a slope. shell.grown.carve=dict(tol=px, rows=rows of the back picture from which on, slope=, fringe=rows of the side picture)"""
    g=reg.c.shell['grown']; k=g['carve']; f=reg.free_=Free(reg,d,t); m=d-bald; n=np.linalg.norm(m,axis=1); w=reg.mane[2]; use=np.zeros(len(d),bool); use[np.unique(t)]=True; on=np.nonzero(use&(w>.02)&(n>1.))[0]; s=np.ones(len(on)); done=np.zeros(len(on),bool); note=np.zeros(3,int)
    for q in np.linspace(1,0,26):
        i=np.nonzero(~done)[0]
        if not len(i): break
        a,b,c_=f(bald[on[i]]+m[on[i]]*q); bad=a|b|c_; s[i]=np.where(bad,max(q-.04,0),s[i]); done[i]=~bad
        if q==1: note=np.array([a.sum(),b.sum(),c_.sum()])
    lim=np.full(len(d),1e9); cut=s<.999; lim[on[cut]]=(s*n[on])[cut]; _,first,same=np.unique(bald.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel(); E=np.sort(same[t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)],1); E=np.unique(E,axis=0); E=E[E[:,0]!=E[:,1]]; l=np.linalg.norm(bald[first[E[:,0]]]-bald[first[E[:,1]]],axis=1)*k.get('slope',1.3); A=np.full(len(first),1e9); np.minimum.at(A,same,lim)
    for _ in range(80): B=A.copy(); np.minimum.at(B,E[:,0],A[E[:,1]]+l); np.minimum.at(B,E[:,1],A[E[:,0]]+l); A=B
    r=np.minimum(1,A[same]/np.maximum(n,1e-6)); r=np.where(use&(w>.02),r,1.); cnt=np.maximum(np.bincount(E.ravel(),minlength=len(first)),1)
    for _ in range(k.get('even',4)): q=np.zeros(len(first)); C=np.full(len(first),1.); np.minimum.at(C,same,r); np.add.at(q,E[:,0],C[E[:,1]]); np.add.at(q,E[:,1],C[E[:,0]]); r=np.where(w>.02,.5*r+.5*np.minimum(q/cnt,1)[same],1.)
    print('hair off the ears: points over ear, skin or background in back, rear and side picture',note,'of',len(on),'-> taken back by up to %.0f mm, by more than 1 mm: %d'%((n*(1-r)).max()*.26106,((n*(1-r))*.26106>1).sum()))
    q=bald+m*r[:,None]; near=smooth(n*(1-r),2,10)*(w>.02)      # the slope of the cut evenly, else its edge shows the triangles
    for _ in range(k.get('smooth',6)): P=np.zeros((len(first),3)); np.add.at(P,same,q); P/=np.maximum(np.bincount(same,minlength=len(first)),1)[:,None]; S=np.zeros_like(P); np.add.at(S,E[:,0],P[E[:,1]]); np.add.at(S,E[:,1],P[E[:,0]]); S/=cnt[:,None]; q=q+(S[same]-q)*(.5*near)[:,None]
    if k.get('wide'): q=widen(reg,q,w,use,k)
    reg.rise_=np.linalg.norm(q-bald,axis=1); reg.cut_=n*(1-r); return q

def widen(reg,q,w,use,k):
    """behind the ear the volume made of front, side and back picture is narrower than the front picture: pushed out sideways until the outline from the front follows wide=((heights in mm),(half widths)). wide_at=((heights),(depths)) where it is widest: the further behind the ear, the freer the ear stays from diagonally behind (behind=)"""
    P=reg.world(q); sg=np.sign(P[:,0]); Y,Z=P[:,1],P[:,2]; hs=np.arange(k['wide'][0][0],k['wide'][0][-1]+1,3.); z0=np.interp(Y,*k['wide_at']); g=np.where(Z>z0,1-smooth(Z-z0,4,k.get('wide_front',30.)),1-smooth(z0-Z,8,k.get('wide_back',42.)))*smooth(w,.1,.5); f=np.radians(146-90); room=(np.interp(Y,*k['behind'],right=1e3)-Z*np.cos(f))/np.sin(f)
    for it in range(4):
        dx=np.zeros(len(P))
        for sd in(-1,1):
            X=P[:,0]*sd; S=np.array([X[(np.abs(Y-h)<4)&(g>.5)&use].max() if ((np.abs(Y-h)<4)&(g>.5)&use).any() else np.nan for h in hs]); o=np.isfinite(S); S=np.interp(hs,hs[o],S[o]); need=(np.interp(hs,*k['wide'])-S).clip(0,16); need[0]=need[-1]=0; need=np.convolve(np.pad(need,2,mode='edge'),np.array([1,2,3,2,1])/9.,'valid')
            if it in(0,3): print('hair from the front, side %+d: half width'%sd,dict(zip(hs[::4].astype(int).tolist(),S[::4].round().astype(int).tolist())),'still missing' if it else 'missing',need[::4].round(1))
            i=sg==sd; dx[i]=(np.interp(Y,hs,need,left=0,right=0)*g)[i]
        X=np.abs(P[:,0]); P[:,0]+=sg*np.minimum(dx,np.maximum(room-X,0)+.3*dx)
    return reg.portrait(P)

def finish(model,reg,p,t,uv,n):
    """relief of the strands (dark = deep) and then only as many triangles as it takes; the last part of the model is the head"""
    from simplify import simplify
    c=reg.c; g=c.shell['grown']; w=np.clip(reg.mane[2],0,1); W=model.parts[-1][1]['W']; mm=float(np.abs(np.asarray(c.scale)).mean()); a=model.atlas.pixels[20:1410,20:2240,:3].astype(np.float32).mean(-1); s=g.get('grain',7.); h=fblur(a,s*.35)-fblur(a,s*2.2); from skin import read; h=read(h,uv[:,0]-20,uv[:,1]-20); on=w>.3; h=np.tanh(h/(1.6*h[on].std()+1e-6))*w*g.get('relief',5.)*mm*(.25+.75*smooth(reg.rise_,10,45) if hasattr(reg,'rise_') and len(reg.rise_)==len(w) else 1)
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); h=(np.bincount(k,h)/np.bincount(k))[k]; q=p+n*h[:,None]; N=normals(q,t); N*=np.sign((N*n).sum(1).mean()); N=unit(mix(n,N,smooth(w,0,.4))); use=np.zeros(len(p),bool); use[t]=True; most=g.get('triangles',17000); face=1+11*(1-smooth(w,*g.get('fringe',(0,.1)))); f=len(t); t=simplify(q,uv,W,t,most,np.where(w>0,np.maximum(.35+np.abs(h)/mm/6,face-1 if g.get('fringe') else 0),face)+(g['carve'].get('fine',2.5)*smooth(reg.cut_,4,12)*(1-smooth(reg.rise_,40,70)) if hasattr(reg,'cut_') and len(reg.cut_)==len(w) else 0),.12) if len(t)>most else t; model.parts[-1]=('Portrait',dict(pos=q/1000,tris=t,uv=uv/4096,normal=N,W=W)); print(f'head with hair: {f} -> {len(t)} triangles, relief {np.percentile(h[on],[2,98]).round(1)} mm')
    import sheet; more=lambda: (lambda k_: w if k_==len(w) else np.r_[w,np.ones(k_-len(w))])(len(model.parts[-1][1]['pos'])); sheet.crown(model,reg,w); sheet.flank(model,reg,more()); sheet.lay(model,reg,more())
    if g.get('curls'): curls(model,reg,q,t,N,w)

def grow_(m): return np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MaxFilter(3)))

def over_edge(reg,P,N,d,er):
    """curls that would hang over the free ears, the skin behind them or the forehead (carve). Beside the ears single ones may hang over the edge, as in front and back picture"""
    if not hasattr(reg,'free_'): return np.zeros(len(P),bool)
    test=lambda L: np.any([np.any(reg.free_(reg.portrait(P+N*h_+np.array([0,v_,0]))),0) for h_,v_ in L],0); beside=(d[:,1]>545)&(d[:,1]<650)&(d[:,2]<er.mid[0]+10)&(np.abs(d[:,0])>215)
    import rear; ear_=np.zeros(len(P),bool)
    if reg.c.name in rear.EAR:
        (tx,ty),(lx,ly),(bx,by)=np.array(rear.EAR[reg.c.name],float)
        for h_,v_ in ((3.,0.),(8.,0.),(8.,-6.)): u,v=reg.free_.rv(reg.portrait(P+N*h_+np.array([0,v_,0]))); ear_|=(v>ty+(ly-ty)*(.3 if reg.free_.k.get('round') else -.02))&(v<ly+8)&(u>np.interp(v,(ty,by,ly),(tx-32,bx-9,lx-34))-8)&(u<tx+70)      # but none over the ear itself as head_rear shows it
        print('curls over the ear in head_rear left out:',int((ear_&beside&~test(((0.,0.),))).sum()))
    in_=-7. if reg.free_.k.get('round') else 0.      # with round= the hair itself reaches that line, the curls stand out over it
    return np.where(beside,test(((in_,0.),))|ear_,test(((0.,0.),(5.,0.),(9.,3.),(9.,-5.))))

def curls(model,reg,p,t,n,w):
    """single round curls that stand out of the hair all over, cut from the outlines of the pictures (pearl.py): one triangle each, point down, in the plane that is seen from in front where the curl stands on the outline.
    shell.grown.curls=dict(count, at=(x,y) of the pictures on the skin, start=weight of the hair from which they grow, sink=(mm) how deep they sit)"""
    import pearl; from project import inpaint; from skin import read
    c=reg.c; k=c.shell['grown']['curls']; x0,y0=k.get('at',(716,3824)); cols,rows=12,4; up,dn,wd=40,22,72; tw,th=wd+4,up+dn+4; mid=19.; mm=float(np.abs(np.asarray(c.scale)).mean()); pic={v:(inpaint(reg.head[v].data,(matte(c.name,v)>.75).astype(np.float32)),matte(c.name,v)) for v in('front','34','left','back','rear')}
    spots=pearl.find(c.name,{v:reg.head[v].data for v in pic})[:cols*rows]; A=model.atlas; h_,u_=np.mgrid[0:th,0:tw]; h_=up+1.5-h_; u_=u_-(tw-1)/2.; print('curls:',len(spots),'round ones found, worst',round(spots[-1][4],2),'from',{v:sum(s[0]==v for s in spots) for v in pic})
    for i in range(cols*rows):
        v,cx,cy,r_,_,d=spots[i%len(spots)]; X=cx+(h_-mid)*np.cos(d)-u_*np.sin(d); Y=cy+(h_-mid)*np.sin(d)+u_*np.cos(d); q=np.hypot(h_-mid,u_); g_=read(pic[v][1],X,Y); tri=np.abs(u_)<(wd/2.+1)*(1-(up-h_)/(up+dn)).clip(0)
        al=(g_>.45)&(q<r_+3.5)|(h_<mid)&(np.abs(u_)<r_*.55)&((g_>.45)|(h_<0)); al&=tri; con=al&(q<4)
        for _ in range(60): con=al&(grow_(con)>0)      # only what hangs on this curl
        al=con; l,o=x0+i%cols*tw,y0+i//cols*th; A.pixels[o:o+th,l:l+tw,:3]=(lambda q_: (q_+(q_.mean(-1,keepdims=True)-q_)*.4)*k.get('bright',.98))(read(pic[v][0],X,Y)).clip(0,255).astype('uint8'); A.pixels[o:o+th,l:l+tw,3]=np.where(al,255,0)
    A.mask[y0:y0+rows*th,x0:x0+cols*tw]=True; r=np.random.default_rng(7); T=t[(w[t].min(1)>k.get('start',.7))]; ar=np.linalg.norm(np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]]),axis=1)/2; N0=k.get('count',700); j=r.choice(len(T),N0*14,p=ar/ar.sum()); b=r.dirichlet((1,1,1),len(j)); P=(p[T[j]]*b[...,None]).sum(1); N=unit((n[T[j]]*b[...,None]).sum(1)); gap=np.sqrt(ar.sum()/N0)*.78; use=[]
    for i in range(len(P)):
        if len(use)<N0 and (not use or ((P[use]-P[i])**2).sum(1).min()>gap*gap): use.append(i)
    P,N=P[use],N[use]; import ear; er=ear.get(c)
    if er is not None: far_=np.min([(lambda d_: er.ratio(d_[:,2],curve(d_[:,1],c.side_y)))(reg.portrait(P+N*h_)) for h_ in(0.,5.,11.)],0)>1.22; d_=reg.portrait(P); far_&=~((d_[:,1]>490)&(d_[:,2]>c.landmarks['tragus'][2]-75)); far_&=~over_edge(reg,P,N,d_,er); P,N=P[far_],N[far_]      # none that comes out through an ear, none in the short hair in front of it
    big=np.ones(len(P)); rim=k.get('rim')
    if rim and hasattr(reg,'cut_'):      # rim=(count,size): small ones along the edge where the hair was cut free around the ears, else it ends in a jagged line
        rd=reg.free_.k.get('round'); tm_=(reg.cut_[t].min(1)>4)&(reg.rise_[t].max(1)>5)&(reg.rise_[t].min(1)<k.get('rim_rise',60))&(w[t].min(1)>.05)
        if rd: c_=p[t].mean(1); r0_,r1_=k.get('rim_from',(560,594)); tm_|=(c_[:,1]>r0_)&(c_[:,1]<r1_)&(c_[:,2]<-14)&(c_[:,2]>-88)&(np.abs(c_[:,0])>44)&(w[t].min(1)>.25)&(n[t].mean(1)[:,1]<.35)      # with round=: along the whole lower edge behind the ear
        T=t[tm_]; ar=np.linalg.norm(np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]]),axis=1)/2; j=r.choice(len(T),rim[0]*12,p=ar/ar.sum()); b=r.dirichlet((1,1,1),len(j)); P2=(p[T[j]]*b[...,None]).sum(1); N2=unit((n[T[j]]*b[...,None]).sum(1)); d_=reg.portrait(P2); hid=(d_[:,1]>k.get('rim_to',738))|(np.abs(d_[:,0])<95)|(d_[:,2]>c.landmarks['tragus'][2]+30)|np.any([np.any(reg.free_(reg.portrait(P2+N2*h_)),0) for h_ in((-4.,) if reg.free_.k.get('round') else (0.,))],0)
        if er is not None: hid|=(d_[:,1]>(668 if rd else 640))&(d_[:,1]<728)&np.any([np.any(reg.free_(reg.portrait(P2+N2*h_)),0) for h_ in(3.,6.)],0); hid|=np.min([(lambda q_: er.ratio(q_[:,2],curve(q_[:,1],c.side_y)))(reg.portrait(P2+N2*h_)) for h_ in(0.,3.)],0)<1.1
        i=np.nonzero(~hid)[0]; use=[]; g2=np.sqrt(ar.sum()/rim[0])*.7
        for a in i:
            if len(use)<rim[0] and (not use or ((P2[use]-P2[a])**2).sum(1).min()>g2*g2): use.append(a)
        print('curls: small ones along the cut',len(use),'of',rim[0],'every %.1f mm'%g2); P,N,big=np.r_[P,P2[use]],np.r_[N,N2[use]],np.r_[big,np.full(len(use),rim[1])]
    q=len(P); up_=np.array([0.,1.,0.])+r.normal(size=(q,3))*[.12,0,.12]; e=unit(up_-(up_*N).sum(1,keepdims=True)*N); z_=r.normal(0,.22,(q,1)); e1=unit(e*np.cos(z_)+np.cross(N,e)*np.sin(z_)); D=unit(N+.25*r.normal(size=(q,1))*e1+.12*r.normal(size=(q,1))*np.cross(N,e1)); ti=k.get('tilt')
    if ti: a_=np.radians(mix(ti[1],ti[0],smooth(N[:,1],.3,.75)))*r.uniform(.8,1.15,(q,1)); F_=unit(np.cross(D,e1)); D=unit(D*np.cos(a_)+F_*np.sin(a_)*r.choice([-1.,1.],(q,1))); P=P+N*(mid*mm*.8*(1-np.cos(a_)))*big[:,None]      # tilt=(degrees on top of the head, elsewhere): upright in the hair a curl shows only its edge to whoever looks straight at it
    s0,s1=k.get('sink',(-.5,3.5)); P=P-N*r.uniform(s0,s1,(q,1))*big[:,None]**2; s=mm*r.uniform(.85,1.12,(q,1))*r.choice([-1.,1.],(q,1))*big[:,None]; sz=np.abs(s)
    fan=lambda s: np.stack([P-D*dn*np.abs(s),P+D*up*np.abs(s)-e1*wd/2*s,P+D*up*np.abs(s)+e1*wd/2*s],1); V=fan(s); V[...,1]=np.minimum(V[...,1],744.); i=r.integers(0,cols*rows,q); l,o=x0+i%cols*tw+2.,y0+i//cols*th+2.; uv=np.stack([np.column_stack([l+wd/2,o+up+dn-1]),np.column_stack([l,o]),np.column_stack([l+wd,o])],1); I=np.arange(q*3).reshape(-1,3)
    model.add('Ear',V.reshape(-1,3),np.r_[I,I[:,::-1]],uv.reshape(-1,2),6,n=np.repeat(N,3,0))
    rc=np.nonzero(big<1)[0][:k.get('low_rim',150)]; m_=np.r_[np.nonzero(big>=1)[0][:k.get('low',600)-len(rc)],rc]; m=len(m_); W_=fan(s*k.get('low_size',1.15))[m_]; W_[...,1]=np.minimum(W_[...,1],744.); model.curls_=dict(pos=W_.reshape(-1,3)/1000,tris=np.r_[I[:m],I[:m,::-1]],uv=uv[m_].reshape(-1,2)/4096,normal=np.repeat(N[m_],3,0),W=rigid(m*3,6))      # fewer and a little larger for the shared model (portrait.py adds them to model.low, which shared.py reads)
    print(f'curls: {q} on the hair, {gap:.1f} mm apart, {len(I)*2} triangles')      # named like the ears because the shared model leaves those as they are

def colours(reg,p,n,hair):
    """colour of free hair (world points, normals) from front, side, rear and back picture, by the direction it faces; hair = pictures with nothing but hair"""
    import rear; from project import inpaint; from skin import read,matte
    c=reg.c; D=reg.portrait(p); x,y,z=D.T; nx,ny,nz=(n*np.sign(np.asarray(c.scale))).T; rv=rear.get(reg); a=np.abs(x); m={v:matte(c.name,v) for v in('front','left','back')}; C=[]; W=[]
    V={'front':(x+c.skull_axis,y,np.maximum(nz,0)**3*2),'left':(z,curve(y,c.side_y),np.abs(nx)**3*1.4),'back':(c.back_axis-x,curve(y,c.rear_y),3*smooth(-nz,.55,.9))}
    if rv:
        f=rv.face(D,np.column_stack([nx,ny,nz])); on=smooth(a,15,80); V['back']=(*V['back'][:2],V['back'][2]*(1-.95*smooth(f,.8,.92)*on)); V['rear']=(*rv(D),3*smooth(f,.82,.95)*on); m['rear']=matte(c.name,'rear')*(rv.ok>.5)
        if not hasattr(rv,'hair'): rv.hair=inpaint(rv.plate.data,(m['rear']>.75).astype(np.float32))
        hair=dict(hair,rear=rv.hair)
    for v,(u,r,w) in V.items(): inn=(u>0)&(u<1253)&(r>0)&(r<1253); C.append(read(hair[v],u,r)); W.append((w+1e-4)*(.03+read(m[v],u,r))*(.02+.98*inn))
    W=np.stack(W,-1)**1.6; W/=W.sum(1,keepdims=True); return (np.stack(C,1)*W[...,None]).sum(1)

def radial(face,S,n=360):
    """how far the head reaches from the axis of the hair: function of angle and row"""
    from project import fragments; from shell import Look
    d,t=face; zc=S.at(d[:,1])[4]; a=np.arctan2(d[:,0],d[:,2]-zc); r=np.hypot(d[:,0],d[:,2]-zc); q=a[t]; q=np.where((q.max(1)-q.min(1)>np.pi)[:,None]&(q<0),q+2*np.pi,q); k=n/(2*np.pi); H=420; Z=np.zeros((H,2*n)); T=np.arange(len(t)*3).reshape(-1,3); A=np.concatenate([q.ravel(),q.ravel()-2*np.pi]); R=np.tile(r[t].ravel(),2); Y=np.tile(d[t,1].ravel(),2); T=np.r_[T,T+len(t)*3]; uv=np.column_stack([(A+np.pi)*k+n/2,Y/3]); f=uv[T]; c=f[:,1]-f[:,0],f[:,2]-f[:,0]; T=T[np.abs(c[0][:,0]*c[1][:,1]-c[0][:,1]*c[1][:,0])>1e-3]
    for x,y,tri,s,w in fragments(uv,T): ok=(x>=0)&(x<2*n)&(y>=0)&(y<H); i,j,l=tri[ok].T; np.maximum.at(Z,(y[ok],x[ok]),R[i]*(1-s[ok]-w[ok])+R[j]*s[ok]+R[l]*w[ok])
    for i in range(1,H): Z[i]=np.where(Z[i]>0,Z[i],Z[i-1])
    L=Look(np.pad(Z,((0,0),(0,1)),mode='edge')); return lambda th,y: L((th+np.pi)*k+n/2,np.broadcast_to(y,np.broadcast(th,y).shape)/3)
