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
        self.S=Shell(reg); self.S.gap=0.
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

def crumpled(q,t,name):
    """how many triangles at the back of the head are folded: they face the other way than their neighbours"""
    g=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]); n=unit(g); _,k=np.unique(q.round(2),axis=0,return_inverse=True); k=k.ravel(); m=np.stack([np.bincount(k[t].ravel(),np.repeat(g[:,j],3),k.max()+1) for j in range(3)],1); m=unit(m)[k][t].mean(1); c=q[t].mean(1); b=((n*m).sum(1)<.3)&(c[:,2]<470)&(c[:,1]>420); a=np.linalg.norm(g,axis=1); print(f'folded at the back of the head after {name}: {b.sum()} triangles, {100*a[b].sum()/a[(c[:,2]<470)&(c[:,1]>420)].sum():.1f}% of the surface, rows',np.percentile(c[b,1],[5,50,95]).round() if b.any() else '-','px from the middle',np.percentile(np.abs(c[b,0]),[5,50,95]).round() if b.any() else '-','depth',np.percentile(c[b,2],[5,50,95]).round() if b.any() else '-')

def grow(reg,d,t,uv):
    import ear; c=reg.c; er=ear.get(c); g=c.shell['grown']; o=Outline(reg); N=lambda: (lambda n: n*np.sign((n*(d-[0,o.S.Y0,o.S.Z0])).sum(1).mean()))(normals(d,t)*1.); h=inside(reg,d,N()); use=np.zeros(len(d),bool); use[np.unique(t)]=True
    def out_(d):
        n=N(); h=inside(reg,d,n); k,C,v=o.reach(d); L=c.landmarks; k=np.maximum(k,.94); r_=g.get('rise',55.); r_=r_+(g.get('nape',150.)-r_)*smooth(-n[:,2],.0,.6)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1]+80); r_=np.maximum(r_,g.get('slope',1.7)*np.linalg.norm(v,axis=1)*np.maximum(k-1,0)); r_=r_+(g['ear_rise']-r_)*smooth(er.mid[0]-d[:,2],10,60)*smooth(d[:,2],250,330)*smooth(np.abs(d[:,0]),110,160)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1])*(1-smooth(d[:,1],L['lobe'][1]-60,L['lobe'][1]+10)) if g.get('ear_rise') and er is not None else r_; import temple; tm=temple.opts(c); early=tm['early'] if tm else 0; w=(smooth(h,0,r_)*(1-early)+(1-(1-np.clip(h/r_,0,1))**2)*early)*(1-smooth(d[:,2],L['tragus'][2]+70,L['tragus'][2]+120)*smooth(d[:,1],L['browPeak'][1]-70,L['browPeak'][1]-25))
        if g.get('hang'): w=w*(1-smooth(d[:,1],g['hang']+10,g['hang']+90)*smooth(L['tragus'][2]-45-d[:,2],0,60))
        if er is not None: w=w*np.where(np.abs(d[:,0])>120,smooth(er.ratio(d[:,2],curve(d[:,1],c.side_y)),1.15,1.2+g.get('ear',.45)),1)
        q=C+v*(1+(k-1)*w)[:,None]
        if g.get('ear_wide') and er is not None:       # ear_wide = share of the full width of the hair that it keeps right behind the ears: the closed surface is an ellipse and falls back there, in the back picture the hair hides the root of the ear
            a=np.abs(q[:,0]); T=L['earTop'][1]; B=L['lobe'][1]; xl,xr=o.S.at(d[:,1])[:2]; to=np.where(q[:,0]>0,xr,-xl)*g['ear_wide']; z_=smooth(d[:,2],335,440)*smooth(er.mid[0]-d[:,2],5,35)*smooth(read_(dl,d[:,2],curve(d[:,1],c.side_y)),3,20)*smooth(d[:,1],T-230,T-20)*(1-smooth(d[:,1],B-75,B-15))*(np.abs(d[:,0])>110); q[:,0]=np.sign(q[:,0])*np.where(z_>0,np.maximum(a,a*(1-z_)+to*z_),a); w=np.maximum(w,z_*.9)
            if g.get('ear_root'):      # ear_root=((row, px from the middle)...): the skin behind the ear, as far out as in the back picture; the head mesh is hollow there and the root of the ear lies bare
                a=np.abs(q[:,0]); to=np.interp(d[:,1],*np.array(g['ear_root'],float).T); z_=smooth(d[:,2],395,435)*(1-smooth(d[:,2],470,520))*smooth(d[:,1],g['ear_root'][0][0]-30,g['ear_root'][0][0])*(1-smooth(d[:,1],g['ear_root'][-1][0]-35,g['ear_root'][-1][0]))*(a>110); q[:,0]=np.sign(q[:,0])*np.where(z_>0,np.maximum(a,a*(1-z_)+to*z_),a); w=np.maximum(w,.004*(z_>0))
        return q,w
    from skin import read as read_; dl=depth(c,'left') if g.get('ear_wide') else None
    n0=len(t); cell=g.get('cell',13.); crumpled(d,t,'the jaw (start)')
    for _ in range(4):      # split where the edges of the grown surface are long
        out,w=out_(d); d,t,uv=finer(d,t,uv,(w>0)&use,1,out,cell); use=np.r_[use,np.ones(len(d)-len(use),bool)]
    out,w=out_(d); moved=np.linalg.norm(out-d,axis=1)*use; h=w
    N0_=lambda q: (lambda n: n*np.sign((n*(q-[0,o.S.Y0,o.S.Z0])).sum(1).mean()))(normals(q,t)*1.)
    # even: the outline is only known in three directions
    E=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); E=np.unique(E,axis=0); cnt=np.bincount(E.ravel(),minlength=len(d))[:,None]; _,first,same=np.unique(d.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel(); m=out-d
    for _ in range(g.get('smooth',6)):
        s=np.zeros_like(m); np.add.at(s,E[:,0],m[E[:,1]]); np.add.at(s,E[:,1],m[E[:,0]]); a=np.zeros((len(first),3)); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); q=(a/np.maximum(b,1))[same]; m=np.where((w>.02)[:,None],.5*m+.5*q,m)
    if g.get('quiff'):      # quiff=(first row, last row in the side picture, half width): forward to the outline of the side picture
        r0,r1,wd=g['quiff']; mk=reg.head['left'].mask; xs=np.array([np.nonzero(q)[0].max() if q.any() else 0 for q in mk],float); xs=fblur(xs[:,None].repeat(9,1).astype(np.float32),3)[:,4]; R=np.arange(r0-24,r1+25,8.); most=0
        for _ in range(3):
            q=d+m; sr=curve(q[:,1],c.side_y); mid_=use&(np.abs(q[:,0])<50)&(q[:,2]>c.shell['centre'][1]); prof=np.array([q[mid_&(np.abs(sr-i)<9),2].max() if (mid_&(np.abs(sr-i)<9)).any() else np.nan for i in R]); need=np.interp(R,np.arange(len(xs)),xs)-prof; need=np.where(np.isfinite(need),need,0).clip(-6,48)*smooth(R,r0-24,r0+16)*(1-smooth(R,r1-55,r1+12)); need=np.convolve(np.pad(need,2,mode='edge'),(.1,.2,.4,.2,.1),'valid'); n_=N0_(q); m[:,2]+=np.interp(sr,R,need)*np.exp(-(np.abs(q[:,0])/wd)**4)*smooth(n_[:,2],-.1,.45)*smooth(w,.02,.3)*(q[:,2]>c.shell['centre'][1]); most=max(most,need.max())
        print(f'quiff forward by up to {most:.0f} px')
    crumpled(d+m,t,'growing')
    if g.get('corners') and hasattr(reg,'cam34'):      # corners = 1: back and front corner of the hair onto its outline in head_34
        import depth as three; q=d+m; L=c.landmarks; xl,xr,zb,zf,mid_=o.S.at(q[:,1]); hw=(xr-xl)/2+o.S.gap; skin_=smooth(L['tragus'][2]-10-q[:,2],0,60)*smooth(q[:,1],L['earTop'][1],L['earTop'][1]+60)
        low_=smooth(q[:,1],L['earTop'][1]+60,L['lobe'][1]+15); c.cam34_=reg.cam34; ex_=three.square(c) if g['corners']==1 else g['corners']; ex_=ex_+(min(ex_,2.4)-ex_)*low_      # the neck is rounder than the hair
        b_=(three.matte(c.name,'back')>.5)|np.isin(three.classes(c.name,'back'),(1,2,3)); R_=np.arange(L['lobe'][1]+25,L['jawCorner'][1]+60,4.); u_=[np.nonzero(b_[int(curve(np.array([r]),c.rear_y)[0])])[0] for r in R_]; w_=np.array([(k[-1]-k[0])/2. if len(k)>60 else np.nan for k in u_]); w_=np.interp(np.arange(len(w_)),np.nonzero(np.isfinite(w_))[0],w_[np.isfinite(w_)]); nw=np.interp(q[:,1],R_,w_); hw=hw+(nw-hw)*low_; mid_=mid_+(zb-o.S.gap+nw*1.03-mid_)*low_; print('neck in head_back, half width',w_[::4].round(),'middle',np.percentile(mid_,[5,50,95]).round())
        lim=o.S.top+45; soft_=np.maximum(smooth(w,.05,.5),skin_)*use; front_=smooth(w,.05,.5)*use
        def even_(mv,n):
            for _ in range(n): s=np.zeros_like(mv); np.add.at(s,E[:,0],mv[E[:,1]]); np.add.at(s,E[:,1],mv[E[:,0]]); a=np.zeros((len(first),3)); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); mv=.4*mv+.6*(a/np.maximum(b,1))[same]
            return mv
        for k_ in(14,6,3):      # the movement is evened over the mesh, what is missing then comes in the next turn: no creases
            q0=q; q=three.fuller(q,soft_*smooth(q[:,1],lim-20,lim+70),hw,zb-o.S.gap,mid_,ex_); q=three.outline(reg,q,front_,hw,-1e4+0*zb,zf+o.S.gap,1,(lim,L['browPeak'][1]-70),40.,name='front corner of the hair',centre=mid_); q=q0+even_(q-q0,k_); a0,a1=np.abs(q0[:,0]),np.abs(q[:,0]); q[:,0]=np.where(q[:,0]<0,-1,1)*np.minimum(a1,np.maximum(a0,hw))
        m=q-d; crumpled(q,t,'the corners')
    if g.get('waves'):      # waves = share of the ups and downs of the outline in the front, back and side picture that the crown takes over (along its own direction in every picture)
        cy,cz=c.shell['centre']; dev={}; from skin import read as rd_
        for v,cx in(('front',c.skull_axis),('back',c.back_axis),('left',cz)):
            mt=matte(c.name,v); a=np.radians(np.arange(-110,110.1,.5)); r=np.arange(150.,640.); e=rd_((mt>.45).astype(np.float32),cx+np.sin(a)[:,None]*r,cy-np.cos(a)[:,None]*r)>.5; R=np.where(e.any(1),r[len(r)-1-e[:,::-1].argmax(1)],np.nan); R=np.interp(a,a[np.isfinite(R)],R[np.isfinite(R)]); ha=lambda q,k: np.convolve(np.pad(q,k,mode='edge'),np.hanning(2*k+3)[1:-1]/np.hanning(2*k+3).sum(),'valid'); dev[v]=(a,(ha(R,3)-ha(R,34)).clip(-14,26))
        q=d+m; n_=N0_(q); up_=cy-q[:,1]; af=np.arctan2(q[:,0],up_); al_=np.arctan2(q[:,2]-cz,up_); f_=smooth(q[:,2]-cz,-60,60); D_=(np.interp(af,*dev['front'])*f_+np.interp(-af,*dev['back'])*(1-f_))*(1-n_[:,2]**2)**2+np.interp(al_,*dev['left'])*(1-n_[:,0]**2)**2*(1-smooth(np.abs(q[:,0]),150,260)); env=smooth(w,.45,.98)*(1-smooth(q[:,1],360,480)); m0_=m; m=m+n_*(D_*env*g['waves'])[:,None]; r0_=(743.-c.origin[1])/c.scale[1]; y_=(d+m)[:,1]; m[:,1]+=np.where(y_<r0_+12,r0_+12*np.exp(np.minimum((y_-r0_-12)/12,0))-y_,0)*(w>.45); reg.plain=(n_,env,m-m0_); print(f'waves on the crown {np.percentile((D_*env)[env>.5],[2,98]).round()} px')
    print(f'hair grown out of the head: {n0} -> {len(t)} triangles, up to {moved.max():.0f} px, median {np.median(moved[w>.9]) if (w>.9).any() else 0:.0f}'); reg.mane=(o,g,w); return d+m,t,uv

def rounder(p,t,uv,n,w,W,most=.1):
    """the bare face with twice the points along every edge, lifted to the curve between the normals (grown=dict(...,round=1)): no corners in the outline of jaw, chin and nose. Same places in the pictures, edges of openings stay"""
    _,i,k=np.unique(p.round(3),axis=0,return_index=True,return_inverse=True); k=k.ravel(); m=np.stack([np.bincount(k,n[:,j]) for j in range(3)],1); m=unit(m)[k]; E=np.stack([t,np.roll(t,-1,1)],-1); key=np.sort(k[E],-1); key=key[...,0]*(k.max()+1)+key[...,1]; u,inv,num=np.unique(key.ravel(),return_inverse=True,return_counts=True); inv=inv.reshape(-1,3)
    a,b=E[...,0].ravel(),E[...,1].ravel(); ok=(w[a]<.02)&(w[b]<.02)&((m[a]*m[b]).sum(1)>.55); bad=np.bincount(inv.ravel(),~ok)>0; cutting=(num==2)&~bad; cut=cutting[inv]
    ab=np.unique(np.sort(E[cut],-1),axis=0); a,b=ab.T; c=(p[a]+p[b])/2; d=-(((c-p[a])*m[a]).sum(1)[:,None]*m[a]+((c-p[b])*m[b]).sum(1)[:,None]*m[b])/2*.75; l=np.linalg.norm(d,axis=1); d*=np.minimum(1,most*np.linalg.norm(p[a]-p[b],axis=1)/np.maximum(l,1e-9))[:,None]
    N0=len(p); ident={(x,y):N0+j for j,(x,y) in enumerate(ab.tolist())}; T=[]
    for q,s in zip(t.tolist(),cut.tolist()):
        e=[ident[tuple(sorted((q[j],q[(j+1)%3])))] if s[j] else None for j in range(3)]; c_=sum(s)
        if c_==0: T.append(q)
        elif c_==3: T+=[[q[0],e[0],e[2]],[e[0],q[1],e[1]],[e[2],e[1],q[2]],[e[0],e[1],e[2]]]
        elif c_==1: j=s.index(True); T+=[[q[j],e[j],q[(j+2)%3]],[e[j],q[(j+1)%3],q[(j+2)%3]]]
        else: j=s.index(False); x,y,z=q[j],q[(j+1)%3],q[(j+2)%3]; f,g=e[(j+1)%3],e[(j+2)%3]; T+=[[x,y,f],[x,f,g],[g,f,z]]
    add=lambda v: np.concatenate([v,(v[a]+v[b])/2]); print(f'face rounded: {len(ab)} points, up to {np.minimum(l,most*np.linalg.norm(p[a]-p[b],axis=1)).max():.1f} mm, {len(t)} -> {len(T)} triangles'); return np.concatenate([p,c+d]),np.array(T),add(uv),unit(add(n)),add(w),add(W)

def finish(model,reg,p,t,uv,n):
    """relief of the strands (dark = deep) and then only as many triangles as it takes; the last part of the model is the head"""
    from simplify import simplify
    c=reg.c; g=c.shell['grown']; w=np.clip(reg.mane[2],0,1); W=model.parts[-1][1]['W']; p,t,uv,n,w,W=rounder(p,t,uv,n,w,W) if g.get('round') else (p,t,uv,n,w,W); mm=float(np.abs(np.asarray(c.scale)).mean()); a=model.atlas.pixels[20:1410,20:2240,:3].astype(np.float32).mean(-1); s=g.get('grain',7.); h=fblur(a,s*.35)-fblur(a,s*2.2); from skin import read; h=read(h,uv[:,0]-20,uv[:,1]-20); on=w>.3; h=np.tanh(h/(1.6*h[on].std()+1e-6))*w*g.get('relief',5.)*mm
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); h=(np.bincount(k,h)/np.bincount(k))[k]; q=p+n*h[:,None]; q[:,1]=np.where(w>.3,np.minimum(q[:,1],744.4),q[:,1]); N=normals(q,t); N*=np.sign((N*n).sum(1).mean()); N=unit(mix(n,N,smooth(w,0,.4))); use=np.zeros(len(p),bool); use[t]=True; most=g.get('triangles',17000); face=1+(g.get('keep',11))*(1-smooth(w,0,.1)); f=len(t); t=simplify(q,uv,W,t,most,np.where(w>0,.35+np.abs(h)/mm/6,face),.12) if len(t)>most else t; model.parts[-1]=('Portrait',dict(pos=q/1000,tris=t,uv=uv/4096,normal=N,W=W)); print(f'head with hair: {f} -> {len(t)} triangles, relief {np.percentile(h[on],[2,98]).round(1)} mm')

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
