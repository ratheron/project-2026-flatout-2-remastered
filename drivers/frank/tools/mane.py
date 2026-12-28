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
        S=self.S; lv=(S.c.shell.get('grown') or {}).get('level'); T=S.c.landmarks['temple'][2]; y=np.maximum(d[:,1],S.Y0 if not lv else S.Y0-(S.Y0-lv)*smooth(d[:,2],T-20,T+80)); return np.column_stack([0*y,y,S.at(y)[4]])
    def reach(self,d):
        """factor by which a point has to move away from the centre to lie on the hair"""
        S=self.S; C=self.centre(d); v=d-C; lo=np.full(len(d),.2); hi=np.full(len(d),4.)
        for _ in range(18):
            k=(lo+hi)/2; p=C+v*k[:,None]; Y=np.clip(p[:,1],S.top,S.bottom); zc=S.at(Y)[4]; q=S.point(np.arctan2(p[:,0],p[:,2]-zc),Y); r=np.hypot(q[:,0],q[:,2]-zc); on=(np.hypot(p[:,0],p[:,2]-zc)<=r)&(p[:,1]>S.top); lo=np.where(on,k,lo); hi=np.where(on,hi,k)
        return (lo+hi)/2,C,v

def inside(reg,d,n):
    """depth in the hair of points of the head"""
    c=reg.c; from skin import read; D={v:depth(c,v) for v in('front','left','back')}; x,y,z=d.T; F=read(D['front'],x+c.skull_axis,y); L=read(D['left'],z,srow(c,y,z)); B=read(D['back'],c.back_axis-x,curve(y,c.rear_y)); w=np.stack([np.maximum(n[:,2],0)**2,n[:,0]**2,np.maximum(-n[:,2],0)**2],-1)+1e-3
    if (c.shell.get('grown') or {}).get('strand'): w[:,1]*=1-.98*smooth(x,60,110)*smooth(F,-6,6)*smooth(z,c.landmarks['tragus'][2]+70,c.landmarks['tragus'][2]+140)*(y<c.landmarks['tragus'][1])
    return (np.stack([F,L,B],-1)*w).sum(1)/w.sum(1)

def around(p,t):
    """averaging over the neighbours on a mesh; vertices at the same place (seams of the texture) count as one"""
    E=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); E=np.unique(E,axis=0); cnt=np.bincount(E.ravel(),minlength=len(p))[:,None]; _,first,same=np.unique(p.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel()
    def f(m):
        s=np.zeros_like(m); np.add.at(s,E[:,0],m[E[:,1]]); np.add.at(s,E[:,1],m[E[:,0]]); a=np.zeros((len(first),m.shape[1])); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); return (a/np.maximum(b,1))[same]
    return f

def side(q,t,sg,blur=9.):
    """the head seen from the side as a height map (distance from the middle, 3 px cells, blurred): returns place -> distance and its slope"""
    from project import fragments; from shell import Look
    Z=np.zeros((420,420)); uv=np.column_stack([q[:,2]/3,q[:,1]/3]); f=uv[t]; c=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=np.abs(c[0][:,0]*c[1][:,1]-c[0][:,1]*c[1][:,0])>1e-3
    for x,y,tri,s,w in fragments(uv,t[ok]): k=(x>=0)&(x<420)&(y>=0)&(y<420); i,j,l=tri[k].T; h=q[:,0]*sg; np.maximum.at(Z,(y[k],x[k]),h[i]*(1-s[k]-w[k])+h[j]*s[k]+h[l]*w[k])
    m=(Z>60).astype(np.float32); Z=fblur((Z*m).astype(np.float32),blur)/np.maximum(fblur(m,blur),1e-3); gy,gx=np.gradient(Z.astype(float)); L=[Look(v) for v in(Z,gy/3,gx/3)]; return lambda y,z: [f_(z/3,y/3) for f_ in L]

class Ledge:
    """between the temple and the back of the head the hair runs over the top of the ear in one surface; grown from the head alone it follows the skin there and leaves a valley of up to 2 cm above the ear.
    ledge=dict(rows=(from, to), cols=(column of head_left at the temple, column where the back hair is at its widest), low=(row from, to where it ends on his right), left=(the same on his left), wide=px)
    call (row, column, side) -> distance from the middle it should have, weight"""
    def __init__(self,reg,q,t,k,S):
        import ear; self.k=k; self.er=ear.get(reg.c); self.c=reg.c; self.Y=np.arange(200.,640.); self.a={}; self.b={}
        for sg in(-1,1): h=side(q,t,sg,3.); r=h(self.Y,np.full(len(self.Y),float(k['cols'][0])))[0]; g=np.exp(-np.arange(-20,21)**2/2/9.**2); r=np.where(self.Y>470,r[int(470-200)],r); self.a[sg]=np.convolve(np.pad(r,20,mode='edge'),g/g.sum(),'valid'); self.b[sg]=np.abs(np.interp(self.Y,S.Y,S.xl if sg<0 else S.xr))+k.get('wide',2.); print('ledge',sg,'temple',self.a[sg][100:290:40].round(),'back',self.b[sg][100:290:40].round())
    def __call__(self,y,z,sg):
        k=self.k; y,z,sg=np.broadcast_arrays(np.asarray(y,float),np.asarray(z,float),sg); A=np.where(sg<0,np.interp(y,self.Y,self.a[-1]),np.interp(y,self.Y,self.a[1])); B=np.where(sg<0,np.interp(y,self.Y,self.b[-1]),np.interp(y,self.Y,self.b[1])); za,zb=k['cols']; u=((za-z)/(za-zb)).clip(0,1); e=A+np.maximum(B-A,0)*(u+k.get('round',.06)*np.sin(np.pi*u)); fall=k.get('fall',28.)*((k.get('behind',575.)-z)/80).clip(0,1)
        low=lambda a: 1-smooth(y,a[0]+fall,a[1]+1.6*fall); w=low(k['low'])
        if self.er is not None: w=w*np.maximum(smooth(self.er.ratio(z,srow(self.c,y,z)),.95,1.06),y<self.c.landmarks['earTop'][1]-20)
        w=np.maximum(w,(sg>0)*(1-smooth(y,*k['left'])))*smooth(y,*k['rows'])*smooth(-z,-za-10,-za+20)*smooth(z,zb-110,zb-40)
        return e,w

def hull(S,x,y,z):
    """normals of the outline of the pictures: head and free hair read their colours by the same ones, so that the strands run through"""
    th=np.arctan2(x,z-S.at(y)[4]); a=S.point(th+.03,y)-S.point(th-.03,y); b=S.point(th,y+6)-S.point(th,y-6); n=unit(np.cross(a,b)); return n*np.sign((n*np.column_stack([x,0*x,z-S.at(y)[4]])).sum(1))[:,None]

def calm(reg,p,t,n,k=14):
    """normals of the grown hair without the small bumps of the mesh: they decide which picture speaks"""
    w=np.maximum(smooth(np.clip(reg.mane[2],0,1),.1,.5),reg.mane[3])[:,None]; f=around(p,t); m=n.astype(float)
    for _ in range(k): m=m+(f(m)-m)*.6*w
    m=unit(m); k3=reg.mane[3][:,None]; return unit(m*(1-k3)+reg.mane[4]*k3)

def grow(reg,d,t,uv):
    import ear; c=reg.c; er=ear.get(c); g=c.shell['grown']; o=Outline(reg); N=lambda: (lambda n: n*np.sign((n*(d-[0,o.S.Y0,o.S.Z0])).sum(1).mean()))(normals(d,t)*1.); h=inside(reg,d,N()); use=np.zeros(len(d),bool); use[np.unique(t)]=True
    def out_(d):
        n=N(); h=inside(reg,d,n); k,C,v=o.reach(d); L=c.landmarks; k=np.maximum(k,.94); r_=g.get('rise',55.); r_=r_+(g.get('nape',150.)-r_)*smooth(-n[:,2],.0,.6)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1]+80); r_=np.maximum(r_,g.get('slope',1.7)*np.linalg.norm(v,axis=1)*np.maximum(k-1,0)); qf=g.get('quiff'); r_=r_+(np.maximum(qf[0],qf[1]*np.linalg.norm(v,axis=1)*np.maximum(k-1,0))*(1+g.get('lean',0.)*smooth(-d[:,0],50,170))-r_)*smooth(n[:,2],.1,.4)*smooth(d[:,2],L['temple'][2],L['temple'][2]+80)*(1-smooth(d[:,1],400,440)) if qf else r_
        if qf and len(qf)>2: k=1+(k-1)*(1+qf[2]*smooth(d[:,2],L['temple'][2]+40,L['temple'][2]+140)*(smooth(d[:,0],20,90) if 'lean' in g and not g.get('peak') else smooth(d[:,0],*g['peak'][:2])*(1-smooth(d[:,0],*g['peak'][2:])) if g.get('peak') else smooth(np.abs(d[:,0]),20,90))*smooth(d[:,1],150,230)*(1-smooth(d[:,1],380,430)))
        w=smooth(h,0,r_)*(1-smooth(d[:,2],L['tragus'][2]+70,L['tragus'][2]+120)*smooth(d[:,1],L['browPeak'][1]-70,L['browPeak'][1]-25))
        if g.get('hang'): l0,l1,lz=g.get('leave',(10,90,45)); w=w*(1-smooth(d[:,1],g['hang']+l0,g['hang']+l1)*smooth(L['tragus'][2]-lz-d[:,2],0,60))
        if er is not None: w=w*np.where(np.abs(d[:,0])>120,smooth(er.ratio(d[:,2],srow(c,d[:,1],d[:,2])),1.15,1.2+g.get('ear',.45)),1)
        return C+v*(1+(k-1)*w)[:,None],w
    n0=len(t); cell=g.get('cell',13.)
    for _ in range(4):      # split where the edges of the grown surface are long
        out,w=out_(d); d,t,uv=finer(d,t,uv,(w>0)&use,1,out,cell); use=np.r_[use,np.ones(len(d)-len(use),bool)]
    out,w=out_(d); moved=np.linalg.norm(out-d,axis=1)*use; h=w
    # even: the outline is only known in three directions
    E=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); E=np.unique(E,axis=0); cnt=np.bincount(E.ravel(),minlength=len(d))[:,None]; _,first,same=np.unique(d.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel(); m=out-d
    L_=c.landmarks
    for _ in range(g.get('smooth',6)):
        s=np.zeros_like(m); np.add.at(s,E[:,0],m[E[:,1]]); np.add.at(s,E[:,1],m[E[:,0]]); a=np.zeros((len(first),3)); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); q=(a/np.maximum(b,1))[same]; m=np.where((w>.02)[:,None],m+(q-m)*(.5-g.get('firm',0.)*smooth(d[:,2],L_['temple'][2],L_['temple'][2]+80)*(1-smooth(d[:,1],400,440)))[:,None],m)
    print('outline (row left right back front):',' | '.join(' '.join(f'{v:.0f}' for v in (r,*(np.interp(r,o.S.Y,k_) for k_ in(o.S.xl,o.S.xr,o.S.zb,o.S.zf)))) for r in(25,40,60,80,100,140,300,340,380)))
    say=lambda q: ' '.join(f'{r}:{(q[use&(np.abs(d[:,1]+m[:,1]-r)<9),2].max()-np.interp(r,o.S.Y,o.S.zf))*.278:.1f}' for r in(60,100,140,220,300,340)); print('front of the hair against the side picture (mm by row):',say(out),'| after smoothing',say(d+m))
    lk=g.get('lock')      # (px, row from, to, row from, to, x from, to): the strand over the left temple hangs free of the skin down to its lower end
    if lk: n_=N()*[1,0,1]; n_=n_/np.maximum(np.linalg.norm(n_,axis=1,keepdims=True),.3); m+=n_*((lk[0]*smooth(d[:,1],lk[1],lk[2])*(1-smooth(d[:,1],lk[3],lk[4])) if np.ndim(lk[0])==0 else np.interp(d[:,1],*np.array(lk[0],float).T))*smooth(d[:,0],lk[5],lk[6])*smooth(inside(reg,d,N()),0,26)*smooth(d[:,2],L_['tragus'][2]+(lk[7:9] or (30,100))[0],L_['tragus'][2]+(lk[7:9] or (30,100))[1]))[:,None]
    ir=g.get('iron')      # (rounds, row from, to, row from, to): above the ears the creases of the bare head are drawn smooth
    if ir:
        q=d+m; T_=L_['tragus'][2]; k_=(smooth(q[:,1],ir[1],ir[2])*(1-smooth(q[:,1],ir[3],ir[4]))*smooth(np.abs(q[:,0]),170,230)*((1-smooth(q[:,2],L_['temple'][2]-60,L_['temple'][2]))+(smooth(q[:,2],L_['temple'][2]-60,L_['temple'][2])-smooth(q[:,2],L_['temple'][2]+ir[5]-70,L_['temple'][2]+ir[5]))*smooth(w,.35,.8)*(1-smooth(q[:,1],330,385))*(len(ir)>5) if len(ir)>5 else 1-smooth(q[:,2],L_['temple'][2]-60,L_['temple'][2]))*smooth(q[:,2],T_-290,T_-200)*use)[:,None]; flat=np.zeros_like(q); on=(k_[:,0]>0)
        for sg in(1,-1): h_=side(q,t,sg,ir[0]); s_=on&(q[:,0]*sg>0); X_,gy,gz=h_(q[s_,1],q[s_,2]); q[s_,0]=q[s_,0]*(1-k_[s_,0])+sg*(X_+g.get('puff',0.))*k_[s_,0]; flat[s_]=unit(np.column_stack([0*gy+sg,-gy,-gz]))*np.sign(np.asarray(c.scale))
        m=q-d
    sf=g.get('soften')      # (rounds, row from, to, row from, to): the outer edge of the strand over the left temple runs on in one curve
    if sf:
        q=d+m; f__=around(q,t); ks=(smooth(q[:,1],sf[1],sf[2])*(1-smooth(q[:,1],sf[3],sf[4]))*smooth(q[:,0],80,150)*smooth(q[:,2],L_['temple'][2]+10,L_['temple'][2]+80)*smooth(inside(reg,d,N()),4,26)*.6)[:,None]; q0=q.copy()
        for _ in range(sf[0]): q=q+(f__(q)-q)*ks
        print('strand: edge drawn smooth by up to',np.linalg.norm(q-q0,axis=1).max().round(),'px,',int((ks[:,0]>.1).sum()),'points'); m=q-d
    if g.get('iron'):      # the pictures are laid on this smooth surface and moved along with waves and strands afterwards: laid on the bumps the strands zigzag from every other direction
        q=d+m; f__=around(q,t); w__=(.5*smooth(w,.55,.95))[:,None]
        for _ in range(12): q=q+(f__(q)-q)*w__
        reg.flat_=q
    wv=g.get('waves')      # (share, row from, to where they fade out): the ups and downs of the outline in the front, back and side picture, put into the shape along its own direction in every picture (after the male player)
    if wv:
        from skin import matte,read as rd_; cy,cz=c.shell['centre']; dev={}; ha=lambda q,k: np.convolve(np.pad(q,k,mode='edge'),np.hanning(2*k+3)[1:-1]/np.hanning(2*k+3).sum(),'valid')
        for v,cx in(('front',c.skull_axis),('back',c.back_axis),('left',cz)):
            e=np.radians(np.arange(-110,110.1,.5)); r=np.arange(150.,640.); i_=rd_((matte(c.name,v)>.45).astype(np.float32),cx+np.sin(e)[:,None]*r,cy-np.cos(e)[:,None]*r)>.5; R=np.where(i_.any(1),r[len(r)-1-i_[:,::-1].argmax(1)],np.nan); R=np.interp(e,e[np.isfinite(R)],R[np.isfinite(R)]); dev[v]=(e,(ha(R,3)-ha(R,34)).clip(-14,26))
        q=d+m; n_=normals(q,t)*1.; n_=n_*np.sign((n_*(q-[0,o.S.Y0,o.S.Z0])).sum(1).mean()); up_=cy-q[:,1]; af=np.arctan2(q[:,0],up_); al_=np.arctan2(q[:,2]-cz,up_); f_=smooth(q[:,2]-cz,-60,60); D_=(np.interp(af,*dev['front'])*f_+np.interp(-af,*dev['back'])*(1-f_))*(1-n_[:,2]**2)**2+np.interp(al_,*dev['left'])*(1-n_[:,0]**2)**2*(1-smooth(np.abs(q[:,0]),150,260)); env=smooth(w,.45,.98)*(1-smooth(q[:,1],wv[1],wv[2])); m=m+n_*(D_*env*wv[0])[:,None]; r0_=(743.-c.origin[1])/c.scale[1]; y_=(d+m)[:,1]; m[:,1]+=np.where(y_<r0_+12,r0_+12*np.exp(np.minimum((y_-r0_-12)/12,0))-y_,0)*(w>.45); print(f'waves on the crown {np.percentile((D_*env)[env>.5],[2,98]).round()} px')
    if g.get('ledge'): q=d+m; reg.ledge=Ledge(reg,q,t,g['ledge'],o.S); a_=np.abs(q[:,0]); e_,w_=reg.ledge(q[:,1],q[:,2],np.where(q[:,0]<0,-1,1)); up_=np.maximum(e_-a_,0)*w_*(a_>100)*use; reg.ledge_x=np.sign(q[:,0])*up_; m[:,0]+=reg.ledge_x; print(f'hair over the ears: valley filled by up to {up_.max():.0f} px, {int((up_>3).sum())} points')
    print(f'hair grown out of the head: {n0} -> {len(t)} triangles, up to {moved.max():.0f} px, median {np.median(moved[w>.9]) if (w>.9).any() else 0:.0f}'); reg.mane=(o,g,w,k_[:,0] if ir else 0*w,flat if ir else 0*d); return d+m,t,uv

def finish(model,reg,p,t,uv,n):
    """relief of the strands (dark = deep) and then only as many triangles as it takes; the last part of the model is the head"""
    from simplify import simplify
    c=reg.c; g=c.shell['grown']; w=np.clip(reg.mane[2],0,1); W=model.parts[-1][1]['W']; mm=float(np.abs(np.asarray(c.scale)).mean()); a=model.atlas.pixels[20:1410,20:2240,:3].astype(np.float32).mean(-1); s=g.get('grain',7.); h=fblur(a,s*.35)-fblur(a,s*2.2); from skin import read; h=read(h,uv[:,0]-20,uv[:,1]-20); on=w>.3; h=np.tanh(h/(1.6*h[on].std()+1e-6))*w*g.get('relief',5.)*mm
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); h=(np.bincount(k,h)/np.bincount(k))[k]; q=p+n*h[:,None]; q[:,1]=np.where(w>.3,np.minimum(q[:,1],744.4),q[:,1]); N=normals(q,t); N*=np.sign((N*n).sum(1).mean()); N=unit(mix(n,N,smooth(w,0,.4))); use=np.zeros(len(p),bool); use[t]=True; most=g.get('triangles',17000); face=1+11*(1-smooth(w,0,.1)); f=len(t); st=g.get('still'); D_=reg.portrait(p); zone=smooth(D_[:,1],st[0],st[0]+40)*(1-smooth(D_[:,1],st[1]-40,st[1]))*smooth(D_[:,2],st[2],st[2]+40)*(1-smooth(D_[:,2],st[3]-40,st[3]))*smooth(np.abs(D_[:,0]),150,200) if st else 0.; t=simplify(q,uv,W,t,most,np.where(w>0,(.35+np.abs(h)/mm/6)*(1+st[4]*zone if st else 1.),face),.12) if len(t)>most else t; model.parts[-1]=('Portrait',dict(pos=q/1000,tris=t,uv=uv/4096,normal=N,W=W)); print(f'head with hair: {f} -> {len(t)} triangles, relief {np.percentile(h[on],[2,98]).round(1)} mm')

def pure(reg):
    """where the pictures show nothing but hair, a little inside of its edge (neither the ear nor what was filled in behind it)"""
    if not hasattr(reg,'pure_'):
        from skin import strands,shrink; reg.pure_={v:fblur(shrink(strands(reg.c,v,reg.head[v].data),7)*(shrink(1-((classes(reg.c.name,v)==0)&(matte(reg.c.name,v)<.5)).astype(np.float32),19) if v=='front' else 1),1.5) for v in('front','left','back')}
    return reg.pure_

def strip(reg):
    """per row and side of head_front: from where to where (px from the middle) there is nothing but hair beside the ear"""
    if not hasattr(reg,'strip_'):
        P=pure(reg)['front']>.6; ax=int(reg.c.skull_axis); r=np.arange(len(P)); out=[]
        for g in(-1,1):
            a=np.full(len(P),np.nan); b=a.copy()
            for i in r:
                k=np.nonzero(P[i,ax+g*np.arange(200,420)])[0]
                if len(k)>8: j=np.nonzero(np.diff(k)>7)[0]; k=k[j[-1]+1:] if len(j) and k[-1]-k[j[-1]+1]>12 else k; a[i],b[i]=200+k[0],200+k[-1]
            f=lambda q: fblur(np.repeat(np.interp(r,r[np.isfinite(q)],q[np.isfinite(q)])[:,None],3,1).astype(np.float32),6)[:,1]
            out.append((f(a),f(b)))
        reg.strip_=out
    return reg.strip_

def colours(reg,p,n,hair,true=None):
    """colour of free hair (world points, normals) from front, side, rear and back picture, by the direction it faces; hair = pictures with nothing but hair"""
    import rear; from project import inpaint; from skin import read,matte
    c=reg.c; D=reg.portrait(p); x,y,z=D.T; nx,ny,nz=(n*np.sign(np.asarray(c.scale))).T; rv=rear.get(reg); a=np.abs(x); m={v:matte(c.name,v) for v in('front','left','back')} if not (c.shell.get('grown') or {}).get('iron') else pure(reg); C=[]; W=[]
    V={'front':(x+c.skull_axis,y,np.maximum(nz,0)**3*2),'left':(z,srow(c,y,z),np.abs(nx)**3*1.4),'back':(c.back_axis-x,curve(y,c.rear_y),3*smooth(-nz,.55,.9))}
    E=0.
    if (c.shell.get('grown') or {}).get('beside'):
        L_=c.landmarks; r0_,r1_=L_['earTop'][1],L_['lobe'][1]; E=(smooth(nz,.4,.6)*smooth(a,286,300) if not c.shell['grown'].get('by_place') else np.maximum(smooth(nz,*c.shell['grown']['by_place'])*smooth(a,296,314)*smooth(y,r0_-10,r0_+35),(x>0)*smooth(nz,.12,.3)*smooth(a,250,290)*(1-smooth(y,520,560))))*smooth(y,r0_-120,r0_-80)*(1-smooth(y,r1_+10,r1_+60)); f_=smooth(a,262,284)*smooth(y,r0_-120,r0_-80)*(1-smooth(y,r1_+10,r1_+60)); new=a.copy()
        for g_,(lo_,hi_) in zip((-1,1),strip(reg)): k_=(x*g_>0); l_,u_=np.interp(y[k_],np.arange(len(lo_)),lo_),np.interp(y[k_],np.arange(len(hi_)),hi_); m_=np.minimum((u_-l_)*.4,24.); q=a[k_]; q=np.where(q>u_-m_,u_-m_+m_*np.tanh((q-u_+m_)/m_),q); q=np.where(q<l_+m_,l_+m_-m_*np.tanh((l_+m_-q)/m_),q); new[k_]=q; E[k_]*=1-smooth(a[k_],u_+2,u_+16)
        V['front']=(c.skull_axis+np.sign(x)*(a+(new-a)*f_),y,V['front'][2]+5*E)
    if (c.shell.get('grown') or {}).get('ahead'): ah_=(.25,.5) if c.shell['grown']['ahead'] is True else c.shell['grown']['ahead']; V['left']=(*V['left'][:2],V['left'][2]*(1-.98*np.maximum(smooth(nz,*ah_),smooth(nz,.36,.56)*smooth(a,290,306)*smooth(y,c.landmarks['earTop'][1]-120,c.landmarks['earTop'][1]-80))*smooth(read(m['front'],*V['front'][:2]),.3,.7)))
    if rv:
        f=rv.face(D if true is None else np.column_stack([x,y,true]),np.column_stack([nx,ny,nz])); on=smooth(a,15,80); V['back']=(*V['back'][:2],V['back'][2]*(1-.95*smooth(f,.8,.92)*on)); V['rear']=(*rv(D if true is None else np.column_stack([x,y,true])),3*smooth(f,.82,.95)*on); m['rear']=matte(c.name,'rear')*(rv.ok>.5)
        if not hasattr(rv,'hair'): rv.hair=inpaint(rv.plate.data,(m['rear']>.75).astype(np.float32))
        hair=dict(hair,rear=rv.hair)
    if getattr(c,'turn34',None) and hasattr(reg,'ob34') and (c.shell.get('grown') or {}).get('iron'):
        from skin import strands
        if not hasattr(reg,'hair34'): s_=strands(c,'34',reg.head['34'].data); reg.hair34=inpaint(reg.head['34'].data,s_); reg.pure34=fblur(shrink(s_,7),1.5)
        q_=reg.ob34(x,y,z if true is None else true); az=np.degrees(np.arctan2(np.abs(nx),nz)); k3=smooth(az,16,30)*(1-smooth(az,56,68))*smooth(y,c.landmarks['lobe'][1]-25,c.landmarks['lobe'][1]+35); m['34']=reg.pure34; hair=dict(hair) | {'34':reg.hair34}; k_=(0. if c.shell['grown'].get('by_place') else .98)*k3*smooth(read(reg.pure34,q_[:,0],q_[:,1]),.4,.8)
        for v in V: V[v]=(*V[v][:2],V[v][2]*(1-k_))
        V['34']=(q_[:,0],q_[:,1],5*k3*(not c.shell['grown'].get('by_place')))
    V={v:(q[0],q[1],q[2]*(1-.985*E) if v!='front' else q[2]) for v,q in V.items()}
    for v,(u,r,w) in V.items(): inn=(u>0)&(u<1253)&(r>0)&(r<1253); C.append(read(hair[v],u,r)); W.append((w+1e-4)*((.001 if (c.shell.get('grown') or {}).get('iron') else .03)+read(m[v],u,r))*(.02+.98*inn))
    W=np.stack(W,-1)**1.6; W/=W.sum(1,keepdims=True); col=(np.stack(C,1)*W[...,None]).sum(1); rt=(c.shell.get('grown') or {}).get('rim')
    if rt:      # seen from the front the outermost millimetres come from the side picture, which is dark there (gaps between the curls): as light as the hair at the outline of head_front. rim=(most, share, nz from, to[, nz from, to where it ends: then only the darkest gaps are lifted])
        if not hasattr(reg,'tone_'): reg.tone_={v:fblur(np.repeat(hair[v].astype(np.float32).mean(-1)[...,None],3,2),8)[...,:1] for v in('front','left')}
        u_=np.where(x<0,*(np.interp(y,np.arange(len(q[1])),q[1]) for q in strip(reg))); f=read(reg.tone_['front'],c.skull_axis+np.sign(x)*np.minimum(a,u_-16),y)[:,0]; s=col.mean(1)/.85 if len(rt)>4 else read(reg.tone_['left'],z,srow(c,y,z))[:,0]; k=smooth(nz,*(rt[2:4] or (-.14,.03)))*(1-smooth(nz,*(rt[4:6] or (.25,.5))))*(smooth(y,250,320) if len(rt)<7 else smooth(y,rt[6],rt[6]+60))*smooth(a,230,270); col=col*(1+((f/np.maximum(s,12)).clip(1,rt[0])-1)*rt[1]*k)[:,None]
    for q_ in getattr(c,'probe_hair',()): i=int(((D-np.array(q_,float))**2).sum(1).argmin()); print('hair probe',q_,'found',D[i].round().astype(int),'normal',np.round([nx[i],ny[i],nz[i]],2),'rgb',col[i].round().astype(int),'rim',(k[i].round(2),f[i].round(),s[i].round()) if rt else '',' | '.join(f'{v} {W[i,j]:.2f} ({V[v][0][i]:.0f},{V[v][1][i]:.0f}) {C[j][i].round().astype(int)}' for j,v in enumerate(V)))
    return col

def radial(face,S,n=360):
    """how far the head reaches from the axis of the hair: function of angle and row"""
    from project import fragments; from shell import Look
    d,t=face; zc=S.at(d[:,1])[4]; a=np.arctan2(d[:,0],d[:,2]-zc); r=np.hypot(d[:,0],d[:,2]-zc); q=a[t]; q=np.where((q.max(1)-q.min(1)>np.pi)[:,None]&(q<0),q+2*np.pi,q); k=n/(2*np.pi); H=420; Z=np.zeros((H,2*n)); T=np.arange(len(t)*3).reshape(-1,3); A=np.concatenate([q.ravel(),q.ravel()-2*np.pi]); R=np.tile(r[t].ravel(),2); Y=np.tile(d[t,1].ravel(),2); T=np.r_[T,T+len(t)*3]; uv=np.column_stack([(A+np.pi)*k+n/2,Y/3]); f=uv[T]; c=f[:,1]-f[:,0],f[:,2]-f[:,0]; T=T[np.abs(c[0][:,0]*c[1][:,1]-c[0][:,1]*c[1][:,0])>1e-3]
    for x,y,tri,s,w in fragments(uv,T): ok=(x>=0)&(x<2*n)&(y>=0)&(y<H); i,j,l=tri[ok].T; np.maximum.at(Z,(y[ok],x[ok]),R[i]*(1-s[ok]-w[ok])+R[j]*s[ok]+R[l]*w[ok])
    for i in range(1,H): Z[i]=np.where(Z[i]>0,Z[i],Z[i-1])
    L=Look(np.pad(Z,((0,0),(0,1)),mode='edge')); return lambda th,y: L((th+np.pi)*k+n/2,np.broadcast_to(y,np.broadcast(th,y).shape)/3)
