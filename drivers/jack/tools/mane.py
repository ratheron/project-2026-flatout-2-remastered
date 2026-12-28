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

def grow(reg,d,t,uv):
    import ear; c=reg.c; er=ear.get(c); g=c.shell['grown']; o=Outline(reg); N=lambda: (lambda n: n*np.sign((n*(d-[0,o.S.Y0,o.S.Z0])).sum(1).mean()))(normals(d,t)*1.); h=inside(reg,d,N()); use=np.zeros(len(d),bool); use[np.unique(t)]=True
    def out_(d):
        n=N(); h=inside(reg,d,n); k,C,v=o.reach(d); L=c.landmarks; k=k-((g['tufts'].get('inset',12.)*smooth(-n[:,1],.1,.5)+g['tufts'].get('crown',12.)*smooth(-n[:,1],.7,.97))/np.maximum(np.linalg.norm(v,axis=1),1) if g.get('tufts') else 0); k=np.maximum(k,.94); r_=g.get('rise',55.); r_=r_+(g.get('nape',150.)-r_)*smooth(-n[:,2],.0,.6)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1]+80); qf=smooth(n[:,2],.05,.5)*smooth(-d[:,1],-430,-370) if g.get('quiff') else 0.; r_=r_+(g.get('quiff',0.)-r_)*qf; r_=np.maximum(r_,(g.get('slope',1.7)+(.45-g.get('slope',1.7))*qf)*np.linalg.norm(v,axis=1)*np.maximum(k-1,0)); r_=r_+(g['ear_rise']-r_)*smooth(er.mid[0]-d[:,2],10,60)*smooth(d[:,2],250,330)*smooth(np.abs(d[:,0]),110,160)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1])*(1-smooth(d[:,1],L['lobe'][1]-60,L['lobe'][1]+10)) if g.get('ear_rise') and er is not None else r_; import temple; tm=temple.opts(c); early=tm['early'] if tm else 0; w=(smooth(h,0,r_)*(1-early)+(1-(1-np.clip(h/r_,0,1))**2)*early)*(1-smooth(d[:,2],L['tragus'][2]+70,L['tragus'][2]+120)*smooth(d[:,1],L['browPeak'][1]-70,L['browPeak'][1]-25))
        if g.get('hang'): w=w*(1-smooth(d[:,1],g['hang']+10,g['hang']+90)*smooth(L['tragus'][2]-45-d[:,2],0,60))
        if er is not None: w=w*np.where(np.abs(d[:,0])>120,smooth(er.ratio(d[:,2],er.row(d[:,1])),1.15,1.2+g.get('ear',.45)),1)
        q=C+v*(1+(k-1)*w)[:,None]
        if g.get('ear_wide') and er is not None:       # ear_wide = share of the full width of the hair that it keeps right behind the ears: the closed surface is an ellipse and falls back there, in the back picture the hair hides the root of the ear
            a=np.abs(q[:,0]); T=L['earTop'][1]; B=L['lobe'][1]; xl,xr=o.S.at(d[:,1])[:2]; to=np.where(q[:,0]>0,xr,-xl)*g['ear_wide']; z_=smooth(d[:,2],335,440)*smooth(er.mid[0]-d[:,2],5,35)*smooth(read_(dl,d[:,2],curve(d[:,1],c.side_y)),3,20)*smooth(d[:,1],T-230,T-20)*(1-smooth(d[:,1],B-130,B-5))*(np.abs(d[:,0])>110); q[:,0]=np.sign(q[:,0])*np.where(z_>0,np.maximum(a,a*(1-z_)+to*z_),a); w=np.maximum(w,z_*.9)
        return q,w
    from skin import read as read_; dl=depth(c,'left') if g.get('ear_wide') else None
    n0=len(t); cell=g.get('cell',13.)
    for _ in range(4):      # split where the edges of the grown surface are long
        out,w=out_(d); d,t,uv=finer(d,t,uv,(w>0)&use,1,out,cell); use=np.r_[use,np.ones(len(d)-len(use),bool)]
    out,w=out_(d); moved=np.linalg.norm(out-d,axis=1)*use; h=w
    # even: the outline is only known in three directions
    E=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); E=np.unique(E,axis=0); cnt=np.bincount(E.ravel(),minlength=len(d))[:,None]; _,first,same=np.unique(d.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel(); m=out-d
    for _ in range(g.get('smooth',6)):
        s=np.zeros_like(m); np.add.at(s,E[:,0],m[E[:,1]]); np.add.at(s,E[:,1],m[E[:,0]]); a=np.zeros((len(first),3)); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); q=(a/np.maximum(b,1))[same]; m=np.where((w>.02)[:,None],.5*m+.5*q,m)
    print(f'hair grown out of the head: {n0} -> {len(t)} triangles, up to {moved.max():.0f} px, median {np.median(moved[w>.9]) if (w>.9).any() else 0:.0f}'); reg.mane=(o,g,w); D=d+m
    if g.get('fit'): import fringe; D=fringe.fit(reg,D,t,w,g['fit'])
    return D,t,uv

def finish(model,reg,p,t,uv,n):
    """relief of the strands (dark = deep) and then only as many triangles as it takes; the last part of the model is the head"""
    from simplify import simplify
    c=reg.c; g=c.shell['grown']; w=np.clip(reg.mane[2],0,1); W=model.parts[-1][1]['W']; mm=float(np.abs(np.asarray(c.scale)).mean()); a=model.atlas.pixels[20:1410,20:2240,:3].astype(np.float32).mean(-1); s=g.get('grain',7.); h=fblur(a,s*.35)-fblur(a,s*2.2); from skin import read; h=read(h,uv[:,0]-20,uv[:,1]-20); on=w>.3; h=np.tanh(h/(1.6*h[on].std()+1e-6))*w*g.get('relief',5.)*mm
    if g.get('clumps'):      # clumps=(pixels of the skin, pixels of the portrait): whole tufts of hair on the top stand higher than the hollows between them
        s,b=g['clumps']; H=fblur(a,s*.4)-fblur(a,s*1.7); H=read(H,uv[:,0]-20,uv[:,1]-20); up=smooth(n[:,1],.1,.55)*w; on_=up>.5; h=h+np.tanh(H/(1.3*H[on_].std()+1e-6))*up*b*mm
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); h=(np.bincount(k,h)/np.bincount(k))[k]; p=reg.world(__import__('fringe').waves(reg,reg.portrait(p),t,w,g['waves'])) if g.get('waves') else p; q=p+n*h[:,None]; N=normals(q,t); N*=np.sign((N*n).sum(1).mean()); N=unit(mix(n,N,smooth(w,0,.4))); use=np.zeros(len(p),bool); use[t]=True; most=g.get('triangles',17000); face=1+11*(1-smooth(w,0,.1)); f=len(t); t=simplify(q,uv,W,t,most,np.where(w>0,.35+np.abs(h)/mm/6,face),.12) if len(t)>most else t; model.parts[-1]=('Portrait',dict(pos=q/1000,tris=t,uv=uv/4096,normal=N,W=W)); print(f'head with hair: {f} -> {len(t)} triangles, relief {np.percentile(h[on],[2,98]).round(1)} mm')
    if g.get('tufts'): tufts(model,reg,q,t,N,w)
    if g.get('spikes') is not None: import fringe; fringe.spikes(model,reg,q,t,N,w,g['spikes'])
    elif g.get('fringe'): import fringe; fringe.strips(model,reg,q,t,N,w,g['fringe'])

def again(model,reg,uv,n,box):
    """repaint=1: the head is painted once more on its finished surface. Relief, waves and the smaller number of triangles have moved it since, and every straight strand of the pictures ran in small zigzags"""
    if not reg.c.shell['grown'].get('repaint'): return
    import skin; from shell import relief; q=[q for k,q in model.parts if k=='Portrait'][-1]; print('head painted again on its finished surface'); skin.paint(model,reg,q['pos']*1000,n,uv,q['tris'],relief(model.face),box)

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

def locks(reg,k):
    """tapered locks cut out of the hair in the pictures along their strands: list of (kind, colour, alpha), root below, tip above"""
    from project import inpaint; from skin import read
    c=reg.c; L,W=k.get('size',(112,46)); out=[]; h_,u_=np.mgrid[0:L+4,0:W+4]; h_=L+1.5-h_; u_=u_-(W+3)/2.
    for kind,(v,num,rows) in enumerate((('front',18,(40,300)),('left',18,(40,310)),('back',16,(40,400)))):
        P=np.asarray(reg.head[v].data).astype(np.float32); m=matte(c.name,v); g=P[...,:3].mean(-1); G=fblur(g,1.2); gy,gx=np.gradient(G); J=[fblur(a.astype(np.float32),8.) for a in(gx*gx,gy*gy,gx*gy)]; th=.5*np.arctan2(2*J[2],J[0]-J[1])+np.pi/2; co=np.sqrt((J[0]-J[1])**2+4*J[2]**2)/(J[0]+J[1]+1e-3); M=fblur((m>.8).astype(np.float32),14.); con=np.sqrt(fblur((g-fblur(g,12.))**2,12.)); fill_=inpaint(P,(m>.75).astype(np.float32)); C=[]
        for y in range(rows[0],rows[1],7):
            for x in range(60,1194,7):
                if M[y,x]<.93: continue
                a=th[y,x]
                C.append((float(co[y,x]*con[y,x]),x,y,a))
        use=[]; low=fblur(g,6.); tip=lambda x,y,a: abs(np.subtract(*[float(low[int(np.clip(y+s_*np.sin(a)*L*.36,0,1253)),int(np.clip(x+s_*np.cos(a)*L*.36,0,1253))]) for s_ in(-1,1)])); wide_=fblur(g,17.); mid_=np.mean([wide_[y,x] for _,x,y,_ in C]); C=sorted([(q*(.35+tip(x,y,a)/45.)*(wide_[y,x]/mid_)**1.4,x,y,a) for q,x,y,a in C],reverse=True)      # best: even strands, dark root, light tip
        for q,x,y,a in C:
            if len(use)>=num: break
            if not all((x-b[0])**2+(y-b[1])**2>32**2 for b in use): continue
            d=np.array([np.cos(a),np.sin(a)]); far=[float(read(low,np.array([x+s_*d[0]*L*.42]),np.array([y+s_*d[1]*L*.42]))[0]) for s_ in(-1,1)]; d=d if far[1]>far[0] else -d; n=np.array([-d[1],d[0]])      # the tips are bleached, the roots dark
            t=h_-L/2.; X=x+d[0]*t+n[0]*u_; Y=y+d[1]*t+n[1]*u_; col=read(fill_,X,Y); f=col.mean(-1); f=fblur(f,.8)-fblur(f,5.); kern=np.ones(31)/31; f=np.stack([np.convolve(np.pad(f[:,j],15,mode='edge'),kern,'valid') for j in range(f.shape[1])],1); f=f/(f.std()+1e-3)
            s=(h_/L).clip(0,1); q=1-s-.62*(np.abs(u_)/(W/2.))**1.5+.15*np.tanh(f)-.05; al=(q>0)&(np.abs(u_)<W/2.-1)&(h_<L); con_=al&(h_<6)
            for _ in range(170): con_=al&(grow_(con_)>0)
            if con_.sum()<.75*al.sum() or (read(m,X,Y)[con_]<.85).mean()>.02 or (col[con_].max(-1)>248).mean()>.01 or (col[con_][:,0]-col[con_][:,2]>95).mean()>.12: continue      # skin, background or a torn place in it
            use.append((x,y,a)); out.append((kind,col,con_))
        print(f'locks from {v}: {len(use)}')
    return out

def grow_(m): return np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MaxFilter(3))).astype(np.float32)/255

def tufts(model,reg,p,t,n,w):
    """locks of the pictures standing on the top of the hair, leaning the way it grows: so its edge is as ragged as in the pictures from everywhere.
    shell['grown']['tufts']=dict(count, inset=px the closed surface stays inside of the outline, from_=(height in mm where they begin, where they are dense), whorl=(x,y,z in mm), lean=(least, most) degrees from the upright). After ray's curls"""
    c=reg.c; k=c.shell['grown']['tufts']; x0,y0=k.get('at',(2280,30)); B=locks(reg,k); cols=k.get('cols',26); th,tw=B[0][2].shape; mm=float(np.abs(np.asarray(c.scale)).mean()); A=model.atlas; kind=np.array([b[0] for b in B]); L=th-4; W=tw-4
    for i,(_,col,al) in enumerate(B): l,o=x0+i%cols*tw,y0+i//cols*th; A.pixels[o:o+th,l:l+tw,:3]=((col-95.)*k.get('contrast',1.)+95.*k.get('light',1.)).clip(0,255).astype('uint8'); A.pixels[o:o+th,l:l+tw,3]=np.where(al,255,0); A.mask[o:o+th,l:l+tw]=True
    r=np.random.default_rng(5); N0=k.get('count',430); f0,f1=k.get('from_',(655.,690.)); T=t[w[t].min(1)>.6]; M=p[T].mean(1); ar=np.linalg.norm(np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]]),axis=1)/2*smooth(M[:,1]-14*smooth(M[:,2],20,60),f0,f1); j=r.choice(len(T),N0*14,p=ar/ar.sum()); b=r.dirichlet((1,1,1),len(j)); Q=(p[T[j]]*b[...,None]).sum(1); N=unit((n[T[j]]*b[...,None]).sum(1)); gap=np.sqrt(ar.sum()/N0)*.78; use=[]
    for i in range(len(Q)):
        if len(use)<N0 and (not use or ((Q[use]-Q[i])**2).sum(1).min()>gap*gap): use.append(i)
    Q,N=Q[use],N[use]; q=len(Q); e=np.array([0,592.,-10.]); R=unit(Q-e); N=unit(.5*N+.5*R)      # the bumps of the surface do not turn the locks
    g=Q-np.array(k.get('whorl',(0.,705.,-80.))); up=np.zeros((q,3)); sd=np.maximum(smooth(np.abs(N[:,0]),.4,.85),smooth(-N[:,2],.45,.9))[:,None]; hi_=smooth(Q[:,1],f0-5,f0+55)[:,None]; up[:,1]=.25+1.*smooth(N[:,2],.25,.75)+.7*smooth(np.abs(N[:,0]),.4,.85); g=unit(unit(g)+up+k.get('mess',.38)*r.normal(size=(q,3))); g=unit(g-(g*N).sum(1,keepdims=True)*N); a0,a1=np.radians(k.get('lean',(48.,74.))); a=r.uniform(a0,a1,(q,1)); a=a+(np.radians(86.)-a)*np.maximum(.55*sd,.8*(1-hi_)); D=unit(N*np.cos(a)+g*np.sin(a)); e1=unit(np.cross(D,N)); e2=np.cross(D,e1); ro=np.radians(r.uniform(-40,40,(q,1))); e1=e1*np.cos(ro)+e2*np.sin(ro)
    z_=np.clip((N[:,2]+.35*r.normal(size=q)),-1,1); want=np.where(z_+.5*smooth(Q[:,2],0,40)>.3,0,np.where(z_<-.3,2,1)); pick=[np.nonzero(kind==i)[0] for i in range(3)]; i=np.array([r.choice(pick[x]) for x in want]); s=mm*r.uniform(*k.get('long',(.7,1.1)),(q,1))*(1-.22*sd)
    ra=(D*R).sum(1,keepdims=True); cap=np.interp(R[:,1:2],(.35,.85),k.get('reach',(7.,12.)))/(L*s); D=unit(D-R*np.maximum(ra-cap,0)); fr=(N[:,2]>.35)&(D[:,1]<-.12); D[fr,1]*=-1; D=unit(D-R*np.maximum((D*R).sum(1,keepdims=True)-cap,0)); tip=Q+D*(L-7)*s; far=np.array([np.sqrt(((p-x)**2).sum(1).min()) for x in tip])[:,None]; s=s*np.clip(cap*L*s/np.maximum(far,1e-3),.45,1)      # no single lock far outside of the outline (reach=mm at the sides, on the top), none hanging over the forehead
    h=W/2*s; base=Q-D*7*s-N*1.; V=np.stack([base-e1*h,base+e1*h,base+D*L*s+e1*h,base+D*L*s-e1*h],1); over=np.maximum(V[...,1]-743.5,0); V[...,1]-=over; l,o=x0+i%cols*tw+tw/2.,y0+i//cols*th+2.; flip=np.where(r.random(q)<.5,-1.,1.)*W/2; uv=np.stack([np.column_stack([l-flip,o+L]),np.column_stack([l+flip,o+L]),np.column_stack([l+flip,o]),np.column_stack([l-flip,o])],1); I=np.arange(q*4).reshape(-1,4); I=np.r_[I[:,[0,1,2]],I[:,[0,2,3]]]; I=np.r_[I,I[:,::-1]]
    model.add('Ear',V.reshape(-1,3),I,uv.reshape(-1,2),6,n=np.repeat(N,4,0)); model.tufts_=model.parts[-1]; print(f'tufts: {q} on the hair out of {len(B)} locks, {gap:.1f} mm apart, {len(I)} triangles')      # named like the ears because the shared model leaves those as they are
