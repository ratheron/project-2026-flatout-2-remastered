"""Fitting cage, closing the mouth, ocular surfaces, neck and portrait reprojection."""
from surface import *
# One common source cage for both skeletons. These are source coordinates,
# independent of the target identity, not indices into nine different meshes.
CAGE=dict(
 crown=(0,712,-16),occiput=(0,639,-92),nape=(0,526,-69.4),
 highTemple=(65,675,20),temple=(73,634,18),hinge=(69,592,22),
 forehead=(0,670,101.4),foreheadMid=(0,646,108.3),glabella=(0,631,110.6),
 browRoot=(15,627,110),browPeak=(33,631,107),browTail=(53,630,92),
 innerEye=(20.36,612.54,92.76),upperLid=(30.31,616.98,94.9),outerEye=(43.27,612.97,85.37),
 lowerLid=(30.23,610.27,94.51),tear=(22.68,611.53,91.94),outerLid=(39.12,616.05,89.89),
 socket=(31,605,93),outerSocket=(44,605,87),
 radix=(0,613,104.74),bridge=(0,596.16,116.49),ridge=(0,582.89,124.4),
 tip=(0,575.44,127.08),columella=(0,566.77,118.03),subnasal=(0,564.72,113.92),
 tipSide=(7.1,575.34,123.01),ala=(15.59,574.84,100.4),nostril=(9.28,572.79,118.21),wingBase=(13.28,570.81,104.01),
 upperCheek=(49,591,86),cheek=(61,591,76),hollow=(56,565,62),
 fold=(23,565,98),philtrum=(0,555.97,112.15),cupid=(0,551.73,115.33),peak=(5.4,553,114.3),
 lipSeam=(0,545.54,108.2),lowerLip=(0,537.66,109.76),lipBase=(0,532.08,105.01),
 mouthCorner=(23.8,543.3,96.8),lipWing=(15.92,548.42,107.29),lipLowerWing=(15,538,104),
 mentalFold=(0,526,103.8),chin=(0,509.5,108.86),chinTip=(0,494.56,97.77),
 chinBase=(0,490.6,79.29),underChin=(0,490.8,69.81),chinSide=(21,497,91),
 mandible=(34.52,504.38,71.15),jawCorner=(55.65,520.06,19.99),ramus=(60.47,543.75,30.13),jawFront=(46.61,516,63),
 earTop=(78,623,-5),earOuter=(88.33,610.48,-9.96),earHelix=(83.62,587,-6),
 tragus=(70.39,596.35,13.3),lobe=(73,567.5,8),earCanal=(75,592,7),
 throat=(0,483,55),neckFront=(0,415,55.4),neckSide=(50,415,-15),neckBack=(0,415,-59),
 neckLeft=(59.93,502.95,-23.33))

def rbf(p,src,dst,smoothing=0.25):
    """3-D biharmonic spline with an affine tail, isotropic distances in mm."""
    n=len(src)
    affine=lambda q: np.column_stack((q,np.ones(len(q))))
    kernel=lambda q: -np.linalg.norm(q[:,None]-src,axis=-1)
    A=affine(src)
    mat=np.block([[kernel(src)+np.eye(n)*smoothing,A],[A.T,np.zeros((4,4))]])
    w=np.linalg.solve(mat,np.vstack([dst-src,np.zeros((4,3))]))
    return p+np.column_stack((kernel(p),affine(p)))@w

def boundary(t):
    e=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _,i,c=np.unique(np.sort(e,1),axis=0,return_index=True,return_counts=True)
    links=dict(e[i[c==1]])
    while links:
        a,b=links.popitem()
        loop=[a]
        while b!=a:
            loop.append(b)
            b=links.pop(b)
        yield np.array(loop)

def front_x(c,x,y,z):
    zz=curve(z,c.like['z']) if hasattr(c,'like') else z
    return x+c.skull_axis+(curve(y,c.front_axis)-c.skull_axis)*smooth(zz,620,905)

def portrait_shader(reg):
    h=reg.skin
    cfg=reg.c
    def shade(p,n,attr):
        x,y,z=reg.portrait(p).T
        if hasattr(cfg,'hair'):
            Y0,Z0=cfg.hair['centre']; hr=np.hypot(x,z-Z0); R=np.hypot(hr,Y0-y); e=np.arctan2(Y0-y,hr); e0=np.radians(cfg.hair.get('arc',30)); hi=cfg.hair.get('crown',.955); f=np.sin(e0)+(hi-np.sin(e0))*(e-e0)/(np.pi/2-e0); y=np.where(e>e0,Y0-R*f,y)
        a=abs(x)
        X0,Y0_,Z0_=x,y,z
        u=front_x(cfg,x,y,z)
        front=h['front'](u,y)
        side=h['left'](z,curve(y,cfg.side_y))
        back=h['back'](cfg.back_axis-x,curve(y,cfg.rear_y))
        # Keep the entire expression on one plate. Use the oblique image at the
        # cheek turn, avoiding the nose, eyes and the far contour.
        ob=cfg.oblique
        if 'affine' in ob: three=h['34'](*(np.column_stack([a,y,z,np.ones(len(a))])@ob['affine']).T)
        else:
            r=np.deg2rad(ob['angle'])
            tu=ob['centre']-a*np.cos(r)+(z-ob['depth'])*np.sin(r)
            three=h['34'](tu,curve(y,ob['rows']))
        if hasattr(cfg,'like'): a,y,z=(curve(q,cfg.like[k]) for q,k in ((a,'x'),(y,'y'),(z,'z')))
        cheek=smooth(a,145,219)*smooth(y,615,690)*smooth(z,649,743)*smooth(y,965,782)
        front=mix(front,three,.56*cheek)
        temple=smooth(z,830,670)
        turn=smooth(a,169,244)*temple
        turn=np.maximum(turn,smooth(z,713,620))
        turn=np.maximum(turn,smooth(y,440,320)*smooth(a,166,290))
        # Fixed landmarks in profile let the earrings/ear relief stay coherent.
        ear=smooth(a,248,283)*smooth(y,480,515)*smooth(y,752,695)*smooth(z,603,545)
        s=mix(front,side,turn)
        rear=smooth(z,446,258)*smooth(a,312,225)
        s=mix(s,back,rear)
        s=mix(s,side,ear)
        s=mix(s,h['front'](cfg.skull_axis+X0*.986,Y0_),ear*smooth(z,481,528)*smooth(a,264,300))
        return s
    return shade

def fit(model,reg,facebox=(20,20,2240,1410),neckbox=(20,1438,1300,1740)):
    cfg=reg.c
    m,_=kit.current(next(k for k,v in kit.SKIN.items() if v=='male_2'))
    use=np.where(m['part']==1)[0]
    t=m['tris'][(m['part'][m['tris']]==1).all(1)].astype(int)-use[0]
    P=m['pos'][use]*1000
    # The stock bridge to the shoulders folds back through the face chart.
    # Excise it, keep the exact boundary and give the new neck a separate UV.
    t=t[(P[t,1]>416).all(1)]
    orig,t=np.unique(t,return_inverse=True)
    t=t.reshape(-1,3)
    P=P[orig]
    source=[]
    target=[]
    for label,q in cfg.landmarks.items():
        s=CAGE[label]
        for sign in ([1,-1] if s[0] else [1]):
            source.append(np.array(s)*[sign,1,1])
            target.append(reg.world(np.array(q)*[sign,1,1]))
    p=rbf(P,np.array(source),np.array(target),getattr(cfg,'smoothing',.42))
    print('landmarks',len(source),'points',len(p),flush=True)
    uv=m['uv'][use][orig]*2048-[4,1028]
    u,v=uv.T
    # Expand the region around the eyes, lips and nose.
    au=curve(508-v,[(-508,0),(-211,.14),(-120,.235),(0,.5),(120,.765),(211,.86),(508,1)])
    av=curve(u,[(0,0),(173,.185),(300,.43),(445,.797),(560,1)])
    uv=rect(facebox,stack(au,av))
    # Weld the nape for loop detection only, preserve atlas seams in output.
    _,first,k=np.unique(P.round(3),axis=0,return_index=True,return_inverse=True)
    loops=[first[q] for q in boundary(k.ravel()[t])]
    shade=portrait_shader(reg)
    for ids in loops:
        x,y,z=P[ids].mean(0)
        if y>590:
            eye(model,reg,p[ids],np.sign(x))
        elif z>80:
            # Closed cavity immediately behind the lip seam.
            mid=p[ids].mean(0)-[0,0,1]
            t=np.vstack([t,stack(np.roll(ids,-1),ids,len(p))])
            p=np.vstack([p,mid])
            uv=np.vstack([uv,uv[ids].mean(0)])
        else: neckids=ids
    # Redistribute the short vertical section of the neck boundary by arc
    # order so the connecting strip never folds at the sternomastoid.
    d=reg.portrait(p)
    ring=d[neckids].copy()
    i=np.argmin(ring[:,2]+abs(ring[:,0]))
    neckids=np.roll(neckids,-i)
    if d[neckids[1],0]>0: neckids=np.roll(neckids[::-1],1)
    J=(lambda q: np.column_stack([np.sign(q[:,0])*curve(abs(q[:,0]),cfg.like['x']),curve(q[:,1],cfg.like['y']),curve(q[:,2],cfg.like['z'])])) if hasattr(cfg,'like') else (lambda q: q)
    ring=d[neckids].copy()
    for _ in range(3):
        q=(np.roll(ring,1,0)+np.roll(ring,-1,0)+2*ring)/4
        ring=mix(ring,q,smooth(abs(J(ring)[:,0]),145,192))
    d[neckids]=ring
    # Soften the upper helix and broaden the lobule without inflating the skull.
    g=J(d); a=abs(g[:,0])
    ear=smooth(a,282,331)*smooth(g[:,1],486,525)*smooth(g[:,1],597,537)
    d[:,0]-=np.sign(d[:,0])*ear*9
    d[:,1]+=ear*12
    g=J(d); d[:,0]+=np.sign(d[:,0])*smooth(abs(g[:,0]),240,278)*smooth(g[:,1],620,711)*smooth(g[:,1],740,720)*smooth(g[:,2],603,532)*10
    import skin
    from shell import relief
    import ear; d,t,uv=ear.cut(reg,d,t,uv)
    if getattr(cfg,'jaw_front',None): import jaw; d,t,uv=jaw.line(reg,d,t,uv,neckids)
    if getattr(cfg,'rounding',True): d=skin.rounding(reg,d,skin.oblique(reg,relief((d,t))),getattr(cfg,'round_most',17.))
    if hasattr(cfg,'dome'): d,t,uv=skin.finer(d,t,uv,(d[:,1]<430)&((d[:,2]<760)|(d[:,1]<170))); d=skin.domefit(reg,d)
    if hasattr(cfg,'shell'):
        import shell
        if cfg.shell.get('grown'):
            import mane; d,t,uv=mane.grow(reg,d,t,uv)
            if cfg.shell['grown'].get('corner'): d=mane.corner(cfg,d)
        else: d=shell.tuck(reg,d)
    p=reg.world(d)
    if hasattr(cfg,'hair'):
        import haircut
        p,t,uv,_=haircut.volume(reg,p,t,uv)
    if getattr(cfg,'skin_even',None): uv=columns(p,t,uv,facebox,cfg.skin_even)
    model.face=(reg.portrait(p),t); model.face_uv=uv
    n=model.add('Portrait',p,t,uv,6)
    if hasattr(cfg,'tufts') and cfg.tufts.get('unmix'):
        import sheet
        for v_ in cfg.tufts['unmix']: sheet.unmix(reg,v_)
    skin.paint(model,reg,p,n,uv,t,relief(model.face),facebox)
    if getattr(cfg,'even',None): import even; even.cheeks(model,reg,p,n,uv,t,facebox)
    if hasattr(cfg,'shell') and cfg.shell.get('grown'): import mane; mane.finish(model,reg,p,t,uv,n)
    if hasattr(cfg,'shell') and (cfg.shell.get('grown') or {}).get('repaint'):      # once more on the finished surface (Jack): the relief and the smaller number of triangles have moved it, straight strands ran in small zigzags
        f_=model.parts[-1][1]; skin.paint(model,reg,f_['pos']*1000,n,uv,f_['tris'],relief(model.face),facebox)
        if getattr(cfg,'even',None): even.cheeks(model,reg,f_['pos']*1000,n,uv,f_['tris'],facebox)
    if hasattr(cfg,'tufts'): import tufts; tufts.build(model,reg,p,t,uv,n,np.clip(reg.mane[2],0,1))
    if getattr(cfg,'under_lobe',None): import even; even.under_lobe(model,*cfg.under_lobe)
    if getattr(cfg,'lobe_shade',None): import even; even.lobe_shade(model,*cfg.lobe_shade)
    if getattr(cfg,'crown_shade',None): import even; even.crown_shade(model,**cfg.crown_shade)
    ear.build(model,reg,(1800,1438,2040,1752))
    neck(model,reg,p[neckids],n[neckids],neckbox,uv[neckids])
    import front
    if getattr(cfg,'calm',None): front.calm(model,cfg)
    if getattr(cfg,'midline',None):
        import midline; midline.hook(model,reg)
        if getattr(cfg,'chin_front',None): front.edge(model,cfg)
        if getattr(cfg,'throat_round',None): front.throat(model,cfg)
        again(model,reg)      # profile and throat on the outline of head_left
    if getattr(cfg,'weld',None): import weld; weld.hook(model,cfg.weld); weld.light(model)      # no slits between head and neck
    if getattr(cfg,'soft_light',None): front.light(model,cfg)

def eye(model,reg,rim,side):
    # Corneal domes grow directly from the eyelid boundary. A recessed return
    # closes each eyeball inside the head, independently of the face.
    c=reg.c
    centre=reg.world(np.array(c.landmarks['upperLid'])*[side,1,1])
    centre[1]=rim[:,1].mean()+.65
    centre[2]=rim[:,2].max()+3.8
    count=len(rim)
    f=np.array([0,.23,.46,.69,.88])[:,None]
    rings=mix(rim,centre,f)
    rings[:,:,2]+=f*(1-f)*5.0
    p=np.vstack([rings.reshape(-1,3),centre,rim.mean(0)-[0,0,17]])
    i=np.arange(count)
    j=(i+1)%count
    faces=[]
    for k in range(len(f)-1):
        a,b=i+k*count,j+k*count
        faces.extend([stack(b,a,a+count),stack(a+count,b+count,b)])
    t=np.vstack(faces+[stack(b+count,a+count,len(p)-2),stack(i,j,len(p)-1)])
    d=reg.portrait(p)
    u=front_x(c,*d.T)
    bx=1340 if side<0 else 1580
    box=bx,1440,bx+201,1558
    q=stack(u,d[:,1])
    uv=rect(box,.05+.9*(q-q.min(0))/np.ptp(q,axis=0))
    n=unit((p-centre)+[0,0,18])
    model.add('Eyes',p,t,uv,6,n=n)
    def shade(p,n,attr):
        x,y,z=reg.portrait(p).T
        return reg.head['front'](front_x(c,x,y,z),y)
    model.atlas.paint(uv,t[:-count],np.column_stack([p,n]),shade)

def inside(model,px,loop,a):
    """colour of the head 1 to 5 mm above the seam by angle: right on the edge of its chart other colours are mixed in"""
    hd=[q for n,q in model.parts if n=='Portrait'][-1]; P,t,uv=np.asarray(hd['pos'])*1000,np.asarray(hd['tris']),np.asarray(hd['uv'])*4096; g=np.linspace(0,1,8,endpoint=False)[:,None,None]; L=(loop[None,:-1]*(1-g)+loop[None,1:]*g).reshape(-1,3); b=(a[None,:-1]*(1-g[...,0])+a[None,1:]*g[...,0]).ravel()
    import skin; lo,hi=loop.min(0)-12,loop.max(0)+12; c=P[t].mean(1); t=t[((c>lo)&(c<hi)).all(1)]; w=np.random.default_rng(4).dirichlet([1,1,1],30); X=np.einsum('kc,tcd->tkd',w,P[t]).reshape(-1,3); U=np.einsum('kc,tcd->tkd',w,uv[t]).reshape(-1,2); d=np.zeros(len(X)); j=np.zeros(len(X),int)
    for i in range(0,len(X),4000): q=np.sqrt(((X[i:i+4000,None]-L[None])**2).sum(-1)); j[i:i+4000]=q.argmin(1); d[i:i+4000]=q.min(1)
    k=(d>1)&(d<5); C=skin.read(skin.fblur(px,1.),U[k,0],U[k,1]) if k.any() else None; e=b[j[k]]; print('neck: colour of the head along the seam from',int(k.sum()),'points')
    if k.sum()<600: return None
    m=np.radians(np.arange(-180,180,3.)); out=[]
    for x in m:
        z=np.abs(np.mod(e-x+np.pi,2*np.pi)-np.pi); z=np.argsort(z)[:max(int((z<np.radians(3)).sum()),40)]; l=C[z].mean(1); z=z[l>=np.percentile(l,45 if abs(x)>1.6 else 10)]; out.append(np.median(C[z],0))      # the skin, not the hair ends over it
    out=np.array(out); return lambda th: np.column_stack([np.interp(th,m,out[:,k],period=2*np.pi) for k in range(3)])

def columns(p,t,uv,box,share):
    """the columns of the skin shared out anew: the face had 7 px per mm across (the pictures have 4), the hair at the sides and behind 1.8, there slanted strands ran in steps like a comb. share = 1: as before, 0: the same everywhere"""
    q,u=p[t],uv[t]; e1,e2,f1,f2=q[:,1]-q[:,0],q[:,2]-q[:,0],u[:,1]-u[:,0],u[:,2]-u[:,0]; det=f1[:,0]*f2[:,1]-f1[:,1]*f2[:,0]; ok=np.abs(det)>.5; det=np.where(ok,det,1); s=np.linalg.norm((e1*f2[:,1:2]-e2*f1[:,1:2])/det[:,None],axis=1); A=np.linalg.norm(np.cross(e1,e2),axis=1)*ok; c=u[:,:,0].mean(1); E=np.linspace(box[0],box[2],61); m=np.zeros(60)
    for i in range(60):
        k=np.nonzero(ok&(c>=E[i])&(c<E[i+1]))[0]
        if len(k): o=k[np.argsort(s[k])]; w=np.cumsum(A[o]); m[i]=s[o][np.searchsorted(w,w[-1]*.6)]
    x=np.arange(60); m=np.interp(x,x[m>0],m[m>0]); m=(m+m[::-1])/2; m=np.convolve(np.pad(m,3,mode='edge'),np.array([1,2,3,4,3,2,1])/16,'valid'); w=m**(1-share); g=np.r_[0,np.cumsum(w)]/w.sum()*(box[2]-box[0])+box[0]; d=np.diff(g)/np.diff(E); print('skin of the head, px per mm across, from behind to the middle: before',(1/m)[:30:4].round(1),'after',(d/m)[:30:4].round(1)); uv=uv.copy(); uv[:,0]=np.interp(uv[:,0],E,g); return uv

def again(model,reg):
    """the neck once more from the pictures, now that midline moved it (Ray): otherwise its colours lie where it was before"""
    if not hasattr(model,'neck_ring'): return
    import skin
    _,_,U0,_,at=model.neck_; box,ring,b,fine=model.neck_ring; U0=U0.reshape(-1,b,2); at=at.reshape(-1,b,2); q=[q for n,q in model.parts if n=='Neck'][0]; U=q['uv']*4096; col=np.interp(U[:,0],U0[0,:,0],np.arange(b)); row=np.interp(U[:,1],U0[:,0,1],np.arange(len(U0))); i=np.minimum(row.astype(int),len(U0)-2); j=np.minimum(col.astype(int),b-2); r,s=(row-i)[:,None],(col-j)[:,None]; A=(at[i,j]*(1-s)+at[i,j+1]*s)*(1-r)+(at[i+1,j]*(1-s)+at[i+1,j+1]*s)*r
    skin.neck_paint(model,reg,q['pos']*1000,q['normal'],U,q['tris'],A,ring,box,fine)

def neck(model,reg,border,n0,box,seam):
    # Follow the full under-jaw loop. Carry the neck below the shirt opening.
    a=np.arctan2(border[:,0],border[:,2])
    ix=np.arange(len(a))
    ix=np.r_[ix,ix[0]]
    a=np.unwrap(a[ix]); a-=2*np.pi*np.round(a.mean()/(2*np.pi))      # 0 = front, also when the loop starts at +180 degrees
    a=np.linspace(-np.pi,np.pi,len(a))*.18+a*.82
    d=reg.portrait(border[ix])
    base=reg.c.landmarks
    centre=(base['neckFront'][2]+base['neckBack'][2])/2
    rz=base['neckFront'][2]-centre
    bottom=stack(np.sin(a)*base['neckSide'][0],base['neckFront'][1],centre+np.cos(a)*rz)
    f=np.array([0,.05,.12,.2,.3,.4,.5,.62,.75,.88,1,1.12,1.3,1.48])[:,None]
    q=mix(d,bottom,f)
    NF=getattr(reg.c,'neck_full',0)      # share of the way down at which the neck has its whole width (landmark neckSide), as in the pictures: right below the jaw, not only under the shirt
    if NF: q=q.copy(); X0=d[None,:,0]; q[:,:,0]+=(bottom[None,:,0]-X0)*(smooth(f,0,NF)-f)
    g_=1+getattr(reg.c,'neck_low',-.07 if hasattr(reg.c,'collar3d') else .05)*smooth(f,.6,1.)-.32*smooth(f,1.05,1.5) if getattr(reg.c,'no_collar',False) else 1+.09*smooth(f,.7,1.55); zc=q[-4,:,2].mean(); q[:,:,0]*=g_; q[:,:,2]=np.where(f>1,zc+(q[:,:,2]-zc)*g_,q[:,:,2])
    q[:,:,2]-=13*smooth(f,.4,1.35)
    q[:,:,2]+=getattr(reg.c,'neck_in',0.)*smooth(f,.45,1.1)*np.maximum(-np.cos(a),0)[None]      # behind it stays inside of the collar (px)
    q[:,:,0]*=1-getattr(reg.c,'neck_slim',0.)*smooth(f,.3,.75)*smooth(-np.cos(a),-.1,.6)[None]
    # below the chin the neck goes back before it comes forward to the collar
    q[:,:,2]-=getattr(reg.c,'throat',24.)*np.sin(np.pi*np.clip(f,0,1)**.8)*np.maximum(np.cos(a),0)[None]
    if getattr(reg.c,'jaw_front',None): import jaw; q=jaw.neck(reg,q,f)
    p=reg.world(q); fl=None
    if hasattr(reg.c,'bare'): import throat; fl=throat.flare(reg,p,f)
    if fl: p,f_=fl[0],fl[1]; q=reg.portrait(p.reshape(-1,3)).reshape(p.shape); a_=np.broadcast_to(a[None],f_.shape)
    else: f_=np.broadcast_to(f,p.shape[:2]); a_=np.broadcast_to(a[None],f_.shape)
    import skin
    px=model.atlas.pixels[...,:3].astype(np.float32); ring=skin.read(px,seam[ix,0],seam[ix,1]); order=np.argsort(a); A0,R0=a[order],ring[order]; ker=np.ones(5)/5; R0=np.column_stack([np.convolve(np.pad(R0[:,k],2,mode='wrap'),ker,'valid') for k in range(3)])
    E0=reg.portrait(border[ix])[order]
    if skin.lowview(reg): skin.lowview(reg).fit(q[(f_>.3)&(f_<.95)].reshape(-1,3))
    fine=None
    if getattr(reg.c,'neck_seam',False):
        s0,s1=seam[ix[:-1]],seam[ix[1:]]; k=np.linalg.norm(s1-s0,axis=1)<150; g=(np.arange(12)+.5)/12; q_=(s0[k,None]*(1-g[:,None])+s1[k,None]*g[:,None]).reshape(-1,2); b_=(a[:-1][k,None]*(1-g)+a[1:][k,None]*g).ravel(); o_=np.argsort(b_); C_=skin.read(skin.fblur(px,2.),q_[:,0],q_[:,1])[o_]; b_=b_[o_]; fine=lambda th: np.column_stack([np.interp(th,b_,C_[:,k],period=2*np.pi) for k in range(3)])
        if getattr(reg.c,'neck_fade',0): fine=inside(model,px,border[ix],a) or fine
    def shade(p,n,attr):
        th,ff=attr[:,0],attr[:,1]; r=np.column_stack([np.interp(th,A0,R0[:,k]) for k in range(3)]); return skin.neck_shade(reg,th,ff,r,reg.portrait(p),np.column_stack([np.interp(th,A0,E0[:,k]) for k in range(3)]))
    h,b=p.shape[:2]
    n=normals(p.reshape(-1,3),grid(h,b,True))
    n[:b]=n0[ix]
    w=weights(6,5,smooth(f_,0,1.05))
    if fl:
        g_=fl[2]; w=mix(w.reshape(h,b,-1),np.broadcast_to(fl[4][None],(h,b,11)),smooth(g_,.1,1.)).reshape(-1,11); n=n.reshape(h,b,3); n=n*np.where((n*(p-p.mean((0,1)))*[1,0,1]).sum()<0,-1,1); n=unit(mix(n,np.broadcast_to(fl[3][None],n.shape),smooth(g_,.75,1.))).reshape(-1,3); n[:b]=n0[ix]
    at_=np.stack([a_,f_],-1); u_=(a-a[0])/(a[-1]-a[0]); model.patch('Neck',p,box,None,w,True,u=u_,n=n)
    model.neck_=(p.reshape(-1,3),n,rect(box,griduv(h,b,None,u_)).reshape(-1,2),grid(h,b,True),at_.reshape(-1,2)); model.flare_=(*model.neck_[:4],fl[2].reshape(-1,1)) if fl else None; fl or delattr(model,'flare_'); ring_=lambda th: np.column_stack([np.interp(th,A0,R0[:,k],period=2*np.pi) for k in range(3)]); skin.neck_paint(model,reg,*model.neck_,ring_,box,fine); model.neck_ring=(box,ring_,b,fine)
