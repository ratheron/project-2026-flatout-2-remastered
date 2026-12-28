"""Last work on the finished head (round 7). driver.py: polish=dict(nose=..., jaw=..., light=..., tips=..., lock=...), everything in mm; Y is always the height in mm.

refine()  finer triangles at one place without cracks (points that lie on each other are split alike), new points on the curve of the surface
nose()    the lower tip of the nose: only the DEPTH of points changes, so the front view stays; line=((height, depth), ...) is the middle line, wide=((height, |x| full, |x| none), ...)
jaw()     the edge of the jaw as one calm curve: finer triangles along it, then evened"""
from surface import *
import ras

def weld(parts,names):
    """all parts together, places that belong together have one number: P (n,3) mm, T triangles over the places, list of (part, slice)"""
    use=[q for n,q in parts if n in names]; X=np.concatenate([q['pos'] for q in use]).astype(float)*1000; _,ix,inv=np.unique(np.round(X,2),axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); T=[]; i=0; S=[]
    for q in use: T.append(inv[q['tris']+i]); S.append((q,slice(i,i+len(q['pos'])))); i+=len(q['pos'])
    P=np.stack([np.bincount(inv,X[:,k]) for k in range(3)],1)/np.bincount(inv)[:,None]; return P,np.concatenate(T),inv,S

def smooth_normals(P,T):
    n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); N=np.zeros_like(P); [np.add.at(N,T[:,k],n) for k in range(3)]; return unit(N)

def snap(parts,names,reach=1.2):
    """open edges of two parts that run beside each other become one line"""
    P,T,inv,S=weld(parts,names); e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u,n=np.unique(e,axis=0,return_counts=True); b=np.unique(u[n==1]); own=np.zeros((len(S),len(P)),bool)
    for i,(q,s) in enumerate(S): own[i,inv[s]]=True
    o=own.argmax(0); A,B=b[o[b]==0],b[o[b]==1]; A=A[~own[1][A]]; B=B[~own[0][B]]; Q=P.copy(); k=0
    if not(len(A) and len(B)): return 0
    D=np.sqrt(((P[A][:,None]-P[B][None])**2).sum(2))
    for i in range(len(A)):
        j=D[i].argmin()
        if D[i,j]<reach and D[:,j].argmin()==i: Q[A[i]]=Q[B[j]]=(P[A[i]]+P[B[j]])/2; k+=1
    for q,s in S: g=inv[s]; m=np.abs(Q[g]-P[g]).max(1)>0; q['pos']=q['pos'].copy(); q['pos'][m]=(Q[g][m]/1000).astype(q['pos'].dtype)
    return k,len(A),len(B)

def refine(parts,names,pick,curved=1.):
    """pick(P of triangle corners (m,3,3)) -> which triangles are cut in four; their neighbours in two or three, so that no crack opens"""
    P,T,inv,S=weld(parts,names); sel=pick(P[T]); n=len(P); key=lambda a,b: np.minimum(a,b)*n+np.maximum(a,b); E=np.unique(np.concatenate([key(T[sel][:,i],T[sel][:,(i+1)%3]) for i in range(3)])); N=smooth_normals(P,T); a,b=E//n,E%n
    M=(P[a]+P[b])/2-curved*(((P[b]-P[a])*N[a]).sum(1)[:,None]*N[a]+((P[a]-P[b])*N[b]).sum(1)[:,None]*N[b])/8; more=0
    for q,s in S:
        g=inv[s]; t=q['tris']; w=g[t]; k=np.stack([key(w[:,i],w[:,(i+1)%3]) for i in range(3)],1); j=np.searchsorted(E,k).clip(0,len(E)-1); cut=E[j]==k; hit=cut.any(1)
        if not hit.any(): continue
        # new points of this part: one per cut edge of its own points
        l=np.stack([np.minimum(t,np.roll(t,-1,1)),np.maximum(t,np.roll(t,-1,1))],-1); own=l[cut]; u,ui=np.unique(own,axis=0,return_inverse=True); ui=ui.ravel(); m=len(q['pos']); num=np.full(cut.shape,-1); num[cut]=m+ui; jj=np.zeros(len(u),int); jj[ui]=j[cut]; new={}
        for c,v in q.items():
            if c=='tris' or not isinstance(v,np.ndarray) or len(v)!=m: continue
            x=(v[u[:,0]].astype(float)+v[u[:,1]])/2; x=M[jj]/1000 if c=='pos' else unit(x) if c=='normal' else x; new[c]=np.concatenate([v,x.astype(v.dtype)])
        out=[t[~hit]]
        for r in np.nonzero(hit)[0]:
            A,B,C=t[r]; x,y,z=num[r]
            if x>=0 and y>=0 and z>=0: out.append([(A,x,z),(x,B,y),(z,y,C),(x,y,z)]); continue
            while not(x>=0 and (z<0)): A,B,C,x,y,z=B,C,A,y,z,x      # turned until the first edge is cut and the last is not
            out.append([(A,x,C),(x,B,C)] if y<0 else [(x,B,y),(A,x,y),(A,y,C)])
        q.update(new); more+=-len(t); q['tris']=np.concatenate([np.asarray(o).reshape(-1,3) for o in out]).astype(t.dtype); more+=len(q['tris'])
    return more

def put(parts,names,move,turn=1.):
    """move(P,T) -> new places; the normals of what moved follow the shape by `turn` (the front picture already holds the light: 1 would lay a second shadow over it)"""
    P,T,inv,S=weld(parts,names); Q=move(P,T); d=np.linalg.norm(Q-P,axis=1); N0,N1=smooth_normals(P,T),smooth_normals(Q,T)
    for q,s in S:
        g=inv[s]; k=d[g]>.003; q['pos']=q['pos'].copy(); q['pos'][k]+=((Q-P)[g][k]/1000).astype(q['pos'].dtype); f=turn*smooth(d[g],.02,.3)[:,None]; q['normal']=unit(q['normal']+(N1-N0)[g]*f)
    return d

def middle(P,T,ys,low=60.):
    """depth of the middle line (x=0) at the heights ys, as the front camera sees it"""
    e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); out=np.full(len(ys),-1e9)
    for t in T[(P[T][:,:,0].min(1)<=0)&(P[T][:,:,0].max(1)>=0)&(P[T][:,:,2].min(1)>low)]:
        s=[]
        for i,j in((0,1),(1,2),(2,0)):
            a,b=P[t[i]],P[t[j]]
            if a[0]*b[0]<=0 and abs(a[0]-b[0])>1e-9: s.append((a+(b-a)*a[0]/(a[0]-b[0]))[1:])
        if len(s)<2: continue
        s=np.array(s); i,j=s[:,0].argmin(),s[:,0].argmax(); k=(ys>=s[i,0]-1e-6)&(ys<=s[j,0]+1e-6); f=(ys[k]-s[i,0])/max(s[j,0]-s[i,0],1e-9); out[k]=np.maximum(out[k],s[i,1]+(s[j,1]-s[i,1])*f)
    ok=out>-1e8; return np.interp(ys,ys[ok],out[ok])

def flank(P,T,rows=(708.,752.),even=3.,reach=5.,most=2.):
    """the far side of the nose as the 34 camera sees it runs in one even line: the points at its outline move along the depth only (nothing changes in front)"""
    a=np.radians(-29); R=np.array([np.cos(a),0,-np.sin(a)]); B=np.array([(6,0,0),(0,6,0),(0,0,6),(3,3,0),(0,3,3),(3,0,3),(4,1,1),(1,4,1),(1,1,4)],float)/6; t=T[(np.abs(P[T][:,:,0]).max(1)<14)&(P[T][:,:,2].min(1)>66)&(P[T][:,:,1].max(1)<rows[1]+12)&(P[T][:,:,1].min(1)>rows[0]-8)]; q=np.einsum('kj,tjd->tkd',B,P[t]).reshape(-1,3); u=q@R; ys=np.arange(rows[0]-6,rows[1]+10,.4); i=((q[:,1]-ys[0])/.4+.5).astype(int); ok=(i>=0)&(i<len(ys)); U=np.full(len(ys),-1e9); np.maximum.at(U,i[ok],u[ok]); g=U>-1e8; U=np.interp(ys,ys[g],U[g]); k=int(3*even/.4); w=np.exp(-.5*(np.arange(-k,k+1)*.4/even)**2); w/=w.sum(); sm=lambda v: np.convolve(np.pad(v,k,mode='reflect',reflect_type='odd'),w,'valid'); V=sm(U); V=V+sm(U-V); d=((V-U)/(-R[2]*-1)).clip(-most,most)*smooth(ys,rows[0]-3,rows[0]+3)*(1-smooth(ys,rows[1]-4,rows[1]+4)); print('polish flank: outline evened by %.2f mm in the middle, %.2f at most'%(np.abs(V-U).mean(),np.abs(V-U)[(ys>rows[0])&(ys<rows[1])].max()))
    Q=P.copy(); y=P[:,1]; on=(np.abs(P[:,0])<16)&(P[:,2]>66)&(y>ys[0])&(y<ys[-1]); near=np.interp(y,ys,U)-P@R; Q[:,2]+=np.interp(y,ys,d)*(1-smooth(near,reach*.3,reach))*smooth(P[:,0],.3,2.5)*on; return Q

def nose(model,reg,o):
    parts=model.parts; L=np.array(o['line'],float)[::-1]; W=np.array(o['wide'],float)[::-1]; y0,y1=L[0,0],L[-1,0]; f=o.get('fine',(702.,715.,8.))
    n=refine(parts,('Portrait',),lambda q:(np.abs(q[:,:,0]).min(1)<f[2])&(q[:,:,1].max(1)>f[0])&(q[:,:,1].min(1)<f[1])&(q[:,:,2].max(1)>74)&(np.linalg.norm(q-np.roll(q,1,1),axis=2).max(1)>o.get('least',0.)))
    def move(P,T):
        ys=np.arange(y0,y1+.01,.1); mid=middle(P,T,ys); goal=np.interp(ys,L[:,0],L[:,1]); g=np.convolve(np.pad(goal,7,mode='edge'),np.ones(15)/15,'valid'); dz=(g-mid)*smooth(ys,y0,y0+1.)*(1-smooth(ys,y1-8,y1)); at=lambda y: np.interp(y,ys,dz,left=0,right=0)
        y=P[:,1]; a=np.abs(P[:,0]); wi=lambda k: np.interp(y,W[:,0],W[:,k]); on=(P[:,2]>62)&(y>y0-1)&(y<y1+1); Q=P.copy(); Q[:,2]+=at(y)*(1-smooth(a,wi(1),wi(2)))*on
        e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); E=np.unique(np.sort(e,1),axis=0); E=E[E[:,0]!=E[:,1]]; deg=np.maximum(np.bincount(E.ravel(),minlength=len(P)),1); zone=on*smooth(np.abs(at(y)),.2,1.5)*smooth(a,1.,3.)*(1-smooth(a,10,13))
        for _ in range(o.get('even',8)):
            for g_ in(.5,-.52): z=Q[:,2]; m=(np.bincount(E[:,0],z[E[:,1]],len(P))+np.bincount(E[:,1],z[E[:,0]],len(P)))/deg; Q[:,2]=z+g_*zone*(m-z)
        return Q
    d=put(parts,('Portrait',),move,o.get('light',.35))
    if 'flank' in o: put(parts,('Portrait',),lambda P,T: flank(P,T,**o['flank']),.0)
    print(f'polish nose: {n} triangles more, {int((d>.1).sum())} points moved in depth, up to {d.max():.1f} mm')

DIR={v:np.array([np.sin(np.radians(a)),0,np.cos(np.radians(a))]) for v,a in ras.YAW.items()}

def frame(reg,v,p):
    """places in mm -> px (x, y) in head_<v>.png as the comparison sees them; the 34 camera is the fitted one (front34 cam)"""
    c=reg.c; row=(float(c.origin[1])-p[:,1])/abs(float(c.scale[1])); s=abs(float(c.scale[0]))
    if v=='34': return np.column_stack([p,np.ones(len(p))])@np.array(c.front34['cam'])
    if v=='left': return np.column_stack([(p[:,2]-float(c.origin[2]))/s,curve(row,c.side_y)])
    if v=='front': return np.column_stack([p[:,0]/s+c.skull_axis,row])
    if v=='back': return np.column_stack([c.back_axis-p[:,0]/s,curve(row,c.rear_y)])

def seen(m,v,box=(300,500,1240,1240),hide=('Hair','HairIn','Strands','Fringe'),spread=0,fine=1):
    """depth picture of the model from the direction v -> function(place) = how far a place lies behind what the camera sees (mm)"""
    _,K,Q,_=ras.view(m,v,box,float(fine),1,hide=hide); d=np.nan_to_num(Q@DIR[v],nan=-1e4)
    if spread: k=range(-spread*fine,spread*fine+1); d=np.min([np.roll(d,i,1) for i in k],0); d=np.min([np.roll(d,i,0) for i in k],0); d=np.mean([np.roll(d,i,0) for i in k],0); d=np.mean([np.roll(d,i,1) for i in k],0)      # what shines through torn edges and next to an outline counts as seen
    a=np.radians(ras.YAW[v]); R=np.array([np.cos(a),0,-np.sin(a)])
    def f(p): u=((700+(p-ras.C)@R*ras.A-box[0])*fine).astype(int).clip(0,d.shape[1]-1); w=((700-(p[:,1]-737.)*ras.A-box[1])*fine).astype(int).clip(0,d.shape[0]-1); return d[w,u]-p@DIR[v]
    return f

def texels(q,k,D):
    """texels of the triangles k of a part with the values D (per point) in between: y, x, values, every texel once"""
    from project import fragments
    t=q['tris'][k]; done=np.zeros((4096,4096),bool)
    if not len(t): return
    for x,y,tri,s,w in fragments(q['uv']*4096.,t):
        g=(x>=0)&(y>=0)&(x<4096)&(y<4096); g[g]&=~done[y[g],x[g]]; x,y,tri,s,w=x[g],y[g],tri[g],s[g,None],w[g,None]; _,i=np.unique(y*4096+x,return_index=True); x,y,tri,s,w=x[i],y[i],tri[i],s[i],w[i]; done[y,x]=True; a,b,c=tri.T; yield y,x,D[a]*(1-s-w)+D[b]*s+D[c]*w

def true_normals(parts,names):
    P,T,inv,S=weld(parts,names); N=smooth_normals(P,T); return {id(q):N[inv[s]] for q,s in S}

def dim(r,S):
    """brightness under hair: S=((axis, from mm, to mm, brightness at the end), ...)"""
    k=np.ones(len(r))
    for ax,e0,e1,g in S: k*=1-(1-g)*(smooth(r[:,ax],e0,e1) if e1>e0 else 1-smooth(r[:,ax],e1,e0))
    return k

def paint(model,reg,Z):
    """a place on the face takes its colour from the picture that looks at it: Z=dict(view=, box=((x0,x1),(y0,y1),(z0,z1)) mm of her right side, soft=mm, face=(from,to) of the slope towards the side that counts,
    move=(px to the right, px down) where the picture is read, both=1 the other side mirrored). The light of the game on that place is taken out, so that the comparison shows the picture"""
    parts=model.parts; N=true_normals(parts,('Portrait','Neck')); m=ras.of(parts,model.atlas.pixels); A=model.atlas.pixels
    for o in Z:
        v=o['view']; behind=seen(m,v); shown=seen(m,o['hidden'],hide=(),spread=3,fine=3,box=(330,480,760,1240)) if 'hidden' in o else None; pic=np.asarray(reg.head[v].original)[...,:3].astype(np.float32); (x0,x1),(y0,y1),(z0,z1)=o['box']; so=o.get('soft',3.); am=o.get('amount',1.); f0,f1=o['face']; du,dv=o.get('move',(0,0)); n=0; tone=o.get('gain',(1.,1.,1.))
        if o.get('skin'): from skin import classes,matte,fblur; cl=classes(reg.c.name,v); good=smooth(fblur((((cl==2)|(cl==3))&(matte(reg.c.name,v)<.04)).astype(np.float32),2.),.8,1.)
        for sg in((-1,1) if o.get('both') else (-1,)):
            for name,q in parts:
                if name not in o.get('parts',('Portrait',)): continue
                p=q['pos']*1000.; c=p[q['tris']].mean(1); M=np.array([-sg,1,1.]); k=(c[:,0]*sg>x0-so)&(c[:,0]*sg<x1+so)&(c[:,1]>y0-so)&(c[:,1]<y1+so)&(c[:,2]>z0-so)&(c[:,2]<z1+so)
                for y,x,V in texels(q,k,np.column_stack([p*M,N[id(q)]*M,q['normal']])):
                    r,g,l=V[:,:3],unit(V[:,3:6]),unit(V[:,6:9]); w=smooth(-r[:,0],x0-so,x0)*(1-smooth(-r[:,0],x1,x1+so))*smooth(r[:,1],y0-so,y0)*(1-smooth(r[:,1],y1,y1+so))*smooth(r[:,2],z0-so,z0)*(1-smooth(r[:,2],z1,z1+so))*smooth(g@DIR[v] if o.get('skin') else -g[:,0],f0,f1)*(1-smooth(behind(r),.8,2.))*(o['mask'](r) if 'mask' in o else 1.)*((1-smooth(g[:,2],*o['front'])) if 'front' in o else 1.)*(smooth(shown(r*[-sg,1,1]),1.8,3.4) if shown else 1.)*am
                    u=frame(reg,v,r)+[du,dv]
                    if o.get('skin'): w=w*good[u[:,1].astype(int).clip(0,1253),u[:,0].astype(int).clip(0,1253)]
                    i,j=(u[:,1]-.5).clip(0,1252.9),(u[:,0]-.5).clip(0,1252.9); a,b=i.astype(int),j.astype(int); fa,fb=(i-a)[:,None],(j-b)[:,None]; col=(pic[a,b]*(1-fb)+pic[a,b+1]*fb)*(1-fa)+(pic[a+1,b]*(1-fb)+pic[a+1,b+1]*fb)*fa
                    st=ras.LO+(ras.HI-ras.LO)*np.clip(l@ras.L,0,1); col=ras.srgb((ras.lin(col/255.)/st[:,None]).clip(0,1))*255*np.array(tone)*dim(r,o.get('shade',()))[:,None]; A[y,x,:3]=(A[y,x,:3]*(1-w[:,None])+col*w[:,None]).clip(0,255).round().astype('uint8'); n+=int((w>.5).sum())
        print(f'polish paint: {v}',o['box'],n,'texels')

def louver(model,reg,o):
    """the lock of front34 in front of the hair of head_left, cut lengthwise into strands that face the front like the slats of a blind: from the front and in 34 they cover each other and look as before (every point stays on its line of sight
    of the 34 camera), from the side one sees them on their edge and temple and cheek between them. o: cuts=columns where it is cut, counted from the front, yaw=direction they face, up=mm off the skin, ease=(mm in front of the hair of head_left)"""
    from skin import matte
    c=reg.c; f=c.front34; n0=len(np.arange(f['rows'][0],f['rows'][1]+.1,f.get('step',13.))); m_=f.get('cols',11)+1; i=next(i for i,(n,q) in enumerate(model.parts) if n=='Hair' and len(q['pos'])==n0*m_); q=model.parts[i][1]; g=lambda k: q[k].reshape(n0,m_,-1); P=g('pos')*1000.
    M=np.asarray(matte(c.name,'left')); row=reg.portrait(P[:,0])[:,1]; ry=curve(row,c.side_y).astype(int).clip(0,1253); zl=np.array([(np.nonzero(M[r]>.5)[0].max()*abs(float(c.scale[0]))+float(c.origin[2])) for r in ry]); w9=np.ones(7)/7; zl=np.convolve(np.pad(zl,3,mode='edge'),w9,'valid'); print('polish louver: hair of head_left ends at depth, lock at depth, by row',' '.join(f'{a:.0f}:{b:.0f}/{d:.0f}' for a,b,d in zip(row[::3],zl[::3],P[::3,0,2])))
    a=np.radians(-29); R=np.array([np.cos(a),0,-np.sin(a)]); F=np.array([np.sin(a),0,np.cos(a)]); ph=np.radians(o.get('yaw',-8.)); D=np.array([np.cos(ph),0,-np.sin(ph)]); cut=o.get('cuts',(0,2,5,7)); k=cut[-1]; e0,e1=o.get('ease',(0.,5.)); new=[]; r0,r1=o.get('rows',(520.,560.)); r2,r3=o.get('until',(840.,880.))
    for j,l in zip(cut[:-1],cut[1:]):
        A,B=P[:,j],P[:,l]; C=(A+B)/2; w=(smooth(C[:,2]-zl,e0,e1)*smooth(row,r0,r1)*(1-smooth(row,r2,r3)))[:,None]; ov=o.get('over',.4)*w; at=lambda z: np.stack([g(z)[:,j],g(z)[:,l]*(1-ov)+g(z)[:,l+1]*ov],1).reshape(2*n0,-1); X=[]
        B=B*(1-ov)+P[:,l+1]*ov      # a little over the next strand, so that no light comes through
        ks=[((e-C)@R)[:,None]/(D@R) for e in(A,B)]; dn=((A-C)@F)[:,None]-(D@F)*ks[0]      # turned round the edge that would dip into the skin: that edge stays where it was, the other one stands off
        for e,kk in zip((A,B),ks): X.append(e*(1-w)+(C+R*((e-C)@R)[:,None]+F*((D@F)*kk+dn+o.get('up',.6)))*w+(e-C)*[0,1,0]*w)
        new.append(('Hair',dict(pos=(np.stack(X,1).reshape(-1,3)/1000).astype(q['pos'].dtype),tris=grid(n0,2),**{z:at(z).astype(q[z].dtype) for z in('uv','normal','W')})))
    t0=q['tris'][0]; turned=t0[1]-t0[0]!=1; rest=('Hair',dict(tris=grid(n0,m_-k),**{z:g(z)[:,k:].reshape(n0*(m_-k),-1).astype(q[z].dtype) for z in('pos','uv','normal','W')}))
    if turned:
        for _,z in new+[rest]: z['tris']=z['tris'][:,::-1]
    model.parts[i:i+1]=new+[rest]; return P[:,0],row

def clean(model,reg,Z):
    """skin that still carries hair or shadow of the pictures (places under the hair): what is much darker than the skin around it takes the colour of the skin around it. dict(parts=, box=, soft=, dark=(from,to) log of the ratio)"""
    A=model.atlas.pixels; names=('Portrait','Neck'); B=np.array([(1,1,1),(4,1,1),(1,4,1),(1,1,4),(3,3,1),(1,3,3),(3,1,3)],float); B/=B.sum(1)[:,None]; lum=lambda c: c@np.array([.2126,.7152,.0722])
    for o in Z:
        P,T,inv,S=weld(model.parts,names); (x0,x1),(y0,y1),(z0,z1)=o['box']; so=o.get('soft',5.); X=np.abs(P[:,0]) if o.get('both',1) else -P[:,0]; zone=smooth(X,x0-so,x0)*(1-smooth(X,x1,x1+so))*smooth(P[:,1],y0-so,y0)*(1-smooth(P[:,1],y1,y1+so))*smooth(P[:,2],z0-so,z0)*(1-smooth(P[:,2],z1,z1+so)); C=np.zeros((len(P),3)); W=np.zeros(len(P)); near=smooth(X,x0-3*so,x0-2*so)*smooth(P[:,1],y0-3*so,y0-2*so)*(1-smooth(P[:,1],y1+2*so,y1+3*so))*smooth(P[:,2],z0-3*so,z0-2*so)*(1-smooth(P[:,2],z1+2*so,z1+3*so))>0; i=0; ts=[]
        for q,s in S:
            t=q['tris']; g=inv[s][t]; u=np.einsum('kj,tjd->tkd',B,q['uv'][t]*4096.); c=ras.LUT[A[u[...,1].astype(int).clip(0,4095),u[...,0].astype(int).clip(0,4095),:3]]; L=lum(c); r_=c[...,0]/np.maximum(c[...,2],1e-4); ok=(L>o.get('least',.13))&(r_>1.7); k=near[g].all(1); ts.append(g[k])
            for a in range(3): W+=np.bincount(g[k][:,a],ok[k].sum(1),len(P)); C+=np.stack([np.bincount(g[k][:,a],(c[k]*ok[k][...,None]).sum(1)[:,d],len(P)) for d in range(3)],1)
        ts=np.concatenate(ts); cnt=np.bincount(ts.ravel(),minlength=len(P))*7.; has=smooth(W/np.maximum(cnt,1),.55,.95); V=C/np.maximum(W,1e-9)[:,None]*has[:,None]; E=np.unique(np.sort(np.concatenate([ts[:,[0,1]],ts[:,[1,2]],ts[:,[2,0]]]),1),axis=0); E=E[E[:,0]!=E[:,1]]; F,w=V.copy(),has.copy(); sp=lambda x: np.bincount(E[:,0],x[E[:,1]],len(P))+np.bincount(E[:,1],x[E[:,0]],len(P))
        for _ in range(200): n1=F+np.stack([sp(F[:,d]) for d in range(3)],1); n2=w+sp(w); g=n1/np.maximum(n2,1e-9)[:,None]; F=V+g*(1-has)[:,None]; w=np.maximum(has,(n2>1e-6)*1.); F*=(w>0)[:,None]
        for _ in range(4): g=(F+np.stack([sp(F[:,d]*w) for d in range(3)],1))/np.maximum(1+sp(w),1e-9)[:,None]; F=np.where((w>0)[:,None],g,F)
        n=0; d0,d1=o.get('dark',(.25,.6))
        for (q,s) in S:
            if o.get('parts') and not any(q is b_ and a_ in o['parts'] for a_,b_ in model.parts): continue
            j=inv[s]; k=(zone[j][q['tris']]>0).any(1)&(w[j][q['tris']]>0).all(1)
            for y,x,D in texels(q,k,np.column_stack([F[j],zone[j]])): c=ras.LUT[A[y,x,:3]]; f=D[:,:3]*o.get('gain',1.); h=(smooth(np.log(np.maximum(lum(f),1e-4)/np.maximum(lum(c),1e-4)),d0,d1)*D[:,3])[:,None]; A[y,x,:3]=(ras.srgb((c*(1-h)+f*h).clip(0,1))*255).round().astype('uint8'); n+=int((h>.5).sum())
        print('polish clean:',o['box'],n,'texels')

def jaw(model,reg,o):
    """the edge of the jaw from the corner to the chin and round to the other side: finer triangles in a band along it (near=mm), evened, then raised or lowered where the pictures ask for it: lift=((x or depth ...)) see goal"""
    import jawline
    c=reg.c; names=('Portrait','Neck'); zg,wg,yg,_,_=jawline.goal(c,c.jawline); k=zg.argsort(); zg,wg,yg=zg[k],wg[k],yg[k]
    # the edge as a line in space, both sides; far(P) = distance to it
    Lz=np.linspace(o.get('from',-4.),zg[-1],160); L=np.column_stack([np.interp(Lz,zg,wg),np.interp(Lz,zg,yg),Lz]); far=lambda P: np.sqrt(((np.column_stack([np.abs(P[:,0]),P[:,1:]])[:,None]-L[None])**2).sum(2)).min(1); near=o.get('near',5.)
    print('polish jaw: points of face and neck joined',snap(model.parts,names)); n=refine(model.parts,names,lambda q: far(q.mean(1))<near)
    def move(P,T):
        d=np.full(len(P),99.); j=(P[:,1]<700)&(P[:,1]>630)&(P[:,2]>-15); d[j]=far(P[j]); w=(1-smooth(d,*o.get('band',(6.,13.))))*smooth(P[:,2],*o.get('root',(-6.,2.))); Q=P.copy()
        E=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0); E=E[E[:,0]!=E[:,1]]; near_=(w[E]>0).any(1); E=E[near_]; deg=np.maximum(np.bincount(E.ravel(),minlength=len(P)),1)
        for _ in range(o.get('even',40)):
            for g in(.5,-.52): m=np.stack([(np.bincount(E[:,0],Q[E[:,1],a],len(P))+np.bincount(E[:,1],Q[E[:,0],a],len(P)))/deg for a in range(3)],1); Q=Q+(g*w)[:,None]*(m-Q)*(w>0)[:,None]
        for sg,x0,y0,z0,r,up in o.get('lift',()):      # single places: side, place, reach in mm, mm up
            h=np.exp(-((np.abs(P[:,0])-x0)**2+(P[:,1]-y0)**2*.6+(P[:,2]-z0)**2)/r**2)*(P[:,0]*sg>0); Q[:,1]+=h*up
        return Q
    d=put(model.parts,names,move,o.get('light',.5)); print(f'polish jaw: {n} triangles more, {int((d>.1).sum())} points evened, up to {d.max():.1f} mm')

def nostril(model,reg,o):
    """the opening of the nose on the steep side of the middle piece, which the front picture does not see: at=(depth, height), size=(half length, half height), tilt, face, colour; sharp above, soft below, both sides"""
    parts=model.parts; N=true_normals(parts,('Portrait','Neck')); A=model.atlas.pixels; (z0,y0),(a,b)=o['at'],o['size']; n=0
    for name,q in parts:
        if name!='Portrait': continue
        p=q['pos']*1000.; c=p[q['tris']].mean(1); k=(np.abs(c[:,0])<16)&(np.abs(c[:,1]-y0)<4*b+3)&(np.abs(c[:,2]-z0)<2*a)
        for y,x,V in texels(q,k,np.column_stack([p,N[id(q)]])):
            g=unit(V[:,3:6]); u=(V[:,2]-z0)/a; v=V[:,1]-y0-o.get('tilt',0.)*(V[:,2]-z0); arch=np.sqrt(np.maximum(1-u*u,0)); up=o.get('soft',(.7,1.6)); w=(1-smooth(v,b*arch-up[0],b*arch+up[0]))*smooth(v,-b*arch*.9-up[1],-b*arch*.9+up[1])*(1-smooth(np.abs(u),.8,1.15))*smooth(np.abs(g[:,0]),*o.get('face',(.45,.7)))*smooth(np.abs(V[:,0]),*o['beside'][:2])*(1-smooth(np.abs(V[:,0]),*o['beside'][2:]))*o.get('dark',.85); w=w[:,None]; A[y,x,:3]=(A[y,x,:3]*(1-w)+np.array(o.get('colour',(92.,44.,34.)))*w).round().astype('uint8'); n+=int((w>.4).sum())
    print('polish nostril:',n,'texels')

def edge_rows(mask_face,mask_skin):
    """per column the last row of the face above the neck, nan where there is none"""
    H=mask_face.shape[0]; e=np.where(mask_face.any(0),H-mask_face[::-1].argmax(0),np.nan).astype(float); below=np.array([mask_skin[int(r):int(r)+6,i].any() if np.isfinite(r) and r<H-1 else False for i,r in enumerate(e)]); e[~below]=np.nan; return e

def tone(model,reg,Z):
    """the light and shade of the pictures in the large on the finished shape: model and picture are laid over each other in every view, their ratio (blurred by `even` mm) goes to the points of the face that this view looks at,
    points nobody sees take it from their neighbours. Z=dict(on=function-like box list ((x0,x1),(y0,y1),(z0,z1),soft), views={view: weight}, rounds=, even=, limit=(darker, lighter))"""
    from skin import classes,matte,fblur
    c=reg.c; names=('Portrait','Neck'); parts=model.parts; A=model.atlas.pixels
    for o in Z:
        P,T,inv,S=weld(parts,names); N=smooth_normals(P,T); (x0,x1),(y0,y1),(z0,z1)=o['box']; so=o.get('soft',8.); side=o.get('side',0); X=np.abs(P[:,0]) if not side else P[:,0]*side
        zone=smooth(X,x0-so,x0)*(1-smooth(X,x1,x1+so))*smooth(P[:,1],y0-so,y0)*(1-smooth(P[:,1],y1,y1+so))*smooth(P[:,2],z0-so,z0)*(1-smooth(P[:,2],z1,z1+so)); 
        for e in o.get('free',()): zone=zone*smooth(np.sqrt((((np.column_stack([X,P[:,1:]])-np.array(e[:3]))/np.array(e[3:]))**2).sum(1)),1.,1.35)
        isneck=np.zeros(len(P),bool); [isneck.__setitem__(inv[s],True) for (nm_,q_),(q,s) in zip([a for a in parts if a[0] in names],S) if nm_=='Neck']
        act=np.nonzero(zone>.002)[0]; k=.5; bx=o.get('window',(420,560,1240,1180)); H,W=int((bx[3]-bx[1])*k),int((bx[2]-bx[0])*k); Yp,Xp=np.mgrid[0:H,0:W]; sig=o.get('even',1.4)*ras.A*k
        for r in range(o.get('rounds',2)):
            m=ras.of(parts,A); num=np.zeros((len(P),3)); den=np.zeros(len(P))
            for v,wv in o['views'].items():
                wv,back=wv if isinstance(wv,tuple) else (wv,1e3)
                pic,K,Q,_=ras.view(m,v,bx,k,o.get('fine',1)); nm=np.array(m.names,dtype=object); on=K>=0; face=np.zeros(K.shape,bool); neck=face.copy(); face[on]=nm[K[on]]=='Portrait'; neck[on]=nm[K[on]]=='Neck'
                # picture in the same frame: px of the model -> mm (any depth: the frames are parallel) -> px of the picture
                a=np.radians(ras.YAW[v]); R=np.array([np.cos(a),0,-np.sin(a)]); u=(bx[0]+(Xp+.5)/k-700)/ras.A; y=737-(bx[1]+(Yp+.5)/k-700)/ras.A; G=ras.C+u.reshape(-1,1)*R; G[:,1]=y.ravel(); f=frame(reg,v,G); I=np.asarray(reg.head[v].original)[...,:3].astype(np.float32); cl=classes(c.name,v); mt=matte(c.name,v); sk=((cl==2)|(cl==3))&(mt<.18)
                at=lambda B,dy=0.: B[(f[:,1]+dy).astype(int).clip(0,1253),f[:,0].astype(int).clip(0,1253)].reshape((H,W)+B.shape[2:])
                dy=np.zeros((H,W))
                if o.get('edge',1):      # the edge of the jaw of the picture on that of the model
                    dep=Q@DIR[v]; ju=np.zeros((H,W),bool); ju[1:]=(np.nan_to_num(np.abs(np.diff(dep,axis=0)))>2.)&(face|neck)[1:]&(face|neck)[:-1]; low=np.full(W,np.nan)
                    for i in range(W):
                        g=np.nonzero(face[:,i])[0]
                        if not len(g): continue
                        e=g.max()+1; j=np.nonzero(ju[max(e-30,0):e+2,i])[0]; low[i]=max(e-30,0)+j.max() if len(j) else e
                    pf=at((cl==3).astype(np.uint8))>0; ps=at(sk.astype(np.uint8))>0; pe=edge_rows(pf,ps); d=pe-low; d[np.abs(d)>14]=np.nan; ok=np.isfinite(d)
                    if ok.sum()>10: q=np.arange(W); d=np.interp(q,q[ok],d[ok]); d=gauss(d,4.); dy=d[None]*np.exp(-((Yp-low[None])/34.)**2); dy=np.nan_to_num(dy)
                s_=1.153 if v=='34' else 1.157; dyp=(dy/k/s_).ravel(); Lp=ras.lin(at(I,dyp)/255.); Lm=ras.lin(pic.astype(np.float32)/255.); ok=((at(sk.astype(np.uint8),dyp)>0)&(face|neck)).astype(np.float32); ok=(fblur(ok,1.2)>.93).astype(np.float32); B=lambda V: fblur(V,sig); w_=B(ok); ra=np.log(np.maximum(B(Lp*ok[...,None]),1e-4)/np.maximum(B(Lm*ok[...,None]),1e-4))
                p=P[act]; U=((700+(p-ras.C)@R*ras.A-bx[0])*k).astype(int); V=((700-(p[:,1]-737)*ras.A-bx[1])*k).astype(int); g=(U>=0)&(U<W)&(V>=0)&(V<H); U,V=U.clip(0,W-1),V.clip(0,H-1); w=g*(smooth(N[act]@DIR[v],.05,.4)*np.maximum(N[act]@DIR[v],0)**o.get('sharp',4.))*(1-smooth(np.nan_to_num(Q@DIR[v],nan=-1e4)[V,U]-p@DIR[v],2.,4.5))*smooth(w_[V,U],.2,.6)*wv*(1-smooth(p[:,2],back-10,back+5)); num[act]+=ra[V,U]*w[:,None]; den[act]+=w
                if o.get('ask') is not None: i=np.sqrt(((p-np.array(o['ask']))**2).sum(1)).argmin(); print('   ask',v,p[i].round(1),'px',U[i]/k+bx[0],V[i]/k+bx[1],'ratio',ra[V[i],U[i]].round(2),'facing',(N[act][i]@DIR[v]).round(2),'weight',w[i].round(3),'model',pic[V[i],U[i]],'dy',dy[V[i],U[i]].round(1),'ok',w_[V[i],U[i]].round(2))
            has=smooth(den,.004,.05); val=np.where(den[:,None]>1e-4,num/np.maximum(den,1e-4)[:,None],0); E=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0); E=E[E[:,0]!=E[:,1]]; near=np.zeros(len(P),bool); near[act]=True; E=E[near[E].all(1)]; F=val*has[:,None]; W_=has.copy()
            for i in range(60):      # spread to the points nobody sees
                sp=lambda x: np.bincount(E[:,0],x[E[:,1]]*.25,len(P))+np.bincount(E[:,1],x[E[:,0]]*.25,len(P)); n1=F+np.stack([sp(F[:,a_]) for a_ in range(3)],1); n2=W_+sp(W_); q=n1/np.maximum(n2,1e-6)[:,None]; F=val*has[:,None]+q*(1-has)[:,None]; W_=np.maximum(has,(n2>1e-3)*1.)
                F*=W_[:,None]
            lo,hi=o.get('limit',(-1.1,.5)); hi=np.where(isneck,o.get('neck',hi),hi)[:,None]; gain=F.clip(lo,hi)*zone[:,None]*o.get('amount',.9); print(f"polish tone {o['box']} round {r}: ratio at the points seen, mean {np.abs(val[act][den[act]>.05]).mean():.3f}")
            for q,s in S:
                g=gain[inv[s]]; k_=(np.abs(g[q['tris']]).max((1,2))>.004)
                for y,x,D in texels(q,k_,g): A[y,x,:3]=(ras.srgb((ras.LUT[A[y,x,:3]]*np.exp(D)).clip(0,1))*255).round().astype('uint8')

def gauss(v,s):
    from costume import gauss as g
    return g(v,s)

def run(model,reg):
    o=reg.c.polish
    if o.get('nose'): nose(model,reg,o['nose'])
    if o.get('jaw'): jaw(model,reg,o['jaw'])
    if o.get('paint'): paint(model,reg,o['paint'])
    if 'louver' in o:
        L,_=louver(model,reg,o['louver']); y_,z_=L[::-1,1],L[::-1,2]; k=o['louver'].get('paint',{}); paint(model,reg,(dict(view='left',box=((40,90),(690,755),(-10,72)),face=(.45,.7),soft=4.,hidden='front',mask=lambda r: smooth(np.interp(r[:,1],y_,z_)-r[:,2],*k.get('back',(5.,9.))),**{a:b for a,b in k.items() if a!='back'}),))
    if o.get('skin'): paint(model,reg,o['skin'])
    if o.get('clean'): clean(model,reg,o['clean'])
    if o.get('tone'): tone(model,reg,o['tone'])
    if o.get('nostril'): nostril(model,reg,o['nostril'])
