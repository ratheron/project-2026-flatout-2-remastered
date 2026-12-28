"""Temples and hairline from the front as in head_front.png (hair in one piece with the head: shell=dict(...,grown=dict(...,temples=dict(...)))).

Before, the side picture painted everything from the temple backwards. It looks straight at the hair there and shows the skin between the hairs, the front picture looks along the hair and shows it dense and dark up to the outline.
So from the front the hair was light and thin, with a straight edge of skin from the forehead to the ear. Now:
1. shape(): the surface runs through the hairline of BOTH pictures (row by row: how far from the middle in head_front, how deep in head_left) and turns outwards right behind it, so that the front camera sees the hair there.
2. choose(): whatever the front camera sees under more than about 20 degrees is painted from head_front, hair and skin alike; the other pictures begin behind a narrow seam.
3. tone(): the strip that is left up to the outline keeps the hairs of the side picture, in the brightness of head_front.

temples=dict(seam=(.30,.42), early=1., slope=.5, rows=(..,..), tone=1.)
seam  = cosine between surface and front camera where the side picture ends / the front picture is alone
early = 1: the volume of the hair begins right at the hairline (mane.py), 0 = as before
slope = how fast the head gets wider behind the sideburns (px sideways per px of depth), 0 = leave the shape alone
rows  = rows of head_front between which it ends downwards (default: a little above and below the ear hole)
tone  = share of the brightness taken over at the outline"""
from surface import *

def opts(c):
    s=getattr(c,'shell',None); g=(s or {}).get('grown') or {}; o=g.get('temples')
    if o is None: return None
    y=c.landmarks['tragus'][1]; return dict(dict(seam=(.30,.42),early=1.,slope=.5,rows=(y-30,y+40),tone=1.,x=118.,even=7,wisps=(9e8,9e9),calm=0.),**(o if isinstance(o,dict) else {}))

def lines(c):
    """hairline beside the face: rows of head_front, px from the middle (mean of both sides), depth in head_left"""
    from skin import matte,soft
    from portrait import front_x
    F=soft(matte(c.name,'front'),3); S=soft(matte(c.name,'left'),3); L=c.landmarks; R=np.arange(L['forehead'][1],L['tragus'][1]+30,6.); X=np.full(len(R),np.nan); Z=X.copy()
    for i,y in enumerate(R):
        s=int(round(float(curve(np.array([y]),c.side_y)[0]))); z=np.nonzero(S[s]>.5)[0]
        if not len(z): continue
        z=float(z.max()); ax=float(np.ravel(front_x(c,np.zeros(1),np.array([y]),np.array([z])))[0]); a=int(round(ax)); r=np.nonzero(F[int(y),a:a+340]>.5)[0]; l=np.nonzero(F[int(y),max(a-340,0):a][::-1]>.5)[0]
        if len(r) and len(l) and min(l[0],r[0])>.45*L['temple'][0]: X[i]=(r[0]+l[0])/2.; Z[i]=z
    ok=np.isfinite(X)&(Z>L['tragus'][2]+25); return R[ok],X[ok],Z[ok]

def burn(c):
    """how wide the hair beside the face is in head_front, by row (px outwards from the hairline, mean of both sides); behind that the picture shows the skin in front of the ear"""
    if not hasattr(c,'burn_'):
        from skin import matte,soft
        F=soft(matte(c.name,'front'),2.)>.45; R,X,Z=lines(c); W=np.full(len(R),340.)
        for i,(y,x) in enumerate(zip(R,X)):
            q=[]
            for s in(-1,1):
                r=F[int(y),(c.skull_axis+s*np.arange(int(x)-25,int(x)+300)).astype(int).clip(0,1253)]; k=np.nonzero(r)[0]
                if len(k): e=np.nonzero(~r[k[0]:])[0]; q.append((k[0]+e[0] if len(e) else 325)-25)
            W[i]=np.mean(q) if q else 340.
        c.burn_=(R,X,W); print('temple: width of the hair beside the face by row',[(int(a),int(b)) for a,b in zip(R[::4],W[::4])])
    return c.burn_

def shape(reg,d,t,uv):
    """behind the sideburns the head gets wider at once (the front camera has to see the hair), not only in front of the ear"""
    from skin import finer
    c=reg.c; o=opts(c); R,X,Z=lines(c); L=c.landmarks
    if not o['slope'] or len(R)<4: return d,t,uv
    k=np.ones(5)/5; X,Z=(np.convolve(np.pad(q,2,mode='edge'),k,'valid') for q in(X,Z)); y0,y1=L['browPeak'][1]-55,L['browPeak'][1]-5; e0,e1=R.max()-6,R.max()+34
    near=lambda d: (np.abs(d[:,0])>150)&(d[:,1]>y0-20)&(d[:,1]<e1+20)&(d[:,2]>L['tragus'][2]-10)&(d[:,2]<np.interp(d[:,1],R,Z)+45)
    o_,g_,w_=reg.mane; pl=getattr(reg,'plain',None); pl=pl if pl is not None and len(pl[0])==len(d) else None; uv=np.column_stack([uv,w_,*((pl[0],pl[1],pl[2]) if pl else ())])      # the share of hair of every point is divided with it
    for _ in range(2): d,t,uv=finer(d,t,uv,near(d),1,d,11.)
    reg.mane=(o_,g_,uv[:,2].copy()); reg.plain=(unit(uv[:,3:6]),uv[:,6].copy(),uv[:,7:10].copy()) if pl else pl; uv=uv[:,:2]      # the evened normals of the crown are divided with it, otherwise they no longer fit and are left out
    xh,zh=np.interp(d[:,1],R,X),np.interp(d[:,1],R,Z); a=np.abs(d[:,0]); to=xh+np.minimum(o['slope']*np.maximum(zh-d[:,2],0),.9*np.interp(d[:,1],*(lambda b:(b[0],b[2]))(burn(c))))+1.; b=smooth(d[:,1],y0,y1)*(1-smooth(d[:,1],e0,e1))*smooth(d[:,2],L['tragus'][2]+8,L['tragus'][2]+62)*(1-smooth(d[:,2],zh+4,zh+40))*(a>150); mv=np.maximum(to-a,0)*b
    d=d.copy(); d[:,0]=np.sign(d[:,0])*(a+mv); print('temple: hairline by row of head_front',[(int(r),int(x),int(z)) for r,x,z in zip(R[::4],X[::4],Z[::4])],'head wider behind the sideburns by up to',mv.max().round(1),'px'); return d,t,uv

def choose(c,o,pw,M,x,y,lx,nz,up,beside,bare=None,z=None):
    """changes the weights of the pictures; returns where the front picture comes first and the evened direction to the front camera"""
    from skin import fblur
    G=np.zeros(M.shape,np.float32); G[M]=nz; n=(fblur(G,o['even'])/np.maximum(fblur(M.astype(np.float32),o['even']),1e-3))[M]; zone=smooth(lx,o['x'],o['x']+40)*(1-smooth(y,*o['rows']))*(1-up)*beside; f=smooth(n,*o['seam']); g_=o.get('late');
    if g_: s_=smooth(y,g_[2],g_[2]+25)*(1-smooth(y,g_[3]-25,g_[3])); f=f*(1-s_)+smooth(n,*g_[:2])*s_      # late=(two cosines, first and last row): between these rows the side picture goes on further to the front
    R,X_,Z_=lines(c); w_=smooth(y,*o['wisps']); near=1-smooth(np.interp(y,R,Z_)-z,14-18*w_,32-26*w_) if z is not None else 0.; f=f if bare is None else np.maximum(f,smooth(n,.18,.30)*np.maximum(smooth(bare,.04,.22),near));      # where the side picture shows skin and the front picture hair, the front one goes on further
    R,X_,W_=burn(c); e_=np.interp(y,R,X_+W_); f=f*(1-smooth(np.abs(x),e_-13,e_-4)*smooth(y,R[0],R[0]+30)); first=zone*f; back=zone*(1-f)
    pw['front']=(pw['front']*(1-.999*back))*(1-first)+4*first
    for v in('34','left','back'): pw[v]=pw[v]*(1-.999*first)
    return first,(zone,n)

def tone(o,F,vF,L,vL,M,at,hair=1.,ends=(-.22,.1),skin=False):
    """the side picture in the brightness of the front picture where the head turns away from the front camera"""
    from skin import fblur
    zone,n=at; G=np.zeros(M.shape,np.float32); G[M]=hair*zone*smooth(n,.06,.16)*(1-smooth(n,.55,.75)); G=G*smooth(F.mean(-1),62,88)*smooth(L.mean(-1),75,105)*smooth(fblur(F.mean(-1),4)/np.maximum(fblur(L.mean(-1),4),1),.66,.80) if skin else G; m=(G*(vF>0)*(vL>0))[...,None]; g=0; s=0      # skin: without the brow, otherwise its shadow gets into the other picture; and only skin against skin: where head_front has hair on this side of the head, it would leave a dark smudge
    for r,k in((14,1.),(45,.02)): g=g+k*fblur(F*m,r); s=s+k*fblur(L*m,r)
    if skin:      # the shaded edge of the hair counts as skin above and pulls the tone down: twice again with what is not clearly darker than the first result
        R=fblur(F.mean(-1),4)/np.maximum(fblur(L.mean(-1),4),1)
        for _ in range(2):
            w=m*smooth(R/np.maximum(g.mean(-1)/np.maximum(s.mean(-1),1e-3),1e-3),.92,1.)[...,None]; g=0; s=0
            for r,k in((14,1.),(45,.02)): g=g+k*fblur(F*w,r); s=s+k*fblur(L*w,r)
    q=np.where(s>1e-4 if skin else s>1e-3,g/np.maximum(s,1e-4 if skin else 1e-3),1.).clip(.78 if skin else .5,1.35); S=np.zeros(M.shape,np.float32); S[M]=hair*zone*smooth(n,*ends)*o['tone']; print('temple: side picture brought to',np.round(np.median(q[S>.5],0),2) if (S>.5).any() else 1,'of its brightness at the outline'); return L*(1+(q-1)*S[...,None])

def calm(o,F,L,M,at,hair):
    """single light, grey hairs that cross the dark ones at the edge of head_front: where the surface turns away from the front camera they are squeezed to a zigzag line seen from the side. There they get the brightness and colour of the side picture"""
    from skin import fblur
    zone,n=at; m=np.zeros(M.shape,np.float32); m[M]=hair*(n>.05); m=m[...,None]; low=lambda P,r: fblur(P*m,r)/np.maximum(fblur(m,r),1e-3); f,l=low(F,2.),low(L,9.); grey=1-smooth(np.ptp(f,axis=-1)/np.maximum(f.max(-1),12),.30,.50); S=np.zeros(M.shape,np.float32); S[M]=hair*zone*(1-smooth(n,.74,.94)); S*=o['calm']*grey*smooth(f.mean(-1)/np.maximum(l.mean(-1),8),1.02,1.35)
    print(f'temple: grey hairs of head_front calmed on {(S>.3).sum()} texels'); return F+(l*(F.mean(-1,keepdims=True)/np.maximum(f.mean(-1,keepdims=True),8)).clip(.6,1.3)-F)*S[...,None]

def middle(model,reg,out=170.):
    """temples=dict(middle=1): the texture is cut along the middle of the back of the head and both halves are levelled for themselves, from behind that is a straight line in the hair, light on the left, dark on the right.
    Brings both to the same tone at the cut, height by height, fading out to the sides (out = px). Only brightness, the hairs stay as they are"""
    from project import fragments; from skin import fblur
    d,tr=model.face; c=reg.c; px=model.atlas.pixels; sel=tr[np.abs(d[tr,0]).min(1)<out]
    y0,z0=float(c.landmarks['earTop'][1]),float(np.median(d[np.abs(d[:,0])<30,2])); got=[]
    for x_,y_,tri,a,b in fragments(model.face_uv,sel):
        f=lambda w: w[tri[:,0]]*(1-a-b)+w[tri[:,1]]*a+w[tri[:,2]]*b; x,y,z=f(d[:,0]),f(d[:,1]),f(d[:,2]); s=np.sign(d[tri].mean(1)[:,0]); t=np.degrees(np.arctan2(y0-y,z0-z)); k=(z<z0+60)&(np.abs(x)<out)&(t>-75)&(t<100); got.append(np.column_stack([x_,y_,x,t,s])[k])
    g=np.concatenate(got); X,Y=g[:,0].astype(int),g[:,1].astype(int); C=px[Y,X,:3].astype(np.float32); B=np.arange(-75,101,2.); m={}
    for s in(-1,1): k=(g[:,4]==s)&(np.abs(g[:,2])<22); i=np.rint((g[k,3]+75)/2).astype(int); n=np.bincount(i,minlength=len(B)); v=np.stack([np.bincount(i,C[k,j],len(B)) for j in range(3)],1); ker=np.exp(-np.arange(-9,10)**2/18.); m[s]=np.stack([np.convolve(v[:,j],ker,'same')/np.maximum(np.convolve(n,ker,'same'),1) for j in range(3)],1)
    r=np.where((m[1]>5)&(m[-1]>5),m[1]/np.maximum(m[-1],1),1.).clip(.6,1.6); w=(1-smooth(np.abs(g[:,2]),6,out))*smooth(g[:,3],-75,-62)*(1-smooth(g[:,3],80,100)); q=np.stack([np.interp(g[:,3],B,np.log(r[:,j])) for j in range(3)],1)*.5*(-g[:,4]*w)[:,None]
    H,W=px.shape[:2]; G=np.zeros((H,W,3),np.float32); M=np.zeros((H,W),np.float32); G[Y,X]=q; M[Y,X]=1; F=fblur(M,3); E=fblur(G,3)/np.maximum(F,1e-3)[...,None]; near=(M==0)&(F>.12); G[near]=E[near]; k=(M>0)|near; px[k,:3]=(px[k,:3]*np.exp(G[k])).clip(0,255).astype('uint8')      # the texels beside the cut too
    print('back of the head: tone of the two halves at the cut, right/left by angle from the nape to the crown',np.round(r.mean(1)[::8],2))
