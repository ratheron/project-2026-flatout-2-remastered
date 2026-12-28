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
lift  = (px, steepness): long hair combed back rises by so much right behind the hairline, so that it stands in front of the outline of the far temple in 34
top   = rows between which shape() begins (default: at the brows; long hair combed back has its volume from the corner of the forehead on)
rows  = rows of head_front between which it ends downwards (default: a little above and below the ear hole)
tone  = share of the brightness taken over at the outline"""
from surface import *

def opts(c):
    s=getattr(c,'shell',None); g=(s or {}).get('grown') or {}; o=g.get('temples')
    if o is None: return None
    y=c.landmarks['tragus'][1]; return dict(dict(seam=(.30,.42),early=1.,slope=.5,rows=(y-30,y+40),tone=1.,x=118.,even=7),**(o if isinstance(o,dict) else {}))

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

def shape(reg,d,t,uv):
    """behind the sideburns the head gets wider at once (the front camera has to see the hair), not only in front of the ear"""
    from skin import finer
    c=reg.c; o=opts(c); R,X,Z=lines(c); L=c.landmarks
    if not o['slope'] or len(R)<4: return d,t,uv
    k=np.ones(5)/5; X,Z=(np.convolve(np.pad(q,2,mode='edge'),k,'valid') for q in(X,Z)); y0,y1=o.get('top',(L['browPeak'][1]-55,L['browPeak'][1]-5)); e0,e1=R.max()-6,R.max()+34
    near=lambda d: (np.abs(d[:,0])>150)&(d[:,1]>y0-20)&(d[:,1]<e1+20)&(d[:,2]>L['tragus'][2]-10)&(d[:,2]<np.interp(d[:,1],R,Z)+45)
    o_,g_,w_=reg.mane; uv=np.column_stack([uv,w_])      # the share of hair of every point is divided with it
    for _ in range(2): d,t,uv=finer(d,t,uv,near(d),1,d,11.)
    reg.mane=(o_,g_,uv[:,2].copy()); uv=uv[:,:2]
    xh,zh=np.interp(d[:,1],R,X),np.interp(d[:,1],R,Z); a=np.abs(d[:,0]); dz_=np.maximum(zh-d[:,2],0); lf,ls=o.get('lift',(0.,1.)); to=xh+o['slope']*dz_+(lf*(1-np.exp(-ls*dz_/lf)) if lf else 0)+1.; b=smooth(d[:,1],y0,y1)*(1-smooth(d[:,1],e0,e1))*smooth(d[:,2],L['tragus'][2]+8,L['tragus'][2]+62)*(1-smooth(d[:,2],zh+4,zh+40))*(a>150); mv=np.maximum(to-a,0)*b
    d=d.copy(); d[:,0]=np.sign(d[:,0])*(a+mv); print('temple: hairline by row of head_front',[(int(r),int(x),int(z)) for r,x,z in zip(R[::4],X[::4],Z[::4])],'head wider behind the sideburns by up to',mv.max().round(1),'px'); return d,t,uv

def choose(c,o,pw,M,x,y,lx,nz,up,beside):
    """changes the weights of the pictures; returns where the front picture comes first and the evened direction to the front camera"""
    from skin import fblur
    G=np.zeros(M.shape,np.float32); G[M]=nz; n=(fblur(G,o['even'])/np.maximum(fblur(M.astype(np.float32),o['even']),1e-3))[M]; zone=smooth(lx,o['x'],o['x']+40)*(1-smooth(y,*o['rows']))*(1-up)*beside; f=smooth(n,*o['seam']); first=zone*f; back=zone*(1-f)
    pw['front']=(pw['front']*(1-.999*back))*(1-first)+4*first
    for v in('34','left','back'): pw[v]=pw[v]*(1-.999*first)
    return first,(zone,n)

def tone(o,F,vF,L,vL,M,at):
    """the side picture in the brightness of the front picture where the head turns away from the front camera"""
    from skin import fblur
    zone,n=at; G=np.zeros(M.shape,np.float32); G[M]=zone*smooth(n,.06,.16)*(1-smooth(n,.55,.75)); m=(G*(vF>0)*(vL>0))[...,None]; g=0; s=0
    for r,k in((14,1.),(45,.02)): g=g+k*fblur(F*m,r); s=s+k*fblur(L*m,r)
    q=np.where(s>1e-3,g/np.maximum(s,1e-3),1.).clip(.5,1.35); S=np.zeros(M.shape,np.float32); S[M]=zone*smooth(n,-.22,.1)*o['tone']; print('temple: side picture brought to',np.round(np.median(q[S>.5],0),2) if (S>.5).any() else 1,'of its brightness at the outline'); return L*(1+(q-1)*S[...,None])
