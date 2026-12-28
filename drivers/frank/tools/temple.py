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
tone  = share of the brightness taken over at the outline
cheek = (from, to): the same rule for cheek and jaw down to the chin, cosines as in seam. The edge of the jaw is seen by the front camera but was painted from the side picture (light, stretched strip), and marks of his right cheek
        (side and 34 picture are mirrored) came out on the left one too
mid   = between these cosines the hair passes from head_34 to the side picture: head_34 sees the strip between front and side best (only inside of the hair). None = without head_34
crown = dict(rows=(72,165), step=.75, cap=(.30,.42)): short hair up to the top. Every picture paints until it looks too flat along the surface (cap), what is left on top gets the stubble of these rows of head_front, hair by hair in the
        same direction (from the whorl to the forehead); step = rows of the picture per px of depth"""
from surface import *

def opts(c):
    s=getattr(c,'shell',None); g=(s or {}).get('grown') or {}; o=g.get('temples')
    if o is None: return None
    y=c.landmarks['tragus'][1]; o=dict(o) if isinstance(o,dict) else {}
    if isinstance(o.get('crown'),dict): o['crown']=dict(o['crown'],on=1)      # an empty dict counts as switched on
    return dict(dict(seam=(.30,.42),early=1.,slope=.5,rows=(y-30,y+40),tone=1.,x=118.,even=7,crown=None,cheek=None,mid=(.04,.16)),**o)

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
    k=np.ones(5)/5; X,Z=(np.convolve(np.pad(q,2,mode='edge'),k,'valid') for q in(X,Z)); y0,y1=L['browPeak'][1]-55,L['browPeak'][1]-5; e0,e1=R.max()-6,R.max()+34
    near=lambda d: (np.abs(d[:,0])>150)&(d[:,1]>y0-20)&(d[:,1]<e1+20)&(d[:,2]>L['tragus'][2]-10)&(d[:,2]<np.interp(d[:,1],R,Z)+45)
    o_,g_,w_=reg.mane; uv=np.column_stack([uv,w_])      # the share of hair of every point is divided with it
    for _ in range(2): d,t,uv=finer(d,t,uv,near(d),1,d,11.)
    reg.mane=(o_,g_,uv[:,2].copy()); uv=uv[:,:2]
    xh,zh=np.interp(d[:,1],R,X),np.interp(d[:,1],R,Z); a=np.abs(d[:,0]); to=xh+o['slope']*np.maximum(zh-d[:,2],0)+1.; b=smooth(d[:,1],y0,y1)*(1-smooth(d[:,1],e0,e1))*smooth(d[:,2],L['tragus'][2]+8,L['tragus'][2]+62)*(1-smooth(d[:,2],zh+4,zh+40))*(a>150); mv=np.maximum(to-a,0)*b
    d=d.copy(); d[:,0]=np.sign(d[:,0])*(a+mv); print('temple: hairline by row of head_front',[(int(r),int(x),int(z)) for r,x,z in zip(R[::4],X[::4],Z[::4])],'head wider behind the sideburns by up to',mv.max().round(1),'px'); return d,t,uv

def ears(c,x,y):
    """0..1: head_front shows an ear there"""
    from skin import matte,grow,soft,read
    L=c.landmarks; m=matte(c.name,'front'); Y,X=np.mgrid[0:m.shape[0],0:m.shape[1]]; e=(m<.5)&(np.abs(X-c.skull_axis)>L['tragus'][0]-6)&(Y>L['earTop'][1]-40)&(Y<L['lobe'][1]+30); return read(soft(grow(e.astype(np.float32),15),2),x+c.skull_axis,y)

def choose(c,o,pw,M,x,y,lx,nz,up,beside,nx,ny,v34):
    """changes the weights of the pictures; returns where the front picture comes first and the evened direction to the front camera"""
    from skin import fblur,read,soft,matte,grow
    G=np.zeros(M.shape,np.float32); G[M]=nz; n=(fblur(G,o['even'])/np.maximum(fblur(M.astype(np.float32),o['even']),1e-3))[M]; side_=smooth(lx,o['x'],o['x']+40)*beside; zone=side_*(1-smooth(y,*o['rows']))*(1-up)*(smooth(y,*o['top']) if o.get('top') else 1)*(1-ears(c,x,y) if o.get('ears') else 1); f=smooth(n,*o['seam']); first=zone*f; back=zone*(1-f); hair=zone
    if o.get('ears'):
        F_=matte(c.name,'front'); hr=read(soft(grow(F_,9),4),x+c.skull_axis,y)*(1-smooth(x,20,60)*smooth(read(F_,x+c.skull_axis,y),.15,.5)); zone=zone*hr; first=first*hr; back=back*hr; hair=zone
    if o['cheek']: ch=side_*smooth(y,*o['rows'])*(1-smooth(-ny,.25,.6)); g=smooth(n,*o['cheek'])*ch; first=np.maximum(first,g); zone=np.maximum(zone,ch*.6)
    pw['front']=(pw['front']*(1-.999*back))*(1-first)+4*first
    for v in('34','left','back'): pw[v]=pw[v]*(1-.999*first)
    if o['crown']:
        k=o['crown']; q=k.get('cap',(.30,.42)); top=smooth(ny,.5,.64)*(y<c.landmarks['foreheadMid'][1]); f=smooth(n,*q); s=smooth(np.abs(nx),*q); b=smooth(-n,*q); s_=s*(1-f)*(1-b*.5); first=np.maximum(first,top*f)
        pw['front']=pw['front']*(1-top)+4*top*f; pw['left']=pw['left']*(1-top)+3*top*s_; pw['back']=pw['back']*(1-top)+3*top*b*(1-f); pw['34']=pw['34']*(1-top)
        if 'rear' in pw: pw['rear']=pw['rear']*(1-top)
        o['cap']=top*(1-np.maximum(np.maximum(f,s),b)); hair=np.maximum(hair,top*np.maximum(f,s))
    if o['mid']:
        m=hair*(1-first)*smooth(n,*o['mid'])*smooth(read(soft(matte(c.name,'34'),2),v34[0],v34[1]),.75,.95)*smooth(v34[2],.38,.52)*(1-smooth(v34[1],c.landmarks['outerEye'][1]-85,c.landmarks['outerEye'][1]-62)); pw['34']=pw['34']*(1-m)+4*m
        for v in('left','back','front'): pw[v]=pw[v]*(1-.985*m)
        if o['crown']: o['cap']=o['cap']*(1-m)
    return first,(zone,n)

def stubble(c,o,P,M,x,z):
    """two layers of the hair of head_front for the cap: [(colour, weight)], shifted against each other, the weight is highest in the middle of each piece"""
    from skin import fblur,read
    k=o['crown']; r0,r1=k.get('rows',(72,165)); step=k.get('step',.75); w=r1-r0; ax=c.skull_axis; low=fblur(P,24); part=low[r0:r1,int(ax-110):int(ax+110)]; T=np.median(part.reshape(-1,3),0)*k.get('dark',.8); hi=P-low; out=[]
    for i in(0,1):
        s=(z*step+i*w/2.)/w; j=np.floor(s); t=s-j; flip=np.where((j+i)%2>0,-1.,1.); u=ax+flip*(((x+27*i+150)%300)-150)*.95; v=r0+4+t*(w-8); col=np.zeros((*M.shape,3),np.float32); g=np.zeros(M.shape,np.float32); col[M]=T+read(hi,u,v); g[M]=6*o['cap']*np.maximum(1-np.abs(2*t-1),.01)**3; out.append((col,g))
    return out

def tone(o,F,vF,L,vL,M,at):
    """the side picture in the brightness of the front picture where the head turns away from the front camera"""
    from skin import fblur
    zone,n=at; G=np.zeros(M.shape,np.float32); G[M]=zone*smooth(n,.06,.16)*(1-smooth(n,.55,.75)); m=(G*(vF>0)*(vL>0))[...,None]; g=0; s=0
    for r,k in((14,1.),(45,.02)): g=g+k*fblur(F*m,r); s=s+k*fblur(L*m,r)
    q=np.where(s>1e-3,g/np.maximum(s,1e-3),1.).clip(.66,1.3); S=np.zeros(M.shape,np.float32); S[M]=zone*smooth(n,-.1,.14)*o['tone']; print('temple: side picture brought to',np.round(np.median(q[S>.5],0),2) if (S>.5).any() else 1,'of its brightness at the outline'); return L*(1+(q-1)*S[...,None])
