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
burn  = (from, to): cosines as in seam for the sideburn (from the brow down): the side picture sees it straight on, the front picture would be stretched three times there
mid   = between these cosines the hair passes from head_34 to the side picture: head_34 sees the strip between front and side best (only inside of the hair). None = without head_34
cheek_far = the same for his left cheek, which no side picture shows (they are mirrored there): lower, so that head_front paints as much of it as it can
crown = dict(rows=(72,165), step=.75, cap=(.30,.42)): short hair up to the top. Every picture paints until it looks too flat along the surface (cap), what is left on top gets the stubble of these rows of head_front, hair by hair in the
        same direction (from the whorl to the forehead); step = rows of the picture per px of depth"""
from surface import *

def opts(c):
    """spots = [(column,row,radius)] in head_front: a mark that only the front picture has (the side picture shows the other cheek); there the front picture comes first although it looks along the skin
    cheek_even, tone_even = how far (texels) the direction to the camera and the brightness correction are evened out; without it both jump at the crease behind the jaw"""
    s=getattr(c,'shell',None); g=(s or {}).get('grown') or {}; o=g.get('temples')
    if o is None: return None
    y=c.landmarks['tragus'][1]; o=dict(o) if isinstance(o,dict) else {}
    if isinstance(o.get('crown'),dict): o['crown']=dict(o['crown'],on=1)      # an empty dict counts as switched on
    return dict(dict(seam=(.30,.42),early=1.,slope=.5,rows=(y-30,y+40),tone=1.,x=118.,even=7,crown=None,cheek=None,cheek_tone=.5,cheek_far=None,spots=(),cheek_even=24,tone_even=36,mid=(.04,.16),burn=None,lift=0.),**o)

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
    k=np.ones(5)/5; X,Z=(np.convolve(np.pad(q,2,mode='edge'),k,'valid') for q in(X,Z)); y0,y1=L['browPeak'][1]-55,L['browPeak'][1]-5; e0,e1=R.max()-14,R.max()+22; yb=L['browPeak'][1]
    near=lambda d: (np.abs(d[:,0])>150)&(d[:,1]>y0-20)&(d[:,1]<e1+20)&(d[:,2]>L['tragus'][2]-10)&(d[:,2]<np.interp(d[:,1],R,Z)+45)
    o_,g_,w_=reg.mane; uv=np.column_stack([uv,w_])      # the share of hair of every point is divided with it
    for _ in range(2): d,t,uv=finer(d,t,uv,near(d),1,d,11.)
    reg.mane=(o_,g_,uv[:,2].copy()); uv=uv[:,:2]
    xh,zh=np.interp(d[:,1],R,X),np.interp(d[:,1],R,Z); a=np.abs(d[:,0]); to=xh+o['slope']*np.minimum(np.maximum(zh-d[:,2],0),95-70*smooth(d[:,1],yb+28,yb+72))+1.;      # beside the ear only a little: a ridge there hides the front edge of the ear from the 34 camera
    b=smooth(d[:,1],y0,y1)*(1-smooth(d[:,1],e0,e1))*smooth(d[:,2],L['tragus'][2]+8,L['tragus'][2]+62)*(1-smooth(d[:,2],zh+4,zh+40))*(a>150); mv=np.maximum(to-a,0)*b
    d=d.copy(); d[:,0]=np.sign(d[:,0])*(a+mv); print('temple: hairline by row of head_front',[(int(r),int(x),int(z)) for r,x,z in zip(R[::4],X[::4],Z[::4])],'head wider behind the sideburns by up to',mv.max().round(1),'px'); return d,t,uv

def choose(c,o,pw,M,x,y,lx,nz,up,beside,nx,ny,v34,vf=None):
    """changes the weights of the pictures; returns where the front picture comes first and the evened direction to the front camera"""
    from skin import fblur,read,soft,matte
    G=np.zeros(M.shape,np.float32); G[M]=nz; n=(fblur(G,o['even'])/np.maximum(fblur(M.astype(np.float32),o['even']),1e-3))[M]; side_=smooth(lx,o['x'],o['x']+40)*beside; zone=side_*(1-smooth(y,*o['rows']))*(1-up); f=smooth(n,*o['seam']); b_=c.landmarks['browPeak'][1]; f=f if not o['burn'] else f+(smooth(n,*o['burn'])-f)*smooth(y,b_-45,b_+5); f=f*np.where(x>0,o.get('ok',1.),1.); first=zone*f; back=zone*(1-f); hair=zone
    if o['cheek']: e_=o['cheek_even']; q=(fblur(G,e_)/np.maximum(fblur(M.astype(np.float32),e_),1e-3))[M]; ch=side_*smooth(y,*o['rows'])*(1-smooth(-ny,.5,.8)); g=np.where(x<0,smooth(q,*o['cheek']),smooth(q,*(o['cheek_far'] or o['cheek'])))*ch; g=np.maximum(g,sum((1-smooth(np.hypot(vf[0]-a,vf[1]-b),r,r*2.))*(vf[2]>.1) for a,b,r in o['spots'])*ch) if o['spots'] and vf is not None else g; first=np.maximum(first,g); zone=np.maximum(zone,ch*np.where((x>0)&bool(o['cheek_far']),o.get('tone_far',1.),o['cheek_tone']))
    pw['front']=(pw['front']*(1-.999*back))*(1-first)+4*first
    for v in('34','left','back'): pw[v]=pw[v]*(1-.999*first)
    if o['crown']:
        k=o['crown']; q=k.get('cap',(.30,.42)); top=smooth(ny,.5,.64)*(y<c.landmarks['foreheadMid'][1]); f=smooth(n,*q); s=smooth(np.abs(nx),*q); b=smooth(-n,*k.get('behind',(.5,.66))); s_=s*(1-f)*(1-b*.5); first=np.maximum(first,top*f)
        pw['front']=pw['front']*(1-top)+4*top*f; pw['left']=pw['left']*(1-top)+3*top*s_; pw['back']=pw['back']*(1-top)+3*top*b*(1-f); pw['34']=pw['34']*(1-top)
        if 'rear' in pw: pw['rear']=pw['rear']*(1-top)
        o['cap']=top*(1-np.maximum(np.maximum(f,s),b)); hair=np.maximum(hair,top*np.maximum(f,s))
    if o['mid']:
        m=hair*(1-first)*smooth(n,*o['mid'])*smooth(read(soft(matte(c.name,'34'),2),v34[0],v34[1]),.75,.95)*smooth(v34[2],.38,.52)*(1-smooth(v34[1],c.landmarks['outerEye'][1]-85,c.landmarks['outerEye'][1]-62)); pw['34']=pw['34']*(1-m)+4*m
        for v in('left','back','front'): pw[v]=pw[v]*(1-.985*m)
        if o['crown']: o['cap']=o['cap']*(1-m)
    return first,(zone,n)

def between_ears(c,mask):
    """mask of the front picture without the ears: beside the ear it may paint the cheek only as far as it sees it (the hollow of the ear came out as a dark spot on the cheek)"""
    from skin import classes
    cl=classes(c.name,'front'); L=c.landmarks; a,b=int(L['earTop'][1])-10,int(L['lobe'][1])+12; ax=int(c.skull_axis); m=mask.astype(np.float32).copy(); edge=lambda r: (ax-int(np.nonzero(mask[r])[0].min()),int(np.nonzero(mask[r])[0].max())-ax)
    lo=np.array([edge(r) for r in range(b+4,b+34,3)]).mean(0); r=np.arange(a,b+4); hr=[]
    for i in range(a+20,b-60,6):
        k=np.nonzero(cl[i]==1)[0]; k=k[np.abs(k-ax)<lo.max()*1.2]
        if len(k) and k.min()<ax<k.max(): hr.append((i,ax-k.min(),k.max()-ax))
    up=np.median(np.array(hr)[:,1:],0) if hr else lo; f=smooth(r,a+(b-a)*.35,b)[:,None]; w=np.minimum(up,lo*1.1)*(1-f)+lo*f; X=np.arange(m.shape[1])[None]-ax; m[r]*=(X>-w[:,:1])&(X<w[:,1:]); return m

def lips(c,h,x,y,z,nz,u):
    """edge of the lips turned inwards: no picture sees it from the front, and the back picture painted it as light as skin. It gets the dark line between the lips. Returns (weight, colour)"""
    import json; from skin import CACHE,fblur,read; from costume import gauss
    F=np.array(json.load(open(CACHE/'lm.json'))[c.name+'_front'],float)[[61,78,191,80,81,82,13,312,311,310,415,308,291],:2]; P=h['front'].data; g=fblur(P,1.).mean(-1); X=np.arange(int(F[0,0]),int(F[-1,0])+1); mid=np.interp(X,F[:,0],F[:,1]); dark=gauss(np.array([int(m)-9+g[int(m)-9:int(m)+14,k].argmin() for k,m in zip(X,mid)],float),2.)
    row=np.interp(u,X,dark); w=((u>X[0]+4)&(u<X[-1]-4)&(np.abs(y-row)<22)&(z>c.landmarks['lipSeam'][2]-70)).astype(np.float32)*(1-smooth(nz,.12,.38)); return w,read(P,u,row)

def rim(c,o,y,ny,nz):
    """short hair is densest where the camera looks along it: all pictures show the crown dark along its upper outline"""
    k=o['crown']; L=c.landmarks['forehead'][1]; return 1-k.get('rim',.3)*(1-smooth(nz,.12,.6))*smooth(nz,-.55,-.1)*smooth(ny,.3,.7)*(1-smooth(y,L-45,L-12))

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
    q=np.where(s>1e-3,g/np.maximum(s,1e-3),1.).clip(.66,1.3); S=np.zeros(M.shape,np.float32); S[M]=zone*smooth(n,-.1,.14)*o['tone']; e_=o['tone_even']; S=np.where(M,fblur(S,e_)/np.maximum(fblur(M.astype(np.float32),e_),1e-3),0) if e_ else S; print('temple: side picture brought to',np.round(np.median(q[S>.5],0),2) if (S>.5).any() else 1,'of its brightness at the outline'); return L*(1+(q-1)*S[...,None])

def lift(o,F,vF,L,vL,M,at,x,y):
    """temples=dict(lift=share): the front picture looks along the cheek beside the mouth and shows it dark, from the side that was a band from the sideburn to below the mole. There it goes by this share to the brightness of head_left (his right side, only brightness, evened over a wide area)"""
    from skin import fblur
    n=at[1]; G=np.zeros(M.shape,np.float32); G[M]=(x<0)*(vL[M]>0)*(vF[M]>0); m=G[...,None]; r=34; q=(fblur(L*m,r).mean(-1)+1e-3)/(fblur(F*m,r).mean(-1)+1e-3); S=np.zeros(M.shape,np.float32); S[M]=(x<0)*smooth(y,*o['rows'])*smooth(n,.12,.34)*(1-smooth(n,.62,.86)); e_=o['tone_even']; S=np.where(M,fblur(S,e_)/np.maximum(fblur(M.astype(np.float32),e_),1e-3),0)
    q=np.clip(q,1.,1.3); print('cheek: front picture darker than head_left by up to %.2f, median %.2f'%(q[S>.5].max(),np.median(q[S>.5]))); return F*(1+(q-1)*S*o['lift'])[...,None]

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
