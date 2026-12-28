"""Tufts of short hair (HAIR.md): every tuft of the pictures that is worth it is picked by hand (line from the root to the tip, half its width), straightened onto a strip of the skin and cut out there as the picture has it:
several fine points, dark gaps, dark root. It becomes a card bent along its length and folded along its middle (12 triangles), and its other side (6 triangles), because the game draws a face from one side only.
1. The tufts of head_front, head_left and head_back that make the outline stand exactly where the picture has them, in the plane of the ridge of the hair, a little in front of or behind each other.
2. Between them, on the crown, the same tufts once more in the direction in which the hair runs from the whorl, rising from the surface and bending down towards the tip. None reaches beyond the outline of the hair in the three pictures.
The closed surface under them has to lie deeper than the tips (mane.py, shell['grown']['low']): it is painted from the dark roots of the pictures.

driver.py: tufts=dict(spikes=dict(front=[((x,y,half width in px), ... from the root to the tip),...], left=[...], back=[...], more=dict(back=[...]) = locks inside of a picture, only for the crown, count=.., gap=mm)), places on the skin: tufts['scales'].
Part name 'Strands': shared.py takes every second part, therefore the order is: front of tuft 1, front of tuft 2, back of tuft 1, back of tuft 2; those of the outline and those of the crown take turns."""
from surface import *
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from skin import matte,read,classes
from sheet import View
from strands import pure,palette,warm,gray,mm
ROWS=np.array([0,.32,.66,1.]); FINE=np.linspace(0,1,7)      # the outline in even steps (more rows only where it bends folded the inner edge over itself)

def line(p,n=161):
    """the picked points as an even line: (n,2) px, (n) half width"""
    p=np.array(p,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]; x=np.linspace(0,s[-1],n); q=PchipInterpolator(s,p)(x); q[:,:2]=nd.gaussian_filter1d(np.concatenate([2*q[:1,:2]-q[n//2:0:-1,:2],q[:,:2],2*q[-1:,:2]-q[-2:-n//2-1:-1,:2]]),n/12,axis=0)[n//2:n//2+n]; return q[:,:2],q[:,2],s[-1]      # no corners, both ends stay

def shape(mk,p):
    """a tuft of the outline: its middle line and half width in px at 161 places, as wide as the picture shows it"""
    c,h,L=line(p); t=np.gradient(c,axis=0); t/=np.maximum(np.linalg.norm(t,axis=1),1e-6)[:,None]; m=np.column_stack([-t[:,1],t[:,0]]); s=np.linspace(0,1,161); o=np.arange(0,1.35,.05); e=[]
    for sg in(-1,1): q=c[:,None]+sg*m[:,None]*(o[None]*h[:,None])[...,None]; on=np.minimum.accumulate(read(mk,q[...,0].ravel(),q[...,1].ravel()).reshape(len(c),-1)>.5,axis=1); on[:,:2]=True; e.append(nd.gaussian_filter1d(o[on.sum(1)-1]*h,3.,mode='nearest'))
    c=c+m*((e[1]-e[0])/2)[:,None]; h=np.maximum((e[0]+e[1])/2,.3); W=np.maximum(np.maximum.accumulate(h[::-1])[::-1],np.median(h)*.9); return dict(c=c,h=nd.gaussian_filter1d(np.maximum(W*np.interp(s,(0,.6,1.),(1.,1.,.7)),4.),8.,mode='nearest'),L=L)

def tones(I,p,until):
    """a clean lock inside of the hair of a picture: its shadow, middle and light colour from the root to the tip (100 places x 3 x rgb)"""
    c,h,L=line(p); k=int(161*until); c,h=c[:k],h[:k]; t=np.gradient(c,axis=0); t/=np.maximum(np.linalg.norm(t,axis=1),1e-6)[:,None]; m=np.column_stack([-t[:,1],t[:,0]]); f=np.linspace(-.9,.9,25); q=c[:,None]+m[:,None]*(f[None]*h[:,None])[...,None]; px=read(I,q[...,0].ravel(),q[...,1].ravel()).reshape(k,25,3); out=np.zeros((100,3,3),np.float32)
    for i in range(100):
        a=i/99*(k-1); w=px[max(int(a-k*.07),0):int(a+k*.07)+2].reshape(-1,3); w=w[np.argsort(gray(w))]; n=len(w); out[i]=[w[int(n*u):max(int(n*v),int(n*u)+1)].mean(0) for u,v in((.06,.22),(.42,.62),(.84,.97))]
    return nd.gaussian_filter1d(out,3.,axis=0,mode='nearest')

def lock(P,cols,rows,R,n=80,ends=(1,4),stray=10,fat=1.):
    """a tuft on its strip (rows from the root to the tip x columns), painted hair by hair in the colours of tones(). As in the pictures: one closed tuft that narrows evenly to ONE fine point, often a smaller point beside it, a few single thin hairs, one side of it lighter; the cut-out is what the hairs cover"""
    S_=4; y=(np.arange(rows)+.5)/rows; X=((np.arange(cols*S_)+.5)/(cols*S_)*2-1)[None]; C=np.zeros((rows,cols*S_,3),np.float32); A=np.zeros((rows,cols*S_),bool); s0=np.linspace(0,1,100); px_=1/cols; k=int(R.integers(*ends)); sg=R.choice((-1,1)); bow=R.uniform(.05,.2)*sg
    pts=([(R.uniform(-.12,.12),1.,.76)]+[(j*sg*R.uniform(.5,.66),R.uniform(.58,.86),.36) for j in(1,-1)])[:k]      # middle, length, half width of the points; the smaller one stands beside the big one
    T3=np.stack([np.stack([np.interp(y,s0,P[:,a,b]) for b in range(3)],1) for a in range(3)],0); f_=R.uniform(0,6,3)
    def hair(x,hw,l,t):
        nonlocal A
        d=np.abs(X-x[:,None])/np.maximum(hw,1e-4)[:,None]; on=(d<1)&(t<1)[:,None]; l=np.clip(l,0,1); col=np.where((l<.5)[:,None],T3[0]+(T3[1]-T3[0])*(l*2)[:,None],T3[1]+(T3[2]-T3[1])*(l*2-1)[:,None]); yy,xx=np.nonzero(on); C[yy,xx]=col[yy]*((1.03-.1*d[yy,xx]**2)*(.93+.17*l[yy]))[:,None]; A|=on
    for a in range(k-1,-1,-1):
        m,L,w=pts[a]; t=y/L; W=w*np.clip(1-t**1.25,0,1)**.95*np.interp(t,(0,.14,.36),(.2,.5,1.)); q=R.beta(1.2,1.0,n); q[int(n*.8):]*=.35; f2,f3=R.uniform(0,6,2);      # the last ones are dark: lines between the light strands
        go=np.clip(t,0,1)**1.5; mid=m*(.55+.45*np.clip(t*2,0,1))+bow*(1-m*sg)*go
        body=np.abs(X-mid[:,None])<W[:,None]*.97; yy,xx=np.nonzero(body); C[yy,xx]=(T3[0]*.8+T3[1]*.2)[yy]; A|=body      # closed ground, between the hairs one sees more hair and no gap
        for i in range(n):
            r=R.uniform(-1,1); en=R.uniform(.55,1.02) if R.random()<.5 else R.uniform(.9,1.02); t2=y/(L*min(en,1.)); x=mid+r*W+.012*np.sin(t*R.uniform(3,8)+R.uniform(0,6)); hw=fat*(R.uniform(.5,1.05) if i<n*.8 else R.uniform(.3,.6))*px_*np.clip((1-t2)/.22,0,1)**.7+1e-5
            hair(x,hw,q[i]*.8+.04+.12*np.sin(r*2.2*sg+f_[0])+(.09*np.sin(r*5.1+f2)+.08*np.sin(r*13.7+f3+1.5*t)+.07*np.sin(r*23.+f_[1]))*(1-.4*t)+.08*np.sin(t*R.uniform(2,5)+R.uniform(0,6)),t2)
    for i in range(int(stray*.4*n/80)):      # single hairs that leave the tuft
        r=R.choice((-1,1)); b=R.uniform(.15,.55); L=R.uniform(max(b+.25,.6),.97); m,_,w=pts[0]; t=y/L; W=w*np.clip(1-y**1.25,0,1)**.95; out=np.clip((y-b)/(L-b),0,1); x=m+bow*y**1.5+r*W*.85+r*out**1.5*R.uniform(.15,.55); hair(np.clip(x,-.98,.98),px_*R.uniform(.5,.75)*np.clip((1-t)/.3,0,1)**.5*(y>b)+1e-5,np.full(rows,R.uniform(.15,.55)),t)
    al=A.reshape(rows,cols,S_).mean(2); w=A.reshape(rows,cols,S_)[...,None]; px=(C.reshape(rows,cols,S_,3)*w).sum(2)/np.maximum(w.sum(2),1); al=nd.binary_closing(np.pad(al>=.42,4),np.ones((5,1)))[4:-4,4:-4]|(al>=.42); lab_,n_=nd.label(al,np.ones((3,3))); big=np.bincount(lab_.ravel())>=.04*rows*cols; big[0]=False; al=big[lab_]; has=al&(w.sum(2)[...,0]>0); ix=nd.distance_transform_edt(~has,return_indices=True)[1]; px=px[ix[0],ix[1]]      # what the closing added has no colour of its own (black dots)
    # the outermost hairs were 35 levels lighter than the tuft: from a distance a pale dashed rim, like cut paper. They get at most the brightness of the tuft around them, and so does what lies beyond the edge (the game mixes it in)
    ga=lambda q: nd.gaussian_filter(q,(7,12)); base=np.stack([ga(px[...,i]*has) for i in range(3)],-1)/np.maximum(ga(has*1.),1e-6)[...,None]; e_=nd.distance_transform_edt(np.pad(al,1))[1:-1,1:-1]; near=1-smooth(e_,1.,4.5); g=gray(px); cap=gray(base)*.88; px=px*(1+near*(np.minimum(cap/np.maximum(g,1),1)-1))[...,None]; return np.where(al[...,None],px,base*.88),al

def card(P,A,B,h,fold):
    """bent card around the line P (rows,3), folded along its middle: points of the front (rows x 3), of the back (rows x 2) and their directions"""
    e=B*(fold*h)[:,None]; X=np.stack([P-A*h[:,None]-e*.5,P+e*.5,P+A*h[:,None]-e*.5],1); O=np.stack([-.4*A+B,B,.4*A+B],1); return X.reshape(-1,3),unit(O.reshape(-1,3)),X[:,[0,2]].reshape(-1,3),np.repeat(-B,2,0)

class Half:
    """head_34 and head_rear as a plain camera, turned by 45 and 135 degrees to her right; at = column of the middle of the head (measured with r/py/crownline.py), top = row of y=0"""
    def __init__(self,reg,turn,at,top,far=False): self.reg,self.at,self.top,self.sg=reg,at,top,(-1 if far else 1); a=np.radians(turn); self.r=np.array([np.cos(a),0,np.sin(a)]); self.t=np.array([-np.sin(a),0,np.cos(a)])
    def to(self,d): p=np.asarray(self.reg.world(d),float)*[self.sg,1,1]; return self.at+p@self.r/mm,self.top-p[:,1]/mm,p@self.t/mm
    def back(self,u,v,w): p=((u-self.at)*mm)[:,None]*self.r+(w*mm)[:,None]*self.t; p[:,1]=(self.top-v)*mm; return self.reg.portrait(p*[self.sg,1,1])
    def toward(self): return self.t*[self.sg,1,1]

def build(model,reg,H,S,shelf,before=lambda X: False):
    from tufts import envelope,tangent,darker
    c=reg.c; a=model.atlas; R=np.random.default_rng(S.get('seed',7)); pal=palette(reg); model.palette_=pal; res=S.get('res',1.4)
    HALF=S.get('half',{'34':(45,647.,3558.),'rear':(135,659.,3558.)}); cam=lambda v,far=False: Half(reg,*HALF[v],far) if v in HALF else View(c,v); tiles={}; LK=[]; LS=[]; SO=model.locks_=[]
    for v in('front','left','back','34','rear'):
        I=reg.head[v].original.astype(np.float32); bg=np.median(np.concatenate([I[:60,:120].reshape(-1,3),I[:60,-120:].reshape(-1,3)]),0); mk=np.maximum(smooth(I[...,0]-I[...,2]-(bg[0]-bg[2]),9.,26.),smooth(np.abs(gray(I)-gray(bg)),26.,52.)); mk=nd.gaussian_filter(mk,.8); tiles[v]=[shape(mk,p) for p in S.get(v,())]
        C=(I+S.get('crisp',.35)*(I-nd.gaussian_filter(I,(4,4,0)))).clip(4,250); g_=gray(C); C=C*(np.minimum(g_,214+(g_-214)*.35)/np.maximum(g_,1))[...,None]; C=warm(C,(pal[0]/S.get('lit',.92),pal[1]),full=True)*S.get('light',1.08); g_=gray(C); C=C*(np.minimum(g_,S.get('top',214)+(g_-S.get('top',214))*.4)/np.maximum(g_,1))[...,None]; g_=gray(C)[...,None]; C=(g_+(C-g_)*S.get('colour',1.25)).clip(2,250)      # the light of the model makes a light strand darker: it gets the hue the pictures show at that brightness
        for p,until in S.get('locks',{}).get(v,()):
            P0=P=tones(C,p,until); z=np.linspace(0,1,100); P=darker(P.reshape(-1,3),(S.get('root',.55)*(1-smooth(z,.05,S.get('dark_to',.5))))[:,None].repeat(3,1).ravel()).reshape(P.shape)
            for list_,cols,rows,n in [(LK,S.get('strip',(88,240))[0],S.get('strip',(88,240))[1],S.get('hairs',170))]*S.get('cuts',2)+[(SO,30,110,34)]*2+[(LS,44,240,85)]*(v!="front"):      # LS: without the dark root, for the sides, where the hair around is light down to the skin
                px,al=lock(P0*.5+P0[45:].mean(0,keepdims=True)*.5 if list_ is LS else P,cols,rows,R,n); x,y=shelf.get(cols,rows,6); a.pixels[y:y+rows,x:x+cols]=np.dstack([px.clip(0,255),al*255.]).astype('uint8'); a.mask[max(y-3,0):y+rows+3,x-3:x+cols+3]=True; list_.append(dict(at=(x,y,cols,rows),v=v,tone=float(gray(px[al]).mean())))
    print('tufts from the pictures:',{k:len(q) for k,q in tiles.items()},'locks:',[(t['v'],round(t['tone'])) for t in LK])
    def dress(v,like=None):      # the lock a tuft is painted with: from the same picture or one beside it
        k=[t for t in LK if t['v'] in dict(front=('front','left'),left=('left','back','rear'),back=('back','rear'),rear=('rear','back')).get(v,('left','rear','front'))]; return k[R.integers(len(k))] if like is None else min(LK,key=lambda t: abs(t['tone']-like)+R.uniform(0,9))
    ENV={v:(cam(v),envelope(c,v,61,S.get('most',10)+(6 if v in('34','rear') else 0))) for v in('front','left','back','34','rear')}; LOW={v:(V,nd.binary_erosion(envelope(c,v,61,0),iterations=S.get('under',22))) for v,(V,_) in ENV.items()}      # the tufts between stay under=px below the outline, otherwise they fill the gaps between its points
    def out(P,skip=None,ENV=ENV):      # share of the points beyond the outline of the hair in the other pictures
        d=reg.portrait(P); b=np.zeros(len(P),bool)
        for v,(V,E) in ENV.items():
            if v==skip: continue
            for sg in(-1,1): x,y,_=V.to(d*[sg,1,1]); b|=~E[y.clip(0,1253).astype(int),x.clip(0,1253).astype(int)]
        return b
    first=[]; second=[]; lying=[]; roots=[]
    def make(tile,P,A,B,h,thick,ROWS=globals()['ROWS']):
        T_,T2=grid(len(P),3),grid(len(P),2); h=np.full(len(P),float(np.max(h))*S.get('slim',.84))
        T=unit(np.gradient(P,axis=0)); A=unit(A-(A*T).sum(1,keepdims=True)*T); B_=np.cross(T,A); B=B_*np.sign((B_*B).sum()); X,O,X2,O2=card(P,A,B,h,thick); Hn=np.asarray(H.at(P,4)[1]).reshape(-1,3); x,y,w,r=tile['at']; UV=np.stack(np.meshgrid(np.array([x+.5,x+w/2,x+w-.5]),y+.6+ROWS*(r-1.2)),-1); turn=lambda X,t,O: t if (np.cross(X[t[:,1]]-X[t[:,0]],X[t[:,2]]-X[t[:,0]])*O[t].sum(1)).sum()>0 else t[:,::-1]; return (X,turn(X,T_,O),UV.reshape(-1,2),unit(.35*O+.8*np.repeat(Hn,3,0))),(X2,turn(X2,T2,O2),UV[:,[0,2]].reshape(-1,2),unit(.2*O2+.8*np.repeat(Hn,2,0)))
    def clear(P):      # half inside of the bumpy surface only scraps of a tuft were left: behind the root it lies on it
        e=H.at(P[1:],4); P[1:]+=np.asarray(e[1]).reshape(-1,3)*np.maximum(np.interp(np.linspace(0,1,len(P))[1:],(.1,.4),(.3,S.get('clear',2.4)))-((P[1:]-e[0])*e[1]).sum(1),0)[:,None]
    # 1. the outline of the pictures
    at=lambda A,q: np.array([np.interp(q*160,np.arange(161),A[:,i]) for i in range(A.shape[1])]).T
    for v,far in(('front',0),('left',0),('back',0),('34',0),('rear',0),('34',1),('rear',1)):
        V=cam(v,far); D=V.toward(); u,r_,w=V.to(reg.portrait(H.P)); k=(H.N@D)>.03; Z=np.full((627,627),-1e4,np.float32); np.maximum.at(Z,((r_[k]/2).clip(0,626).astype(int),(u[k]/2).clip(0,626).astype(int)),w[k]); on=nd.grey_closing(Z,size=(5,5))>-9e3; edge=on&~nd.binary_erosion(on,iterations=2); f=lambda A: nd.gaussian_filter(A,6.); k2=np.abs(H.N@D)<.25; lo=np.zeros((627,627),np.float32); n_=lo.copy(); ij=((r_[k2]/2).clip(0,626).astype(int),(u[k2]/2).clip(0,626).astype(int)); np.add.at(lo,ij,w[k2]); np.add.at(n_,ij,1); lo,n_=f(lo*edge),f(n_*edge); (ey,ex)=nd.distance_transform_edt(~(n_>1e-4),return_indices=True)[1]; ridge=(lo/np.maximum(n_,1e-9))[ey,ex]; short=[]
        for j,tile in enumerate(tiles[v]):
            for d0,size in S.get('rows',dict(front=((8.,1.),),back=((8.,1.),),left=((-7.,1.),(9.,.94)))).get(v,((0.,.93 if far else 1.),)):
                ROWS=FINE; q=at(tile['c'],ROWS); h=np.interp(ROWS*160,np.arange(161),tile['h'])*mm*S.get('wide',1.15); m_=at(tile['c'],np.array([.45]))[0]; z0=ridge[int(m_[1]/2),int(m_[0]/2)]; best=None; sd=0 if v not in('front','back') else smooth(abs(reg.world(V.back(m_[:1],m_[1:2],ridge[int(m_[1]/2),int(m_[0]/2)][None]))[0,0]),40.,66.); lean=(ROWS-.3)*mix(np.array(R.uniform(-.3,.3)),np.array(R.uniform(.35,.75)*(-1 if v=='front' else 1)),sd)*tile['L']      # at the sides the hair runs back as well
                for d1 in ((d0+R.uniform(-5,5),d0*.3,-d0*.5,-d0*1.2,d0*1.8,-d0*2) if not(v=='left' and tile['c'][0,0]>S.get('front_from',690)) else np.sign(d0)*np.array([26.,21.,31.,17.])+R.uniform(-3,3)):      # those above the forehead stand beside the dark parting, in it the front saw only their tips
                         # in front of or behind the ridge: where the other pictures leave it the most room
                    P1=reg.world(V.back(q[:,0],q[:,1],z0+d1/mm+(lean if v!='left' else (ROWS-.3)*np.sign(d1)*R.uniform(*(S.get('front_lean',(1.,1.3)) if tile['c'][0,0]>S.get('front_from',690) else (.12,.45)))*tile['L'])));      # sideways as well: the front saw nothing but their tips
                    k_=size*S.get('grow',1.07)
                    for _ in range(S.get('steps',3)):      # at most 14 % shorter: its own picture counts more than the others
                        P=P1[0]+(P1-P1[0])*k_
                        if not out(P,v).any(): break
                        k_*=.95
                    if best is None or k_>best[0]+.02: best=(k_,P)
                    if k_>.97*size*S.get('grow',1.07): break
                k_,P=best; A=unit(np.cross(unit(np.gradient(P,axis=0)),D))
                short.append(k_); e=H.at(P[:1],4); up=((P[:1]-e[0])*e[1]).sum()
                if up>-4.: P[0]-=np.asarray(e[1]).reshape(3)*(up+4.5)
                clear(P)
                an=np.radians(R.uniform(10,32)*R.choice((-1,1))); T=unit(np.gradient(P,axis=0)); B=unit(np.cross(T,A)); B*=np.sign(B@D)[:,None]; A2=A*np.cos(an)+B*np.sin(an); e=H.at(P[1:3],6); steep=S.get('steep',.5)>float(np.asarray(e[1]).reshape(-1,3)[:,1].mean()); like=float(gray(np.asarray(e[2],float)).mean())*S.get('match',1.12); first.append(make(min(LS,key=lambda t: abs(t['tone']-like)+R.uniform(0,9)) if steep else dress(v),P,A2,D[None]*1.,np.maximum(h*(.35+.65*k_)*1.06,.12),S.get('fold',.5),ROWS)); roots.append(P[1])
        print(f'outline of {v}{" mirrored" if far else ""}: {len(short)} tufts, shortened for the other pictures:',np.round(short,2).tolist())
    # 2. the crown between them
    ear=reg.world(np.array([c.landmarks['earTop']],float))[0]; VB=View(c,'back'); u,r_,w=VB.to(reg.portrait(H.P)); k=np.nonzero((H.N@VB.toward())>.03)[0]; wh=H.P[k[np.argmin(np.hypot(u[k]-S['whorl'][0],r_[k]-S['whorl'][1]))]]; nx,ny,nz=H.N.T
    can=np.nonzero((H.w>.97)&(ny>S.get('above',.42))&(nz<S.get('front_',.42)+.1*smooth(ny,.84,.96))&(H.P[:,1]>ear[1]+S.get('low',68.)))[0]; can=R.permutation(can)[:9000]; keep=[]; gap=S.get('gap',12.); occ=np.array(roots)
    for i in can:
        p=H.P[i]
        if len(keep)>=S.get('count',110): break
        if len(occ) and np.linalg.norm(occ-p,axis=1).min()<gap*.55: continue
        if keep and np.linalg.norm(H.P[keep]-p,axis=1).min()<gap: continue
        keep.append(i)
    ks=[]; ROWS=globals()['ROWS']
    for i in keep:
        p,n=H.P[i].astype(float),H.N[i].astype(float); side=smooth(abs(n[0]),.45,.85); front=smooth(p[2]-wh[2],35.,75.); F=tangent((p-wh)[None],n[None])[0]*1.; sd=np.sign(p[0]) if abs(p[0])>8 else R.choice((-1,1)); F=unit((F*(1-.55*front)+np.array([sd*(.35+.45*front),0,.12*front-.45*side*(1-.5*front)])+R.normal(0,S.get('stray',.11),3))[None]); F=tangent(F,n[None])[0]
        v=('back' if p[2]<wh[2]+12 else 'front' if R.random()<.45 else 'left') if side<.5 else 'left'; tile=dress(v); L=R.uniform(*S.get('long',(24.,38.))); top=smooth(n[1],.45,.9); a0,a1=np.radians(np.array(S.get('rise',(38.,64.)))@[1-top,top]+R.normal(0,7)),np.radians(R.uniform(4,24)+14*top)
        for _ in range(14):
            s=np.linspace(0,1,41); an=a0+(a1-a0)*s**.8; d=np.cos(an)[:,None]*F+np.sin(an)[:,None]*n; q=np.concatenate([[[0,0,0]],np.cumsum((d[1:]+d[:-1])/2,0)])*L/40; P=(p-n*S.get('deep',4.)+q)[np.round(ROWS*40).astype(int)]
            if not ((out(P[1:],None,LOW)&((P[1:]-p)@n>S.get('flat',5.)))|out(P[1:],None)).any(): break      # near the edge they may lie flat
            L*=.95; a0*=.9; a1*=.9
        else: continue
        flat=((P[1:]-p)@n).max()<S.get('flat',5.)*1.3
        if flat: e=H.at(P[1:],4); P[1:]+=np.asarray(e[1]).reshape(-1,3)*np.maximum(1.2-((P[1:]-e[0])*e[1]).sum(1),0)[:,None]      # half in the surface only scraps of it were left
        elif (P[-1]-P[1])[2]>.5*L and p[2]>wh[2]+18: continue      # points at the one who looks from the front: he sees a scrap, not a tuft
        if n[2]>S.get('front_',.42) and not flat or flat and n[2]>.1+.28*smooth(n[1],.84,.96): continue      # lying on the front of the crown they are strokes of a brush across the painted hair, only on the very top they are needed
        if flat: tile=dress(v,float(gray(np.asarray(H.at(p[None],6)[2],float)).mean())*S.get('match',1.12))
        if L<15 or flat and (S.get('lie',.72)>=1 or n[1]<S.get('lie',.72)): continue      # on the sharply painted sides a flat one looks like a tooth
        h=np.array([1.,1.,.95,.65])*R.uniform(*S.get('half_',(4.,6.2))); A=np.cross(n,F); an=np.radians(R.uniform(-1,1)*S.get('twist',50)); A2=np.repeat((A*np.cos(an)+n*np.sin(an))[None],len(ROWS),0); clear(P); (lying if flat else second).append(make(tile,P,A2,n[None],np.maximum(h,.12),S.get('fold',.5))); ks.append(L); roots.append(P[1])
    # what the enlargement showed: tufts in the middle of the crown that point at the one who looks from the front (claws) are turned outwards and stand beside the parting; low at the sides the painted hair is better alone, there they were dark leaves
    turned=away=0; keep_=[]
    for q in first+second:
        X=q[0][0].reshape(-1,3,3).mean(1); r0=X[1]; L0=np.linalg.norm(np.diff(X,axis=0),axis=1).sum()
        if abs(r0[0])>S.get('side_x',70.) and r0[1]<S.get('side_y',840.) or any(np.linalg.norm(r0-np.array(p_))<4 for p_ in S.get('leave',())): away+=1; continue
        if abs(r0[0])<16 and r0[2]>S.get('claw_z',15.) and X[-1,2]-r0[2]>.6*L0:
            sg=np.sign(r0[0]) or 1.; an=sg*np.radians(S.get('claw_turn',42.)); M=np.array([[np.cos(an),0,np.sin(an)],[0,1,0],[-np.sin(an),0,np.cos(an)]]); q=tuple(((Y-r0)@M.T+r0+[sg*S.get('claw_side',10.),-1.5,0],t_,UV_,N_@M.T) for Y,t_,UV_,N_ in q); turned+=1
        keep_.append(q)
    first,second=keep_[::2],keep_[1::2]; print('tufts turned out of the middle:',turned,'left out at the sides:',away)
    model.roots_=np.array([q[0][0][:3].mean(0) for q in first+second])      # where the standing tufts leave the head, mm (even.crown_shade)
    # every second one stays in the shared model: outline and crown take turns
    n_t=0; hi=0; Z=[]
    for i in range(max(len(first),len(second))):
        for q in(first,second):
            Z+=q[i:i+1]
    for i in range(0,len(Z),2):
        for side in(0,1):
            for q in Z[i:i+2]: X,t,UV,N=q[side]; model.add('Strands',X,t,UV,6,N); n_t+=len(t); hi=max(hi,X[:,1].max())
    for q in lying: X,t,UV,N=q[0]; model.add('Strands',X,t,UV,6,N); n_t+=len(t)      # nobody sees their lower side
    print(f'spikes: {len(first)} of the outline, {len(second)} on the crown, {len(lying)} lying (length {np.min(ks):.0f} .. {np.max(ks):.0f} mm), {n_t} triangles, highest {hi:.0f} mm'); return np.array(roots)
