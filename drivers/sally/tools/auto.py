"""Makes the whole configuration of a driver from its seven pictures, starting from Jack's hand-measured one.

The face points of the pictures (MediaPipe, cache/lm.json) say how a face differs from Jack's; the same difference is applied to
Jack's landmarks. The profile line comes from the outline of the side portrait. driver.py of a driver:

    from auto import make; globals().update(make('frank', ...))

body    = dict(shoulder=row of the arm axis in the front picture, ...) more rows of body_front that differ from an even scale
ear     = dict(top=(Z,Y), lobe=(Z,Y), out=X) seen in head_left / head_front, when the ear shows
"""
import json,runpy,sys
import level      # straightens head_left: ears as high as in head_front
from surface import *
from PIL import Image,ImageDraw,ImageFilter
HERE=Path(__file__).resolve().parent
IDX=dict(glabella=9,radix=168,bridge=197,ridge=195,tip=4,columella=1,subnasal=2,philtrum=164,cupid=0,lipSeam=13,lowerLip=17,lipBase=18,mentalFold=200,chin=199,chinTip=152,foreheadMid=151)
PAIR=dict(mouthCorner=(61,291),outerEye=(33,263),innerEye=(133,362),upperLid=(159,386),lowerLid=(145,374),ala=(129,358),browRoot=(55,285),browPeak=(105,334),browTail=(70,300),
          upperCheek=(117,346),cheek=(116,345),jawCorner=(172,397),socket=(230,450),outerSocket=(226,446),tipSide=(45,275),nostril=(98,327),fold=(206,426),lipWing=(40,270),lipLowerWing=(91,321),
          chinSide=(176,400),mandible=(150,379),ramus=(58,288),hollow=(187,411))
FACE='glabella radix bridge ridge tip columella subnasal philtrum cupid lipSeam lowerLip lipBase mentalFold chin chinTip foreheadMid'.split()

def figure(path):
    path=Path(path); c=HERE/f'cache/fig-{path.parent.name}-{path.stem}.png'
    if c.exists() and c.stat().st_mtime>path.stat().st_mtime: return np.array(Image.open(c))>0
    a=np.array(Image.open(path).convert('RGB')).astype(int); m=~outside(np.abs(a-a[0,0]).max(-1)<=16)
    im=Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3)); im.save(c); return np.array(im)>0

def hairmask(n,v):
    f=HERE/f'cache/masks/{n}_{v}_hair.png'; return np.array(Image.open(f)).astype(np.float32)/255

class Face:
    """what the pictures of one driver say about the face, in portrait pixels"""
    def __init__(self,n):
        L={k:np.array(v) for k,v in json.load(open(HERE/'cache/lm.json')).items()}; self.F,self.L,self.Q=(L[f'{n}_{v}'] for v in('front','left','34')); self.B=L[f'{n}_body']; self.n=n; F=self.F
        self.axis=float(np.mean([(F[a,0]+F[b,0])/2 for a,b in((33,263),(133,362),(234,454),(172,397))])); self.pupils=float(np.hypot(*(F[[159,145],:2].mean(0)-F[[386,374],:2].mean(0))))
        root=HERE.parent/n; self.root=root; self.mf,self.ms,self.mb=(figure(root/f'head_{v}.png') for v in('front','left','back')); self.hs=hairmask(n,'left')>.5
        top=lambda m: int(np.nonzero(m.sum(1)>12)[0][0]); self.top=[top(m) for m in(self.mf,self.ms,self.mb,figure(root/'head_34.png'))]
        xs=np.where(self.ms.any(1),self.ms.shape[1]-1-np.argmax(self.ms[:,::-1],1),0).astype(float); xs=np.convolve(np.pad(xs,2,mode='edge'),np.ones(5)/5,'valid'); self.xs=xs
        S=self.L; e=S[[33,133,159,145],1].mean(); mo=S[61,1]; r=np.arange(int(e),int(mo)); self.tip=int(r[np.argmax(xs[r])]); r=np.arange(int(mo)-28,int(mo)+29); d=xs[r]-np.minimum(np.array([xs[q-26:q-6].max() for q in r]),np.array([xs[q+7:q+27].max() for q in r])); self.lip=int(r[np.argmin(d)])
        r=np.arange(self.lip+60,self.lip+260); r=r[r<1250]; c=xs[self.lip+50:self.lip+130].max(); below=r[xs[r]<c-90]; self.chin=int(below[0]) if len(below) else int(S[152,1])
        self.eye=e; ef=F[[33,133,159,145,263,362,386,374],1].mean(); self.rows=[(ef,e),(F[4,1],self.tip),(F[13,1],self.lip),(F[152,1],self.chin)]
        self.side_y=[(self.top[0],self.top[1])]+[(float(a),float(b)) for a,b in self.rows]+[(1254.,1254.+(self.chin-F[152,1])*.3)]
    def points(self):
        F,L=self.F,self.L; out={}
        for k,i in IDX.items(): y=F[i,1]; r=int(round(curve(y,self.side_y))); out[k]=np.array([0,y,self.xs[min(r,1253)] if not self.hs[min(r,1253),max(int(self.xs[min(r,1253)])-14,0)] else np.nan])
        for k,(a,b) in PAIR.items(): out[k]=np.array([(F[b,0]-F[a,0])/2,(F[a,1]+F[b,1])/2,L[a,0]])
        return out
    def oblique(self,L):
        """3/4 view: angle, centre, depth so that column = centre - X cos + (Z-depth) sin on the near side; from the finished landmarks"""
        ks=[k for k in L if (k in IDX or k in PAIR) and k not in('jawCorner','ramus')]; X=np.array([L[k] for k in ks],float); u=np.array([self.Q[IDX[k] if k in IDX else PAIR[k][0],0] for k in ks]); best=None
        for a in np.arange(20,50,.5):
            r=np.radians(a); v=-X[:,0]*np.cos(r)+X[:,2]*np.sin(r); c=np.median(u-v); e=np.abs(u-v-c).mean()
            if best is None or e<best[0]: best=(e,a,c)
        e,a,c=best; Q=self.Q; F=self.F; near=[33,133,159,145]; rows=[(self.top[0],self.top[3]),(F[near,1].mean(),Q[near,1].mean()),(F[4,1],Q[4,1]),(F[13,1],Q[13,1]),(F[152,1],Q[152,1]),(1254,1248)]
        return dict(angle=float(a),centre=float(c),depth=0.,rows=[(float(p),float(q)) for p,q in rows],error=float(e))

def hairline(n,step=30,drop=6):
    """short hair: lowest hair pixel per column of the side portrait -> [(Z, Y)...] (haircut.py: hair = dict(line=...))"""
    H=hairmask(n,'left')>.5; F=figure(HERE.parent/n/'head_left.png'); out=[]
    for z in range(int(np.nonzero(F[300:700].any(0))[0].min())+15,1100,step):
        c=H[:,max(z-4,0):z+5].mean(1)>.5; y=np.nonzero(c)[0]
        if not len(y): out.append((z,None)); continue
        i=y[0]; miss=0; last=i; gap=90 if z<430 else 14     # behind the ear down to the nape
        while miss<gap and i<len(c)-1: i+=1; miss=0 if c[i] else miss+1; last=i if c[i] else last
        out.append((z,last+drop))
    y=np.array([np.nan if b is None else b for _,b in out]); z=np.array([a for a,_ in out],float); k=np.isfinite(y); last=np.nonzero(k)[0].max(); y[last+1:]=y[last]-60; k=np.isfinite(y); y=np.interp(z,z[k],y[k]); y=np.convolve(np.pad(y,1,mode='edge'),[.25,.5,.25],'valid'); return [(float(a),float(b)) for a,b in zip(z,y)]

def clothes(n,v,k=21):
    f=HERE/f'cache/masks/{n}_{v}_class.png'; return np.array(Image.fromarray(((np.array(Image.open(f))==4)*255).astype('uint8')).filter(ImageFilter.MaxFilter(k)))>0

def spline(src,dst,smoothing=6.):
    """smooth displacement field src -> dst (3-D biharmonic with an affine tail)"""
    n=len(src); K=lambda q:-np.linalg.norm(q[:,None]-src,axis=-1); A=lambda q: np.column_stack([q,np.ones(len(q))]); M=np.block([[K(src)+np.eye(n)*smoothing,A(src)],[A(src).T,np.zeros((4,4))]]); w=np.linalg.solve(M,np.vstack([dst-src,np.zeros((4,3))])); return lambda q: q+np.column_stack([K(q),A(q)])@w

def make(name,body={},ear=None,skin=None,pupil=None,chin=None,neck=None,hairtop=None,back_axis=None,extra={},legs={},side_rows=False,side_map=None,aspect=.985,**over):      # aspect = height : width of the head frame, 1. is as in the pictures
    ear=level.ear(name,ear); J=runpy.run_path(str(HERE.parent/'jack/work/driver.py')); gender='male' if kit.SKIN[name].startswith('male') else 'female'; male=gender=='male'
    f,j=Face(name),Face('jack'); C=dict(J); C.update(name=name,gender=gender,skin=kit.SKIN[name],root=HERE.parent/name); [C.pop(k,None) for k in('hair','collar3d','no_collar')]
    # head frame in the world: size from the distance of the eyes, limited by the highest point allowed; chin and nose stay where the skeleton wants them
    chin=chin or (495. if male else 650.); hairtop=hairtop or (742. if male else 896.); rc=f.F[152,1]; s=min((pupil or (62.5 if male else 60.))/f.pupils/aspect,(hairtop-chin)/(rc-f.top[0])/aspect); sy=s*aspect
    tipz=127.5 if male else 104.; oz=tipz-f.xs[f.tip]*s; oy=chin+rc*sy; C['origin']=np.array([0.,oy,oz]); C['scale']=np.array([s,-sy,s])
    portrait=lambda w: (np.asarray(w,float)-C['origin'])/C['scale']; Jw=lambda q: J['origin']+np.asarray(q)*J['scale']
    # Jack's landmarks moved by the difference between the two faces
    PJ,PT=j.points(),f.points(); src=[];dst=[]
    for k in PJ:
        a,b=PJ[k],PT[k]
        if not(np.isfinite(a).all() and np.isfinite(b).all()): continue
        q=np.array(J['landmarks'][k],float)
        for sg in((1,-1) if q[0] else (1,)): src.append(q*[sg,1,1]); dst.append((q*[1,1,1]+(b-a)*np.array([1,1,1]))*[sg,1,1])
    # Eyes: both pictures are measured well, everything is relative to them
    eJ=np.array(J['landmarks']['outerEye'],float); eT=eJ+(PT['outerEye']-PJ['outerEye']); shift=C['origin']+eT*C['scale']-Jw(eJ); k_=float(np.clip(s*eT[0]/(J['scale'][0]*eJ[0]),.9,1.12)); 
    rel=lambda q,sc=1.: portrait((Jw(q)-Jw(eJ)*[0,1,1])*sc+Jw(eJ)*[0,1,1]+shift*[0,1,1])
    fixed={k:rel(J['landmarks'][k]) for k in('crown','occiput','nape','highTemple','temple')}
    E=['earTop','earOuter','earHelix','tragus','lobe','earCanal','hinge']; ej=J['landmarks']
    if ear:
        C['ear_']=ear
        t0,l0=np.array(ej['earTop'],float),np.array(ej['lobe'],float); g=lambda q:(np.array([(q[1]-t0[1])/(l0[1]-t0[1])]),np.array(q[2]-np.interp(q[1],[t0[1],l0[1]],[t0[2],l0[2]])))
        inv=lambda r: np.interp(r,*np.array(sorted((b,a) for a,b in f.side_y)).T); ty,ly=inv(ear['top'][1]),inv(ear['lobe'][1]); kz=(ly-ty)/(l0[1]-t0[1])
        for k in E[:-1]: q=np.array(ej[k],float); v,dz=g(q); fixed[k]=np.array([ear.get('out',q[0]*k_)*(q[0]/ej['earOuter'][0]) if 'out' in ear else q[0]*J['scale'][0]/s*k_,ty+v[0]*(ly-ty),np.interp(v[0],[0,1],[ear['top'][0],ear['lobe'][0]])+dz*kz])
    else:
        for k in E: fixed[k]=rel(J['landmarks'][k])
    N=neck or (dict(front=46.,back=-54.,side=57.,bottom=428.,mid=(53.,-9.)) if male else dict(front=16.,back=-92.,side=49.,bottom=590.,mid=(47.,-42.)))
    fixed.update(neckFront=portrait([0,N['bottom'],N['front']]),neckBack=portrait([0,N['bottom'],N['back']]),neckSide=portrait([N['side'],N['bottom'],(N['front']+N['back'])/2]))
    j0=np.array(J['landmarks']['neckLeft'],float); wl=Jw(j0)+shift*[0,1,1]; fixed['neckLeft']=portrait([N['mid'][0],wl[1],N['mid'][1]])
    src2=src+[np.array(J['landmarks'][k],float)*[sg,1,1] for k in fixed for sg in((1,-1) if J['landmarks'][k][0] else (1,))]; dst2=dst+[np.asarray(fixed[k],float)*[sg,1,1] for k in fixed for sg in((1,-1) if J['landmarks'][k][0] else (1,))]
    T=spline(np.array(src2),np.array(dst2)); keys=list(J['landmarks']); q=T(np.array([J['landmarks'][k] for k in keys],float)); L={k:tuple(np.round(v*[0 if not J['landmarks'][k][0] else 1,1,1],1)) for k,v in zip(keys,q)}
    # the profile exactly on the outline of the side portrait
    for k in 'forehead foreheadMid glabella radix bridge ridge tip subnasal philtrum cupid lipSeam lowerLip lipBase mentalFold chin'.split():
        r=int(round(curve(L[k][1],f.side_y))); x=f.xs[r]
        if 'lipSeam'==k: x=f.xs[f.lip]-6
        if not f.hs[r,max(int(x)-14,0)] and abs(x-L[k][2])<60: L[k]=(0.,L[k][1],round(float(x)-1,1))
    L.update(extra); C['landmarks']=L; C['side_y']=f.side_y; C['skull_axis']=f.axis
    C['front_axis']=sorted((float(f.F[i,1]),float(f.F[i,0])) for i in(151,168,197,4,2,13,152)); b=f.mb; r=slice(200,700); xx=np.arange(b.shape[1]); C['back_axis']=back_axis or float(np.mean([(np.nonzero(m)[0].min()+np.nonzero(m)[0].max())/2 for m in b[r]])); C['rear_y']=[(f.top[0],f.top[2]),(1254,1254)]
    C['oblique']=f.oblique(L); JL=J['landmarks']; pick=lambda ax,ks: sorted((float(L[k][ax]),float(JL[k][ax])) for k in ks)
    # weights of the blending are given in Jack's pixels
    C['like']=dict(x=[(0.,0.)]+pick(0,('innerEye','outerEye','upperCheek','cheek','temple','earOuter'))+[(L['earOuter'][0]*2,JL['earOuter'][0]*2)],y=pick(1,('crown','foreheadMid','outerEye','tip','lipSeam','chinTip','neckFront')),z=pick(2,('occiput','earCanal','cheek','outerEye','tip')))
    ny=float(rc+(1254-rc)*.33); C['neck_rows']=dict(front=(min(ny,1150),45),side=(f.chin+75,45),back=(1000,10)); C['shift']=shift; C['neck_plain']=(float(rc+(85 if male else 95)),.62)
    # body: even scale between crown and sole, corrected at the arm axis and the chin
    w=dict(J['world']) if male else dict(top=896,eye=0,chin=0,shoulder=556,wrist=655,end=755,elbow=413,centre=0,armpit=190,cuff=650,base=640,stripe=555,bottom=505,hem=60,belt=40,crotch=0,knee=-354,ankle=-780,sole=-875.,rear=-130,axis=-40,toe=158)
    w['chin']=chin; w['neckz']=-4. if male else -38.; w['top']=hairtop if s*aspect*(rc-f.top[0])>hairtop-chin-1 else chin+(rc-f.top[0])*sy; w['eye']=oy-sy*f.rows[0][0]; C['world']=w; marks={}
    for v in('front','back','left'):
        m=figure(C['root']/f'body_{v}.png'); rows=np.nonzero(m.sum(1)>6)[0]; t,b=int(rows[0]),int(rows[-1]); lin=lambda y: t+(w['top']-y)/(w['top']-w['sole'])*(b-t); y=dict(top=t,sole=b)
        for k in('hem','crotch','knee','ankle'): y[k]=lin(w[k])
        if v=='front':
            mmpx=(w['top']-w['sole'])/(b-t); cx=float(np.mean([m_.min()+m_.max() for m_ in (np.nonzero(r)[0] for r in m[int(y['hem'])+30:int(y['ankle'])] if r.any())])/2); ax=[]
            for sg in(-1,1):
                for h in(330,410,500): k=np.nonzero(m[:int(y['hem']),int(cx+sg*h/mmpx)])[0]; ax.append((k.min()+k.max())/2)
            axis_=np.median(ax)-t; W_=m.shape[1]/1254; bf=f.B[:,1]/4*W_; chin_=bf[152]-t; eye_=bf[[33,133,159,145,263,362,386,374]].mean()-t
        y['shoulder']=t+axis_; y['bottom']=y['shoulder']+(w['shoulder']-w['bottom'])*(b-t)/(w['top']-w['sole']); y['belt']=lin(w['belt']); y['chin']=t+chin_; y['eye']=t+eye_
        for k in body:
            if k in('hem','crotch','knee','ankle','belt','bottom','collar','neckline','shoulder','chin'): y[k]=body[k]
        q=m[int(y['hem'])+30:int(y['ankle'])]; xs=[((n:=np.nonzero(r)[0]).min()+n.max())/2 for r in q if r.any()]
        if v=='left': ft=np.nonzero(m[b-40:b].any(0))[0]; marks[v]=dict(y=y,z=dict(rear=float(ft.min()),toe=float(ft.max())))
        else: marks[v]=dict(y=y,x=dict(centre=float(np.median(xs)) if 'centre' not in body else body['centre']))
    if side_rows:   # the front picture looks slightly down, the side picture straight ahead: tip of the nose and mouth hang lower in it. Height and depth both come from the side picture (even scale from eye to chin); in the front view the picture stays where it is
        # nose_rows: rows of the side picture for the front of the face (skin.py, portrait.py), profile: its outline
        e_,t_,l_,c_=(q[0] for q in f.rows); n_=float(f.F[2,1]); r=np.arange(f.tip,f.lip-10); k=r[int(np.argmax(f.xs[r[0]]+(f.xs[r[-1]]-f.xs[r[0]])*(r-r[0])/(r[-1]-r[0])-f.xs[r]))]; up=lambda v: float(np.interp(v,[f.eye,f.chin],[e_,c_])); K=[(0.,0.),(e_,e_),(t_,up(f.tip)),(n_,up(k)),(l_,up(f.lip)),(c_,c_),(1254.,1254.)]; to=lambda y: float(curve(np.array([y*1.]),K)[0])
        C['nose_rows']=m_=[f.side_y[0],(e_,f.eye),(c_,f.chin),f.side_y[-1]]; C['profile']=f.xs
        for k_ in('radix','bridge','ridge','tip','subnasal','philtrum','cupid','lipSeam','lowerLip','lipBase','mentalFold'): y=to(L[k_][1]); L[k_]=(0.,round(y,1),round(float(f.xs[f.lip]-6 if k_=='lipSeam' else np.interp(curve(np.array([y]),m_)[0],np.arange(1254),f.xs)-1),1))
        for k_,s_ in dict(tipSide=.9,columella=.9,nostril=.8,ala=.55,wingBase=.55,peak=1.,lipWing=.6,lipLowerWing=.5,fold=.1).items(): a,b,z_=L[k_]; L[k_]=(a,round(b+(to(b)-b)*s_,1),z_)
        print('profile: rows of the front picture -> heights',[(round(float(a)),round(float(b))) for a,b in K[1:-1]])
        if side_map:      # everything beside the face at the height the side picture shows it: ((height of the top of the ear, its row in the side picture), the same for the lobe, ...)
            C['side_y']=q=[f.side_y[0],*[tuple(map(float,v)) for v in side_map],(c_,f.chin),f.side_y[-1]]; back_=lambda r: np.interp(r,*np.array(sorted((b,a) for a,b in q)).T)
            for k_ in E: a,b,z_=L[k_]; L[k_]=(a,round(float(back_(curve(np.array([b]),f.side_y)[0])),1),z_)
    C['marks']=marks; C['collar']=(415,514) if male else (615,661); C['neck_edge']=112 if male else 100; C['collar_move']=(.7,28) if male else (.45,80); C.update(over); return C

if __name__=='__main__':
    np.set_printoptions(suppress=True,linewidth=200)
    for n in sys.argv[1:]:
        c=make(n); f=Face(n); print(n,'pupils',round(f.pupils,1),'scale',c['scale'].round(4),'origin',c['origin'].round(1),'axis',round(f.axis,1),'tip/lip/chin',f.tip,f.lip,f.chin,'side_y',[(round(a),round(b)) for a,b in f.side_y],'oblique',c['oblique'])
        for k,v in c['landmarks'].items(): print(f"  {k:12s} {v}  world {(c['origin']+np.array(v)*c['scale']).round(1)}",runpy.run_path(str(HERE.parent/'jack/work/driver.py'))['landmarks'][k] if n=='jack' else '')
        print({v:{k:{a:round(float(b)) for a,b in q.items()} for k,q in m.items()} for v,m in c['marks'].items()})
