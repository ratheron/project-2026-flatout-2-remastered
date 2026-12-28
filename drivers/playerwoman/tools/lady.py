"""Hands of the four women: the rounder hands of tools/hands.py (hands_female.npz) at the end of the fitted arms, painted finger by finger from the fists of the pictures. Points, triangles and places
on the skin are the same for all four. costume.py only calls this file (hooks: r/women/kit/hooks.py of ray), the general rules for strips and wrist are those of tools/grip.py.
driver.py, all places in pixels of body_front.png / body_back.png, side -1 = left edge of body_front = her right hand:
 skin_at={(side,'front'|'back'): column where the bare skin begins beside the cuff}      open sleeve; leave it out for a bare arm or a strap: the arm closes around the wrist
 fist={side: dict(roll=((x,y) of a free finger at the end next to the palm,(x,y) at its outer end,half its height),thumb=((x,y) of the tip,(x,y) further back,half its width),
       nail=length of the nail on the picture in pixels, wide=how much narrower the nail is than the finger (1.35), glove=mm from the finger tip where the glove begins)}
 sleeve_at={(side,'front'|'back'):column}      last column of the cloth of the sleeve, if the picture's sleeve ends before the model's (streaks at the edge)
 strap={(side,'front'|'back'):column}, back_end=mm      bare arm with a glove: where the strap ends on the arm; how much is left out at the knuckles in the picture from behind
 nail_made=dict(rgb=(r,g,b),long=(thumb,finger) mm,gloss=.2)      nails made up, for a picture that does not show any
 rings=[dict(side=-1,finger=0..3 (index..little),at=mm from the finger tip,wide=mm,pic=((x,y) of the edge next to the palm,(x,y) of the other edge,half its height),inside=(r,g,b))]
 palm_soft=0..1 (creases of the palm softer); palm_from,palm_free=share of the hand (0 wrist, 1 knuckles) that shows bare palm; hand_holes=.7 (black gaps between the knuckles); hand_shadow=.6; lining=(r,g,b)"""
from surface import *
import grip
from grip import ways,fill_,back_and_forth,bend,strip
from pathlib import Path

CUFF=650.; HAND=.95
# finger tips in the game's mm (hands_female.npz): index, middle, ring, little finger, thumb; reach = up to which way from the tip a finger is painted as a finger: inside, outside (whole, gone)
TIPS={-1:((-702,576,-32),(-691,559,-18),(-695,539,-29),(-699,520,-26),(-733,596,-4)),1:((702,574,-14),(703,558,-22),(706,539,-25),(700.6,522.4,-22.7),(731,597,1))}
REACH=(((50,64),(78,96)),((54,70),(80,98)),((48,64),(76,94)),((32,44),(46,60)),((28,46),(32,50)))
SIZE=.96        # way over the surface (game) -> mm of the finished hand
def costume(): import costume as c; return c

def fields(h):
    """per point of the hands: how far it is painted as a finger (0..1), way from the tip (mm), direction across the finger and outwards (-1..1), which finger (0..4, 4 = thumb)"""
    P=h['pos'].astype(float); T=h['tris']; out=np.zeros((len(P),5)); n=normals(P,T)
    for sd,sg in((0,-1),(1,1)):
        t=T[h['part']==3+sd]; v=np.unique(t); D=np.array([ways(P,t,int(v[np.linalg.norm(P[v]-c,axis=1).argmin()])) for c in TIPS[sg]]); own=D.argmin(0); s=D.min(0)
        for i in range(5):
            k=v[own[v]==i]; S=np.arange(0,110,5.); C=np.array([np.median(P[k[np.abs(s[k]-a)<7]],0) if (np.abs(s[k]-a)<7).sum()>3 else [np.nan]*3 for a in S]); C=np.stack([fill_(C[:,j]) for j in range(3)],1)
            for _ in range(2): C[1:-1]=(C[:-2]+2*C[1:-1]+C[2:])/4
            along=unit(np.gradient(C,axis=0))
            if i<4: m=C[:12].mean(0); out_=np.cross(along,[0,1.,0]); out_=unit(out_*np.where(((C-m)*out_).sum(1)[:,None]<0,-1,1))
            else: out_=np.array([0,.8,.6]); out_=unit(out_-along*(along@out_)[:,None])                # the thumb lies on the index finger: its nail looks up and to the front
            side=unit(np.cross(along,out_)); side*=np.sign(side[:,1:2]+1e-9) if i<4 else 1; at=lambda A: np.stack([np.interp(s[k],S,A[:,j]) for j in range(3)],1); a,b=(n[k]*at(side)).sum(1),(n[k]*at(out_)).sum(1)
            # the end with the nail: places along one straight axis (they run evenly over the triangles, so the edge of the nail is a clean line; with the directions of the points it was ragged)
            ax_=unit(C[4]-C[0]); near=s[k]<34
            for _ in range(4): l=P[k]@ax_; l=l-l[near].min(); c0,c1=(P[k][near&(l>x)&(l<y)].mean(0) for x,y in((3,9),(15,22))); ax_=unit(c1-c0)      # the middle line of the last joint, whatever point the way was counted from
            ot=unit(out_[2]-ax_*(ax_@out_[2])); sd=np.cross(ax_,ot); sd=sd*np.sign(sd@side[2]); v0=P[k]-(c0+c1)/2; l=v0@ax_; l=l-l[near].min(); e=near&(l>3)&(l<16); R=np.percentile(np.abs(v0@sd)[e],92); Q=np.percentile((v0@ot)[e],92); on=(1-smooth(l,17,27))*(1-smooth(s[k],33,44))
            a=a+((v0@sd)/R-a)*on; b=b+((v0@ot)/Q-b)*on; m=near&(b>.3)&(np.abs(a)<.5)&(l<18); e_=(14.5,20.5) if i==4 else (12.,18.); on=(1-smooth(l,*e_))*(1-smooth(s[k],36,46)); way=l+(s[k]-l)*(1-on)-max(l[m].min()-1.5,0)*on      # only the nail: further back the edge of a glove follows the plane below
            if '-v' in __import__('sys').argv: print(f'   finger {i} side {sg:+d}: half width {R:.1f}, half depth {Q:.1f}, nail begins {way[m].min():.1f} mm behind the tip')
            # around the edge of a glove and the rings: the way is that of the plane across the finger that goes through the point (over the triangles it ran in steps, the edges were ragged)
            X=np.arange(0,70,.5); C_=np.stack([np.interp(X,S,C[:,j]) for j in range(3)],1)
            for _ in range(60): C_[1:-1]=(C_[:-2]+2*C_[1:-1]+C_[2:])/4
            A_=unit(np.gradient(C_,axis=0)); D_=((P[k][:,None]-C_[None])*A_[None]).sum(-1); z0=(D_[:,:-1]>0)&(D_[:,1:]<=0); at_=X[:-1]+.5*D_[:,:-1]/np.maximum(D_[:,:-1]-D_[:,1:],1e-6); far=np.where(z0,np.abs(at_-s[k][:,None]),1e9); j=far.argmin(1); ok=far.min(1)<14; flat=np.where(ok,at_[np.arange(len(k)),j],s[k]); O_=unit(np.stack([np.interp(X,S,out_[:,m]) for m in range(3)],1)); off=-((P[k]-C_[j])*O_[j]).sum(1); lim=(6.,8.) if i==3 else (13.,17.); way=way+(flat-s[k])*smooth(s[k],18,26)*(1-smooth(s[k],52,62))*(1-smooth(off,*lim)); way=np.where((i==3)&(s[k]>20),way+(np.maximum(way,40.)-way)*smooth(off,6.5,8.5),way)      # the plane also cuts the palm, on the inner side of the finger: not there
            print(f'   finger {i} side {sg:+d}: flat cuts, {int((~ok&(s[k]>20)&(s[k]<52)).sum())} points without one, moved by up to {np.abs(flat-s[k])[(s[k]>24)&(s[k]<52)].max():.1f} mm') if '-v' in __import__('sys').argv else None
            (p0,p1),(q0,q1)=REACH[i]; f=smooth(b,-.2,.4); lo,hi=p0+(q0-p0)*f,p1+(q1-p1)*f; out[k]=np.column_stack([(1-smooth((s[k]-lo)/(hi-lo),0,1))*(1-(i==3)*smooth(off,6.5,8.5)*smooth(s[k],20,26)),way,a,b,np.full(len(k),i)])
        rim=np.unique(t[(own[t]!=own[t[:,:1]]).any(1)]); out[rim,0]=0; e=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); w=out[:,0].copy(); deg=np.bincount(e.ravel(),minlength=len(P)); has=deg>0; deg=deg.clip(1)      # where two fingers meet, neither is painted as a finger
        for _ in range(2): g=np.zeros(len(P)); np.add.at(g,e[:,0],w[e[:,1]]); np.add.at(g,e[:,1],w[e[:,0]]); w=np.where(has,(w+g/deg)/2,w)
        w[rim]=0; out[v,0]=np.minimum(w,1)[v]
    return out

# ---- shape (Jason's, tools/costume.py at 49d5f40; open sleeve as Jack has it)
def split(z):
    """sleeve and its lining = arm, everything from the wrist on = hand"""
    p,t=z['pos'],z['tris']; part=z['part'].copy(); reg=z['reg'].copy(); fn=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])); C=p[t].mean(1); ax=np.abs(C[:,0]); lining=np.zeros(len(t),bool)
    def joined(k):
        T=t[k]; lab=np.arange(len(p))
        while True:
            new=lab.copy(); np.minimum.at(new,T.ravel(),np.repeat(lab[T].min(1),3)); new=new[new]
            if (new==lab).all(): return lab[T[:,0]]
            lab=new
    for sd in(0,1):
        k=np.nonzero(np.isin(part,(1+sd,3+sd))&(ax>CUFF-160))[0]; c=p[t[k[np.abs(ax[k]-CUFF)<9]]].reshape(-1,3).mean(0); v=C[k]-c; inn=(ax[k]<CUFF+16)&((v[:,1]*fn[k,1]+v[:,2]*fn[k,2])/np.maximum(np.hypot(v[:,1],v[:,2]),1)<-.02); l=k[inn]; r=joined(l); u,m=np.unique(r,return_counts=True); l=l[r==u[m.argmax()]]; rest=np.setdiff1d(k,l); r=joined(rest); hand=rest[r==r[ax[rest].argmax()]]
        was=part.copy(); part[k]=1+sd; part[hand]=3+sd; lining[l]=True; reg[np.nonzero(part!=was)[0]]+=40        # charts of their own for what changed sides
    return dict(z,part=part,reg=reg,lining=lining)

def body():
    """the body of the game with the rounder hands. z['game'] = as it was, for the places on the skin; z['src'] = triangle there"""
    z=split(dict(np.load(costume().CACHE/'body_female.npz'))); h=np.load(Path(__file__).with_name('hands_female.npz')); keep=np.nonzero(~np.isin(z['part'],(3,4)))[0]; n0=len(z['pos']); m=len(h['tris'])
    used=np.unique(z['tris'][keep]); d={tuple(v):i for i,v in zip(used,z['pos'][used].round(2))}; at=np.array([d.get(tuple(v),-1) for v in h['pos'].round(2)]); at=np.where(at<0,n0+np.arange(len(at)),at)        # points at the end of the lining belong to both
    t=np.concatenate([z['tris'][keep],at[h['tris']]]); use,t=np.unique(t,return_inverse=True); j=lambda a,b: np.concatenate([a,b])
    return dict(pos=j(z['pos'],h['pos'])[use],tris=t.reshape(-1,3),W=j(z['W'],h['W'])[use],light=j(np.ones(n0),h['light'])[use],hid=j(np.zeros(n0),h['hid'])[use],tip=j(np.zeros(n0),h['tip'])[use],grip=j(np.zeros((n0,5)),fields(h))[use],**{k:j(z[k][keep],h[k]) for k in('uvt','part','reg')},
        olduv=j(z['olduv'][keep],np.zeros((m,3,2))),lining=j(z['lining'][keep],np.zeros(m,bool)),src=j(keep,h['src']),game={k:z[k] for k in('pos','tris','uvt','part','reg')},use=use)

def places(cfg,b,*a):
    """places on the skin: the body as always (with the game's own hands, so nothing moves there); the rounder hands have charts of their own in the box that is kept free for hands (hands_female.npz: uvt = pixels in pack.HANDS)"""
    import pack; G=b['game']; q=G['pos'].astype(float).copy(); k=b['use']<len(q); q[b['use'][k]]=b['q'][k]; old=~np.isin(b['part'],(3,4)); show=np.where(np.isin(G['part'],(3,4)),G['part'],-1); show[b['src'][old]]=b.get('show',b['part'])[old]
    pl=pack.body(cfg,dict(G,q=q,show=show),*a); out=np.zeros((len(b['tris']),3,2)); out[old]=pl[b['src'][old]]; l,t,r,d=pack.HANDS; u=b['uvt'][~old]; assert u.min()>=0 and (u.reshape(-1,2).max(0)<=(r-l,d-t)).all(),'charts of the hands'; out[~old]=u+(l,t); return out

def hit(P,T,o,d):
    """how far the surface T lies from the points o in the directions d (nan = nowhere)"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; out=np.full(len(o),np.nan)
    for i,(q,r) in enumerate(zip(o,d)):
        h=np.cross(r,f); det=(e*h).sum(1); det=np.where(np.abs(det)<1e-9,1e-9,det); s=q-a; u=(s*h).sum(1)/det; g=np.cross(s,e); v=(g@r)/det; w=(f*g).sum(1)/det; k=(u>=-.01)&(v>=-.01)&(u+v<=1.01)&(w>0); out[i]=w[k].max() if k.any() else np.nan
    return out

def hands(cfg,o,z,q):
    """hands in their own size at the end of the fitted arms. A bare arm or a strap closes around the wrist; a sleeve stays open and as it was"""
    p,t,part=z['pos'],z['tris'],z['part']; cuff,s_=CUFF,HAND; cfg.wrist_={}; mid=lambda v: (v.min(0)+v.max(0))/2
    for sd,sg in((0,-1),(1,1)):
        T=t[part==3+sd]; hv=np.unique(T); av=np.setdiff1d(np.unique(t[part==1+sd]),hv); x=p[:,0]*sg; outer=np.setdiff1d(np.unique(t[(part==1+sd)&~z['lining']]),hv); tip=outer[x[outer]>cuff-26]; w=hv[(x[hv]>cuff-34)&(x[hv]<cuff-4)]; c0=mid(p[w]); a=mid(q[tip]); C=o.cols(np.arange(cuff+45,cuff+95,5.)*sg); C=C[np.isfinite(C).all(1)]; F=hv[(x[hv]>cuff+45)&(x[hv]<cuff+95)]; f0=(p[F,1].min()+p[F,1].max())/2
        y1=np.median(C.mean(1))+(c0[1]-f0)*s_ if len(C)>3 else a[1]; dy=a[1]+(y1-a[1])*smooth(x[hv],cuff-10,cuff+50); q[hv,0]=np.where(x[hv]>cuff,sg*(cuff+(x[hv]-cuff)*(1+s_)/2),p[hv,0]); q[hv,1]=dy+(p[hv,1]-c0[1])*s_; q[hv,2]=a[2]+(p[hv,2]-c0[2])*s_
        pic=o.cols(np.arange(cuff-22,cuff-4,3.)*sg); high=float(np.nanmedian(pic[:,1]-pic[:,0])); have=float(np.ptp(q[w,1])); hug=0. if hasattr(cfg,'skin_at') else 1.; cfg.wrist_[sg]=(hug,a[1],a[2])
        c=np.array([0,a[1],a[2]]); v=(q[av]-c)*[0,1,1]; r=np.linalg.norm(v,axis=1); d=v/np.maximum(r,1e-6)[:,None]; near=x[av]>cuff-95; isin=~np.isin(av,outer); r_=r.copy(); ax_=lambda lo,hi,i: np.column_stack([sg*np.clip(x[av[i]],lo,hi),np.full(len(i),a[1]),np.full(len(i),a[2])])
        if hug: i=np.nonzero(near)[0]; R=np.full(len(av),np.nan); R[i]=hit(q,T,ax_(cuff-6,cuff+14,i),d[i]); R=np.where(np.isfinite(R),R,r); to=np.where(isin,np.minimum(r,R-2.5),R+.7); r_=r+(to-r)*np.where(isin,1.,smooth(x[av],cuff-95,cuff-12))*near
        else: i=np.nonzero(isin&near)[0]; S=hit(q,t[(part==1+sd)&~z['lining']],ax_(-1e9,cuff-3,i),d[i]); r_[i]=np.where(np.isfinite(S),np.minimum(r_[i],S-3),r_[i])      # the lining never comes through the sleeve
        q[av]=c*[0,1,1]+q[av]*[1,0,0]+d*r_[:,None]
        print(f'hand {sg:+d}: arm {high:.0f} mm high in the picture, wrist {have:.0f} mm, closed {hug:.0f}, moved up {y1-a[1]:.1f} mm, lining {int((z["lining"]&(part==1+sd)).sum())} triangles')

# ---- paint
class Skin:
    """the outlines of the pictures, but of the bare skin alone: beside the cuff the picture shows its black inside below the hand"""
    def __init__(self,o,reg): self.o=o; self.reg=reg; self.px,self.py,self.h,self.s,self.x0=o.px,o.py,o.h,o.s,o.x0
    def cols(self,x,view='front'):
        P=self.reg.body[view]; D=P.data; M=P.mask&(D.sum(-1)>190)&(D[...,0]>D[...,2]*1.18); out=[]
        for p in np.rint(self.o.px(view,x)).astype(int).clip(0,M.shape[1]-1): q=np.nonzero(M[:700,p])[0]; q=q[q>150]; out.append([np.nan]*2 if len(q)<8 else self.reg.inv(view,'body',np.array([q.max()+.5,q.min()-.5])))
        return np.array(out)

def start(cfg,reg,o,b):
    """before the skin of the pictures is toned: where the hands begin and end in the pictures and on the model, and the rule for the wrist"""
    c_=costume(); gauss,fill=c_.gauss,c_.fill; q,t,part=b['q'],b['tris'],b['part']; cu=CUFF; M={}; so=getattr(cfg,'skin_at',None); cfg.skin_from={}; st_=getattr(cfg,'strap',None); cfg.strap_={(sg,v):float(abs(o.h(v,st_[sg,v]))-(cu-2)) if st_ else 0. for sg in(-1,1) for v in('front','back')}; print('strap: moved by',{k:round(x,1) for k,x in cfg.strap_.items()}) if st_ else None; o_=o; o=Skin(o,reg) if so else o
    for sd,sg in((0,-1),(1,1)):
        hv=q[np.unique(t[part==3+sd])]; x=hv[:,0]*sg; X=np.arange(cu-30,x.max(),4.); ext=np.array([[hv[np.abs(x-v)<7][:,1].min(),hv[np.abs(x-v)<7][:,1].max()] for v in X])
        for v in('front','back'):
            Y=np.arange(cu-60,cu+190,2.); C=o.cols(Y*sg,v); end=Y[np.isfinite(C[:,0])].max()-(3 if v=='front' else getattr(cfg,'back_end',7)); begin=float(abs(o.h(v,so[sg,v]))) if so else cu+cfg.strap_[sg,v]; cfg.skin_from[sg,v]=begin if so else -1e9; lo,hi=(fill(np.where((Y<end+(3 if v=='back' else -6))&(Y>=(begin+2 if so else -1)),C[:,i],np.nan)) for i in(0,1)); w_=lambda a,f_: gauss(f_(np.stack([np.pad(a,4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2); M[sg,v]=(begin,end,Y,w_(lo,np.max)+1.5,w_(hi,np.min)-1.5); print(f'hand {sg:+d} {v}: picture {begin:.0f}..{end:.0f} mm, model {cu:.0f}..{x.max():.0f}')
        M[sg]=(X,gauss(ext[:,0],2),gauss(ext[:,1],2),x.max())
    cfg.hem_at={sg:float(np.abs(q[np.unique(t[(part==1+sd)&~b['lining']])][:,0]).max()) for sd,sg in((0,-1),(1,1))}; print('sleeves end at',{k:round(v) for k,v in cfg.hem_at.items()})
    if so: cfg.sleeve_open={k:v-2 for k,v in cfg.skin_from.items()}      # the same for grip.Wrist, in mm
    cfg.hands_=M; cfg.hand_ends={(sg,v):(M[sg,v][0],M[sg,v][1],M[sg][3]) for sg in(-1,1) for v in('front','back')}; cfg.at_wrist=grip.Wrist(cfg,o,b,cu,c_.crossings,gauss,fill); cfg.at_wrist.column=lambda v,sg,a: a+cfg.strap_[sg,v]*smooth(a,cu-55,cu-18); o=o_; print('pictures of the body: pixels per mm',{v:round(float(o.s[v]),4) for v in('front','back')})

def heal(cfg,P,o):
    """the black gaps between the knuckles in the picture of the back of the hand take the skin around them: on the model there lies a finger (playerman's)"""
    from skin import fblur
    D=P.data.copy(); n=0
    for sg in(-1,1):
        c=int(cfg.skin_at[sg,'back']); I=slice(0,c) if c<P.w/2 else slice(c,P.w); y=int(o.py('back',cfg.wrist_[sg][1])); J=slice(y-70,y+70); a=D[J,I]; m=P.mask[J,I]; blur=lambda w,r: np.stack([fblur((a*w[...,None]).astype(np.float32),r)[...,i] for i in range(3)],-1)/np.maximum(fblur(np.repeat(w[...,None],3,-1).astype(np.float32),r),1e-3)
        hole=np.zeros(m.shape,bool); L=a.sum(-1)
        for _ in range(3): hole=m&(L<cfg.hand_holes*blur((m&~hole)*1.,9).sum(-1))
        for _ in range(2): e=np.pad(hole,1); hole=e[1:-1,1:-1]|e[:-2,1:-1]|e[2:,1:-1]|e[1:-1,:-2]|e[1:-1,2:]
        k=fblur(np.repeat(hole[...,None]*1.,3,-1).astype(np.float32),.8); k=np.maximum(k,hole[...,None]); D[J,I]=a+(blur((m&~hole)*1.,3)-a)*k; n+=int(hole.sum())
    print('back of the hands: holes filled,',n,'pixels'); P.data=D

def knuckles(cfg,reg,o,b):
    """the round holes of a glove over the knuckles: cut out of the picture from behind and laid on the four knuckles of the model, all at the same distance from the outer edge of the finger"""
    from skin import fblur
    K=cfg.knuckle; P=reg.body['back']; O=type('Copy',(),{})(); D0=P.data.copy(); k=float(o.s['back']); R=K['r']; D=P.data.copy(); m=P.mask; yy,xx=np.indices(m.shape); q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); cfg.holes_=[]
    old=P.data; full=fblur
    for sg in(-1,1):
        hole=np.zeros(m.shape,bool)
        for x,y in K[sg]: hole|=(xx-x)**2+(yy-y)**2<(R+1.5)**2
        w=(m&~hole)*1.; x0,x1=int(min(x for x,_ in K[sg])-40),int(max(x for x,_ in K[sg])+40); y0,y1=int(min(y for _,y in K[sg])-40),int(max(y for _,y in K[sg])+40); J,I=slice(max(y0,0),y1),slice(max(x0,0),x1); a=D0[J,I].astype(float); w=w[J,I]*(a.sum(-1)<260); bl=lambda v: np.stack([fblur(np.repeat(v[...,None],3,-1).astype(np.float32),5)[...,0]],-1)[...,0]; den=np.maximum(bl(w),1e-3); fill=np.stack([bl(a[...,i]*w)/den for i in range(3)],-1); D[J,I]=np.where(hole[J,I][...,None],fill,D0[J,I])
        T=t[part==3+(sg>0)]; v=np.unique(T); f=b['grip'][:,4]
        E=[]; Y=[]
        for i in range(4): me=v[(np.abs(f[v]-i)<.02)&(b['grip'][v,1]>34)&(b['grip'][v,1]<(62 if i<3 else 52))]; E.append(np.abs(q[me,0]).max()); tip=q[me[np.abs(q[me,0])>E[-1]-16]]; Y.append((tip[:,1].min()+tip[:,1].max())/2)
        Y=np.polyval(np.polyfit(np.arange(4),Y,1),np.arange(4))      # evenly one below the other
        for i,(x,y) in enumerate(K[sg]):
            at=E[i]-K['edge']; yc=Y[i]; o_=np.array([[sg*at,yc,-900.]]); d=hit(q,T,o_,np.array([[0,0,1.]])); T_=q[T]; c=None
            # the first surface from behind
            h=[]; e1,e2=T_[:,1]-T_[:,0],T_[:,2]-T_[:,0]; h_=np.cross([0,0,1.],e2); det=(e1*h_).sum(1); det=np.where(np.abs(det)<1e-9,1e-9,det); s_=o_-T_[:,0]; u_=(s_*h_).sum(1)/det; g_=np.cross(s_,e1); v_=g_[:,2]/det; w_=(e2*g_).sum(1)/det; ok=(u_>=0)&(v_>=0)&(u_+v_<=1); assert ok.any(),'no knuckle'; c=o_[0]+[0,0,w_[ok].min()]; near=v[np.linalg.norm(q[v]-c,axis=1)<9]; N=unit(n[near].mean(0)); ex=unit(np.array([1.,0,0])-N*N[0]); ey=np.cross(N,ex); ey*=np.sign(ey[1]); cfg.holes_.append((c,N,ex,ey,x,y)); print(f'knuckle {i} side {sg:+d}: {K["edge"]:.0f} mm from the edge, height {yc:.0f}')
    P.data=D.astype(old.dtype); S_=[1. if float(o.px('back',10.))>float(o.px('back',0.)) else -1.,1. if float(o.py('back',10.))>float(o.py('back',0.)) else -1.]
    import copy; Q=copy.copy(P); Q.data=D0; Z=copy.copy(P); Z.data=fblur(D0.astype(np.float32),2.2).clip(0,255).astype(D0.dtype)      # the middle softer: the creases of the knuckles stand in the picture as rings, enlarged they look like a target
    def lay(p,c):
        for m0,N,ex,ey,x,y in cfg.holes_:
            v=p-m0; i=np.nonzero((np.abs(v)<20).all(1))[0]
            if not len(i): continue
            v=v[i]; du,dv,dn=v@ex/K.get('size',1.),v@ey/K.get('size',1.),v@N; rad=np.hypot(du,dv)*k; on=(1-smooth(rad,R-.8,R+.3))*(np.abs(dn)<9); X_,Y_=x+S_[0]*du*k,y+S_[1]*dv*k; c[i]=mix(c[i],mix(Q(X_,Y_),Z(X_,Y_),1-smooth(rad,R-3.4,R-1.9)),on)
        return c
    return lay

def fingers(cfg,reg,o,sg,g):
    """colour of the points g=(weight, way, across, outwards, finger) of the hand on the side sg"""
    F=cfg.fist[sg]; P=reg.body['front']; s=g[:,1]*SIZE; thumb=g[:,4]>3.5; r=bend(g[:,2],g[:,3])*.9; k=o.s['front']; (i0,i1,h),(t0,t1,w)=F['roll'],F['thumb']; long=lambda a,b: np.linalg.norm(np.subtract(a,b))/k; Li=long(i0,i1)
    way=back_and_forth(np.maximum(s,3.),.5,Li-.5)
    if 'glove' in F: e=F['glove']; s=s/np.where((g[:,4]>2.5)&(g[:,4]<3.5),.8,1.); s=np.where(np.abs(g[:,4]-np.rint(g[:,4]))>.02,np.maximum(s,e+6),s); way=np.where(s<Li-.5,np.maximum(s,3.),back_and_forth(s,e+1.5,Li-.5))      # behind its edge the glove goes on
    c=strip(P,i0,i1,h,way,r,k); f0=smooth(g[:,3],-.1,.35); N=getattr(cfg,'nail_made',None)
    if N:       # drawn: a smooth oval in the colour of the picture, a little darker at its edge, one small light; the edge is about half a millimetre soft
        long_=np.where(thumb,N['long'][0],N['long'][1]); u=g[:,2]/N.get('wide',.5)/1.28; v=(s-N.get('from_tip',1.))/long_; d=(np.abs(u)**2.5+np.abs(2*v-1)**2.5)**.4; e=(1-d)*long_*.45; on=smooth(e,-.3,.35)*smooth(g[:,3],.08,.3); rgb=np.array(N['rgb'],float)*(1-.2*(1-smooth(e,-.2,1.1)))[:,None]*(1.04-.1*v.clip(0,1))[:,None]
        end=N.get('end',0.)*(1-smooth(v,.08,.22)); rgb=rgb+(np.array((250,232,218.))-rgb)*end[:,None]; gl=N.get('gloss',.2)*np.exp(-((u+.2)/.17)**2-((v-.42)/.17)**2); rgb=rgb+(255-rgb)*gl[:,None]
        c=c*(1-N.get('fold',.16)*np.exp(-((e+.55)/.5)**2)*smooth(g[:,3],0,.3))[:,None]; return mix(c,rgb,on)
    n_=F.get('nail',7.)/k; q=np.minimum(np.maximum(s*np.where(thumb,1.,1.4),.6),long(t0,t1)-1); nail=strip(P,t0,t1,w,q,r*F.get('wide',1.35),k,.92); n_=np.where(thumb,n_,n_/1.4); return mix(c,nail,f0*(1-smooth(s,n_+.6,n_+3.2)))

def ring(cfg,reg,o,sg,g,c):
    P=reg.body['front']; s=g[:,1]*SIZE; r=bend(g[:,2],g[:,3])*.95
    for R in getattr(cfg,'rings',()):
        if R['side']!=sg: continue
        (x0,y0),(x1,y1),h=R['pic']; of=(np.abs(g[:,4]-R['finger'])<.02)*1.; t=(s-R['at'])/R['wide']+.5; q=t.clip(.02,.98); on=smooth(t,-.06,.06)*(1-smooth(t,.94,1.06))*of*smooth(g[:,3],-.35,-.05); pic=P(x0+(x1-x0)*q,y0+(y1-y0)*q+(-1 if True else 1)*r.clip(-.96,.96)*h); c=mix(c,pic,on)
        thin=smooth(t,.2,.32)*(1-smooth(t,.68,.8))*of*(1-smooth(g[:,3],-.35,-.05)); c=mix(c,np.array(R.get('inside',(150,148,150)),float)*(.75+.35*np.cos((t-.5)*5))[:,None],thin)       # the band on the inner side of the finger
    return c

def shader(cfg,reg,o):
    """hands from the pictures: palm side and fingers from the front, back of the hand from behind, laid over the hand by its outline; every finger along its own length"""
    cu=CUFF; WR=cfg.at_wrist; M=cfg.hands_; so_={sg:(cfg.skin_at[sg,'front'] if hasattr(cfg,'skin_at') else -1e9*sg) for sg in(-1,1)}; free=getattr(cfg,'palm_free',.3); from_=getattr(cfg,'palm_from',.05)
    def shade(p,n,attr):
        x,y,z=p.T; ax=np.abs(x); out=[]; light,hid,tip=attr.T[:3]; near=np.zeros(len(p)); face=smooth(attr[:,8],-.2,.2)
        for v in('back','front'):
            c=np.zeros((len(p),3),np.float32)
            for sg in(-1,1):
                k=x*sg>0
                if not k.any(): continue
                X,lo,hi,last=M[sg]; start,end,Y,l,h=M[sg,v]; a=ax[k]; u=np.where(a>cu,start+(a-cu)*(end-start)/(last-cu),np.maximum(start+(a-cu),start) if hasattr(cfg,'skin_at') else WR.column(v,sg,a)); u=np.maximum(u,cfg.skin_from[sg,v])      # never the cloth of the cuff
                if v=='front': L=end-start; m=np.clip((free-from_)/max(.7-from_,.05),.5,1.); t=(u-start)/L; d=free-from_; t=np.where(t>from_,from_+d-np.abs((t-from_)*m%(2*d)-d),t); u=start+t*L      # the picture shows fingers and nails there: only its bare palm, up to twice as long, then to and fro (the fingers of the model are painted on their own)
                f=((y[k]-np.interp(a,X,lo))/np.maximum(np.interp(a,X,hi)-np.interp(a,X,lo),5)).clip(.02,.98); e=np.arctan2(n[k,1],np.abs(n[k,2])); e=(np.sin(e)*.25+e/(np.pi/2)*.75)*.955; f=f+((e*.5+.5)-f)*(1-smooth(a,cu-2,cu+34)); row=np.interp(u,Y,l)+f*(np.interp(u,Y,h)-np.interp(u,Y,l))
                if sg in WR.S: w_=1-smooth(a,cu+12,cu+34); r_,to=WR.row(v,sg,u,p[k]); row=row+(r_-row)*w_; near[k]=w_; face[k]+=(smooth(to,-.14,.14)-face[k])*w_*(1-smooth(a,cu+4,cu+18))
                PX,PY=o.px(v,u*sg),o.py(v,row); soft=getattr(cfg,'palm_soft',0.)*(v=='front'); c[k]=reg.body[v](PX,PY)
                if soft: c[k]+=soft*(sum(reg.body[v](np.where((PX+i-so_[sg])*sg>0,PX+i,PX),PY+j) for i,j in((-3,0),(3,0),(0,-3),(0,3),(2,2),(-2,-2),(2,-2),(-2,2)))/8-c[k])      # creases of the fist softer
            out.append(c)
        if any('glove' in F for F in cfg.fist.values()): k=smooth(np.abs(out[0].sum(-1)-out[1].sum(-1)),110,240); face=face+(smooth(face,.43,.57)-face)*k      # skin in one picture and leather in the other: a clean edge, no brown smear between them
        c=mix(out[0],out[1],face)
        if any('glove' in F for F in cfg.fist.values()): L=c.sum(-1); g_=np.minimum(L/3,44.); c=mix(c,np.column_stack([g_,g_,g_*1.02]),(1-smooth(L,200,330))*smooth(c[:,0]-c[:,2],5,14))      # the rim of the opening is dark brown in the picture and lies stretched over the base of the thumb: leather
        for sg in(-1,1):
            w=attr[:,3]
            if 'glove' in cfg.fist[sg]: s=attr[:,4]*SIZE; w=np.maximum(w,(attr[:,7]>2.98)*(attr[:,7]<3.02)*smooth(s,20,24)*(1-smooth(s,46,58))*(1-smooth(attr[:,6],-.2,.2)))      # inner side of the short little finger: glove up to the palm
            i=np.nonzero((x*sg>0)&(w>.003))[0]
            if len(i): c[i]=mix(c[i],ring(cfg,reg,o,sg,attr[i,3:],fingers(cfg,reg,o,sg,attr[i,3:])),w[i])
        if hasattr(cfg,'lay_'): c=cfg.lay_(p,c)
        return c*(1-getattr(cfg,'hand_shadow',.6)*(1-smooth(light,.1,.95))*(1-near))[:,None]
    return shade

def paint(cfg,reg,o,b,vi):
    if hasattr(cfg,'hand_holes') and hasattr(cfg,'skin_at'): heal(cfg,reg.body['back'],o)
    if hasattr(cfg,'knuckle'): cfg.lay_=knuckles(cfg,reg,o,b)
    t=b['tris'][np.isin(b['part'],(3,4))]; n=normals(b['q'],t); e=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); d=np.zeros(len(n)); np.add.at(d,e.ravel(),1.)       # a fold of the palm that looks backwards belongs to the front picture all the same (Sally: skin of the back of the hand in the glove)
    for _ in range(12): m=np.zeros_like(n); np.add.at(m,e[:,0],n[e[:,1]]); np.add.at(m,e[:,1],n[e[:,0]]); n=unit(n+m/np.maximum(d,1)[:,None]*2)
    return shader(cfg,reg,o),np.column_stack([b['light'][vi],b['hid'][vi],b['tip'][vi],b['grip'][vi],n[vi][:,2]])

def draw(atlas,name,uv,T,data,shade):
    """atlas.paint; the hands with nine points in every texel (nails and rings are 10 to 20 texels small: with one point their edges were ragged). Some charts of the hands lie a little over themselves: what lies in the light is painted last"""
    if name!='Hands': return atlas.paint(uv,T,data,shade)
    from project import fragments; T=T[np.argsort(data[T][...,6].mean(1),kind='stable')]
    for x,y,tri,s,w in fragments(uv,T):
        a,b,c=tri.T; e,f=uv[b]-uv[a],uv[c]-uv[a]; det=e[:,0]*f[:,1]-e[:,1]*f[:,0]; det=np.where(np.abs(det)<1e-6,1e6,det); val=0.
        for dx in(-1/3,0,1/3):
            for dy in(-1/3,0,1/3): s_,w_=(s+(dx*f[:,1]-dy*f[:,0])/det).clip(0,1),(w+(dy*e[:,0]-dx*e[:,1])/det).clip(0,1); k=np.maximum(s_+w_,1); s_,w_=s_/k,w_/k; d=data[a]*(1-s_-w_)[:,None]+data[b]*s_[:,None]+data[c]*w_[:,None]; val=val+shade(d[:,:3],unit(d[:,3:6]),d[:,6:])/9
        atlas.pixels[y,x,:val.shape[-1]]=val.clip(0,255).astype('uint8'); atlas.mask[y,x]=True

def cuff(b,q,s,tt,vi,f,N,attr):
    """sleeve and lining each with their own directions near the edge; the lining is marked by a negative height"""
    li=b['lining'][s][f//3]; ax=np.abs(q[vi][:,0]); N=N.copy()
    for i in(False,True): k=(li==i)&(ax>CUFF-14); N[k]=normals(q,tt[b['lining'][s]==i])[vi][k]
    attr=attr.copy(); attr[:,0]=np.abs(attr[:,0])*np.where(li,-1,1); return N,attr

def arms(cfg,reg,o,B,shade,paint):
    """around the arm shader of costume.py: dark lining; a bare arm goes over into the hand by the common rule of the wrist"""
    P=B or reg.body; dark=np.array(getattr(cfg,'lining',(34.,33.,35.)),float)*paint
    def f(p,n,attr):
        li=attr[:,0]<0; at=attr.copy(); at[:,0]=np.abs(at[:,0]); c=np.asarray(shade(p,n,at),float); ax=np.abs(p[:,0])
        E=getattr(cfg,'sleeve_at',None); k=ax>CUFF-70
        if E and k.any():       # the last columns of the cloth in the pictures come to lie on the edge of the sleeve (it reaches up to 16 mm beyond CUFF)
            sg=np.sign(p[k,0]); end=np.where(sg>0,cfg.hem_at[1],cfg.hem_at[-1]); go=smooth(ax[k]-end,-75,-4); d=[]
            for v in('back','front'): e=p[k].copy(); e[:,0]+=sg*go*(np.where(sg>0,abs(float(o.h(v,E[1,v]))),abs(float(o.h(v,E[-1,v]))))-end); d.append(np.asarray(shade(e,n[k],at[k]),float))
            c[k]=mix(*d,smooth(n[k,2],-.2,.2))
        if hasattr(cfg,'at_wrist') and not hasattr(cfg,'skin_at'):
            k=smooth(ax,CUFF-62,CUFF-46); i=np.nonzero(k>0)[0]
            if len(i): xf,yf,xb,yb,m=cfg.at_wrist.arm(cfg.hand_ends,p[i],(p[i,0],p[i,1],p[i,0],p[i,1],smooth(n[i,2],-.2,.2))); sg=np.sign(p[i,0]); a=ax[i]; mv=lambda v: np.where(sg>0,cfg.strap_[1,v],cfg.strap_[-1,v])*smooth(a,CUFF-55,CUFF-18)*sg*(a<=CUFF); xf,xb=xf+mv('front'),xb+mv('back'); c[i]=mix(c[i],mix(P['back'](o.px('back',xb),o.py('back',yb)),P['front'](o.px('front',xf),o.py('front',yf)),m),k[i])
            li=li&(ax<CUFF-8)
        return mix(c,dark[None].repeat(len(p),0),li*1.)
    return f

def light(cfg,name,p,N,hand): return N if name!='Arms' or hasattr(cfg,'skin_at') else grip.light(cfg,CUFF,p,N,hand)
