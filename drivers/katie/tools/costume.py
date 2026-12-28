"""Clothes and body: the game's body is fitted to the outlines of the body pictures and textured from them.
Upper charts (torso, arms, hands) go to the left square of the atlas, legs and shoes to the right one."""
from surface import *
import sys
import lady
CACHE=Path(__file__).resolve().parent/'cache'

def gauss(a,s):
    k=int(3*s)+1; w=np.exp(-.5*(np.arange(-k,k+1)/s)**2); w/=w.sum(); return np.convolve(np.pad(a,k,mode='edge'),w,'valid')

class Outline:
    """outlines of the pictures in world millimetres. Horizontal scale = one scale for the whole picture."""
    def __init__(self,reg):
        c=reg.c; self.reg=reg; self.s={}; self.x0={}
        for v in ('front','back','left'):
            m=c.marks[v]['y']; self.s[v]=(m['sole']-m['top'])/(c.world['top']-c.world['sole'])
        self.x0['front']=c.marks['front']['x']['centre']; self.x0['back']=c.marks['back']['x']['centre']; self.x0['left']=c.marks['left']['z']['toe']-c.world['toe']*self.s['left']
    def px(self,view,h): return self.x0[view]+self.s[view]*np.asarray(h)*(-1 if view=='back' else 1)
    def h(self,view,px): return (np.asarray(px)-self.x0[view])/self.s[view]*(-1 if view=='back' else 1)
    def py(self,view,y): return self.reg.map(view,'body',y)
    def rows(self,y,view='front'):
        """per height: left end, right end, and the gap in the middle (nan where there is none)"""
        M=self.reg.body[view].mask; out=[]
        for p in np.rint(self.py(view,y)).astype(int).clip(0,len(M)-1):
            q=np.nonzero(M[p])[0]
            if not len(q): out.append([np.nan]*4); continue
            c=int(self.x0['front']) if view=='front' else q.mean().astype(int); g=[np.nan]*2
            if view=='front' and not M[p,c-3:c+4].all():
                l=q[q<c]; r=q[q>c]
                if len(l) and len(r): g=[self.h(view,l.max()+.5),self.h(view,r.min()-.5)]
            out.append([self.h(view,q.min()-.5),self.h(view,q.max()+.5)]+g)
        return np.array(out)
    def cols(self,x,view='front'):
        """per place on the arm: lower and upper edge of the front (back) picture"""
        M=self.reg.body[view].mask; out=[]
        for p in np.rint(self.px(view,x)).astype(int).clip(0,M.shape[1]-1):
            q=np.nonzero(M[:700,p])[0]; q=q[q>150]; out.append([np.nan]*2 if not len(q) else self.reg.inv(view,'body',np.array([q.max()+.5,q.min()-.5])))
        return np.array(out)

CUFF=dict(male=716.,female=650.)
HAND=dict(male=.80,female=.95)       # size of the fists in the pictures against those of the game; the same for everybody: the men share one pair

def shoulder_line(o,x,view,w):
    """upper edge of shoulder and arm: upwards from inside the body to the first gap (loose strands of hair above it don't count)"""
    M=o.reg.body[view].mask; r0=int(o.py(view,w['shoulder']-30)); out=[]
    for p in np.rint(o.px(view,x)).astype(int).clip(0,M.shape[1]-1):
        r=r0
        while r>150 and M[r-1,p]: r-=1
        out.append(r)
    return o.reg.inv(view,'body',np.array(out)-.5)

def crossings(p,t,axis,other,levels,sel=None):
    """min and max of coordinate `other` where the surface crosses axis=level"""
    e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0)
    if sel is not None: e=e[sel[e].all(1)]
    a,b=p[e[:,0]],p[e[:,1]]; lo=[];hi=[]
    for l in levels:
        k=(a[:,axis]-l)*(b[:,axis]-l)<=0; d=b[k,axis]-a[k,axis]; f=np.where(abs(d)<1e-6,0,(l-a[k,axis])/np.where(abs(d)<1e-6,1,d)); v=a[k,other]+f*(b[k,other]-a[k,other]); lo.append(v.min() if len(v) else np.nan); hi.append(v.max() if len(v) else np.nan)
    return np.array(lo),np.array(hi)

def fill(a):
    i=np.arange(len(a)); ok=np.isfinite(a); return np.interp(i,i[ok],a[ok]) if ok.any() else np.zeros(len(a))

def wrists(z,cuff):
    """the sleeve of the game turns in at its end, and deep inside begins the hand. Told apart by what is connected and which way it faces (not by a cut at one
    place of the arm, which left a jagged edge): sleeve and its lining = arm, everything from the wrist on = hand. Same result for all characters of a gender"""
    p,t=z['pos'],z['tris']; part=z['part'].copy(); reg=z['reg'].copy(); fn=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])); C=p[t].mean(1); ax=np.abs(C[:,0]); lining=np.zeros(len(t),bool)
    def joined(k):
        T=t[k]; lab=np.arange(len(p))
        while True:
            new=lab.copy(); np.minimum.at(new,T.ravel(),np.repeat(lab[T].min(1),3)); new=new[new]
            if (new==lab).all(): return lab[T[:,0]]
            lab=new
    for sd in(0,1):
        k=np.nonzero(np.isin(part,(1+sd,3+sd))&(ax>cuff-160))[0]; c=p[t[k[np.abs(ax[k]-cuff)<9]]].reshape(-1,3).mean(0); v=C[k]-c; inn=(ax[k]<cuff+16)&((v[:,1]*fn[k,1]+v[:,2]*fn[k,2])/np.maximum(np.hypot(v[:,1],v[:,2]),1)<-.02); l=k[inn]; r=joined(l); u,m=np.unique(r,return_counts=True); l=l[r==u[m.argmax()]]; rest=np.setdiff1d(k,l); r=joined(rest); hand=rest[r==r[ax[rest].argmax()]]
        was=part.copy(); part[k]=1+sd; part[hand]=3+sd; lining[l]=True; ch=np.nonzero(part!=was)[0]; reg[ch]+=40        # charts of their own for what changed sides
    return dict(z,part=part,reg=reg,lining=lining)

def fit(cfg,reg,o,limit=34.):
    z=lady.body(); p=z['pos'].copy(); t=z['tris']; part=z['part']; J=kit.joints(cfg.gender)*1000; w=cfg.world
    vp=np.zeros(len(p),int); vp[t]=part[:,None]; q=p.copy(); hem,crotch,sole=w['hem'],w['crotch'],w['sole']; x,y,d=p.T
    sm=getattr(cfg,'outline_smooth',2.5)
    # heights of torso and legs: outer edge left and right, gap between the legs, depth
    Y=np.arange(sole+3,w['stripe'],4.); R=o.rows(Y); S=o.rows(Y,'left'); torso=(vp==0)|(vp>=5); body=np.isin(vp,(0,5,6))
    inner=np.abs(p[:,0])<abs(J[7][0])+60
    lo,hi=crossings(p,t,1,0,Y,body&inner); zl,zh=crossings(p,t,1,2,Y,body); g0=np.full(len(Y),0.); g1=g0.copy()
    L=vp==5; Rr=vp==6; _,a=crossings(p,t,1,0,Y,L); b,_=crossings(p,t,1,0,Y,Rr)
    seg=[Y<hem-2,Y>=hem-2]
    def clean(v): 
        v=fill(v); return np.concatenate([gauss(v[s],sm) for s in seg])
    tl,tr,tg0,tg1=(clean(R[:,i]) if i<2 else R[:,i] for i in range(4)); lo,hi,zl,zh=map(clean,(lo,hi,zl,zh)); sl,sr=clean(S[:,0]),clean(S[:,1])
    f=lambda v,yy: np.interp(yy,Y,v)
    k=body&inner; upper=1-smooth(y,w['bottom']-70,w['bottom']+15)
    dx=np.where(x>0,x/np.maximum(f(hi,y),20)*(f(tr,y)-f(hi,y)),x/np.minimum(f(lo,y),-20)*(f(tl,y)-f(lo,y)))
    # legs: inner edge to the gap, outer edge to the outline
    for s,e_in,e_out,ti,to in((Rr,b,hi,tg1,tr),(L,a,lo,tg0,tl)):
        ei=clean(e_in); tt=np.where(np.isfinite(ti),ti,ei); c=Y<crotch-25; tt=np.where(c,gauss(fill(np.where(c,tt,np.nan)),sm*1.5),ei); yy=y[s]; u=(x[s]-f(ei,yy))/np.where(abs(f(e_out,yy)-f(ei,yy))<5,5,f(e_out,yy)-f(ei,yy)); tgt=f(tt,yy)+u*(f(to,yy)-f(tt,yy)); legw=smooth(yy,crotch-5,crotch-60); dx[s]=mix(dx[s,None],(tgt-x[s])[:,None],legw)[:,0]
    q[k,0]+=np.clip(dx,-limit,limit)[k]*np.where(vp[k]==0,upper[k],1)
    u=(d-f(zl,y))/np.maximum(f(zh,y)-f(zl,y),20); dz=f(sl,y)+u*(f(sr,y)-f(sl,y))-d; fade=1-smooth(y,w['stripe']-60,w['stripe']); q[k,2]+=np.clip(dz,-limit,limit)[k]*fade[k]
    # collar: outline of the front and the side picture above the shoulders
    if getattr(cfg,'collar_fit',True) and not getattr(cfg,'no_collar',False):
        C0,C1=cfg.collar; CM=getattr(cfg,'collar_move',(.7,28)); yc=np.arange(C0,C1,3.); k=(y>C0)&(np.abs(x)<200); rf,rs=o.rows(yc),o.rows(yc,'left'); a0,a1=crossings(p,t,1,0,yc); b0,b1=crossings(p,t,1,2,yc); e=lambda v: np.interp(y[k],yc,gauss(fill(v),3)); fin=smooth(y[k],C0,C0+25)
        if hasattr(cfg,'collar_size'):
            # the hair hides the collar in the pictures: half width and depth (back, front) at the lower and upper edge, given
            h=(yc-C0)/(C1-C0); (w0,w1),(z0,z1),(f0,f1)=cfg.collar_size; rf=np.column_stack([-(w0+(w1-w0)*h),w0+(w1-w0)*h]); rs=np.column_stack([z0+(z1-z0)*h,f0+(f1-f0)*h])
        rx=np.where(x[k]>0,e(rf[:,1])/np.maximum(e(a1),20),e(rf[:,0])/np.minimum(e(a0),-20)).clip(CM[0],1.35); q[k,0]+=(x[k]*(rx-1)).clip(-CM[1],CM[1])*fin
        u=(d[k]-e(b0))/np.maximum(e(b1)-e(b0),20); q[k,2]+=(e(rs[:,0])+u*(np.minimum(e(rs[:,1]),e(b1)+15)-e(rs[:,0]))-d[k]).clip(-22,22)*fin
    # arms: the section is scaled to the edges of the sleeve or arm; the shoulder line follows the upper edge
    for sg in(-1,1):
        X=np.arange(cfg.neck_edge,w['wrist']+2,4.)*sg; C=o.cols(X); m0,m1=crossings(p,t[~(np.isin(part,(3,4))|z['lining'])],0,1,X,y>w['bottom']-120); c0,c1=(gauss(fill(C[:,i]),sm) for i in(0,1)); m0,m1=(gauss(fill(v),sm) for v in(m0,m1)); a=np.abs(X); s=(x*sg>cfg.neck_edge)&(y>w['bottom']-120)&~np.isin(vp,(5,6)); g=lambda v: np.interp(np.abs(x[s]),a,v); arm=smooth(np.abs(x[s]),w['armpit']-5,w['armpit']+45)
        cm,ct=(g(m0)+g(m1))/2,(g(c0)+g(c1))/2; r=((g(c1)-g(c0))/np.maximum(g(m1)-g(m0),10)).clip(.55,1.5); axis=np.interp(np.abs(x[s]),[abs(J[7][0]),abs(J[8][0]),w['wrist']],[J[7][2],J[8][2],J[8][2]])
        dy=ct+(y[s]-cm)*r-y[s]; top=(g(c1)-g(m1)).clip(-60,30)*smooth(y[s],g(m1)-110,g(m1)); q[s,1]+=np.clip(mix(top[:,None],dy[:,None],arm)[:,0],-60,limit)*smooth(np.abs(x[s]),cfg.neck_edge,cfg.neck_edge+28); q[s,2]+=(d[s]-axis)*(r-1)*arm
    lady.hands(cfg,o,z,q)
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    return dict(z,q=q,vp=vp)

def along(P,T,o,d):
    """how far the surface T lies from the points o in the directions d (nan = nowhere)"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; out=np.full(len(o),np.nan)
    for i,(q,r) in enumerate(zip(o,d)):
        h=np.cross(r,f); det=(e*h).sum(1); det=np.where(np.abs(det)<1e-9,1e-9,det); s=q-a; u=(s*h).sum(1)/det; g=np.cross(s,e); v=(g@r)/det; w=(f*g).sum(1)/det; k=(u>=-.01)&(v>=-.01)&(u+v<=1.01)&(w>0); out[i]=w[k].max() if k.any() else np.nan
    return out

def hands(cfg,o,z,q):
    """hands in their own size at the end of the fitted arms (they used to be squeezed with the sleeve). A bare arm, a band or a watch closes around the wrist; a sleeve stays open"""
    p,t,part=z['pos'],z['tris'],z['part']; cuff,s_=CUFF[cfg.gender],HAND[cfg.gender]; cfg.wrist_={}
    for sd,sg in((0,-1),(1,1)):
        T=t[part==3+sd]; hv=np.unique(T); av=np.setdiff1d(np.unique(t[part==1+sd]),hv); x=p[:,0]*sg; outer=np.unique(t[(part==1+sd)&~z['lining']]); outer=np.setdiff1d(outer,hv); tip=outer[x[outer]>cuff-26]; w=hv[(x[hv]>cuff-34)&(x[hv]<cuff-4)]; mid=lambda v: (v.min(0)+v.max(0))/2; c0=mid(p[w]); a=mid(q[tip]); X=np.arange(cuff+45,cuff+95,5.)*sg; C=o.cols(X); C=C[np.isfinite(C).all(1)]; F=hv[(x[hv]>cuff+45)&(x[hv]<cuff+95)]; f0=(p[F,1].min()+p[F,1].max())/2
        y1=np.median(C.mean(1))+(c0[1]-f0)*s_ if len(C)>3 else a[1]; dy=a[1]+(y1-a[1])*smooth(x[hv],cuff-10,cuff+50); q[hv,0]=np.where(x[hv]>cuff,sg*(cuff+(x[hv]-cuff)*(1+s_)/2),p[hv,0]); q[hv,1]=dy+(p[hv,1]-c0[1])*s_; q[hv,2]=a[2]+(p[hv,2]-c0[2])*s_
        pic=o.cols(np.arange(cuff-22,cuff-4,3.)*sg); high=float(np.nanmedian(pic[:,1]-pic[:,0])); have=float(np.ptp(q[w,1])); hug=float(1-smooth(np.array(high/have),1.25,1.45)); cfg.wrist_[sg]=(hug,a[1],a[2])
        c=np.array([0,a[1],a[2]]); v=(q[av]-c)*[0,1,1]; r=np.linalg.norm(v,axis=1); d=v/np.maximum(r,1e-6)[:,None]; org=np.column_stack([sg*np.clip(x[av],cuff-6,cuff+14),np.full(len(av),a[1]),np.full(len(av),a[2])]); near=x[av]>cuff-95; R=np.full(len(av),np.nan); R[near]=along(q,T,org[near],d[near]); isin=~np.isin(av,outer); R=np.where(np.isfinite(R),R,r); to=np.where(isin,np.minimum(r,R-2.5),R+.7); k=hug*np.where(isin,1.,smooth(x[av],cuff-95,cuff-12))*near; r_=r+(to-r)*k
        if hug<1: s=np.nonzero(isin&near)[0]; S=along(q,t[(part==1+sd)&~z['lining']],np.column_stack([sg*np.minimum(x[av[s]],cuff-3),np.full(len(s),a[1]),np.full(len(s),a[2])]),d[s]); r_[s]=np.minimum(r_[s],np.where(np.isfinite(S),mix((S-3)[:,None],r_[s][:,None],hug*np.ones(len(s)))[:,0],r_[s]))      # the lining never comes through the sleeve
        q[av]=c*[0,1,1]+q[av]*[1,0,0]+d*r_[:,None]
        print(f'hand {sg:+d}: arm {high:.0f} mm high in the picture, wrist {have:.0f} mm, closed {hug:.1f}, lining {int((z["lining"]&(part==1+sd)).sum())} triangles')

FLAT={ # tops without a collar: per angle (0 = front, 180 = back) where the old collar starts, where shirt or skin meets the neck, radius of the neck
 'male':dict(yb=(418,425,456,462,462),h=(420,436,474,482,484),r=(50,53,57,54,50)),'female':dict(yb=(594,600,626,620,608),h=(596,606,641,643,640),r=(54,52,49,52,54))}

def flatten(cfg,q,p,t,vp):
    """no_collar: the wall of the old collar becomes the slope from the shoulder to the neck"""
    F=FLAT[cfg.gender]; o=getattr(cfg,'no_collar'); o=o if isinstance(o,dict) else {}; nz=cfg.world.get('neckz',0.); A=(0,45,90,135,180); x,y,z=p[:,0],p[:,1],p[:,2]-nz; a=np.degrees(np.arctan2(np.abs(x),z)); r=np.hypot(x,z)+1e-3
    yb,h,R=(np.interp(a,A,o.get(k,F[k])) for k in('yb','h','r')); n=normals(p,t); inward=(x*n[:,0]+z*n[:,2])/r<-.15; k=np.isin(vp,(0,5,6))&(r<135)&(y>cfg.collar[0]-60)
    wall=k&~inward&(y>yb); u=smooth(y-yb,0,np.array(30.)); r2=mix(np.minimum(r,104)[:,None],(R-9)[:,None],u)[:,0]; y2=yb+(h-yb)*u; dy=q[:,1]-p[:,1]
    inn=k&inward&(r<100); r2=np.where(inn,R-16,r2); y2=np.where(inn,np.minimum(y,h-14),y2); s=wall|inn; out=q.copy(); out[s,0]=(x/r*r2)[s]; out[s,2]=(z/r*r2+nz)[s]; out[s,1]=(y2+np.minimum(dy,0)*(1-u))[s]; return out

def neckline(cfg,reg,o):
    """height -> how far the bare neck reaches to both sides in the front picture (mm), from the colours"""
    A=reg.body['front'].data[...,:3].astype(float); C0,C1=cfg.collar; Y=np.arange(C0-60,C1+12,2.); ref=int(np.rint(o.py('front',C1-20))); c=int(o.x0['front']); skin=np.median(A[ref-6:ref+7,c-12:c+13].reshape(-1,3),0); ch=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30)
    out=[]
    for r in np.rint(o.py('front',Y)).astype(int):
        d=np.abs(ch(A[r-1:r+2].mean(0))-ch(skin)).sum(-1)+np.abs(A[r-1:r+2].mean((0,2))-skin.mean())/900; ok=d<.13; e=[]
        for sg in(-1,1):
            i=0; miss=0
            while miss<6 and i<200: i+=1; miss=0 if ok[c+sg*i] else miss+1
            e.append((i-miss)/o.s['front'] if i-miss>3 else 0.)
        out.append(e)
    out=np.array(out); return Y,gauss(out[:,0],2),gauss(out[:,1],2)

def ridge(cfg,b,X,y0,near=0.):
    """top of the shoulders of the fitted body: height, depth of the ridge, and how far front and back lie from it `y0` mm further down"""
    q,vp=b['q'],b['vp']; s=vp<3; x,y,z=np.abs(q[s,0]),q[s,1],q[s,2]; R=[]
    for v in X:
        k=np.abs(x-v)<13
        if k.sum()<4: R.append([np.nan]*4); continue
        t=y[k].max(); zr=z[k][y[k]>t-4].mean(); lv=k&(np.abs(y-(t-y0))<(near or 24)); f=lv&(z>zr); r=lv&(z<=zr)
        if near: R.append([t,zr,np.percentile(z[f],70)-zr if f.any() else np.nan,zr-np.percentile(z[r],30) if r.any() else np.nan]); continue
        R.append([t,zr,(z[f].max()-zr) if f.any() else np.nan,(zr-z[r].min()) if r.any() else np.nan])
    R=np.array(R); return [gauss(fill(R[:,i]),2) for i in range(4)]

def smoother(p,t,n,rounds=8):
    """directions of the surface without its small bumps: they decide which picture speaks, so that the border between two pictures is a clean line"""
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); m=k.max()+1; T=k[t]; e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); e=np.r_[e,e[:,::-1]]; v=np.zeros((m,3)); np.add.at(v,k,n); v=unit(v); c=np.bincount(e[:,0],minlength=m)
    for _ in range(rounds): v=unit(v+np.stack([np.bincount(e[:,0],v[e[:,1],i],m) for i in range(3)],1)/np.maximum(c,1)[:,None])
    return v[k]

def piping(cfg,reg,o):
    """side_join=(from, to, to in front) in mm: the yellow piping beside the red side stripe in all three pictures, and where the one of front and back lies on the body.
    The side picture is then shifted so that its two lines fall on those, otherwise the stripe is there twice"""
    if hasattr(cfg,'piping_'): return cfg.piping_
    b=cfg.fitted_[1]; T=b['q'][b['tris'][b['part']==0]]; r=np.random.default_rng(0); f=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); a=np.linalg.norm(f,axis=1); i=r.choice(len(T),200000,p=a/a.sum()); u=r.random((len(i),2)); u=np.where(u.sum(1,keepdims=True)>1,1-u,u); P=T[i,0]+(T[i,1]-T[i,0])*u[:,:1]+(T[i,2]-T[i,0])*u[:,1:]; N=f[i]
    Y=np.arange(*cfg.side_join[:2],3.); smooth_=lambda v: gauss(fill(np.array(v)),1.5)
    def line(v,h,y):
        c=reg.body[v](o.px(v,h),o.py(v,np.full(len(h),y))); k=(c[:,0]>140)&(c[:,1]>.55*c[:,0])&(c[:,2]<.45*c[:,1])
        if not k.any(): return np.nan
        i=int(k.argmax()); return h[i:i+int(np.argmin(np.r_[k[i:],False]))].mean()
    out=dict(Y=Y,rear=smooth_([line('left',np.arange(-220.,200,.5),y) for y in Y]),fore=smooth_([line('left',np.arange(220.,-200,-.5),y) for y in Y])); H=np.arange(75.,215,.5)
    for sg in(-1,1):
        for v,e in(('back',-1),('front',1)):
            X=smooth_([line(v,H*sg,y) for y in Y])*sg; Z=[]
            for x,y in zip(X,Y): k=(np.abs(P[:,1]-y)<7)&(np.abs(P[:,0]*sg-x)<5)&(N[:,2]*e>0); Z.append(np.median(P[k,2]) if k.sum()>3 else np.nan)
            out[v,sg]=(X,smooth_(Z))
    print('piping: side picture',out['rear'][::20].round(),out['fore'][::20].round(),'body',{k:(v[0][::20].round().tolist(),v[1][::20].round().tolist()) for k,v in out.items() if isinstance(k,tuple)}); cfg.piping_=out; return out

def stripe(cfg,reg):
    """band_strip=dict(edge=[(x,y),...] outer edge of the yellow line in head_left.png from the collar down, yellow=width of it in mm, wide=mm of red that can be used, red=share of the red of the body pictures): the stripe with
    its seams and grain, straightened -> (f(mm along, mm from the outer edge inwards) -> colours, width of the yellow line)"""
    from skin import read
    b=cfg.band_strip; I=np.asarray(Image.open(cfg.root/'head_left.png').convert('RGB').resize((1254,1254),Image.LANCZOS)).astype(np.float32); mm=float(np.abs(cfg.scale[0])); E=np.array(b['edge'],float); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(E,axis=0),axis=1))]*mm; d=unit((E[-1]-E[0])[None])[0]; n=np.array([-d[1],d[0]]); n*=-np.sign(n[1]); y=b.get('yellow',7.); w=b.get('wide',20.); L=l[-1]
    def f(t,u): t=L-np.abs(np.mod(t,2*L)-L); u=np.where(u>w,w-6+np.abs(np.mod(u-w,12)-6),u); e=np.column_stack([np.interp(t,l,E[:,k]) for k in(0,1)])+n[None]*(u/mm)[:,None]; return read(I,e[:,0],e[:,1])
    t,u=(q.ravel() for q in np.meshgrid(np.linspace(2,L-2,40),np.linspace(y+3,w-1,12))); red=np.median(f(t,u),0); B=reg.body['back'].data[...,:3].reshape(-1,3); k=(B[:,0]>170)&(B[:,1]<70)&(B[:,2]<70); to=np.median(B[k],0) if k.sum()>200 else red; g=(red*(1-b.get('red',.5))+to*b.get('red',.5)+6)/(red+6); print('stripe from head_left: red',red.round(),'body pictures',to.round()); return (lambda t,u: (lambda c: mix(c,(c*g).clip(0,255),smooth(u,y-.5,y+.7)))(f(t,u))),y

def plain(c,far):
    """below the yellow line: leather without the coloured fringe of the picture"""
    l=c.mean(-1,keepdims=True); k=((c[:,2]-c[:,0]>8)|((c[:,0]>1.5*c[:,2]+12)&(far>3.5)))[:,None]; return np.where(k,np.minimum(l,46.),c)

def place(p,e):
    """where the line lies on the surface (height, depth) and the direction across it, up the shoulder; e = 1 front, -1 back"""
    m=np.median(p[:,1:],0); q=p[:,1:]-m; w,V=np.linalg.eigh(q.T@q); t=V[:,1]; return np.r_[m,t*np.sign(t@np.array([1.,-.6*e]))]

def band(cfg,reg,o):
    """shoulder_band=(from, to) in mm from the middle: the stripe over the shoulder, drawn from its edges. The yellow line of front and back picture is followed from the collar to the sleeve, evened out and laid
    on the body where the pictures see it (on the sleeve where arm_shader puts it); between the lines lies the red of the pictures. Returns f(points, plates, colours) -> colours"""
    if hasattr(cfg,'band_'): return cfg.band_
    b=cfg.fitted_[1]; q,t,part=b['q'],b['tris'],b['part']; T=q[t[np.isin(part,(0,1,2))&~b['lining']]]; r=np.random.default_rng(1); fn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); a=np.linalg.norm(fn,axis=1); i=r.choice(len(T),900000,p=a/a.sum()); u=r.random((len(i),2)); u=np.where(u.sum(1,keepdims=True)>1,1-u,u); P=T[i,0]+(T[i,1]-T[i,0])*u[:,:1]+(T[i,2]-T[i,0])*u[:,1:]; N=unit(fn[i]); k=(np.abs(P[:,0])>50)&(np.abs(P[:,0])<max(330,cfg.shoulder_band[1]+24))&(N[:,1]>-.2)&(P[:,1]>cfg.world['shoulder']-60); P,N=P[k],N[k]
    lo,hi=cfg.shoulder_band; X=np.arange(56.,max(322,hi+16),4.); g_=lambda v,s: gauss(fill(np.array(v,float)),s); E={}
    for sg in(-1,1):
        near=[np.nonzero(np.abs(P[:,0]*sg-x)<5)[0] for x in X]; e_=getattr(cfg,'band_even',(3,4,5)); RT=g_([np.percentile(P[k,1],99.5) for k in near],e_[0]); RZ=g_([P[k][P[k,1]>np.percentile(P[k,1],97),2].mean() for k in near],e_[1]); m0,m1=crossings(q,t[~(np.isin(part,(3,4))|b['lining'])],0,1,X*sg,q[:,1]>cfg.world['bottom']-120); h_,c_=(m1-m0)/2,(m1+m0)/2; E[sg]=(RT,RZ)
        for v,e in(('front',1),('back',-1)):
            Y=np.full(len(X),np.nan); M=reg.body[v].mask; A=reg.body[v].data; S=[]
            for j,x in enumerate(X):
                p=int(np.rint(o.px(v,x*sg))); y0=int(o.py(v,RT[j]+14)); C=A[y0:y0+60,p,:3].astype(float); w=M[y0:y0+60,p]&(C[:,0]>150)&(C[:,1]>.6*C[:,0])&(C[:,2]<.4*C[:,1])
                if w.sum()>=2: n0=int(w.argmax()); n1=n0+int(np.argmin(np.r_[w[n0:],False])); Y[j]=float(o.reg.inv(v,'body',np.array([y0+(n0+n1-1)/2]))[0])
            ok=np.isfinite(Y); med=np.array([np.nanmedian(Y[max(j-4,0):j+5]) if ok[max(j-4,0):j+5].any() else np.nan for j in range(len(Y))]); Y[np.abs(Y-med)>7]=np.nan; x0=X[np.isfinite(Y)].min(); Y=g_(Y,2.5); G=np.full((len(X),4),np.nan)
            for j,k in enumerate(near):
                k=k[(P[k,2]-RZ[j])*e>0]; s=np.abs(P[k,2]-RZ[j])+np.maximum(RT[j]-P[k,1],0); th=np.arctan2(N[k,1],np.abs(N[k,2])); arm=c_[j]+h_[j]*(.25*np.sin(th)+.75*th/(np.pi/2))*.955; f=smooth(X[j],200.,240.); yy=P[k,1]*(1-f)+arm*f; hit=np.abs(yy-Y[j])<4; G[j]=place(P[k][np.abs(yy-Y[j])<7],e) if hit.sum()>20 else np.nan; S.append(np.median(s[hit]) if hit.sum()>5 else np.nan)
            H=np.zeros(len(X))
            for j,x in enumerate(X):
                C=A[max(int(o.py(v,Y[j]+16)),0):int(o.py(v,Y[j]+4)),int(np.rint(o.px(v,x*sg))),:3].astype(float); H[j]=((C[:,0]>120)&(C[:,1]<.5*C[:,0])&(C[:,2]<.5*C[:,0])).mean() if len(C) else 0
            x1=x0; good=(H>.9)&(X>=x0); x0=X[next((j for j in range(len(X)-3) if good[j:j+4].all()),int(np.argmax(X>=x0)))]
            S=g_(S,e_[2]); G=np.stack([g_(np.where(np.abs(G[:,i]-np.array([np.nanmedian(G[max(j-5,0):j+6,i]) if np.isfinite(G[max(j-5,0):j+6,i]).any() else np.nan for j in range(len(X))]))<(8,8,.4,.4)[i],G[:,i],np.nan),getattr(cfg,'band_line',5.)) for i in range(4)],1); 
            path=getattr(cfg,'band_path',{}).get(v)      # the course of the line seen from above (|x|, depth): seen along the arm a bulge over the armhole looks like the outline of a map
            if path:
                a_=np.array(path,float); go=smooth(a_[-1,0]-X,0,40); z_=np.interp(X,a_[:,0],a_[:,1])*go+G[:,1]*(1-go); h_=g_([np.percentile(P[k[np.abs(P[k,2]-z_[j])<4],1],90) if (np.abs(P[k,2]-z_[j])<4).sum()>12 else np.nan for j,k in enumerate(near)],4.); D_=np.array([(np.percentile(P[k[np.abs(P[k,2]-z_[j]+e*5)<3],1],90)-np.percentile(P[k[np.abs(P[k,2]-z_[j]-e*5)<3],1],90))/10 if min((np.abs(P[k,2]-z_[j]+e*5)<3).sum(),(np.abs(P[k,2]-z_[j]-e*5)<3).sum())>8 else np.nan for j,k in enumerate(near)]); D_=g_(D_,8.); n_=np.hypot(D_,1.); G=np.column_stack([h_*go+G[:,0]*(1-go),z_,(D_/n_)*go+G[:,2]*(1-go),(-e/n_)*go+G[:,3]*(1-go)])
            E[sg,v]=(Y,S,x0,x1,G); print(f'band {v} {sg:+d}: line seen from {x0:.0f} mm on, height',Y[::10].round(),'away from the ridge',S[::10].round())
    strip=stripe(cfg,reg) if hasattr(cfg,'band_strip') else None
    def paint(p,B,c):
        ax=np.abs(p[:,0]); wx=smooth(ax,lo,lo+8)*(1-smooth(ax,hi-22,hi)); on=np.nonzero((wx>0)&(p[:,1]>cfg.world['shoulder']-70))[0]
        if not len(on): return c
        x,y,z=p[on].T; ax=ax[on]; sg=np.where(x>0,1,-1); at=lambda f_: np.where(sg>0,np.interp(ax,X,f_(1)),np.interp(ax,X,f_(-1))); RT,RZ=at(lambda s: E[s][0]),at(lambda s: E[s][1]); s=np.abs(z-RZ)+np.maximum(RT-y,0); C=[]; W=[]
        for v in('back','front'):
            Y,S,x0=(at(lambda q_: E[q_,v][0]),at(lambda q_: E[q_,v][1]),np.where(sg>0,E[1,v][2],E[-1,v][2])); G=[at(lambda q_,i=i: E[q_,v][4][:,i]) for i in range(4)]; far=(-((y-G[0])*G[2]+(z-G[1])*G[3])/np.maximum(np.hypot(G[2],G[3]),.3)) if hasattr(cfg,'band_line') else s-S; d=far*.55; inn=np.maximum(-d,0); r_=np.where(inn>13,7+np.abs(np.mod(inn-13,12)-6),inn); x1=np.where(sg>0,E[1,v][3],E[-1,v][3]); l0=130. if v=='front' else x1+14; xl=np.where(ax<l0,l0+12-np.abs(np.mod(l0-ax,24)-12),ax); Yl=np.where(sg>0,np.interp(xl,X,E[1,v][0]),np.interp(xl,X,E[-1,v][0])); line=B[v](o.px(v,sg*xl),o.py(v,Yl-np.maximum(d,0)+np.minimum(inn,7))); line=line if hasattr(B[v],'z') or not hasattr(cfg,'band_line') else plain(line,far)
            bx=np.where(sg>0,E[1,'back'][2],E[-1,'back'][2]); xm=np.maximum(ax,bx+np.abs(np.mod(bx-ax,80)-40)); Ym=np.where(sg>0,np.interp(xm,X,E[1,'back'][0]),np.interp(xm,X,E[-1,'back'][0])); red=B['back'](o.px('back',sg*xm),o.py('back',Ym+r_))
            if v=='front': k_=smooth(ax,x0+2,x0+14)*(1-smooth(inn,7,12)); red=mix(red,B[v](o.px(v,sg*np.maximum(ax,x0)),o.py(v,Y+r_)),k_)
            C.append(mix(line,red,smooth(inn,4.5,6.5)))
            if strip: g_=smooth(ax,165,205); u_=(-far*.85 if hasattr(cfg,'band_line') else (S-s)*.8*g_+(y-Y)*1.45*(1-g_))+strip[1]/2; cl_=getattr(cfg,'band_clean',None) and not hasattr(B[v],'z'); C[-1]=mix(plain(C[-1],np.full(len(u_),99.)) if cl_ else C[-1],strip[0](ax,u_)*(not hasattr(B[v],'z')),smooth(u_,-.45,.1) if cl_ else smooth(u_,-4.5,-2.5))      # B with z: heights are read, not colours; the stripe is flat
            if strip and getattr(cfg,'band_clean',None) and not hasattr(B[v],'z'):      # the edges of the photographed stripe waver by a millimetre; seen along the arm all wavers lie over each other as a frayed rim. Colour and grain stay, the edges are drawn
                q_=C[-1]; l_=q_.mean(-1); yel,red_=(np.array(k,float) for k in cfg.band_clean); yw=strip[1]; gy=1+.35*np.clip(l_/max(yel.mean(),1)-1,-.35,.25); gr=1+.5*np.clip(l_/max(red_.mean(),1)-1,-.4,.3); isy=q_[:,1]>.5*q_[:,0]; a_=smooth(u_,-.35,.35); b_=smooth(u_,yw-.35,yw+.35); near_=(u_>-6)&(u_<yw+4)
                c_=mix(q_,yel*gy[:,None],a_*(1-b_)); c_=mix(c_,red_*gr[:,None],b_*(isy|(u_<yw+1.2))*(1-smooth(u_,yw+3,yw+5))); C[-1]=np.where(near_[:,None],c_,q_)
            nar=1.*(ax<x1+6); W.append(1-smooth(far,26-18*nar,52-34*nar))
        f=smooth(z-RZ,-4,4); w=(W[0]*(1-f)+W[1]*f)*wx[on]; c=c.copy()
        if hasattr(B['front'],'z'): w=w*(1-smooth(ax,170,230))      # folds of the sleeve stay
        if hasattr(cfg,'band_line'):
            G=[at(lambda q_,i=i: E[q_,'front'][4][:,i])*f+at(lambda q_,i=i: E[q_,'back'][4][:,i])*(1-f) for i in range(4)]; far=-((y-G[0])*G[2]+(z-G[1])*G[3])/np.maximum(np.hypot(G[2],G[3]),.3); near=smooth(far,-20,-8)*(1-smooth(far,5,12))*wx[on]
            if hasattr(B['front'],'z'): c[on]=c[on]*(1-near).reshape(-1,*[1]*(c.ndim-1))      # the leather lies flat along the stripe, otherwise the folds bend the line
            else: b_=c[on]; bad=((b_[:,0]>110)&(b_[:,1]>.55*b_[:,0])&(b_[:,2]<.45*b_[:,1])&(far>3)&(far<45)&(wx[on]>0)); w=np.maximum(w,bad*1.)      # rests of the yellow line of the picture beside the drawn one
        for s_,a_,b_ in getattr(cfg,'band_patch',()): w=w*(1-smooth(ax,a_-4,a_)*(1-smooth(ax,b_,b_+4))*(sg==s_)*smooth(z-RZ,-8.6,-7.6))      # a patch that is sewn over the stripe
        c[on]=mix(c[on],mix(C[0],C[1],f),w)
        if not hasattr(B['front'],'z'):
            for s_,a_,b_ in getattr(cfg,'band_patch',()): k_=smooth(ax,a_-2,a_)*(1-smooth(ax,b_,b_+2))*(sg==s_); h_=z-RZ; c[on]=mix(c[on],np.array([196,30,24.]),k_*smooth(h_,-8,-7)*(1-smooth(h_,-3.6,-3))); c[on]=mix(c[on],np.array([92,16,13.]),k_*smooth(h_,-8.6,-8)*(1-smooth(h_,-7.2,-6.6)))      # upper hem of the patch, lies on the ridge of the shoulder and is seen by no picture
        return c
    cfg.band_=paint; return paint

def body_shader(cfg,reg,o,legs,ends=1e9,B=None):
    NY,NL,NR=neckline(cfg,reg,o); nk=cfg.collar[0]-(0 if cfg.gender=='female' else 45); print('bare neck in the picture (mm, left right):',[(int(a),int(b),int(c)) for a,b,c in list(zip(NY,NL,NR))[::12]])
    B=B or reg.body; C0_=cfg.collar[0]; TX=np.arange(66 if getattr(cfg,'no_collar',False) else cfg.neck_edge,cfg.world['armpit']+120,4.); TY,TB=(np.minimum(shoulder_line(o,TX,v,cfg.world),shoulder_line(o,-TX,v,cfg.world)) for v in('front','back'))
    if getattr(cfg,'no_collar',False):
        # hair beside the neck stands above the shoulder: from the arm inwards the line may rise only gently
        long=getattr(cfg,'hair_on_collar',False) and not getattr(cfg,'shoulder_free',False); TY=TB=np.minimum(TY,TB)-(6 if long else -3); rise=1.6 if long else 9.
        for i in range(len(TX)-2,-1,-1): TY[i]=min(TY[i],TY[i+1]+rise)
    RX=np.arange(60.,cfg.world['armpit']+80,8.); DN=70.; RT,RZ,RF,RB=ridge(cfg,cfg.fitted_[1],RX,DN,12. if getattr(cfg,'lay_even',False) else 0.)
    # beside the chest the side picture shows sleeve and fist: the cloth just below them goes on upwards
    XA=np.arange(cfg.world['armpit']+40,cfg.world['wrist']+60,8.); free=np.nanmin(np.r_[o.cols(XA)[:,0],o.cols(-XA)[:,0]])-getattr(cfg,'side_margin',10); print('side picture free below',round(float(free)),'mm')
    YS=np.arange(cfg.world['hem'],free+40,4.); SL=o.rows(YS); SL=[gauss(fill(SL[:,i]),2) for i in(0,1)]     # close to the outline of the front picture the side picture sees more
    PI=piping(cfg,reg,o) if hasattr(cfg,'side_join') else None; SD=np.array(getattr(cfg,'side_drop',((0.,0.),)),float).T      # side_drop=((height, mm), ...): the side picture shows belt and hem this much higher (+) or lower (-)
    def shade(p,n,attr):
        x,y,z=p.T; nx,ny,nz=n.T; yl=np.where(np.abs(x)<cfg.world['armpit']+60,np.minimum(y,free-10*np.tanh(np.maximum(free-y,0)/10)*0),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-5-s_*DN/S1; lay_=.4; on=(ax>TX[0]-20)&(ax<RX[-1])&(y>g(RT)-DN-2)
        if getattr(cfg,'lay_even',False): lay_=.8; q_=(s_/S1).clip(0,1); lay=(lay+s_*DN/S1)*(1-q_)+(g(RT)-DN)*q_      # evenly spread between the shoulder line and the place where the plain picture takes over: no stretched stripes
        y=np.where(on,mix(y[:,None],np.clip(lay,y-30,y+60)[:,None],(1-smooth(g(RT)-y,DN*lay_,DN))*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,cfg.world['armpit']-60,cfg.world['armpit']-15)))[:,0],y)
        slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-6+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5+slack),y)
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        for x0_,x1_,x2_,x3_,y0_,y1_,y2_,y3_,dx in getattr(cfg,'print_shift',()): xf=xf+dx*smooth(xf,x0_,x1_)*(1-smooth(xf,x2_,x3_))*smooth(y,y0_,y1_)*(1-smooth(y,y2_,y3_))      # a print that reaches into the crease before the armpit is moved whole (between x1 and x2, y1 and y2) onto the even part of the chest
        f=B['front'](o.px('front',xf),o.py('front',y)); b=B['back'](o.px('back',xb),o.py('back',np.where(over,y,np.minimum(y,yr)))); f=np.where(over[:,None],b*.95,f); zs=z
        if PI:
            at=lambda v,i: np.where(x>0,np.interp(p[:,1],PI['Y'],PI[v,1][i]),np.interp(p[:,1],PI['Y'],PI[v,-1][i])); r0,r1,z0,z1=np.interp(yl,PI['Y'],PI['rear']),np.interp(yl,PI['Y'],PI['fore']),at('back',1),at('front',1); u=((z-z0)/np.maximum(z1-z0,20)); hi=smooth(yl,cfg.side_join[2]-35,cfg.side_join[2])*smooth(u,.2,.8); zs=np.where(u<0,r0+z-z0,np.where(u>1,r1+z-z1,r0+(r1-r0)*u)); zs=z+(zs-z)*smooth(p[:,1],PI['Y'][0]-22,PI['Y'][0]-6)*(1-hi)
        BD=band(cfg,reg,o) if hasattr(cfg,'shoulder_band') else None
        s=B['left'](o.px('left',zs),o.py('left',yl+np.interp(yl,*SD)*(1-1.3*smooth(z,0,70))))
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=inner[:,None]&(nx[:,None]*np.sign(x[:,None])<-.35)
        f=np.where(k,B['front'](o.px('front',xi),o.py('front',y)),f); b=np.where(k,B['back'](o.px('back',xi),o.py('back',y)),b)
        c=mix(b,f,smooth(nz,-.22,.22)); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); w=np.maximum(smooth(mx,.72,.93),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-smooth(y,free+25,free+65))
        if PI: wl=smooth(np.abs(p[:,0])-np.where(u<.5,at('back',0),at('front',0)),2.,6.)*(1-smooth(p[:,1],free+35,free+62)); w=w+(wl-w)*smooth(p[:,1],PI['Y'][0]-14,PI['Y'][0]-6)*(1-hi)      # just outside of the piping, where both pictures show the same
        c=mix(c,s,np.where(inner,w*(1-smooth(y,cfg.world['sole']+88,cfg.world['sole']+104)) if getattr(cfg,'cuff_even',False) else 0,w))      # inner sides of the shoes like the outer ones
        if BD: c=BD(p,B,c)
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,.45,.75)*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return mix(c,B['left'](o.px('left',z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k)
    return shade

def arm_shader(cfg,reg,o,B=None,torso=None): return lady.arms(cfg,reg,o,B,arm_shader_(cfg,reg,o,B,torso),torso is not None)

def arm_shader_(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body; a0=cfg.world['armpit']+60; XE=np.arange(a0,CUFF[cfg.gender]+8,2.); few=lambda a,f_: gauss(f_(np.stack([np.pad(fill(a),4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2)
    E={(v,sg):(few(C[:,0],np.max)+1.5,few(C[:,1],np.min)-1.5) for v in('front','back') for sg in(-1,1) for C in[o.cols(XE*sg,v)]}
    def inside(v,x,c,h,e):
        """never beside the arm of the picture: where the mesh is wider (next to a watch, at the cuff) the background was painted on it"""
        ax=np.abs(x); lo,hi=(np.where(x>0,np.interp(ax,XE,E[v,1][i]),np.interp(ax,XE,E[v,-1][i])) for i in(0,1)); k=smooth(ax,a0,a0+20); lo=np.maximum(c-h,lo); hi=np.maximum(np.minimum(c+h,hi),lo+8); return c+h*e+((lo+hi)/2+(hi-lo)/2*e-c-h*e)*k
    XL=np.arange(cfg.world['armpit']+34,cfg.world['wrist'],4.); LO=np.max([fill(o.cols(XL*sg,v)[:,0]) for v in('front','back') for sg in(-1,1)],0)+5 if hasattr(cfg,'side_join') else None      # lower edge of the sleeve
    def shade(p,n,attr):
        c_=wrap(p,n,attr)
        if torso is None: return c_
        f_=smooth(np.abs(p[:,0]),cfg.world['armpit']+4,cfg.world['armpit']+52); c_=mix(torso(p,n,attr),c_,f_); return band(cfg,reg,o)(p,B,c_) if hasattr(cfg,'shoulder_band') else c_      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    def wrap(p,n,attr):
        x,y,z=p.T; h=np.abs(attr[:,0]); inn=(attr[:,0]<0)*1.; c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); ce=smooth(np.abs(x),CUFF[cfg.gender]-95,CUFF[cfg.gender]-30)*(getattr(cfg,'cuff_even',False)*1.)*smooth((y-c)/np.maximum(h,1),-.35,.25); th=th+(np.arcsin(((y-c)/np.maximum(h,1)).clip(-1,1))-th)*ce; e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955; flat=smooth(np.abs(x),cfg.world['armpit']-10,cfg.world['armpit']+60); yy=lambda v: mix(y[:,None],inside(v,x,c,h,e)[:,None],flat)[:,0]; low=0 if LO is None else np.interp(np.abs(x),XL,LO)-40*smooth(np.abs(x),cfg.world['armpit']+70,cfg.world['armpit']+110)
        cu=CUFF[cfg.gender]       # lining of the sleeve (marked in build by a negative height): the cloth of the cuff in the shade and no relief
        x=np.where(inn>.5,np.sign(x)*(cu-16),x); f=B['front'](o.px('front',x),o.py('front',yy('front') if LO is None else np.maximum(yy('front'),low))); b=B['back'](o.px('back',x),o.py('back',yy('back') if LO is None else np.maximum(yy('back'),low))); return mix(b,f,smooth(n[:,2],-.2,.2))*(1-inn*(.65 if B is reg.body or 'front' in B and hasattr(B['front'],'data') else 1.))[:,None]
    return shade

def hand_shader(cfg,reg,o,b):
    """hands from the pictures: palm side and fingers from the front, back of the hand from behind, laid over the hand by its outline"""
    q,t,part=b['q'],b['tris'],b['part']; cu=CUFF[cfg.gender]; M={}
    for sd,sg in((0,-1),(1,1)):
        hv=q[np.unique(t[part==3+sd])]; x=hv[:,0]*sg; X=np.arange(cu-30,x.max(),4.); ext=np.array([[hv[np.abs(x-v)<7][:,1].min(),hv[np.abs(x-v)<7][:,1].max()] for v in X])
        for v in('front','back'):
            Y=np.arange(cu-40,cu+190,2.); C=o.cols(Y*sg,v); H=C[:,1]-C[:,0]; end=Y[np.isfinite(H)].max()-3; near=Y<cu+45; fist=np.nanmin(H[near&(Y>cu-10)]); wide=np.nanmedian(H[Y<cu-20]); start=cu if cfg.wrist_[sg][0]>.5 or wide<fist*1.12 else float(Y[near&(H>(wide+fist)/2)].max())+5; lo,hi=(fill(np.where(Y<end-6,C[:,i],np.nan)) for i in(0,1)); w_=lambda a,f_: gauss(f_(np.stack([np.pad(a,4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2); M[sg,v]=(start,end,Y,w_(lo,np.max)+1.5,w_(hi,np.min)-1.5); print(f'hand {sg:+d} {v}: picture {start:.0f}..{end:.0f} mm, model {cu:.0f}..{x.max():.0f}')
        M[sg]=(X,gauss(ext[:,0],2),gauss(ext[:,1],2),x.max())
    def shade(p,n,attr):
        x,y,z=p.T; ax=np.abs(x); out=[]
        for v in('back','front'):
            c=np.zeros((len(p),3),np.float32)
            for sg in(-1,1):
                k=x*sg>0
                if not k.any(): continue
                X,lo,hi,last=M[sg]; start,end,Y,l,h=M[sg,v]; a=ax[k]; u=np.where(a>cu,start+(a-cu)*(end-start)/(last-cu),np.maximum(start+(a-cu),start if start>cu+1 else 0)); f=((y[k]-np.interp(a,X,lo))/np.maximum(np.interp(a,X,hi)-np.interp(a,X,lo),5)).clip(.02,.98); e=np.arctan2(n[k,1],np.abs(n[k,2])); e=(np.sin(e)*.25+e/(np.pi/2)*.75)*.955; f=f+((e*.5+.5)-f)*(1-smooth(a,cu-2,cu+34)); c[k]=reg.body[v](o.px(v,u*sg),o.py(v,np.interp(u,Y,l)+f*(np.interp(u,Y,h)-np.interp(u,Y,l))))
            out.append(c)
        return mix(out[0],out[1],smooth(n[:,2],-.2,.2))
    return shade

def fitted(cfg,reg):
    """the fitted body, worked out once (the hair needs it before the clothes are painted)"""
    if not hasattr(cfg,'fitted_'):
        o=Outline(reg)
        # the shoulder line starts where neither collar nor hair stand above it
        while cfg.neck_edge<200 and np.nanmax(o.cols(np.array([-1.,1.])*cfg.neck_edge)[:,1])>cfg.collar[1]-(12 if cfg.gender=='female' else -30): cfg.neck_edge+=4
        print('shoulder line from',cfg.neck_edge); b=fit(cfg,reg,o); cfg.fitted_=(o,b)
        if getattr(cfg,'no_collar',False): import yoke; yoke.prepare(cfg,b,o)
    return cfg.fitted_

def kept(cfg):
    """triangles that polish.py and strand.py add after the clothes"""
    o=getattr(cfg,'polish',None)
    if not o: return 0
    import strand; return o.get('spare',1500)+(strand.count(o['strands']) if 'strands' in o else 0)

def build(model,reg):
    cfg=reg.c; o,b=fitted(cfg,reg); q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); w=cfg.world
    import pack,yoke as yk; reserved=[(3968,3968,4096,4096)]+([(2280,1800,4070,2180)] if hasattr(cfg,'collar3d') else [])+([(2280,2200,4070,2560)] if 'yoke' in b else [])+([yk.BOX] if 'chest' in b else [])+([cfg.polish['strands'].get('box',(2280,1044,4070,1316))] if 'strands' in (getattr(cfg,'polish',None) or {}) else [])      # strand.py paints there after the clothes
    placed=lady.places(cfg,b,model.atlas.mask,reserved,lambda p: {0:1.1,1:1.15,2:1.15}.get(p,.8))
    X=np.arange(0,900,4.); hc={}
    for sg in(-1,1): m0,m1=crossings(q,t[~(np.isin(part,(3,4))|b['lining'])],0,1,X*sg,q[:,1]>w['bottom']-120); hc[sg]=(gauss(fill((m1-m0)/2),2),gauss(fill((m1+m0)/2),2))
    LY=np.arange(w['sole']+3,w['crotch']+10,4.); l0,l1=crossings(q,t,1,0,LY,b['vp']==6); l0,l1=gauss(fill(l0),3),gauss(fill(l1),3); legs=(LY,(l0+l1)/2,(l1-l0)/2)
    lady.start(cfg,reg,o,b); tone(model,cfg,reg,o); done=[]; pics=None; M=smoother(q,t[part<5],n)
    if hasattr(cfg,'collar3d'): import collar; pics=collar.plates(cfg,reg,o)
    elif hasattr(cfg,'bare'): import throat; pics=throat.shoulders(cfg,reg,o)
    torso=body_shader(cfg,reg,o,legs,getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9,pics)
    for name,parts,sh in(('Body',(0,5,6),torso),('Arms',(1,2),arm_shader(cfg,reg,o,pics,torso)),('Hands',(3,4),None)):
        s=np.isin(b.get('show',part),parts); tt=t[s]; uv=placed[s].copy()
        corner=np.concatenate([tt[...,None],np.rint(uv*8),np.repeat(b['lining'][s][:,None,None],3,1)],-1).reshape(-1,4); _,f,inv=np.unique(corner,axis=0,return_index=True,return_inverse=True); vi=tt.ravel()[f]; T=inv.reshape(-1,3); U=uv.reshape(-1,2)[f]; p=q[vi]; N=n[vi]; W=b['W'][vi]
        W=W/np.maximum(W.sum(1),1e-9)[:,None]
        if sh is None: sh,attr=lady.paint(cfg,reg,o,b,vi)
        else: sg=np.where(p[:,0]>0,1,-1); attr=np.column_stack([np.where(sg>0,np.interp(abs(p[:,0]),X,hc[1][i]),np.interp(abs(p[:,0]),X,hc[-1][i])) for i in(0,1)]+[M[vi][:,0]])
        NP=N
        if name=='Arms':       # at the cuff the direction of the sleeve alone, without its lining and its creases
            li=b['lining'][s][f//3]; near=smooth(np.abs(p[:,0]),CUFF[cfg.gender]-110,CUFF[cfg.gender]-50); to=t[(part<5)&~b['lining']]; u_=np.unique(to); no=n.copy(); no[u_]=normals(q,to)[u_]; so=smoother(q,to,no); NP=np.where(li[:,None],N,unit(mix(N,so[vi],near))); attr[:,0]*=np.where(li&(np.where(p[:,0]>0,cfg.wrist_[1][0],cfg.wrist_[-1][0])<.5),-1,1)
        if name=='Body' and 'yoke' in b: import yoke; yoke.build(model,cfg,b,sh,reg=reg,o=o)
        lady.draw(model.atlas,name,U,T,np.column_stack([p,NP,attr]),sh); done.append((name,p,T,U,W,N,np.column_stack([attr,NP])))
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,np.column_stack([ca,cn]))
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v))) for v in('front','back','left')}; hand=done.pop(); done+=[extra] if 'chest' in b else []; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])-kept(cfg)
    paint_={'Body':torso,'Chest':torso,'Arms':arm_shader(cfg,reg,o,pics,torso)}      # rounding and relief move the points sideways too: painted again where they are now, otherwise prints break where two pieces or folds meet
    for n_,p,T,U,W,N,N0,at in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2): model.add(n_,p,T,U,W,lady.light(cfg,n_,p,N,hand)); model.atlas.paint(U,T,np.column_stack([p,unit(at[:,3:6]),at[:,:3]]),paint_[n_])
    model.add('Hands',*hand[1:6])
    if 'yoke' in b: import yoke; yoke.light(model,cfg)
    if hasattr(cfg,'soft_neck'):      # like the face: the pictures already hold the light and shadow of the neck
        for n_,q_ in model.parts:
            if n_=='Neck': d_=reg.portrait(q_['pos']*1000); r_=unit(np.column_stack([d_[:,0]/cfg.soft_shape[0]**2,0*d_[:,0]+.0008,(d_[:,2]-600)/330**2])); q_['normal']=unit(mix(q_['normal'],r_,cfg.soft_neck*smooth(q_['normal'][:,2],.1,.5)*smooth(q_['pos'][:,1]*1000,590,650)))
    return b

def tone(model,cfg,reg,o):
    """bare skin in the body pictures gets the tone of the painted neck: they are lit differently from the portraits"""
    want=getattr(model,'neck_tone',None)
    if want is None: return
    C0,C1=cfg.collar; A=reg.body['front'].data; k=o.s['front']; r=int(o.py('front',C1-20)); c=int(o.x0['front']); n=max(int(5*k),3); ref=np.median(A[r-n:r+n,c-3*n:c+3*n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30); t=hue(ref)
    if not(ref[0]>ref[1]*1.1>ref[2]*1.15 and ref.sum()>150): print('chest: no bare skin at the neckline',ref.round()); return
    # the skin that touches the neckline, a little further down
    r2=int(o.py('front',C0-15)); a,b=min(r,r2)-n,max(r,r2)+n; w=A[a:b,c-int(45*k):c+int(45*k)].reshape(-1,3); s=(np.abs(hue(w)-t).sum(-1)<.08)&(w.sum(-1)>.55*ref.sum())&(w.sum(-1)<1.5*ref.sum()); have=np.median(w[s],0) if s.sum()>200 else ref; gain=(want/have).clip(.6,1.5); print('chest: skin',have.round(),'-> tone of the neck',want.round())
    from skin import soft
    for P in reg.body.values(): D=P.data; m=1-smooth(np.abs(hue(D)-t).sum(-1),.10,.17); m=m*smooth(D.sum(-1),.30*ref.sum(),.45*ref.sum())*(D.sum(-1)<1.6*ref.sum()); m=soft(m.astype(np.float32),1.); P.data=P.base=(D*(1+(gain-1)*m[...,None])).clip(0,255).astype(np.float32)

from PIL import Image
