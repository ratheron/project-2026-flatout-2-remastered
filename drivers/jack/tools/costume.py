"""Clothes and body: the game's body is fitted to the outlines of the body pictures and textured from them.
Upper charts (torso, arms, hands) go to the left square of the atlas, legs and shoes to the right one."""
from surface import *
import sys
import grip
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

def wrists_(z,cuff):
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

def wrists(gender):
    """the body of the game with the rounder hands of tools/hands.py (same for all characters of a gender). z['game'] = as it was, for the places on the skin; z['src'] = triangle there"""
    z=wrists_(dict(np.load(CACHE/f'body_{gender}.npz')),CUFF[gender]); h=np.load(Path(__file__).with_name(f'hands_{gender}.npz')); keep=np.nonzero(~np.isin(z['part'],(3,4)))[0]; n0=len(z['pos'])
    # points at the end of the lining belong to both
    used=np.unique(z['tris'][keep]); d={tuple(v):i for i,v in zip(used,z['pos'][used].round(2))}; at=np.array([d.get(tuple(v),-1) for v in h['pos'].round(2)]); at=np.where(at<0,n0+np.arange(len(at)),at)
    t=np.concatenate([z['tris'][keep],at[h['tris']]]); use,t=np.unique(t,return_inverse=True); j=lambda a,b: np.concatenate([a,b])
    return dict(pos=j(z['pos'],h['pos'])[use],tris=t.reshape(-1,3),W=j(z['W'],h['W'])[use],light=j(np.ones(n0),h['light'])[use],hid=j(np.zeros(n0),h['hid'])[use],tip=j(np.zeros(n0),h['tip'])[use],grip=j(np.zeros((n0,5)),grip.fields(gender,h))[use],**{k:j(z[k][keep],h[k]) for k in('uvt','part','reg')},lining=j(z['lining'][keep],np.zeros(len(h['tris']),bool)),src=j(keep,h['src']),game={k:z[k] for k in('pos','tris','uvt','part','reg')},use=use)

def places(cfg,b,*a):
    """places on the skin: worked out with the game's own triangles (every man has his hands at the same place), carried over to the rounder hands"""
    import pack; G=b['game']; q=G['pos'].astype(float).copy(); k=b['use']<len(q); q[b['use'][k]]=b['q'][k]; old=~np.isin(b['part'],(3,4)); show=G['part'].copy(); show[b['src'][old]]=b.get('show',b['part'])[old]
    pl=pack.body(cfg,dict(G,q=q,show=show),*a); out=np.zeros((len(b['tris']),3,2)); out[old]=pl[b['src'][old]]; out[~old]=grip.own_places(b,old); return out

def fit(cfg,reg,o,limit=34.):
    z=wrists(cfg.gender); p=z['pos'].copy(); t=z['tris']; part=z['part']; J=kit.joints(cfg.gender)*1000; w=cfg.world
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
        X=np.arange(cfg.neck_edge,w['wrist']+2,4.)*sg; C=o.cols(X); G=z['game']; m0,m1=crossings(G['pos'],G['tris'],0,1,X,G['pos'][:,1]>w['bottom']-120) if getattr(cfg,'sleeve_open',None) else crossings(p,t[~(np.isin(part,(3,4))|z['lining'])],0,1,X,y>w['bottom']-120);       # an open sleeve is measured with the hand and the lining in it, as it always was
        c0,c1=(gauss(fill(C[:,i]),sm) for i in(0,1)); m0,m1=(gauss(fill(v),sm) for v in(m0,m1)); a=np.abs(X); s=(x*sg>cfg.neck_edge)&(y>w['bottom']-120)&~np.isin(vp,(5,6)); g=lambda v: np.interp(np.abs(x[s]),a,v); arm=smooth(np.abs(x[s]),w['armpit']-5,w['armpit']+45)
        cm,ct=(g(m0)+g(m1))/2,(g(c0)+g(c1))/2; r=((g(c1)-g(c0))/np.maximum(g(m1)-g(m0),10)).clip(.55,1.5); axis=np.interp(np.abs(x[s]),[abs(J[7][0]),abs(J[8][0]),w['wrist']],[J[7][2],J[8][2],J[8][2]])
        dy=ct+(y[s]-cm)*r-y[s]; top=(g(c1)-g(m1)).clip(-60,30)*smooth(y[s],g(m1)-110,g(m1)); q[s,1]+=np.clip(mix(top[:,None],dy[:,None],arm)[:,0],-60,limit)*smooth(np.abs(x[s]),cfg.neck_edge,cfg.neck_edge+28); q[s,2]+=(d[s]-axis)*(r-1)*arm
    hands(cfg,o,z,q)
    if getattr(cfg,'keep_in',False):      # nothing below the armpit and nothing at the edge of the jacket stands out of the outlines of the pictures
        a=np.isin(vp,(1,2))&(q[:,1]<w['bottom']-2); h_=(vp==0)&(q[:,1]<hem+75)&(np.abs(q[:,0])<abs(J[7][0])+60)
        def into(v,lo,hi,soft_=.12): return np.where(v>hi,hi+(v-hi)*soft_,np.where(v<lo,lo+(v-lo)*soft_,v))
        k=a|h_; yy=q[k,1]; q[k,0]=into(q[k,0],f(tl,yy)-1,f(tr,yy)+1); k=h_&(q[:,1]<hem+75); yy=np.maximum(q[k,1],hem+3); q[k,2]=into(q[k,2],f(sl,yy)-1,f(sr,yy)+1)
    if getattr(cfg,'armpit_soft',0):      # the pocket under the sleeve hangs down in a step: smoothed into the side of the jacket
        _,key=np.unique(p.round(1),axis=0,return_inverse=True); key=key.ravel(); T=key[t]; m=key.max()+1; e=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0); e=np.r_[e,e[:,::-1]]; v=np.zeros((m,3)); v[key]=q; o0=np.zeros((m,3)); o0[key]=p; ax=np.abs(o0[:,0]); r=np.hypot((ax-230)/70,(o0[:,1]-262)/62); g_=(1-smooth(r,.55,1.))[:,None]*.6; c=np.bincount(e[:,0],minlength=m)[:,None]
        for _ in range(cfg.armpit_soft): v=v+(np.stack([np.bincount(e[:,0],v[e[:,1],i],m) for i in range(3)],1)/np.maximum(c,1)-v)*g_
        q=np.where(g_[key]>0,v[key],q)
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    if hasattr(cfg,'top_line'): q=slope(cfg,q,t,vp)
    return dict(z,q=q,vp=vp)

def slope(cfg,q,t,vp):
    """top_line=((distance from the middle, height),...): the line of the shoulders from the collar to the sleeve; nape_line=((height, depth),...): the line of the upper back seen from the side"""
    k=vp<3; T=t[np.isin(vp[t],(0,1,2)).all(1)]; q=q.copy()
    if hasattr(cfg,'nape_line'):
        Y,Z=np.array(cfg.nape_line,float).T; y_=np.arange(Y.min(),Y.max()+1,3.); near=np.abs(q[:,0])<45; lo,_=crossings(q,T,1,2,y_,near); d=np.interp(y_,Y,Z)-gauss(fill(lo),1.5); print('upper back moved by (mm)',d[::4].round().astype(int)); w=smooth(-q[:,2],0,50)*(1-smooth(np.abs(q[:,0]),80,165))*k; q[:,2]+=np.interp(q[:,1],y_,d)*smooth(q[:,1],Y.min(),Y.min()+35)*w
    X,H=np.array(cfg.top_line,float).T; x_=np.arange(X.min(),X.max()+1,4.)
    for sg in(-1,1):
        _,hi=crossings(q,T,0,1,x_*sg,q[:,1]>380); hi=gauss(fill(hi),1.); d=np.interp(x_,X,H)-hi; print('shoulder line moved by (mm)',d[::4].round().astype(int)); ax=q[:,0]*sg; r=np.interp(ax,x_,hi); w=smooth(q[:,1]-r,-75,-8)*smooth(ax,X.min()-25,X.min())*(1-smooth(ax,X.max()-25,X.max()))*k; q[:,1]+=np.interp(ax,x_,d)*w
    return q

def along(P,T,o,d):
    """how far the surface T lies from the points o in the directions d (nan = nowhere)"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; out=np.full(len(o),np.nan)
    for i,(q,r) in enumerate(zip(o,d)):
        h=np.cross(r,f); det=(e*h).sum(1); det=np.where(np.abs(det)<1e-9,1e-9,det); s=q-a; u=(s*h).sum(1)/det; g=np.cross(s,e); v=(g@r)/det; w=(f*g).sum(1)/det; k=(u>=-.01)&(v>=-.01)&(u+v<=1.01)&(w>0); out[i]=w[k].max() if k.any() else np.nan
    return out

def hands(cfg,o,z,q):
    """hands in their own size at the end of the fitted arms (they used to be squeezed with the sleeve). A bare arm, a band or a watch closes around the wrist; a sleeve stays open. sleeve_open={(side,view): mm where the bare hand begins in the picture} says so for certain"""
    p,t,part=z['pos'],z['tris'],z['part']; cuff,s_=CUFF[cfg.gender],HAND[cfg.gender]; cfg.wrist_={}
    for sd,sg in((0,-1),(1,1)):
        T=t[part==3+sd]; hv=np.unique(T); av=np.setdiff1d(np.unique(t[part==1+sd]),hv); x=p[:,0]*sg; outer=np.unique(t[(part==1+sd)&~z['lining']]); outer=np.setdiff1d(outer,hv); tip=outer[x[outer]>cuff-26]; w=hv[(x[hv]>cuff-34)&(x[hv]<cuff-4)]; mid=lambda v: (v.min(0)+v.max(0))/2; c0=mid(p[w]); a=mid(q[tip]); X=np.arange(cuff+45,cuff+95,5.)*sg; C=o.cols(X); C=C[np.isfinite(C).all(1)]; F=hv[(x[hv]>cuff+45)&(x[hv]<cuff+95)]; f0=(p[F,1].min()+p[F,1].max())/2
        y1=np.median(C.mean(1))+(c0[1]-f0)*s_ if len(C)>3 else a[1]; dy=a[1]+(y1-a[1])*smooth(x[hv],cuff-10,cuff+50); q[hv,0]=np.where(x[hv]>cuff,sg*(cuff+(x[hv]-cuff)*(1+s_)/2),p[hv,0]); q[hv,1]=dy+(p[hv,1]-c0[1])*s_; q[hv,2]=a[2]+(p[hv,2]-c0[2])*s_
        pic=o.cols(np.arange(cuff-22,cuff-4,3.)*sg); high=float(np.nanmedian(pic[:,1]-pic[:,0])); have=float(np.ptp(q[w,1])); hug=0. if getattr(cfg,'sleeve_open',None) else float(1-smooth(np.array(high/have),1.25,1.45)); cfg.wrist_[sg]=(hug,a[1],a[2])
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

def ridge(cfg,b,X,y0):
    """top of the shoulders of the fitted body: height, depth of the ridge, and how far front and back lie from it `y0` mm further down"""
    q,vp=b['q'],b['vp']; s=vp<3; x,y,z=np.abs(q[s,0]),q[s,1],q[s,2]; R=[]
    for v in X:
        k=np.abs(x-v)<13
        if k.sum()<4: R.append([np.nan]*4); continue
        t=y[k].max(); zr=z[k][y[k]>t-4].mean(); lv=k&(np.abs(y-(t-y0))<24); f=lv&(z>zr); r=lv&(z<=zr); R.append([t,zr,(z[f].max()-zr) if f.any() else np.nan,(zr-z[r].min()) if r.any() else np.nan])
    R=np.array(R); return [gauss(fill(R[:,i]),2) for i in range(4)]

def smoother(p,t,n,rounds=8):
    """directions of the surface without its small bumps: they decide which picture speaks, so that the border between two pictures is a clean line"""
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); m=k.max()+1; T=k[t]; e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); e=np.r_[e,e[:,::-1]]; v=np.zeros((m,3)); np.add.at(v,k,n); v=unit(v); c=np.bincount(e[:,0],minlength=m)
    for _ in range(rounds): v=unit(v+np.stack([np.bincount(e[:,0],v[e[:,1],i],m) for i in range(3)],1)/np.maximum(c,1)[:,None])
    return v[k]

def body_shader(cfg,reg,o,legs,ends=1e9,B=None):
    NY,NL,NR=neckline(cfg,reg,o); nk=cfg.collar[0]-(0 if cfg.gender=='female' else 45); print('bare neck in the picture (mm, left right):',[(int(a),int(b),int(c)) for a,b,c in list(zip(NY,NL,NR))[::12]])
    B=B or reg.body; C0_=cfg.collar[0]; TX=np.arange(66 if getattr(cfg,'no_collar',False) else cfg.neck_edge,cfg.world['armpit']+120,4.); TY,TB=(np.minimum(shoulder_line(o,TX,v,cfg.world),shoulder_line(o,-TX,v,cfg.world)) for v in('front','back'))
    if getattr(cfg,'no_collar',False):
        # hair beside the neck stands above the shoulder: from the arm inwards the line may rise only gently
        long=getattr(cfg,'hair_on_collar',False); TY=TB=np.minimum(TY,TB)-(6 if long else -3); rise=1.6 if long else 9.
        for i in range(len(TX)-2,-1,-1): TY[i]=min(TY[i],TY[i+1]+rise)
    RX=np.arange(60.,cfg.world['armpit']+80,8.); DN=70.; RT,RZ,RF,RB=ridge(cfg,cfg.fitted_[1],RX,DN)
    LF=getattr(cfg,'lay_fade',(.4,1.))      # how far below the top of the shoulders (part of DN) the cloth is laid instead of projected: seams further down stay straight
    HL=getattr(cfg,'hem_line',None)      # the edge of the jacket of the skeleton is not level: ((angle from the front, height), ...); the hem of the pictures follows it
    # beside the chest the side picture shows sleeve and fist: the cloth just below them goes on upwards
    XA=np.arange(cfg.world['armpit']+40,cfg.world['wrist']+60,8.); free=np.nanmin(np.r_[o.cols(XA)[:,0],o.cols(-XA)[:,0]])-getattr(cfg,'side_margin',10); print('side picture free below',round(float(free)),'mm')
    YS=np.arange(cfg.world['hem'],free+40,4.); SL=o.rows(YS); SL=[gauss(fill(SL[:,i]),2) for i in(0,1)]     # close to the outline of the front picture the side picture sees more
    ST=getattr(cfg,'side_top',(25,65))      # how far above `free` the side picture fades out
    def shade(p,n,attr):
        x,y,z=p.T; nx,ny,nz=n.T
        if HL: L_=np.interp(np.degrees(np.arctan2(np.abs(x),z)),*np.array(HL,float).T); y=y+(cfg.world['hem']-L_)*np.where(y>L_-3,1-smooth(y,L_+25,L_+130),smooth(y,L_-140,L_-3))
        yl=np.where(np.abs(x)<cfg.world['armpit']+60,np.minimum(y,free-10*np.tanh(np.maximum(free-y,0)/10)*0),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-5-s_*DN/S1; on=(ax>TX[0]-20)&(ax<RX[-1])&(y>g(RT)-DN-2); y=np.where(on,mix(y[:,None],np.clip(lay,y-30,y+60)[:,None],(1-smooth(g(RT)-y,DN*LF[0],DN*LF[1]))*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,cfg.world['armpit']-60,cfg.world['armpit']-15)))[:,0],y)
        slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-6+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5+slack),y)
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        f=B['front'](o.px('front',xf),o.py('front',y)); b=B['back'](o.px('back',xb),o.py('back',np.where(over,y,np.minimum(y,yr)))); f=np.where(over[:,None],b*.95,f); s=B['left'](o.px('left',z),o.py('left',yl))
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=inner[:,None]&(nx[:,None]*np.sign(x[:,None])<-.35); IS=getattr(cfg,'inner_side',False); xi=x if IS else xi      # inner_side: the inner sides of legs and shoes take the side picture like the outer ones
        f=np.where(k,B['front'](o.px('front',xi),o.py('front',y)),f); b=np.where(k,B['back'](o.px('back',xi),o.py('back',y)),b)
        c=mix(b,f,smooth(nz,-.22,.22)); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); w=np.maximum(smooth(mx,.72,.93),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-smooth(y,free+ST[0],free+ST[1])); c=mix(c,s,np.where(inner&(not IS),0,w))
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,.45,.75)*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return mix(c,B['left'](o.px('left',z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k)
    return shade

class Band:
    """band at the end of an open sleeve: the real edge of the mesh around the sleeve, and how far a place is from it. cuff_band=dict(wide=mm, ends={(side,view): mm from the middle where the band ends in the picture, from its lower to its upper edge}, rows={view: (upper, lower row of the picture)})"""
    def __init__(self,cfg,q,t,part,lining):
        self.k=cfg.cuff_band; self.Z=cfg.arm_z_; self.x0=cfg.cuff_end[0]; self.E={}
        for sd,sg in((0,-1),(1,1)):
            T=t[(part==1+sd)&~lining]; e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u,c=np.unique(e,axis=0,return_counts=True); u=u[(c==1)&(np.abs(q[u][...,0]).min(1)>self.x0-45)]; f=np.linspace(0,1,9)[None,:,None]; p=(q[u[:,0]][:,None]*(1-f)+q[u[:,1]][:,None]*f).reshape(-1,3); a=self.angle(p); x=np.abs(p[:,0]); A=np.linspace(-np.pi,np.pi,181)[:-1]; X=np.array([x[np.abs(np.angle(np.exp(1j*(a-v))))<.05].max() if (np.abs(np.angle(np.exp(1j*(a-v))))<.05).any() else np.nan for v in A]); ok=np.isfinite(X); self.E[sg]=(A[ok],X[ok]); print(f'band {sg:+d}: edge of the sleeve {X[ok].min():.0f}..{X[ok].max():.0f} mm, {ok.sum()} of 180 directions, {len(u)} edges')
    def angle(self,p):
        xc=self.x0-42; za,hz,c,h=(np.where(p[:,0]>0,np.interp(xc,self.Z[0],self.Z[1][i]),np.interp(xc,self.Z[0],self.Z[-1][i])) for i in range(4)); return np.arctan2((p[:,1]-c)/np.maximum(h,5),(p[:,2]-za)/np.maximum(hz,5))
    def end(self,p):
        a=self.angle(p); return np.where(p[:,0]>0,*(np.interp(a,*self.E[s],period=2*np.pi) for s in(1,-1)))
    def free(self,p):
        """0 on the band, 1 beside it"""
        d=self.end(p)-np.abs(p[:,0]); w=self.k['wide']; return smooth(d,w,w+2.)

def arm_shader(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body; AZ=getattr(cfg,'arm_z_',None); CE=getattr(cfg,'cuff_end',None)      # cuff_end=(where the sleeve of the skeleton ends, where the one of the picture does: (below, middle, above) for front -x, front +x, back -x, back +x, slope of that end with the height, with the depth)
    def shade(p,n,attr):
        c_=wrap(p,n,attr)
        if torso is None: return c_
        SB=getattr(cfg,'sleeve_blend',(4,52)); sb_=SB[1]+(52-SB[1])*(1-smooth(p[:,1],cfg.world['bottom']+8,cfg.world['bottom']+26)) if hasattr(cfg,'sleeve_blend') else SB[1]; f_=smooth(np.abs(p[:,0]),cfg.world['armpit']+SB[0],cfg.world['armpit']+sb_); return mix(torso(p,n,attr),c_,f_)      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    def wrap(p,n,attr):
        x,y,z=p.T; h=attr[:,0]; c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); turn=n[:,2]; xs=np.abs(x)
        if AZ:
            xc=np.minimum(xs,CE[0]-42) if CE else xs; za,hz,c2,h2=(np.where(x>0,np.interp(xc,AZ[0],AZ[1][i]),np.interp(xc,AZ[0],AZ[-1][i])) for i in range(4)); c,h=(np.where(xs>xc,c2,c),np.where(xs>xc,h2,h)); turn=(z-za)/np.maximum(hz,5); th=np.arctan2((y-c)/np.maximum(h,5),np.abs(turn))      # by the place around the arm: the folds of the mesh do not bend the stripes
        if CE:
            ye,ze=y-c,z-za; E=CE[0]+CE[2]*ye+CE[3]*ze; rn=ye/np.maximum(h,5); sx=np.sign(x); xb,x=(sx*np.minimum(xs+(e_-E)*smooth(xs,E-130,E-14),e_-1.5) for e_ in(np.where(x>0,np.interp(rn,(-1,0,1),CE[1][i+1]),np.interp(rn,(-1,0,1),CE[1][i])) for i in(2,0)))
        e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955
        BD=getattr(cfg,'band_',None) if torso is not None else None
        if BD:      # paint only: the end of the picture's sleeve comes to the real edge of the mesh (the relief keeps its own places, the shape stays)
            E=BD.end(p); K=BD.k['ends']; pt=lambda v,s: np.interp(e/.955,np.linspace(-1,1,len(K[s,v])),K[s,v]); d=E-xs; xb,x=(sx*np.minimum(xs+(np.where(sx>0,pt(v,1),pt(v,-1))-E)*smooth(xs,E-130,E-20),np.where(sx>0,pt(v,1),pt(v,-1))) for v in('back','front'))
        yy=c+h*e; fl_=0 if not hasattr(cfg,'sleeve_blend') else cfg.sleeve_blend[0]+10; flat=smooth(np.abs(x),cfg.world['armpit']-10+fl_,cfg.world['armpit']+60+fl_); yy=mix(y[:,None],yy[:,None],flat)[:,0]; yf=yb=yy
        if BD: yf,yb=(yy+(np.clip(yy,*np.sort(o.reg.inv(v,'body',np.array(BD.k['rows'][v],float))))-yy)*(1-smooth(d,25,60)) for v in('front','back'))      # at the end of the sleeve never above or below the band of the picture
        f=B['front'](o.px('front',x),o.py('front',yf)); b=B['back'](o.px('back',xb if CE else x),o.py('back',yb)); f=mix(b,f,smooth(turn,-.2,.2))
        if CE and torso is None: f=f*(1-smooth(xs,CE[0]-50,CE[0]-28))[:,None]      # no relief at the edge of the sleeve: it would part from its lining
        if CE and attr.shape[1]>3: f=mix(f,np.array([30.,29.,30.]) if torso is not None else f*0,attr[:,3]>.5)      # inside of the sleeve: dark lining
        return f
    return shade

def hand_ends(cfg,o,b):
    """where the hands begin and end in the pictures and on the model"""
    q,t,part=b['q'],b['tris'],b['part']; cu=CUFF[cfg.gender]; M={}
    for sd,sg in((0,-1),(1,1)):
        hv=q[np.unique(t[part==3+sd])]; x=hv[:,0]*sg; X=np.arange(cu-30,x.max(),4.); ext=np.array([[hv[np.abs(x-v)<7][:,1].min(),hv[np.abs(x-v)<7][:,1].max()] for v in X])
        for v in('front','back'):
            Y=np.arange(cu-40,cu+190,2.); C=o.cols(Y*sg,v); H=C[:,1]-C[:,0]; end=Y[np.isfinite(H)].max()-(3 if v=='front' else 9); near=Y<cu+45; fist=np.nanmin(H[near&(Y>cu-10)]); wide=np.nanmedian(H[Y<cu-20]); start=cu if cfg.wrist_[sg][0]>.5 or wide<fist*1.12 else float(Y[near&(H>(wide+fist)/2)].max())+5; start=getattr(cfg,'sleeve_open',None) and cfg.sleeve_open[sg,v] or start; lo,hi=(fill(np.where((Y<end+(3 if v=='back' else -6))&(Y>=start+(4 if start>cu+1 else -60)),C[:,i],np.nan)) for i in(0,1)); w_=lambda a,f_: gauss(f_(np.stack([np.pad(a,4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2); M[sg,v]=(start,end,Y,w_(lo,np.max)+1.5,w_(hi,np.min)-1.5); print(f'hand {sg:+d} {v}: picture {start:.0f}..{end:.0f} mm, model {cu:.0f}..{x.max():.0f}')
        M[sg]=(X,gauss(ext[:,0],2),gauss(ext[:,1],2),x.max())
    cfg.hand_ends={(sg,v):(M[sg,v][0],M[sg,v][1],M[sg][3]) for sg in(-1,1) for v in('front','back')}; cfg.at_wrist=grip.Wrist(cfg,o,b,cu,crossings,gauss,fill); print('pictures of the body: middle',{v:round(float(o.x0[v]),1) for v in('front','back')},'pixels per mm',{v:round(float(o.s[v]),4) for v in('front','back')}); return M

def hand_shader(cfg,reg,o,M):
    """hands from the pictures: palm side and fingers from the front, back of the hand from behind, laid over the hand by its outline; fingers and wrist by tools/grip.py"""
    cu=CUFF[cfg.gender]; WR=cfg.at_wrist; H=grip.healed(cfg,reg,o,M)
    def shade(p,n,attr):
        x,y,z=p.T; ax=np.abs(x); out=[]; light,hid,tip=attr.T[:3]; near=np.zeros(len(p)); face=smooth(n[:,2],-.2,.2)
        for v in('back','front'):
            c=np.zeros((len(p),3),np.float32)
            for sg in(-1,1):
                k=x*sg>0
                if not k.any(): continue
                X,lo,hi,last=M[sg]; start,end,Y,l,h=M[sg,v]; a=ax[k]; u=np.where(a>cu,start+(a-cu)*(end-start)/(last-cu),np.maximum(start+(a-cu),start) if start>cu+1 else WR.column(v,sg,a))
                if v=='front': far,near_=start+getattr(cfg,'palm_free',.47)*(end-start),start+.22*(end-start); bare=near_+np.abs((u-near_+far-near_)%(2*(far-near_))-(far-near_)); u=np.where((hid[k]>.5)&(u>near_),bare,u); L_=end-start; u=np.where((tip[k]>.5)&(hid[k]<=.5),np.interp(u,start+np.array([.34,.74])*L_,start+np.array([.57,.74])*L_,right=0)*(u<=start+.74*L_)+u*(u>start+.74*L_),u)     # and the ends of the fingers over it, which are rolled in there, take the skin of the fingers
                # the palm behind the fingers: the picture shows the fingers there, so the bare part of the palm goes on, mirrored
                f=((y[k]-np.interp(a,X,lo))/np.maximum(np.interp(a,X,hi)-np.interp(a,X,lo),5)).clip(.02,.98); e=np.arctan2(n[k,1],np.abs(n[k,2])); e=(np.sin(e)*.25+e/(np.pi/2)*.75)*.955; f=f+((e*.5+.5)-f)*(1-smooth(a,cu-2,cu+34)); row=np.interp(u,Y,l)+f*(np.interp(u,Y,h)-np.interp(u,Y,l))
                if sg in WR.S: w_=1-smooth(a,cu+16,cu+44); r_,to=WR.row(v,sg,u,p[k]); row=row+(r_-row)*w_; near[k]=w_; face[k]+=(smooth(to,-.14,.14)-face[k])*w_*(1-smooth(a,cu+4,cu+22))
                c[k]=H[v](o.px(v,u*sg),o.py(v,row))
                if v=='front' and hasattr(cfg,'fist'):       # beside the fingers of the picture too only bare palm (at the top edge the picture has the thumb: that stays)
                    j=(hid[k]<=.5)&(a>cu+44)&(bare<u-.01)&(f<.86); i=np.nonzero(k)[0][j]; c[i]=mix(H[v](o.px(v,bare[j]*sg),o.py(v,np.interp(bare[j],Y,l)+f[j]*(np.interp(bare[j],Y,h)-np.interp(bare[j],Y,l)))),c[i],smooth(f[j],.7,.86))
            out.append(c)
        c=mix(out[0],out[1],face)
        for sg in(-1,1) if hasattr(cfg,'fist') else():
            i=np.nonzero((x*sg>0)&(attr[:,3]>.003))[0]
            if len(i): c[i]=mix(c[i],grip.fingers(cfg,reg,o,sg,attr[i,3:]),attr[i,3])
        return c*(1-getattr(cfg,'hand_shadow',.6)*(1-smooth(light,.1,.95))*(1-near))[:,None]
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

def build(model,reg):
    cfg=reg.c; o,b=fitted(cfg,reg)
    q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); w=cfg.world
    import pack,yoke as yk; reserved=[(3968,3968,4096,4096)]+([(2280,1800,4070,2180)] if hasattr(cfg,'collar3d') else [])+([(2280,2200,4070,2560)] if 'yoke' in b else [])+([yk.BOX] if 'chest' in b else [])
    placed=places(cfg,b,model.atlas.mask,reserved,lambda p: {0:1.1,1:1.15,2:1.15}.get(p,.8))
    X=np.arange(0,900,4.); hc={}
    sleeve=t[~(np.isin(part,(3,4))|b['lining'])]
    for sg in(-1,1): m0,m1=crossings(q,sleeve,0,1,X*sg,q[:,1]>w['bottom']-120); hc[sg]=(gauss(fill((m1-m0)/2),2),gauss(fill((m1+m0)/2),2))
    if getattr(cfg,'cuff_end',None) or getattr(cfg,'sleeve_place',False):
        cfg.arm_z_={0:X}
        for sg in(-1,1): m0,m1=crossings(q,sleeve,0,2,X*sg,q[:,1]>w['bottom']-120); cfg.arm_z_[sg]=(gauss(fill((m1+m0)/2),2),gauss(fill((m1-m0)/2),2),hc[sg][1],hc[sg][0])
    if hasattr(cfg,'cuff_band'): cfg.band_=Band(cfg,q,t,part,b['lining'])
    LY=np.arange(w['sole']+3,w['crotch']+10,4.); l0,l1=crossings(q,t,1,0,LY,b['vp']==6); l0,l1=gauss(fill(l0),3),gauss(fill(l1),3); legs=(LY,(l0+l1)/2,(l1-l0)/2)
    M_=hand_ends(cfg,o,b); tone(model,cfg,reg,o); done=[]; pics=None; M=smoother(q,t[part<5],n)
    if hasattr(cfg,'collar3d'): import collar; pics=collar.plates(cfg,reg,o)
    elif hasattr(cfg,'bare'): import throat; pics=throat.shoulders(cfg,reg,o)
    if getattr(cfg,'leather_grain',None): import leather; pics=leather.calm(cfg,o,pics or reg.body)
    torso=body_shader(cfg,reg,o,legs,getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9,pics)
    arms=lambda: arm_shader(cfg,reg,o,pics,torso)
    if hasattr(cfg,'top_leather'):      # what faces up takes its structure from a clean piece of the cloth
        import leather; L_=leather.Top(cfg,reg,o,pics,b); t_=body_shader(cfg,reg,o,legs,1e9,L_.soft); s_=body_shader(cfg,reg,o,legs,1e9,L_.share); h_=torso; torso=L_.over(h_,t_,s_); arms=lambda: L_.over(arm_shader(cfg,reg,o,pics,h_),arm_shader(cfg,reg,o,L_.soft,t_),arm_shader(cfg,reg,o,L_.share,s_))
    if getattr(cfg,'leather_grain',None): import leather; G_=leather.Grain(cfg,reg); a_=arms; torso=G_.over(torso); arms=lambda: G_.over(a_())
    for name,parts,sh in(('Body',(0,5,6),torso),('Arms',(1,2),arms()),('Hands',(3,4),None)):
        s=np.isin(b.get('show',part),parts); tt=t[s]; uv=placed[s].copy()
        CU=name=='Arms' and getattr(cfg,'cuff_end',None); corner=np.concatenate([tt[...,None],np.rint(uv*8),np.repeat(b['lining'][s][:,None,None],3,1)],-1).reshape(-1,4); _,f,inv=np.unique(corner,axis=0,return_index=True,return_inverse=True); vi=tt.ravel()[f]; T=inv.reshape(-1,3); U=uv.reshape(-1,2)[f]; p=q[vi]; N=n[vi]; W=b['W'][vi]
        W=W/np.maximum(W.sum(1),1e-9)[:,None]
        if sh is None:
            sh=hand_shader(cfg,reg,o,M_); attr=np.column_stack([b['light'][vi],b['hid'][vi],b['tip'][vi],b['grip'][vi]])
        else: sg=np.where(p[:,0]>0,1,-1); attr=np.column_stack([np.where(sg>0,np.interp(abs(p[:,0]),X,hc[1][i]),np.interp(abs(p[:,0]),X,hc[-1][i])) for i in(0,1)]+[M[vi][:,0]])
        if CU:
            cv=b['lining'][s][f//3]; attr=np.column_stack([attr,cv])
            for i in(False,True): N=np.where((cv==i)[:,None]&(np.abs(p[:,:1])>640),normals(q,tt[b['lining'][s]==i])[vi],N)
        NP=N
        if name=='Body' and 'yoke' in b: import yoke; yoke.build(model,cfg,b,sh)
        # some charts of the hands lie a little over themselves: what lies in the light is painted last
        grip.draw(model.atlas,name,U,T,np.column_stack([p,NP,attr]),sh); done.append((name,p,T,U,W,N,attr))
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,ca)
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v))) for v in('front','back','left')}; hand=done.pop(); done+=[extra] if 'chest' in b else []; m_=max(e[6].shape[1] for e in done); done=[(*e[:6],np.pad(e[6],((0,0),(0,m_-e[6].shape[1])))) for e in done]; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])
    paint_={'Body':torso,'Chest':torso,'Arms':arms()}      # rounding and relief move the points sideways too: painted again where they are now, otherwise prints break where two pieces or folds meet
    for n_,p,T,U,W,N,N0,at in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2):
        if n_=='Arms': N=grip.light(cfg,CUFF[cfg.gender],p,N,hand)
        model.add(n_,p,T,U,W,N); model.atlas.paint(U,T,np.column_stack([p,N0,at]),paint_[n_])
    model.add('Hands',*hand[1:6])
    if 'yoke' in b: import yoke; yoke.settle(model,cfg,b); yoke.light(model,cfg)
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
    far=getattr(cfg,'tone_to',0)      # mm from the middle: hands further out keep the tone of the picture
    for v,P in reg.body.items(): D=P.data; m=1-smooth(np.abs(hue(D)-t).sum(-1),.10,.17); m=m*smooth(D.sum(-1),.30*ref.sum(),.45*ref.sum())*(D.sum(-1)<1.6*ref.sum()); m=m*(np.abs(np.arange(P.w)-o.x0[v])<far*o.s[v])[None] if far and v!='left' else m; m=soft(m.astype(np.float32),1.); P.data=P.base=(D*(1+(gain-1)*m[...,None])).clip(0,255).astype(np.float32)

from PIL import Image
