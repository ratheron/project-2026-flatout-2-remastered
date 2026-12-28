"""Clothes and body: the game's body is fitted to the outlines of the body pictures and textured from them.
Upper charts (torso, arms, hands) go to the left square of the atlas, legs and shoes to the right one."""
from surface import *
from PIL import Image,ImageFilter
import sys,grip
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
        M=self.reg.body[view].mask; out=[]; be=getattr(self.reg.body[view],'bend',None)
        for p in np.rint(self.py(view,y)).astype(int).clip(0,len(M)-1):
            q=np.nonzero(M[p])[0]
            if be: d_=int(np.rint(np.interp(p,*np.array(be,float).T))); q=q-d_
            if not len(q): out.append([np.nan]*4); continue
            c=int(self.x0['front']) if view=='front' else q.mean().astype(int); g=[np.nan]*2
            if view=='front' and not np.isin(np.arange(c-3,c+4),q).all():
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
    if getattr(cfg,'foot_fit',False):       # nothing of the shoe stands out over its outlines
        yy=np.maximum(q[:,1],sole+8); k=(vp>=5)&(q[:,1]<sole+95); lo_,hi_=(np.interp(yy,Y,fill(S[:,i])) for i in(0,1)); to=np.clip(q[:,2],lo_+.5,hi_-.5); fd=1-smooth(q[:,1],sole+34,sole+50); q[k,2]+=((to-q[:,2])*fd)[k]
        for s,i_,o_,sg in((Rr,3,1,1),(L,2,0,-1)): a_,b_=np.interp(yy,Y,fill(R[:,i_])),np.interp(yy,Y,fill(R[:,o_])); to=np.clip(q[:,0]*sg,np.minimum(a_*sg,b_*sg-40),b_*sg)*sg; j=k&s; q[j,0]+=((to-q[:,0])*fd)[j]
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
    hands(cfg,o,z,q)
    if getattr(cfg,'snug',None): q=snug(cfg,o,q,t,vp)
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    return dict(z,q=q,vp=vp)

def snug(cfg,o,q,t,vp):
    """armpits: what hangs out of the outline of the front picture between arm and torso goes back to it. snug = (from x, to x) in mm"""
    P=o.reg.body['front']; M=np.asarray(Image.fromarray(P.mask.astype('uint8')*255).filter(ImageFilter.MinFilter(5)))>0; w=cfg.world; a,b=cfg.snug; u,v=o.px('front',q[:,0]),o.py('front',q[:,1]); i,j=np.rint(u).astype(int).clip(0,P.w-1),np.rint(v).astype(int).clip(0,P.h-1); k=np.isin(vp,(0,1,2))&(np.abs(q[:,0])>a)&(np.abs(q[:,0])<b)&(q[:,1]>w['hem']+60)&(q[:,1]<w['shoulder']-20)&np.isin(np.arange(len(q)),t); s=k&~M[j,i]
    e=M&~(np.asarray(Image.fromarray(M.astype('uint8')*255).filter(ImageFilter.MinFilter(3)))>0); y,x=np.nonzero(e); y0=int(o.py('front',w['shoulder'])); r=(y>y0)&(y<o.py('front',w['hem'])); y,x=y[r],x[r]; mv=np.zeros((len(q),2)); n=np.nonzero(s)[0]
    for h in range(0,len(n),200): m=n[h:h+200]; g=((u[m,None]-x)**2+(v[m,None]-y)**2).argmin(1); mv[m]=np.column_stack([o.h('front',x[g]),o.reg.inv('front','body',y[g].astype(float))])-q[m,:2]
    _,c=np.unique(q.round(2),axis=0,return_inverse=True); c=c.ravel(); T=c[t]; E=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); E=np.r_[E,E[:,::-1]]; z=c.max()+1; deg=np.maximum(np.bincount(E[:,0],minlength=z),1); f=np.zeros((z,2)); f[c]=mv; own=np.zeros(z,bool); own[c]=s; ok=np.zeros(z,bool); ok[c]=k
    for _ in range(5): h=np.stack([np.bincount(E[:,0],f[E[:,1],l],z) for l in(0,1)],1)/deg[:,None]; f=np.where((ok&~own)[:,None],h*.8,f)
    out=q.copy(); out[:,:2]+=f[c]; print(f'armpits: {int(s.sum())} points outside of the outline, up to {np.linalg.norm(mv,axis=1).max():.0f} mm'); return out

def along(P,T,o,d):
    """how far the surface T lies from the points o in the directions d (nan = nowhere)"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; out=np.full(len(o),np.nan)
    for i,(q,r) in enumerate(zip(o,d)):
        h=np.cross(r,f); det=(e*h).sum(1); det=np.where(np.abs(det)<1e-9,1e-9,det); s=q-a; u=(s*h).sum(1)/det; g=np.cross(s,e); v=(g@r)/det; w=(f*g).sum(1)/det; k=(u>=-.01)&(v>=-.01)&(u+v<=1.01)&(w>0); out[i]=w[k].max() if k.any() else np.nan
    return out

def hands(cfg,o,z,q):
    """hands in their own size at the end of the fitted arms (they used to be squeezed with the sleeve). A bare arm, a band or a watch closes around the wrist; a sleeve stays open. band={side: (mm a thick band stands off the wrist, mm where the bare hand begins behind it in the front picture, in the back picture)}"""
    p,t,part=z['pos'],z['tris'],z['part']; cuff,s_=CUFF[cfg.gender],HAND[cfg.gender]; cfg.wrist_={}
    for sd,sg in((0,-1),(1,1)):
        T=t[part==3+sd]; hv=np.unique(T); av=np.setdiff1d(np.unique(t[part==1+sd]),hv); x=p[:,0]*sg; outer=np.unique(t[(part==1+sd)&~z['lining']]); outer=np.setdiff1d(outer,hv); tip=outer[x[outer]>cuff-26]; w=hv[(x[hv]>cuff-34)&(x[hv]<cuff-4)]; mid=lambda v: (v.min(0)+v.max(0))/2; c0=mid(p[w]); a=mid(q[tip]); X=np.arange(cuff+45,cuff+95,5.)*sg; C=o.cols(X); C=C[np.isfinite(C).all(1)]; F=hv[(x[hv]>cuff+45)&(x[hv]<cuff+95)]; f0=(p[F,1].min()+p[F,1].max())/2
        y1=np.median(C.mean(1))+(c0[1]-f0)*s_ if len(C)>3 else a[1]; dy=a[1]+(y1-a[1])*smooth(x[hv],cuff-10,cuff+50); q[hv,0]=np.where(x[hv]>cuff,sg*(cuff+(x[hv]-cuff)*(1+s_)/2),p[hv,0]); q[hv,1]=dy+(p[hv,1]-c0[1])*s_; q[hv,2]=a[2]+(p[hv,2]-c0[2])*s_
        pic=o.cols(np.arange(cuff-22,cuff-4,3.)*sg); high=float(np.nanmedian(pic[:,1]-pic[:,0])); have=float(np.ptp(q[w,1])); band=getattr(cfg,'band',{}).get(sg,(0,))[0]; hug=1. if band else float(1-smooth(np.array(high/have),1.25,1.45)); cfg.wrist_[sg]=(hug,a[1],a[2])
        c=np.array([0,a[1],a[2]]); v=(q[av]-c)*[0,1,1]; r=np.linalg.norm(v,axis=1); d=v/np.maximum(r,1e-6)[:,None]; org=np.column_stack([sg*np.clip(x[av],cuff-6,cuff+14),np.full(len(av),a[1]),np.full(len(av),a[2])]); near=x[av]>cuff-95; R=np.full(len(av),np.nan); R[near]=along(q,T,org[near],d[near]); isin=~np.isin(av,outer); R=np.where(np.isfinite(R),R,r); to=np.where(isin,np.minimum(r,R-2.5),R+.7+band*(1-smooth(x[av],cuff-16,cuff-3))); k=hug*np.where(isin,1.,smooth(x[av],cuff-95,cuff-12))*near; r_=r+(to-r)*k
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
    # beside the chest the side picture shows sleeve and fist: the cloth just below them goes on upwards
    XA=np.arange(cfg.world['armpit']+40,cfg.world['wrist']+60,8.); free=np.nanmin(np.r_[o.cols(XA)[:,0],o.cols(-XA)[:,0]])-getattr(cfg,'side_margin',10); print('side picture free below',round(float(free)),'mm')
    YS=np.arange(cfg.world['hem'],free+40,4.); SL=o.rows(YS); SL=[gauss(fill(SL[:,i]),2) for i in(0,1)]     # close to the outline of the front picture the side picture sees more
    SH=getattr(cfg,'shoes',0); LG=None
    if getattr(cfg,'legs_by_picture',False):
        LG=(np.arange(cfg.world['sole']+3,cfg.world['crotch']+30,4.),{})
        for v_ in('front','back'):
            R_=o.rows(LG[0],v_); c_=int(o.x0[v_]); M_=reg.body[v_].mask; be=getattr(reg.body[v_],'bend',None); E_=[]
            for y_ in np.rint(o.py(v_,LG[0])).astype(int).clip(0,len(M_)-1): q_=np.nonzero(M_[y_])[0]-(int(np.rint(np.interp(y_,*np.array(be,float).T))) if be else 0); h_=o.h(v_,q_); E_.append([[-h_[h_<0].max(initial=-300),-h_[h_<0].min(initial=0)],[h_[h_>0].min(initial=300),h_[h_>0].max(initial=0)]])
            E_=np.array(E_); LG[1][v_]=np.stack([np.stack([gauss(E_[:,a_,b_],1.5) for b_ in(0,1)],1) for a_ in(0,1)])
    sl_=getattr(cfg,'sleeves',None)
    if sl_:
        XL=np.arange(214.,420,4.); LO=[]
        for v0_,sg in(('front',1),('front',-1),('back',1),('back',-1)):        # lower edge of the sleeve: from its middle down to the first gap (further down in the same column there is the hip)
            M_=reg.body[v0_].mask; r0=int(o.py(v0_,.5*(free+cfg.world['shoulder']))); q_=[(lambda c_: r0+c_.argmin() if not c_.all() else 1e9)(M_[r0:,int(np.rint(c0_))]) for c0_ in o.px(v0_,XL*sg)]; v_=reg.inv(v0_,'body',np.array(q_,float).clip(0,len(M_)-1)); v_[v_<free+8]=np.nan; LO.append(gauss(fill(v_),1.5))
        cfg.lower_=(XL,LO)
    def shade(p,n,attr):
        x,y,z=p.T; nx,ny,nz=n.T; yl=np.where(np.abs(x)<cfg.world['armpit']+60,np.minimum(y,free-10*np.tanh(np.maximum(free-y,0)/10)*0),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-5-s_*DN/S1; on=(ax>TX[0]-20)&(ax<RX[-1])&(y>g(RT)-DN-2); y=np.where(on,mix(y[:,None],np.clip(lay,y-30,y+60)[:,None],(1-smooth(g(RT)-y,*getattr(cfg,'lay_drop',(DN*.4,DN))))*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,cfg.world['armpit']-60,cfg.world['armpit']-15)))[:,0],y)
        y0_=y; slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-6-getattr(cfg,'line_in',0.)+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5-getattr(cfg,'line_in',0.)+slack),y)
        if hasattr(cfg,'back_top'): bt=cfg.back_top; yr=below(y0_,np.minimum(np.interp(np.abs(x),TX,TB)-6-getattr(cfg,'line_in',0.)+slack,bt[0]+60*smooth(np.abs(x),bt[1],bt[1]+30)),bt[2])      # (height, half width, mm): above it the back picture shows the collar; the cloth below it goes on
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        if sl_:     # below the sleeve the pictures show nothing: its lower edge goes on to where the cloth of the torso begins
            yq=np.minimum(y,free-15); aside=np.where(x>0,x-np.interp(yq,YS,SL[1]),np.interp(yq,YS,SL[0])-x); lf_,lb_=(np.where(x>0,np.interp(ax,XL,LO[i_]),np.interp(ax,XL,LO[i_+1]))+9 for i_ in(0,2)); AH=cfg.armhole; lm=np.maximum(lf_,lb_)-9; sd=np.where((ax<XL[-1])&(p[:,1]<lm),np.minimum(ax-181-15*smooth(np.abs(nz),.25,.7),p[:,1]-AH[0]-(z-AH[1])**2/np.where(z>AH[1],AH[3],AH[2])),-99.); up_=sd>-1.3; no_=(ax>170)&(ax<228)&(p[:,1]<lm)&(p[:,1]>AH[0]-34)&(sd<1.3); fn=np.where(no_,smooth(p[:,1],AH[0]-32,AH[0]-10),0); xn=np.where(ax>188,np.where(x>0,1,-1)*(188-(ax-188)*.9),x); yn=y; aside=np.where(up_,9.,aside); xf,xb=(np.where(up_,v_+(np.where(x>0,1,-1)*np.maximum(np.abs(v_),XL[0]+3)-v_)*smooth(e_-p[:,1],0,14),v_) for v_,e_ in((xf,lf_),(xb,lb_))); y,yr=np.where(up_&(y<lf_),lf_,y),np.where(up_&(yr<lb_),lb_,yr)
        bo=getattr(cfg,'boots',None)
        if bo:      # boots=dict(laces=(z from, to, mm above the sole), hem=[(z, height of the hem in the side picture)...], back=height of the hem in the back picture, inner=half width inside of which there is only cloth)
            s0=cfg.world['sole']; h_=y-s0; low=h_<bo['back']+70; hz_=np.interp(z,*np.array(bo['hem'],float).T); lift_=np.maximum(bo['back']-hz_,0)*np.clip((h_-34)/(bo['back']-34),0,1)*(1-smooth(h_,bo['back']+17,bo['back']+60)); yl=np.where(low,yl-lift_,yl)      # behind, the hem of the side picture sits as high as in the back picture
            l0,l1,l2=bo['laces']; k_=smooth(z,l0,l1)*(h_<100); y=np.where(low,mix(y[:,None],(s0+np.minimum(h_,l2*.7)+np.maximum(h_-l2*.7,0)*.35)[:,None],k_)[:,0],y)      # in front of the laces there is only leather
            cl=low&(np.abs(x)<bo['inner'])&(h_>40); up_h=np.maximum(np.maximum(hz_,bo['back'])+9,h_)+s0; y,yr,yl=(np.where(cl,np.maximum(v_,up_h),v_) for v_ in(y,yr,yl))
        f=B['front'](o.px('front',xf),o.py('front',y)); b=B['back'](o.px('back',xb),o.py('back',np.where(over,y,yr if sl_ else np.minimum(y,yr)))); f=np.where(over[:,None],b*.95,f); s=B['left'](o.px('left',z),o.py('left',yl))
        if hasattr(cfg,'back_top') and type(B['back']).__name__!='Field':      # the narrow strip between seam and collar, seen edge-on: calm cloth instead of drawn-out pixels
            if not hasattr(cfg,'calm_'): from skin import fblur; q_=B['back']; cfg.calm_=q_.__class__.__new__(q_.__class__); cfg.calm_.__dict__.update(q_.__dict__); cfg.calm_.data=fblur(q_.data.astype(np.float32),2.5*q_.w/1254); cfg.calm_.fine=None
            k_=(smooth(p[:,1],bt[0]-9,bt[0]-1)*(1-smooth(ax,bt[1]+32,bt[1]+60))*smooth(-z,-np.interp(ax,RX,RZ)-14,-np.interp(ax,RX,RZ)-2)*.85)[:,None]; q_=cfg.calm_(o.px('back',x),o.py('back',np.full(len(x),bt[0]-4.))); f,b=mix(f,q_,k_[:,0]),mix(b,q_,k_[:,0])
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=inner[:,None]&(nx[:,None]*np.sign(x[:,None])<-.35)
        f=np.where(k,B['front'](o.px('front',xi),o.py('front',y)),f); b=np.where(k,B['back'](o.px('back',xi),o.py('back',y)),b)
        if LG:
            sx=np.where(x>0,1,-1); k_=smooth(-nx*sx,.12,.5)*smooth(-y,-cfg.world['crotch']-10,-cfg.world['crotch']+25); u_=(.25*np.sin(th)+.75*th/(np.pi/2))*.93
            for v_ in('front','back'):
                i0,i1=(np.where(x>0,np.interp(y,LG[0],LG[1][v_][1][:,j_]),np.interp(y,LG[0],LG[1][v_][0][:,j_])) for j_ in(0,1)); xe=x+(sx*((i0+i1)/2-(i1-i0)/2*u_)-x)*k_; c_=B[v_](o.px(v_,xe),o.py(v_,y)); f,b=(np.where(k_[:,None]>0,c_,f),b) if v_=='front' else (f,np.where(k_[:,None]>0,c_,b))
        c=mix(b,f,smooth(nz,-.22,.22)); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); w=np.maximum(smooth(mx,.72,.93),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-smooth(y,free+25,free+65)); w=w*(1-smooth(aside,1,3)*smooth(p[:,1],*sl_)) if sl_ else w; w=np.maximum(w,smooth(aside,1,3)*(1-smooth(p[:,1],*sl_))*smooth(p[:,1],free-60,free-30)) if sl_ else w; w=np.maximum(w,smooth(mx,.3,.6)*(1-smooth(y,cfg.world['sole']+SH-25,cfg.world['sole']+SH))) if SH else w; c=mix(c,s,np.where(inner,smooth(mx,.6,.85)*(1-smooth(y,cfg.world['sole']+SH-25,cfg.world['sole']+SH)) if SH else 0,w))
        if sl_: c=mix(c,mix(B['back'](o.px('back',xn),o.py('back',yn)),B['front'](o.px('front',xn),o.py('front',yn)),smooth(nz,-.22,.22)),fn*(1-smooth(sd,-1.2,1.2)))
        if hasattr(cfg,'shirt_head') and type(B['front']).__name__!='Field':
            if not hasattr(cfg,'crew_'): cfg.crew_=crew(cfg,reg,o)
            near=(p[:,1]>cfg.shirt_head[0])&(np.abs(x)<90)
            if near.any(): c_,w_=cfg.crew_(p[near]); c=c.copy(); c[near]=mix(c[near],c_,w_)
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,.45,.75)*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return lit(cfg,mix(c,B['left'](o.px('left',z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k),p,n,B)
    return shade

def denim(cfg,reg,sh,calm):
    """cloth on top of the shoulders and between collar and seam of the back: the body pictures see it edge-on or not at all. Its calm colour, with the weave of head_back. denim=dict(patch=(rows, columns of head_back with nothing but weave), seam=(height of the seam in the middle of the back, how fast it falls: mm per mm²))"""
    from skin import fblur,read
    o=cfg.denim; r0,r1,c0,c1=o['patch']; q=reg.head['back'].data[r0:r1,c0:c1].astype(np.float32); q=q-fblur(q,5); q=q-q.mean((0,1)); e=np.linspace(0,1,24)[:,None,None]; w=np.sqrt(e**2+(1-e)**2); q=np.r_[(q[:24]*e+q[-24:]*(1-e))/w,q[24:-24]]; e,w=e.swapaxes(0,1),w.swapaxes(0,1); q=np.concatenate([(q[:,:24]*e+q[:,-24:]*(1-e))/w,q[:,24:-24]],1)*o.get('strength',1.); H,W=q.shape[:2]; s=1/abs(cfg.scale[0]); hue=lambda c: (c[:,2]-c[:,0])/(c[:,2]+1); print('weave of the cloth: +-',q.std((0,1)).round(1))
    from skin import grow,shrink,soft; hb=reg.head['back'].data.astype(np.float32); blue=((hb[...,2]>2.*hb[...,0])&(hb[...,2]>45)&(np.arange(len(hb))[:,None]>1020)&(shrink(reg.head['back'].mask.astype(np.float32),15)>.5)).astype(np.float32); blue=soft(shrink(shrink(grow(blue,5),5),11),4); gain=np.array(o.get('gain',(1.05,.98,.93))); mean=hb[r0:r1,c0:c1].mean((0,1))*gain; e0,e1=o.get('rows',(1205,1245))
    def f(p,n,attr):
        c=f_(p,n,attr); d=reg.portrait(p); u=cfg.back_axis-d[:,0]; v=curve(d[:,1],cfg.rear_y); inn=(u>2)&(u<1251)&(v>1000)&(v<1251); g=read(blue,u,v)*inn*smooth(-n[:,2],.3,.55)*(1-smooth(v,e0,e1))*smooth(hue(c),.3,.5); return mix(c,read(hb,u,v)*gain,g)
    def f_(p,n,attr):
        c=sh(p,n,attr); x,y,z=p.T; ax=np.abs(x); k=np.maximum(smooth(n[:,1],.3,.55),smooth(-n[:,2],.15,.4)*smooth(y-o['seam'][0]+o['seam'][1]*ax**2,3,7))*(y>365)*(1-smooth(ax,200,240)); i=np.nonzero(k>0)[0]
        if len(i): m=calm(p[i],n[i],attr[i]); m=mix(m,np.broadcast_to(mean,m.shape),np.full(len(m),.6)); g=k[i]*smooth(hue(m),.5,.68)*smooth(hue(c[i]),.3,.5); t=read(np.pad(q,((0,1),(0,1),(0,0)),mode='wrap'),np.mod(x[i]*s,W),np.mod((np.abs(z[i]+4)-y[i])*s,H)); c=c.copy(); c[i]=mix(c[i],m+t,g)
        return c
    return f

def crew(cfg,reg,o):
    """the shirt at the neck as the front portrait shows it (four times finer than the body picture), with its ribbed edge; round the neck the edge goes on. shirt_head=(y from, y to): from where on; neckline=[(degrees,mm),...]"""
    from skin import soft,shrink,read
    H=reg.head['front'].data; m=(H[...,0]>2.2*H[...,1])&(H[...,0]>70)&(np.arange(len(H))[:,None]>930); ax=cfg.skull_axis; e=soft(shrink(m.astype(np.float32),3),1.5); red=lambda D: np.median(D[(D[...,0]>2.2*D[...,1])&(D[...,0]>90)],0)
    P=reg.body['front']; r0,r1=sorted((int(o.py('front',420.)),int(o.py('front',330.)))); c0,c1=int(o.px('front',-25.)),int(o.px('front',25.)); g=red(P.data[r0:r1,c0:c1])/np.maximum(red(H[930:]),1); D=H*(1+(g-1)*m[...,None]); from project import inpaint; D=inpaint(D,(e>.6).astype(np.float32)); print('shirt at the neck from the portrait, colour x',g.round(2))
    X=np.array([ax+s for s in range(-230,231,5)]).astype(int); T=np.array([np.nonzero(m[:,x_])[0].min() if m[:,x_].any() else np.nan for x_ in X]); T=fill(T); NL=np.array(cfg.neckline,float).T; nz=cfg.world.get('neckz',0.); ya,yb=cfg.shirt_head
    def f(p):
        # the edge of the shirt in the picture lies on the edge of the model; beside the neck the ribbed edge goes on, mirrored back and forth
        q=reg.portrait(p); a=np.degrees(np.arctan2(np.abs(p[:,0]),p[:,2]-nz)); r=np.hypot(p[:,0],p[:,2]-nz); sg=np.sign(p[:,0]+1e-6); h=(np.interp(a,*NL)-p[:,1])/abs(cfg.scale[1])
        t=smooth(a,*getattr(cfg,'rib',(48,62)))*(1-smooth(r,68,76)); un=np.abs(q[:,0])*(1-t)+(171-np.abs(np.mod((a-55)*2.4+90,180)-90))*t; u=ax+sg*un; T_=np.interp(u,X,T); v=q[:,1]+(T_+5+h-q[:,1])*t; v=T_+5+np.abs(v-T_-5)
        w0=read(e,u,v)*smooth(p[:,1],ya,yb)*(1-smooth(a,getattr(cfg,'rib',(48,62))[0]+10,getattr(cfg,'rib',(48,62))[1]+10)); w1=(1-smooth(r,68,73))*(1-smooth(h,48,68)); return read(D,u,v),w0+(np.maximum(w0,w1)-w0)*smooth(a,getattr(cfg,'rib',(48,62))[0]-2,getattr(cfg,'rib',(48,62))[1]-6)
    return f

def below(y,top,d):
    """heights up to `top`: the last d mm are pressed together instead of cut off, so the edge of the picture is not drawn out into stripes"""
    return np.where(y>top-d,top-d*np.exp(-np.maximum(y-top+d,0)/d),y)

def lit(cfg,c,p,n,B):
    """under_sleeve=share: white cloth under the arm lies not in its own shade; the same rule for arm and torso, their border is jagged"""
    k=getattr(cfg,'under_sleeve',0); a=np.abs(p[:,0])
    if not k or type(B['front']).__name__=='Field': return c
    return c*(1+k*smooth(-n[:,1],.3,.7)*smooth(a,150,165)*(1-smooth(a,290,330))*smooth(p[:,1],cfg.world['crotch']+150,cfg.world['crotch']+200)*smooth(c.min(1),85,115)*(1-smooth(c.max(1)-c.min(1),16,30)))[:,None]

def arm_shader(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body; a0=max(cfg.world['armpit']+60,getattr(cfg,'sleeves',(0,0))[1]+14); XE=np.arange(a0,CUFF[cfg.gender]+8,2.); few=lambda a,f_: gauss(f_(np.stack([np.pad(fill(a),4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2); AT=None
    if hasattr(cfg,'arm_top'): AX=np.arange(200.,cfg.world['wrist']-4,4.); AT={(v,sg):gauss(shoulder_line(o,sg*AX,v,dict(shoulder=cfg.world['shoulder']+cfg.arm_from)),1.5)-cfg.arm_top for v in('front','back') for sg in(-1,1)}
    E={(v,sg):(few(C[:,0],np.max)+1.5,few(C[:,1],np.min)-1.5) for v in('front','back') for sg in(-1,1) for C in[o.cols(XE*sg,v)]}
    def inside(v,x,c,h,e):
        """never beside the arm of the picture: where the mesh is wider (next to a watch, at the cuff) the background was painted on it"""
        ax=np.abs(x); lo,hi=(np.where(x>0,np.interp(ax,XE,E[v,1][i]),np.interp(ax,XE,E[v,-1][i])) for i in(0,1)); k=smooth(ax,a0,a0+20); lo=np.maximum(c-h,lo); hi=np.maximum(np.minimum(c+h,hi),lo+8); return c+h*e+((lo+hi)/2+(hi-lo)/2*e-c-h*e)*k
    def shade(p,n,attr):
        c_=wrap(p,n,attr)
        if torso is None: return lit(cfg,c_,p,n,B)
        f_=smooth(np.abs(p[:,0]),*((218,240) if hasattr(cfg,'lower_') else (cfg.world['armpit']+4,cfg.world['armpit']+52))); t_=torso(p,n,attr); return mix(t_,lit(cfg,c_,p,n,B),f_)      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    def wrap(p,n,attr):
        x,y,z=p.T; h=np.abs(attr[:,0]); inn=(attr[:,0]<0)*1.; c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955; flat=smooth(np.abs(x),cfg.world['armpit']-10,cfg.world['armpit']+60); yf,yb=(mix(y[:,None],inside(v_,x,c,h,e)[:,None],flat)[:,0] for v_ in('front','back')); cu=CUFF[cfg.gender]; x=np.where(inn>.5,np.sign(x)*(cu-16),x)
        if hasattr(cfg,'lower_'): XL,LO=cfg.lower_; yf,yb=(np.where(np.abs(x)<XL[-1],np.maximum(v_,np.where(x>0,np.interp(np.abs(x),XL,LO[i]),np.interp(np.abs(x),XL,LO[i+1]))+4),v_) for i,v_ in((0,yf),(2,yb)))      # never below the sleeve
        if AT: bg=getattr(cfg,'badge',None); w_=smooth(x,bg[0]-3,bg[0]+3)*(1-smooth(x,bg[1],bg[1]+6)) if bg else 0.; yf,yb=(np.where(np.abs(x)>200,below(v_,np.where(x>0,np.interp(np.abs(x),AX,AT[k_,1]),np.interp(np.abs(x),AX,AT[k_,-1]))+w_,9.-6.5*w_),v_) for k_,v_ in(('front',yf),('back',yb)))
        bg=getattr(cfg,'badge',None); e_=.2-.15*smooth(x,bg[0]-6,bg[0])*(1-smooth(x,bg[1],bg[1]+6)) if bg else .2; ab=getattr(cfg,'arm_back',{}); xb=np.sign(x)*np.where(x>0,*(np.interp(np.abs(x),*np.array(ab[s_],float).T) if s_ in ab else np.abs(x) for s_ in(1,-1))); at=(x,yf,xb,yb,smooth(n[:,2]/e_,-1.,1.))      # badge=(x from, to): a print that runs over the top of the sleeve, not blended from two pictures
        if hasattr(cfg,'at_wrist'): at=cfg.at_wrist.arm(cfg.hand_ends,p,at)
        xf,yf,xb,yb,m=at; return mix(B['back'](o.px('back',xb),o.py('back',yb)),B['front'](o.px('front',xf),o.py('front',yf)),m)*(1-inn*(.65 if B is reg.body or 'front' in B and hasattr(B['front'],'data') else 1.))[:,None]
    return shade

def hand_ends(cfg,o,b):
    """where the hands begin and end in the pictures and on the model"""
    q,t,part=b['q'],b['tris'],b['part']; cu=CUFF[cfg.gender]; M={}
    for sd,sg in((0,-1),(1,1)):
        hv=q[np.unique(t[part==3+sd])]; x=hv[:,0]*sg; X=np.arange(cu-30,x.max(),4.); ext=np.array([[hv[np.abs(x-v)<7][:,1].min(),hv[np.abs(x-v)<7][:,1].max()] for v in X])
        for v in('front','back'):
            Y=np.arange(cu-40,cu+190,2.); C=o.cols(Y*sg,v); H=C[:,1]-C[:,0]; end=Y[np.isfinite(H)].max()-(3 if v=='front' else 9); near=Y<cu+45; fist=np.nanmin(H[near&(Y>cu-10)]); wide=np.nanmedian(H[Y<cu-20]); bd=getattr(cfg,'band',{}).get(sg); start=bd[1+(v=='back')] if bd else cu if cfg.wrist_[sg][0]>.5 or wide<fist*1.12 else float(Y[near&(H>(wide+fist)/2)].max())+5; lo,hi=(fill(np.where((Y<end-6)&(Y>=(start if bd else -1e9)),C[:,i],np.nan)) for i in(0,1)); w_=lambda a,f_: gauss(f_(np.stack([np.pad(a,4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2); M[sg,v]=(start,end,Y,w_(lo,np.max)+1.5,w_(hi,np.min)-1.5); print(f'hand {sg:+d} {v}: picture {start:.0f}..{end:.0f} mm, model {cu:.0f}..{x.max():.0f}')
        M[sg]=(X,gauss(ext[:,0],2),gauss(ext[:,1],2),x.max())
    cfg.hand_ends={(sg,v):(M[sg,v][0],M[sg,v][1],M[sg][3]) for sg in(-1,1) for v in('front','back')}; cfg.at_wrist=grip.Wrist(cfg,o,b,cu,crossings,gauss,fill); return M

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
        if getattr(cfg,'no_collar',False): import yoke; yoke.prepare(cfg,b,o); hasattr(cfg,'collar3d') and cfg.collar3d.get('mm') and yoke.under(cfg,reg,o,b)
    return cfg.fitted_

def build(model,reg):
    cfg=reg.c; o,b=fitted(cfg,reg); q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); w=cfg.world
    import pack,yoke as yk; reserved=[(3968,3968,4096,4096)]+([(2280,1800,4070,2180)] if hasattr(cfg,'collar3d') else [])+([(2280,2200,4070,2560)] if 'yoke' in b else [])+([yk.BOX] if 'chest' in b else [])
    placed=places(cfg,b,model.atlas.mask,reserved,lambda p: {0:1.1,1:1.15,2:1.15}.get(p,.8))
    X=np.arange(0,900,4.); hc={}
    for sg in(-1,1): m0,m1=crossings(q,t[~(np.isin(part,(3,4))|b['lining'])],0,1,X*sg,q[:,1]>w['bottom']-120); hc[sg]=(gauss(fill((m1-m0)/2),2),gauss(fill((m1+m0)/2),2))
    LY=np.arange(w['sole']+3,w['crotch']+10,4.); l0,l1=crossings(q,t,1,0,LY,b['vp']==6); l0,l1=gauss(fill(l0),3),gauss(fill(l1),3); legs=(LY,(l0+l1)/2,(l1-l0)/2)
    M_=hand_ends(cfg,o,b); tone(model,cfg,reg,o); done=[]; pics=None; M=smoother(q,t[part<5],n)
    if hasattr(cfg,'collar3d'): import collar; pics=collar.plates(cfg,reg,o)
    elif hasattr(cfg,'bare'): import throat; pics=throat.shoulders(cfg,reg,o)
    torso=body_shader(cfg,reg,o,legs,getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9,pics)
    if hasattr(cfg,'denim'):
        from skin import fblur; cp={}
        for v_,q_ in pics.items(): r_=q_.__class__.__new__(q_.__class__); r_.__dict__.update(q_.__dict__); r_.data=fblur(q_.data.astype(np.float32),4.*q_.w/1254); r_.fine=None; cp[v_]=r_
        torso=denim(cfg,reg,torso,body_shader(cfg,reg,o,legs,getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9,cp))
    for name,parts,sh in(('Body',(0,5,6),torso),('Arms',(1,2),arm_shader(cfg,reg,o,pics,torso)),('Hands',(3,4),None)):
        s=np.isin(b.get('show',part),parts); tt=t[s]; uv=placed[s].copy()
        corner=np.concatenate([tt[...,None],np.rint(uv*8),np.repeat(b['lining'][s][:,None,None],3,1)],-1).reshape(-1,4); _,f,inv=np.unique(corner,axis=0,return_index=True,return_inverse=True); vi=tt.ravel()[f]; T=inv.reshape(-1,3); U=uv.reshape(-1,2)[f]; p=q[vi]; N=n[vi]; W=b['W'][vi]
        W=W/np.maximum(W.sum(1),1e-9)[:,None]
        if sh is None:
            sh=hand_shader(cfg,reg,o,M_); attr=np.column_stack([b['light'][vi],b['hid'][vi],b['tip'][vi],b['grip'][vi]])
        else: sg=np.where(p[:,0]>0,1,-1); attr=np.column_stack([np.where(sg>0,np.interp(abs(p[:,0]),X,hc[1][i]),np.interp(abs(p[:,0]),X,hc[-1][i])) for i in(0,1)]+[M[vi][:,0]])
        NP=N
        if name=='Arms':       # at the cuff the direction of the sleeve alone, without its lining and its creases
            li=b['lining'][s][f//3]; near=smooth(np.abs(p[:,0]),CUFF[cfg.gender]-110,CUFF[cfg.gender]-50); to=t[(part<5)&~b['lining']]; u_=np.unique(to); no=n.copy(); no[u_]=normals(q,to)[u_]; so=smoother(q,to,no); NP=np.where(li[:,None],N,unit(mix(N,so[vi],near))); attr[:,0]*=np.where(li&(np.where(p[:,0]>0,cfg.wrist_[1][0],cfg.wrist_[-1][0])<.5),-1,1)
        if name=='Body' and 'yoke' in b: import yoke; yoke.build(model,cfg,b,sh)
        # some charts of the hands lie a little over themselves: what lies in the light is painted last
        grip.draw(model.atlas,name,U,T,np.column_stack([p,NP,attr]),sh); done.append((name,p,T,U,W,N,attr))
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,ca)
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v)),getattr(reg.body[v],'bend',None)) for v in('front','back','left')}; hand=done.pop(); done+=[extra] if 'chest' in b else []; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])
    paint_={'Body':torso,'Chest':torso,'Arms':arm_shader(cfg,reg,o,pics,torso)}      # rounding and relief move the points sideways too: painted again where they are now, otherwise prints break where two pieces or folds meet
    for n_,p,T,U,W,N,N0,at in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2):
        if n_=='Arms': N=grip.light(cfg,CUFF[cfg.gender],p,N,hand)
        model.add(n_,p,T,U,W,N); model.atlas.paint(U,T,np.column_stack([p,N0,at]),paint_[n_])
    model.add('Hands',*hand[1:6])
    if hasattr(cfg,'collar3d'): collar.hang(model)
    if 'yoke' in b: import yoke; yoke.light(model,cfg)
    return b

def tone(model,cfg,reg,o):
    """bare skin in the body pictures gets the tone of the painted neck: they are lit differently from the portraits"""
    want=getattr(model,'neck_tone',None)
    if want is None: return
    C0,C1=cfg.collar; A=reg.body['front'].data; k=o.s['front']; r=int(getattr(cfg,'tone_row',0)*reg.body['front'].w/1254) or int(o.py('front',C1-20)); c=int(o.x0['front']); n=max(int(5*k),3); ref=np.median(A[r-n:r+n,c-3*n:c+3*n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30); t=hue(ref)
    if not(ref[0]>ref[1]*1.1>ref[2]*1.15 and ref.sum()>150): print('chest: no bare skin at the neckline',ref.round()); return
    # the skin that touches the neckline, a little further down
    r2=int(o.py('front',C0-15)); a,b=min(r,r2)-n,max(r,r2)+n; w=A[a:b,c-int(45*k):c+int(45*k)].reshape(-1,3); s=(np.abs(hue(w)-t).sum(-1)<.08)&(w.sum(-1)>.55*ref.sum())&(w.sum(-1)<1.5*ref.sum()); have=np.median(w[s],0) if s.sum()>200 else ref; gain=(want/have).clip(.6,1.5); print('chest: skin',have.round(),'-> tone of the neck',want.round())
    from skin import soft
    for P in reg.body.values(): D=P.data; m=1-smooth(np.abs(hue(D)-t).sum(-1),.10,.17); m=m*smooth(D.sum(-1),.30*ref.sum(),.45*ref.sum())*(D.sum(-1)<1.6*ref.sum()); m=soft(m.astype(np.float32),1.); P.data=P.base=(D*(1+(gain-1)*m[...,None])).clip(0,255).astype(np.float32)

from PIL import Image
