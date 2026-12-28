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
        ei=clean(e_in); tt=np.where(np.isfinite(ti),ti,ei); c=Y<crotch-25; ys=np.maximum(y,sole+getattr(cfg,'shoes',(0,0))[0]); tt=np.where(c,gauss(fill(np.where(c,tt,np.nan)),sm*1.5),ei); yy=ys[s]; u=(x[s]-f(ei,yy))/np.where(abs(f(e_out,yy)-f(ei,yy))<5,5,f(e_out,yy)-f(ei,yy)); tgt=f(tt,yy)+u*(f(to,yy)-f(tt,yy)); legw=smooth(yy,crotch-5,crotch-60); dx[s]=mix(dx[s,None],(tgt-x[s])[:,None],legw)[:,0]
    q[k,0]+=np.clip(dx,-limit,limit)[k]*np.where(vp[k]==0,upper[k],1)
    u=(d-f(zl,ys))/np.maximum(f(zh,ys)-f(zl,ys),20); dz=f(sl,ys)+u*(f(sr,ys)-f(sl,ys))-d; fade=1-smooth(y,w['stripe']-60,w['stripe']); q[k,2]+=np.clip(dz,-limit,limit)[k]*fade[k]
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
        X=np.arange(cfg.neck_edge,w['wrist']+2,4.)*sg; C=o.cols(X); G=z['game']; m0,m1=crossings(G['pos'],G['tris'],0,1,X,G['pos'][:,1]>w['bottom']-120) if getattr(cfg,'sleeve_open',None) else crossings(p,t[~(np.isin(part,(3,4))|z['lining'])],0,1,X,y>w['bottom']-120); c0,c1=(gauss(fill(C[:,i]),sm) for i in(0,1)); m0,m1=(gauss(fill(v),sm) for v in(m0,m1)); a=np.abs(X); s=(x*sg>cfg.neck_edge)&(y>w['bottom']-120)&~np.isin(vp,(5,6)); g=lambda v: np.interp(np.abs(x[s]),a,v); arm=smooth(np.abs(x[s]),w['armpit']-5,w['armpit']+45)
        cm,ct=(g(m0)+g(m1))/2,(g(c0)+g(c1))/2; r=((g(c1)-g(c0))/np.maximum(g(m1)-g(m0),10)).clip(.55,1.5); axis=np.interp(np.abs(x[s]),[abs(J[7][0]),abs(J[8][0]),w['wrist']],[J[7][2],J[8][2],J[8][2]])
        dy=ct+(y[s]-cm)*r-y[s]; top=(g(c1)-g(m1)).clip(-60,30)*smooth(y[s],g(m1)-110,g(m1)); q[s,1]+=np.clip(mix(top[:,None],dy[:,None],arm)[:,0],-60,limit)*smooth(np.abs(x[s]),cfg.neck_edge,cfg.neck_edge+28); q[s,2]+=(d[s]-axis)*(r-1)*arm
    hands(cfg,o,z,q)
    if hasattr(cfg,'hem_down'):       # mm in front, beside, behind: the edge of the jacket goes down to where the pictures have it
        a=np.degrees(np.arctan2(np.abs(p[:,0]),p[:,2]-5)); k=np.isin(vp,(0,5,6)); q[k,1]-=(np.interp(a,(0,45,90,135,180),cfg.hem_down)*smooth(-y,-30,92)*(1-smooth(-y,128,185)))[k]
    if hasattr(cfg,'slope'):          # [(distance from the middle, up)...] mm: the line of the shoulders goes to where the pictures have it
        ax=np.abs(q[:,0]); k=np.isin(vp,(0,1,2))&(y>w['bottom']-60); X=np.arange(60,460,8.); T=gauss(fill(np.array([q[k&(np.abs(ax-v)<9),1].max() if (k&(np.abs(ax-v)<9)).any() else np.nan for v in X])),1.5); top=np.interp(ax,X,T); q[k,1]+=(np.interp(ax,*zip(*cfg.slope))*smooth(q[:,1],top-95,top-8))[k]
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    return dict(z,q=q,vp=vp)

def along(P,T,o,d):
    """how far the surface T lies from the points o in the directions d (nan = nowhere)"""
    a=P[T[:,0]]; e=P[T[:,1]]-a; f=P[T[:,2]]-a; out=np.full(len(o),np.nan)
    for i,(q,r) in enumerate(zip(o,d)):
        h=np.cross(r,f); det=(e*h).sum(1); det=np.where(np.abs(det)<1e-9,1e-9,det); s=q-a; u=(s*h).sum(1)/det; g=np.cross(s,e); v=(g@r)/det; w=(f*g).sum(1)/det; k=(u>=-.01)&(v>=-.01)&(u+v<=1.01)&(w>0); out[i]=w[k].max() if k.any() else np.nan
    return out

def hands(cfg,o,z,q):
    """hands in their own size at the end of the fitted arms (they used to be squeezed with the sleeve). A bare arm, a band or a watch closes around the wrist; a sleeve stays open.
    sleeve_open={(side,view): column in the picture from which on there is only bare skin} says so for certain"""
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
    # beside the chest the side picture shows sleeve and fist: the cloth just below them goes on upwards
    XA=np.arange(cfg.world['armpit']+40,cfg.world['wrist']+60,8.); free=np.nanmin(np.r_[o.cols(XA)[:,0],o.cols(-XA)[:,0]])-getattr(cfg,'side_margin',10); print('side picture free below',round(float(free)),'mm')
    YS=np.arange(cfg.world['hem'],free+40,4.); SL=o.rows(YS); SL=[gauss(fill(SL[:,i]),2) for i in(0,1)]     # close to the outline of the front picture the side picture sees more
    LAY=getattr(cfg,'lay',(-60,-15))
    def shade(p,n,attr):
        x,y,z=p.T; nx,ny,nz=n.T; yl=np.where(np.abs(x)<cfg.world['armpit']+getattr(cfg,'side_free',60),np.minimum(y,free-10*np.tanh(np.maximum(free-y,0)/10)*0),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-5-s_*DN/S1; on=(ax>TX[0]-20)&(ax<RX[-1])&(y>g(RT)-DN-2); y=np.where(on,mix(y[:,None],np.clip(lay,y-30,y+60)[:,None],(1-smooth(g(RT)-y,DN*.4,DN))*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,cfg.world['armpit']+LAY[0],cfg.world['armpit']+LAY[1])))[:,0],y)
        slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-6+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5+slack),y)
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        if getattr(cfg,'no_collar',False) and getattr(cfg,'neck_clear',0):      # neck_clear = mm: where the shirt stands a little higher than in the picture, it stays shirt, no skin of the neck on it
            up_=lambda B_: np.interp(np.abs(x),np.maximum.accumulate(B_)+np.arange(len(B_))*1e-3,NY); y=np.where((z>-20)&(np.abs(x)<75),np.minimum(y,np.where(x>0,up_(NR),up_(NL))-cfg.neck_clear),y)
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        f=B['front'](o.px('front',xf),o.py('front',y)); b=B['back'](o.px('back',xb),o.py('back',np.where(over,y,np.minimum(y,yr)))); f=np.where(over[:,None],b*.95,f); s=B['left'](o.px('left',z),o.py('left',yl))
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=inner[:,None]&(nx[:,None]*np.sign(x[:,None])<-.35); fade=getattr(cfg,'crotch_fade',0); k=(smooth(-nx*np.sign(x),.2,.5)*smooth(-y,-cfg.world['crotch']-10,-cfg.world['crotch']-10+fade)*inner)[:,None] if fade else k; k=k*(y>cfg.world['ankle']+30)[:,None] if hasattr(cfg,'shoes') else k
        f=mix(f,B['front'](o.px('front',xi),o.py('front',y)),k[:,0]*1.); b=mix(b,B['back'](o.px('back',xi),o.py('back',y)),k[:,0]*1.)
        c=mix(b,f,smooth(nz,-.22,.22)); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); w=np.maximum(smooth(mx,.72,.93),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-smooth(y,free+25,free+65)); c=mix(c,s,np.where(inner,0,w)); shoes=getattr(cfg,'shoes',None)
        if shoes: c=mix(c,s,smooth(np.abs(nx)/np.maximum(np.hypot(nx,nz),1e-3),.45,.75)*(1-smooth(ny,.8,.97))*(1-smooth(y,cfg.world['ankle']-shoes[1]-8,cfg.world['ankle']-shoes[1])))      # shoes=(height without fitting, distance from the ankle): both sides as the side picture shows them
        if shoes and hasattr(cfg,'instep'):      # instep=dict(z=..,row=..,x=(middle of the shoe here, there, scale)): top and toe from the front picture, laid over the shoe by its length: seen from in front it is edge-on
            I=cfg.instep; m0,m1,ms=I['x']; row=np.interp(z,I['z'],I['row'])+((I['toe']-y)*.8).clip(0,I.get('sole',16))*smooth(z,I['z'][-1]-45,I['z'][-1]-8); an_=cfg.world['ankle']; low_=np.maximum(1-smooth(y,an_-shoes[1]-8,an_-shoes[1]),smooth(ny,.25,.5)*(1-smooth(y,an_+2,an_+14))); fs=B['front'](o.px('front',np.sign(x)*(m1+(np.abs(x)-m0)*ms)),row); c=mix(c,fs,(1-smooth(np.abs(nx),.45,.72))*low_*smooth(z,I['z'][0]-5,I['z'][0]+15)*(ny>-.8))
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,*((.85,.97) if shoes else (.45,.75)))*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return mix(c,B['left'](o.px('left',z*0+60 if hasattr(cfg,'instep') else z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k)
    return shade

def stripes(cfg,o,row):
    """bands sewn around the sleeves. In front and back picture they lie a few mm apart, and as straight slanted lines they would meet in a kink on top of the arm. On the sleeve every line becomes a flat cut
    around the arm: x = A + B * height + C * depth (-1..1), fitted to both pictures; both are read along these lines, so nothing breaks or blurs where one picture goes over into the other.
    stripes=dict(row=400,rows=(340,456),lines={(side,view): columns of the coloured lines in that row}): side -1 = his right arm"""
    g=cfg.stripes; got={}; out={}; H=np.arange(g['rows'][0],g['rows'][1]+1); th=np.radians(np.linspace(-84,84,43)); e=(.25*np.sin(th)+.75*th/(np.pi/2))*.955
    for (sg,v),C in g['lines'].items():
        a=o.reg.body[v].original.astype(float); red=(a[...,0]-(a[...,1]+a[...,2])/2).clip(8,None)-8; P=[]
        for c in C:
            at={}
            for R in(range(g['row'],H[-1]+1),range(g['row'],H[0]-1,-1)):
                x=float(c); q=[]
                for r in R:
                    i=np.arange(int(round(x))-4,int(round(x))+5); w=red[r,i]*np.exp(-((i-x)/2.6)**2)
                    if w.sum()<=12: break
                    k=float((w*i).sum()/w.sum()); x=.5*x+.5*k; q.append((r,k))
                at.update(q[:-3])      # the last pixels before the outline are already mixed with the background
            r=np.array(sorted(at)); y=np.abs(o.h(v,np.array([at[k] for k in r]))); n=8; a0,a1=np.polyfit(r[:n],y[:n],1),np.polyfit(r[-n:],y[-n:],1); y=np.where(H<r[0],np.polyval(a0,H),np.where(H>r[-1],np.polyval(a1,H),np.interp(H,r,y))); P.append(gauss(y,2.))
        got[sg,v]=np.array(sorted(P,key=lambda p: p[g['row']-H[0]]))
    for sg in(-1,1):
        L=[]
        for j in range(len(got[sg,'front'])):
            M=[];Y=[]
            for v,f in(('front',1),('back',-1)):
                l=got[sg,v][j]; x=np.full(len(e),l[g['row']-H[0]]*sg)
                for _ in range(3): r=o.py(v,row(v,x,e,None)); x=np.interp(r,H,l)*sg
                M.append(np.column_stack([1+0*th,np.sin(th),f*np.cos(th)])); Y.append(x*sg)
            M,Y=np.concatenate(M),np.concatenate(Y); q=np.linalg.lstsq(M,Y,rcond=None)[0]; L.append(q); n=len(th); print('stripe',sg,j,'at %.1f mm, up %+.1f, to the front %+.1f, moved by up to %.1f mm, before %.1f mm apart on top, %.1f mm below'%(*q,np.abs(M@q-Y).max(),abs(Y[n-1]-Y[-1]),abs(Y[0]-Y[n])))
        out[sg]=np.array(L)
    return dict(cut=out,pic=got,H=H,far=g.get('far',38.))

def along_stripes(S,v,x,r,up,front):
    """place along the arm on the sleeve -> place in the picture v (mm), so that the lines of the bands lie on their cuts; beyond `far` mm beside the bands nothing changes"""
    x=x.copy()
    for sg in(-1,1):
        T=S['cut'][sg]; i=np.nonzero((x*sg>T[0,0]-S['far']-30)&(x*sg<T[-1,0]+S['far']+30))[0]
        if not len(i): continue
        a=x[i]*sg; t=T[:,0]+up[i][:,None]*T[:,1]+front[i][:,None]*T[:,2]; l=np.stack([np.interp(r[i],S['H'],p) for p in S['pic'][sg,v]],1); t=np.column_stack([t[:,0]-S['far'],t,t[:,-1]+S['far']]); l=np.column_stack([t[:,0],l,t[:,-1]]); y=a.copy()
        for j in range(t.shape[1]-1): k=(a>=t[:,j])&(a<t[:,j+1]); y[k]=(l[:,j]+(a-t[:,j])/(t[:,j+1]-t[:,j])*(l[:,j+1]-l[:,j]))[k]
        x[i]=y*sg
    return x

def arm_shader(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body; fit_={}
    if hasattr(cfg,'arm_fit'):      # mm inside of the outline of front and back picture: the sleeve is laid between the edges it has there
        XF=np.arange(cfg.world['armpit']+50,cfg.world['wrist']-3,4.); fit_={(v,sg):[gauss(fill(o.cols(XF*sg,v)[:,i]),2)+(1,-1)[i]*m_ for i in(0,1)] for v,m_ in zip(('front','back'),cfg.arm_fit) for sg in(-1,1)}
        if hasattr(cfg,'stripes'):      # at the bands the cloth is as grey as the background and its edge only drawn as a line from side to side: stay further inside
            for (v,sg),q in fit_.items(): c_=np.abs(o.h(v,np.array(cfg.stripes['lines'][sg,v]))); k=smooth(XF,c_.min()-26,c_.min()-8)*(1-smooth(XF,c_.max()+8,c_.max()+26)); q[0]=q[0]+k*cfg.stripes['inside']; q[1]=q[1]-k*cfg.stripes['inside']
    def row(v,x,e,yy):
        if not fit_: return yy
        ax=np.abs(x); lo,hi=(np.where(x>0,np.interp(ax,XF,fit_[v,1][i]),np.interp(ax,XF,fit_[v,-1][i])) for i in(0,1)); k=smooth(ax,cfg.world['armpit']+40,cfg.world['armpit']+90); q=(lo+hi)/2+(hi-lo)/2*(e/.955).clip(-1,1); return q if yy is None else yy*(1-k)+k*q
    if hasattr(cfg,'stripes') and not hasattr(cfg,'stripes_'): cfg.stripes_=stripes(cfg,o,row)
    S=getattr(cfg,'stripes_',None)
    def shade(p,n,attr):
        c_=wrap(p,n,attr)
        if torso is None: return c_
        f_=smooth(np.abs(p[:,0]),cfg.world['armpit']+4,cfg.world['armpit']+52); return mix(torso(p,n,attr),c_,f_)      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    def wrap(p,n,attr):
        x,y,z=p.T; h=np.abs(attr[:,0]); inn=attr[:,0]<0; x=np.where(inn,np.sign(x)*(CUFF[cfg.gender]-16),x); c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955; yy=c+h*e; flat=smooth(np.abs(x),cfg.world['armpit']-10,cfg.world['armpit']+60); yy=mix(y[:,None],yy[:,None],flat)[:,0]
        rf,rb=o.py('front',row('front',x,e,yy)),o.py('back',row('back',x,e,yy)); xf=xb=x
        if S: up=((y-c)/np.maximum(h,5)).clip(-1,1); fr=n[:,2]/np.maximum(np.hypot(n[:,1],n[:,2]),1e-6); xf,xb=(along_stripes(S,v,x,r_,up,fr) for v,r_ in(('front',rf),('back',rb)))
        f=B['front'](o.px('front',xf),rf); b=B['back'](o.px('back',xb),rb); return mix(b,f,smooth(n[:,2],-.2,.2))*np.where(inn,.35 if B is reg.body or 'front' in B and hasattr(B['front'],'data') else 0.,1.)[:,None]      # lining: the cloth in the shade, no relief
    return shade

def hand_ends(cfg,o,b):
    """where the hands begin and end in the pictures and on the model"""
    q,t,part=b['q'],b['tris'],b['part']; cu=CUFF[cfg.gender]; M={}
    for sd,sg in((0,-1),(1,1)):
        hv=q[np.unique(t[part==3+sd])]; x=hv[:,0]*sg; X=np.arange(cu-30,x.max(),4.); ext=np.array([[hv[np.abs(x-v)<7][:,1].min(),hv[np.abs(x-v)<7][:,1].max()] for v in X])
        for v in('front','back'):
            Y=np.arange(cu-40,cu+190,2.); C=o.cols(Y*sg,v); H=C[:,1]-C[:,0]; end=Y[np.isfinite(H)].max()-(3 if v=='front' else 9); near=Y<cu+45; fist=np.nanmin(H[near&(Y>cu-10)]); wide=np.nanmedian(H[Y<cu-20]); start=cu if cfg.wrist_[sg][0]>.5 or wide<fist*1.12 else float(Y[near&(H>(wide+fist)/2)].max())+5; so=getattr(cfg,'sleeve_open',None); start=float(abs(o.h(v,so[sg,v]))) if so else start; lo,hi=(fill(np.where((Y<end-6)&(Y>=(start+2 if so else -1)),C[:,i],np.nan)) for i in(0,1)); cfg.skin_from={**getattr(cfg,'skin_from',{}),(sg,v):start if so else -1e9}; start=end-(end-start)*(x.max()-cu)/(x.max()-cfg.cuffs.get('end',734.)+4) if so and hasattr(cfg,'cuffs') else start; w_=lambda a,f_: gauss(f_(np.stack([np.pad(a,4,mode='edge')[j:j+len(a)] for j in range(9)]),0),2); M[sg,v]=(start,end,Y,w_(lo,np.max)+1.5,w_(hi,np.min)-1.5); print(f'hand {sg:+d} {v}: picture {start:.0f}..{end:.0f} mm, model {cu:.0f}..{x.max():.0f}')
        M[sg]=(X,gauss(ext[:,0],2),gauss(ext[:,1],2),x.max())
    cfg.hand_ends={(sg,v):(M[sg,v][0],M[sg,v][1],M[sg][3]) for sg in(-1,1) for v in('front','back')}; cfg.at_wrist=grip.Wrist(cfg,o,b,cu,crossings,gauss,fill); return M

def heal(cfg,P,o):
    """the black holes between the knuckles in the picture of the back of the hand take the skin around them: on the model there lies a finger. hand_holes = share of the brightness around, below which it is a hole"""
    from skin import fblur
    D=P.data.copy(); n=0
    for sg in(-1,1):
        c=int(cfg.sleeve_open[sg,'back']); I=slice(0,c) if c<P.w/2 else slice(c,P.w); y=int(o.py('back',cfg.wrist_[sg][1])); J=slice(y-70,y+70); a=D[J,I]; m=P.mask[J,I]; blur=lambda w,r: np.stack([fblur((a*w[...,None]).astype(np.float32),r)[...,i] for i in range(3)],-1)/np.maximum(fblur(np.repeat(w[...,None],3,-1).astype(np.float32),r),1e-3)
        hole=np.zeros(m.shape,bool); L=a.sum(-1)
        for _ in range(3): hole=m&(L<cfg.hand_holes*blur((m&~hole)*1.,9).sum(-1))
        for _ in range(2): e=np.pad(hole,1); hole=e[1:-1,1:-1]|e[:-2,1:-1]|e[2:,1:-1]|e[1:-1,:-2]|e[1:-1,2:]
        k=fblur(np.repeat(hole[...,None]*1.,3,-1).astype(np.float32),.8); k=np.maximum(k,hole[...,None]); D[J,I]=a+(blur((m&~hole)*1.,3)-a)*k; n+=int(hole.sum())
    print('back of the hands: holes filled,',n,'pixels'); P.data=D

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
                X,lo,hi,last=M[sg]; start,end,Y,l,h=M[sg,v]; a=ax[k]; u=np.where(a>cu,start+(a-cu)*(end-start)/(last-cu),np.maximum(start+(a-cu),start) if start>cu+1 else WR.column(v,sg,a)); u=np.maximum(u,cfg.skin_from[sg,v])      # never the cloth of the cuff
                if v=='front': far,near_=start+getattr(cfg,'palm_free',.47)*(end-start),start+getattr(cfg,'palm_from',.22)*(end-start); bare=near_+np.abs((u-near_+far-near_)%(2*(far-near_))-(far-near_)); u=np.where((hid[k]>.5)&(u>near_),bare,u); L_=end-start; u=np.where((tip[k]>.5)&(hid[k]<=.5),np.interp(u,start+np.array([.34,.74])*L_,start+np.array([.57,.74])*L_,right=0)*(u<=start+.74*L_)+u*(u>start+.74*L_),u)     # and the ends of the fingers over it, which are rolled in there, take the skin of the fingers
                # the palm behind the fingers: the picture shows the fingers there, so the bare part of the palm goes on, mirrored
                f=((y[k]-np.interp(a,X,lo))/np.maximum(np.interp(a,X,hi)-np.interp(a,X,lo),5)).clip(.02,.98); e=np.arctan2(n[k,1],np.abs(n[k,2])); e=(np.sin(e)*.25+e/(np.pi/2)*.75)*.955; f=f+((e*.5+.5)-f)*(1-smooth(a,cu-2,cu+34)); row=np.interp(u,Y,l)+f*(np.interp(u,Y,h)-np.interp(u,Y,l))
                if sg in WR.S: w_=1-smooth(a,cu+16,cu+44); r_,to=WR.row(v,sg,u,p[k]); row=row+(r_-row)*w_; near[k]=w_; face[k]+=(smooth(to,-.14,.14)-face[k])*w_*(1-smooth(a,cu+4,cu+22))
                c[k]=H[v](o.px(v,u*sg),o.py(v,row))
                if v=='front' and hasattr(cfg,'fist'):       # beside the fingers of the picture too only bare palm (at the top edge the picture has the thumb: that stays)
                    j=(hid[k]<=.5)&(a>cu+(getattr(cfg,'palm_free',.47)*(last-cu) if hasattr(cfg,'palm_from') else 44))&(bare<u-.01)&(f<.86); i=np.nonzero(k)[0][j]; c[i]=mix(H[v](o.px(v,bare[j]*sg),o.py(v,np.interp(bare[j],Y,l)+f[j]*(np.interp(bare[j],Y,h)-np.interp(bare[j],Y,l)))),c[i],smooth(f[j],.7,.86))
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
    cfg=reg.c; o,b=fitted(cfg,reg); q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); w=cfg.world
    import pack,yoke as yk; reserved=[(3968,3968,4096,4096)]+([(2280,1800,4070,2180)] if hasattr(cfg,'collar3d') else [])+([(2280,2200,4070,2560)] if 'yoke' in b else [])+([yk.BOX] if 'chest' in b else [])
    cuffs=cuff(cfg,b,o) if hasattr(cfg,'cuffs') else []; reserved+=[v[-1] for v in cuffs]
    placed=places(cfg,b,model.atlas.mask,reserved,lambda p: {0:1.1,1:1.15,2:1.15}.get(p,.8))
    X=np.arange(0,900,4.); hc={}
    for sg in(-1,1): m0,m1=crossings(q,t[~(np.isin(part,(3,4))|b['lining'])],0,1,X*sg,q[:,1]>w['bottom']-120); hc[sg]=(gauss(fill((m1-m0)/2),2),gauss(fill((m1+m0)/2),2))
    LY=np.arange(w['sole']+3,w['crotch']+10,4.); l0,l1=crossings(q,t,1,0,LY,b['vp']==6); l0,l1=gauss(fill(l0),3),gauss(fill(l1),3); legs=(LY,(l0+l1)/2,(l1-l0)/2)
    M_=hand_ends(cfg,o,b); tone(model,cfg,reg,o); done=[]; pics=None; M=smoother(q,t[part<5],n)
    import cloth; cloth.start(model,cfg)
    if hasattr(cfg,'collar3d'): import collar; pics=collar.plates(cfg,reg,o)
    elif hasattr(cfg,'bare'): import throat; pics=throat.shoulders(cfg,reg,o)
    torso=body_shader(cfg,reg,o,legs,getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9,pics)
    for name,parts,sh in(('Body',(0,5,6),torso),('Arms',(1,2),arm_shader(cfg,reg,o,pics,torso)),('Hands',(3,4),None)):
        s=np.isin(b.get('show',part),parts); tt=t[s]; uv=placed[s].copy()
        corner=np.concatenate([tt[...,None],np.rint(uv*8),np.repeat(b['lining'][s][:,None,None],3,1)],-1).reshape(-1,4); _,f,inv=np.unique(corner,axis=0,return_index=True,return_inverse=True); vi=tt.ravel()[f]; T=inv.reshape(-1,3); U=uv.reshape(-1,2)[f]; p=q[vi]; N=n[vi]; W=b['W'][vi]
        W=W/np.maximum(W.sum(1),1e-9)[:,None]
        if sh is None:
            if hasattr(cfg,'hand_holes'): heal(cfg,reg.body['back'],o)
            sh=hand_shader(cfg,reg,o,M_); attr=np.column_stack([b['light'][vi],b['hid'][vi],b['tip'][vi],b['grip'][vi]])
        else: sg=np.where(p[:,0]>0,1,-1); attr=np.column_stack([np.where(sg>0,np.interp(abs(p[:,0]),X,hc[1][i]),np.interp(abs(p[:,0]),X,hc[-1][i])) for i in(0,1)]+[M[vi][:,0]])
        if name=='Arms': attr[:,0]*=np.where(b['lining'][s][f//3],-1,1)
        if name=='Hands': model.atlas.after=None
        if name=='Body' and 'yoke' in b: import yoke; cloth.start(model,cfg,True); yoke.build(model,cfg,b,sh); cloth.start(model,cfg)
        # some charts of the hands lie a little over themselves: what lies in the light is painted last
        grip.draw(model.atlas,name,U,T,np.column_stack([p,N,attr]),sh); done.append((name,p,T,U,W,N,attr))
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,ca)
    cloth.start(model,cfg,None)
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    for P,at,rev,box in cuffs: sh=arm_shader(cfg,reg,o,pics); model.patch('Arms',P,box,lambda p,n,a: sh(np.column_stack([a[:,2],p[:,1:]]),n,a[:,:2])*a[:,3:],None,rev,attr=at)
    model.atlas.after=None
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v))) for v in('front','back','left')}; hand=done.pop(); done+=[extra] if 'chest' in b else []; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])
    for n_,p,T,U,W,N in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2): model.add(n_,p,T,U,W,N)
    model.add('Hands',*hand[1:6])
    if 'yoke' in b: import yoke; yoke.light(model,cfg)
    return b

def give(cfg,b,sg,m,R,x1,A,most=7.):
    """how far the end of the cuff goes back per angle, where the ball of the thumb would stand out through it (the hands are the same for all men, so the cloth gives way)"""
    q=b['q']; t=b['tris'][b['part']==(3 if sg<0 else 4)]; p=q[t]*[sg,1,1]; X=np.arange(x1-most-3,x1+1.6,.5); back=np.zeros(len(A))
    for x in X[::-1]:
        r=np.zeros(len(A))
        for i,j in((0,1),(1,2),(2,0)): u,v=p[:,i],p[:,j]; k=(u[:,0]-x)*(v[:,0]-x)<0; f=((x-u[k,0])/(v[k,0]-u[k,0]))[:,None]; c=(u[k]+f*(v[k]-u[k]))[:,1:]-m; a=np.arctan2(c[:,0],c[:,1]); h=np.hypot(*c.T); r=np.maximum(r,[h[np.abs(np.angle(np.exp(1j*(a-w))))<.13].max(initial=0) for w in A])
        back=np.where(r>R-1.2,x1-x+.7,back)
    back=back[:-1].clip(0,most); back=np.maximum(back,np.maximum(np.roll(back,1),np.roll(back,-1))); back=np.convolve(np.pad(back,2,mode='wrap'),np.array([1,2,3,2,1])/9,'valid'); print('cuff',sg,'gives way to the thumb by (mm)',back.round(1).tolist()); return np.r_[back,back[:1]]

def cuff(cfg,b,o,cols=29):
    """cuffs=dict(start,end,out,box=[left,right],cloth={(side,view): last column of the picture that is cloth only}): a clean end of the sleeve over the hand; sleeve and hand of the body meet in a jagged line"""
    c=cfg.cuffs; q=b['q']; t=b['tris'][np.isin(b['part'],(1,2,3,4))]; x0,x1=c.get('start',690.),c.get('end',734.); out=[]; e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0)
    for sg,box in zip((-1,1),c['box']):
        def ring(X):
            u,v=q[e[:,0]]*[sg,1,1],q[e[:,1]]*[sg,1,1]; k=(u[:,0]-X)*(v[:,0]-X)<0; f=((X-u[k,0])/(v[k,0]-u[k,0]))[:,None]; return (u[k]+f*(v[k]-u[k]))[:,1:]
        S=ring(x0+4); m=(S.min(0)+S.max(0))/2; A=np.linspace(-np.pi,np.pi,cols); Q=np.concatenate([ring(X) for X in np.arange(x0,min(x1,cfg.world['wrist']+14),4.)])-m; a=np.arctan2(Q[:,0],Q[:,1]); r=np.hypot(*Q.T); R0=np.array([r[np.abs(np.angle(np.exp(1j*(a-w))))<.2].max() for w in A]); s=S-m; a,r=np.arctan2(s[:,0],s[:,1]),np.hypot(*s.T); R1=np.array([r[np.abs(np.angle(np.exp(1j*(a-w))))<.16].max() for w in A])
        even=lambda v: (lambda w: np.r_[w,w[:1]])(np.convolve(np.pad(v[:-1],2,mode='wrap'),np.array([1,2,3,2,1])/9,'valid')); R0,R1=even(R0),even(R1); g=c.get('out',2.); W=cfg.world['wrist']
        rows=[(x0,R1-1.5,1.),(x0+3,R1+g*.6,1.),((x0+x1)/2,np.maximum(R1,R0)*.6+R1*.4+g,1.),(x1-2,np.maximum(R1,R0)+g,1.),(x1,np.maximum(R1,R0)+g-1.5,.8),(x1-1,np.maximum(R1,R0)-1.5,.5),(x1-5,np.maximum(R1,R0)-4,.35),(x1-6,np.maximum(R1,R0)*.45,.15)]
        P=np.stack([np.column_stack([np.full(cols,X*sg),m[0]+r_*np.sin(A),m[1]+r_*np.cos(A)]) for X,r_,_ in rows]); h=(np.ptp(P[1,:,1])/2); to=min([W-c.get('inset',6.)]+[float(abs(o.h(v,k))) for (s_,v),k in c.get('cloth',{}).items() if s_==sg]); src=[sg*np.interp(X,(x0,x1),(x0,to)) for X,_,_ in rows]
        if c.get('cloth'): g_=give(cfg,b,sg,m,np.maximum(R1,R0)+g,x1,A); P[:,:,0]-=sg*g_*smooth(np.array([X for X,_,_ in rows]),(x0+x1)/2-1,x1-6)[:,None]
        at=np.stack([np.stack([np.full(cols,h),np.full(cols,m[0]),np.full(cols,X),np.full(cols,d)],-1) for X,(_,_,d) in zip(src,rows)]); out.append((P,at,sg>0,box))
    print('cuffs: from',x0,'to',x1,'mm, radius',[int(v) for v in(R1.min(),R1.max(),R0.max())]); return out

def tone(model,cfg,reg,o):
    """bare skin in the body pictures gets the tone of the painted neck: they are lit differently from the portraits. The hands beyond a sleeve stay as they are: their shade was lifted, the lit skin beside it was not (HANDS.md, bare arms)"""
    want=getattr(model,'neck_tone',None)
    if want is None: return
    C0,C1=cfg.collar; A=reg.body['front'].data; k=o.s['front']; r=int(o.py('front',C1-20)); c=int(o.x0['front']); n=max(int(5*k),3); ref=np.median(A[r-n:r+n,c-3*n:c+3*n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30); t=hue(ref)
    if not(ref[0]>ref[1]*1.1>ref[2]*1.15 and ref.sum()>150): print('chest: no bare skin at the neckline',ref.round()); return
    # the skin that touches the neckline, a little further down
    r2=int(o.py('front',C0-15)); a,b=min(r,r2)-n,max(r,r2)+n; w=A[a:b,c-int(45*k):c+int(45*k)].reshape(-1,3); s=(np.abs(hue(w)-t).sum(-1)<.08)&(w.sum(-1)>.55*ref.sum())&(w.sum(-1)<1.5*ref.sum()); have=np.median(w[s],0) if s.sum()>200 else ref; gain=(want/have).clip(.6,1.5); print('chest: skin',have.round(),'-> tone of the neck',want.round())
    from skin import soft
    for v,P in reg.body.items(): D=P.data; m=1-smooth(np.abs(hue(D)-t).sum(-1),.10,.17); m=m*smooth(D.sum(-1),.30*ref.sum(),.45*ref.sum())*(D.sum(-1)<1.6*ref.sum()); m=soft(m.astype(np.float32),1.); hand=[c for (_,v_),c in getattr(cfg,'sleeve_open',{}).items() if v_==v]; m=m*((np.arange(m.shape[1])>min(hand)+14)&(np.arange(m.shape[1])<max(hand)-14)) if hand else m; P.data=P.base=(D*(1+(gain-1)*m[...,None])).clip(0,255).astype(np.float32)

from PIL import Image
