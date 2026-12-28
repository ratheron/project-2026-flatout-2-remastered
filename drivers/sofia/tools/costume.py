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

def tube(q,t,use,y0=112.,y1=262.,zc=22.):
    """the waist as one even surface: the lips of the old hem and waistband disappear"""
    c=q[t]; c=c[(c[...,1].max(1)>y0-30)&(c[...,1].min(1)<y1+30)]; g=np.array([(i,j,9-i-j) for i in range(10) for j in range(10-i)])/9.; P=(c[:,None]*g[None,:,:,None]).sum(2).reshape(-1,3); Y=np.arange(y0-30,y1+31,3.); n=72; at=lambda a: (np.degrees(np.arctan2(a[:,0],a[:,2]-zc))%360)/5.
    r=np.hypot(P[:,0],P[:,2]-zc); i=np.rint((P[:,1]-Y[0])/3).astype(int); ok=(i>=0)&(i<len(Y)); R=np.zeros((len(Y),n)); np.maximum.at(R,(i[ok],np.rint(at(P[ok])).astype(int)%n),r[ok]); R[R<40]=np.nan; R=np.stack([gauss(fill(v),3.2) for v in R.T],1); R=np.stack([gauss(np.r_[v[-6:],v,v[:6]],1.)[6:-6] for v in R]); a=at(q); j=a.astype(int)%n; f=a-a.astype(int); u=((q[:,1]-Y[0])/3).clip(0,len(Y)-1.001); i=u.astype(int); u=u-i; at2=lambda k: R[k,j]*(1-f)+R[k,(j+1)%n]*f; to=at2(i)*(1-u)+at2(i+1)*u
    r=np.hypot(q[:,0],q[:,2]-zc); w=smooth(q[:,1],y0,y0+14)*(1-smooth(q[:,1],y1-20,y1))*use*(r>.72*to); s=1+(to/np.maximum(r,1)-1)*w; g_=np.gradient(R,3.,axis=0); h_=(np.roll(R,-1,1)-np.roll(R,1,1))/np.radians(10.); at3=lambda G: (G[i,j]*(1-f)+G[i,(j+1)%n]*f)*(1-u)+(G[i+1,j]*(1-f)+G[i+1,(j+1)%n]*f)*u; er=np.column_stack([q[:,0],0*r,q[:,2]-zc])/np.maximum(r,1)[:,None]; et=np.column_stack([er[:,2],0*r,-er[:,0]]); N=unit(er-et*(at3(h_)/np.maximum(to,1))[:,None]-np.array([0,1.,0])*at3(g_)[:,None]); out=q.copy(); out[:,0]*=s; out[:,2]=zc+(q[:,2]-zc)*s; print('waist evened out: up to',np.abs((to-r)*(w>.5)).max().round(),'mm'); return out,(w,N)

def weld(q,z,w,near=2.):
    """ledges that the even surface has pressed flat: their two edges become one, the triangles between them go"""
    t=z['tris']; e=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); e=e[(w[e]>.5).all(1)&(np.linalg.norm(q[e[:,0]]-q[e[:,1]],axis=1)<near)]; lab=np.arange(len(q)); _,same=np.unique(q.round(3),axis=0,return_inverse=True); same=same.ravel(); first=np.full(same.max()+1,len(q)); np.minimum.at(first,same,np.arange(len(q))); lab=first[same]
    while True:
        m=np.minimum(lab[e[:,0]],lab[e[:,1]]); new=lab.copy(); np.minimum.at(new,lab[e[:,0]],m); np.minimum.at(new,lab[e[:,1]],m); new=new[new]; new=new[lab]
        if (new==lab).all(): break
        lab=new
    c=np.bincount(lab,minlength=len(q)); m=np.stack([np.bincount(lab,q[:,i],len(q)) for i in range(3)],1)/np.maximum(c,1)[:,None]; q=np.where((w>.5)[:,None],m[lab],q); T=lab[t]; keep=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,2]!=T[:,0]); print('waist:',int((~keep).sum()),'pressed triangles left out'); return q,{k:v[keep] if len(v)==len(t) and k in('tris','uvt','part','reg','olduv','lining','src') else v for k,v in z.items()}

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
    tl,tr,tg0,tg1=(clean(R[:,i]) if i<2 else R[:,i] for i in range(4)); exact=getattr(cfg,'waist',False); lo,hi=(gauss(fill(v),.7) for v in(lo,hi)) if exact else map(clean,(lo,hi)); zl,zh=map(clean,(zl,zh)); sl,sr=clean(S[:,0]),clean(S[:,1])
    f=lambda v,yy: np.interp(yy,Y,v)
    k=body&inner; upper=1-smooth(y,w['bottom']-70,w['bottom']+15)
    dx=np.where(x>0,x/np.maximum(f(hi,y),20)*(f(tr,y)-f(hi,y)),x/np.minimum(f(lo,y),-20)*(f(tl,y)-f(lo,y)))
    # legs: inner edge to the gap, outer edge to the outline
    for s,e_in,e_out,ti,to in((Rr,b,hi,tg1,tr),(L,a,lo,tg0,tl)):
        ei=clean(e_in); tt=np.where(np.isfinite(ti),ti,ei); c=Y<crotch-25; tt=np.where(c,gauss(fill(np.where(c,tt,np.nan)),sm*1.5),ei); yy=y[s]; u=(x[s]-f(ei,yy))/np.where(abs(f(e_out,yy)-f(ei,yy))<5,5,f(e_out,yy)-f(ei,yy)); tgt=f(tt,yy)+u*(f(to,yy)-f(tt,yy)); legw=smooth(yy,crotch-5,crotch-60); dx[s]=mix(dx[s,None],(tgt-x[s])[:,None],legw)[:,0]
    wide=70. if exact else limit; q[k,0]+=np.clip(dx,-wide,wide)[k]*np.where(vp[k]==0,upper[k],1)
    u=(d-f(zl,y))/np.maximum(f(zh,y)-f(zl,y),20); dz=f(sl,y)+u*(f(sr,y)-f(sl,y))-d; fade=1-smooth(y,w['stripe']-60,w['stripe']); q[k,2]+=np.clip(dz,-limit,limit)[k]*fade[k]
    ring=None
    if exact: q,ring=tube(q,t[(np.isin(vp[t],(0,5,6))).all(1)&(np.abs(p[t][...,0])<np.abs(J[7][0])+60).all(1)],k)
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
        X=np.arange(cfg.neck_edge,w['wrist']+2,4.)*sg; C=o.cols(X); m0,m1=crossings(z['game']['pos'],z['game']['tris'],0,1,X,z['game']['pos'][:,1]>w['bottom']-120); C[:,0]=np.where(getattr(cfg,'waist',False)&(C[:,0]<w['bottom']-60),np.nan,C[:,0]); c0,c1=(gauss(fill(C[:,i]),sm) for i in(0,1)); m0,m1=(gauss(fill(v),sm) for v in(m0,m1)); a=np.abs(X); s=(x*sg>cfg.neck_edge)&(y>w['bottom']-120)&~np.isin(vp,(5,6)); g=lambda v: np.interp(np.abs(x[s]),a,v); arm=smooth(np.abs(x[s]),w['armpit']-5,w['armpit']+45)
        cm,ct=(g(m0)+g(m1))/2,(g(c0)+g(c1))/2; r=((g(c1)-g(c0))/np.maximum(g(m1)-g(m0),10)).clip(.55,1.5); axis=np.interp(np.abs(x[s]),[abs(J[7][0]),abs(J[8][0]),w['wrist']],[J[7][2],J[8][2],J[8][2]])
        dy=ct+(y[s]-cm)*r-y[s]; top=(g(c1)-g(m1)).clip(-60,30)*smooth(y[s],g(m1)-110,g(m1)); q[s,1]+=np.clip(mix(top[:,None],dy[:,None],arm)[:,0],-60,limit)*smooth(np.abs(x[s]),cfg.neck_edge,cfg.neck_edge+28); q[s,2]+=(d[s]-axis)*(r-1)*arm
    lady.hands(cfg,o,z,q)
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    if exact: q,z=weld(q,dict(z),ring[0])
    return dict(z,q=q,vp=vp,ring=ring)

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
    B=B or reg.body; C0_=cfg.collar[0]; TX=np.arange(66 if getattr(cfg,'no_collar',False) else cfg.neck_edge,cfg.world['armpit']+120+getattr(cfg,'lay_more',0),4.); TY,TB=(np.minimum(shoulder_line(o,TX,v,cfg.world),shoulder_line(o,-TX,v,cfg.world)) for v in('front','back'))
    if getattr(cfg,'no_collar',False):
        # hair beside the neck stands above the shoulder: from the arm inwards the line may rise only gently
        long=getattr(cfg,'hair_on_collar',False); TY=TB=np.minimum(TY,TB)-(6 if long else -3); rise=1.6 if long else 9.
        for i in range(len(TX)-2,-1,-1): TY[i]=min(TY[i],TY[i+1]+rise)
    LT=getattr(cfg,'lay_to',(-60,-15)); TY,TB=(gauss(v,3) for v in(TY,TB)) if hasattr(cfg,'lay_to') else (TY,TB)
    RX=np.arange(60.,cfg.world['armpit']+80+getattr(cfg,'lay_more',0),8.); DN=getattr(cfg,'lay_down',70.); RT,RZ,RF,RB=ridge(cfg,cfg.fitted_[1],RX,DN)
    # beside the chest the side picture shows sleeve and fist: the cloth just below them goes on upwards
    XA=np.arange(cfg.world['armpit']+40,cfg.world['wrist']+60,8.); free=np.nanmin(np.r_[o.cols(XA)[:,0],o.cols(-XA)[:,0]])-getattr(cfg,'side_margin',10); print('side picture free below',round(float(free)),'mm')
    print('top of the sleeve: x, model, picture',[(int(a),int(np.interp(a,RX,RT)),int(np.interp(a,TX,TY)),int(np.interp(a,TX,TB))) for a in range(150,345,15)]); YS=np.arange(cfg.world['hem'],free+40,4.); SL=o.rows(YS); SL=[gauss(fill(SL[:,i]),2) for i in(0,1)]     # close to the outline of the front picture the side picture sees more
    if getattr(cfg,'waist',False):      # an open jacket is wider in the front picture than in the one from behind
        q=o.rows(YS,'back'); WB=gauss(fill((q[:,1]-q[:,0])/2),4); WB=(WB/((SL[1]-SL[0])/2)).clip(.8,1.); narrow=lambda y: 1+(np.interp(y,YS,WB)-1)*smooth(y,YS[0]-40,YS[0])*(1-smooth(y,YS[-1]-30,YS[-1]+50))
    else: narrow=lambda y: 1.
    SB=getattr(cfg,'shoulder_back',None)      # stripes behind the shoulder: ((x, mm behind the ridge),..), width on the model, ((x, mm below the outline of the picture),..), width in the picture
    if SB: BL=gauss(np.minimum(*(shoulder_line(o,g_*TX,'back',cfg.world) for g_ in(-1,1))),2); BL={-1:BL,1:BL}; print('ridge of the shoulder: x, height, z, front, back',[(int(a),int(b_),int(c_),int(d_),int(e_)) for a,b_,c_,d_,e_ in zip(RX,RT,RZ,RF,RB)][:12]); print('outline of the back picture',[(int(a),round(float(b_)),round(float(c_))) for a,b_,c_ in zip(TX,BL[-1],BL[1])][:20])
    def shade(p,n,attr):
        x,y,z=p.T; y_=y; nx,ny,nz=n.T; yl=np.where(np.abs(x)<cfg.world['armpit']+60,np.where(y>free,free-(y-free)*getattr(cfg,'side_mirror',0.),y),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-5-s_*DN/S1; on=(ax>TX[0]-20)&(ax<RX[-1])&(y>g(RT)-DN-2); y=np.where(on,mix(y[:,None],np.clip(lay,y-(30 if not getattr(cfg,'lay_more',0) else 30+50*smooth(ax,190,215)),y+60)[:,None],(1-smooth(g(RT)-y,DN*.4,DN))*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,cfg.world['armpit']+LT[0],cfg.world['armpit']+LT[1])))[:,0],y)
        slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-6+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5+slack),y)
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        f=B['front'](o.px('front',xf),o.py('front',y)); b=B['back'](o.px('back',xb*narrow(y)),o.py('back',np.where(over,y,np.minimum(y,yr)))); f=np.where(over[:,None],b*.95,f); s=B['left'](o.px('left',np.where(yl>getattr(cfg,'side_back',(0,1e9))[1],np.maximum(z,getattr(cfg,'side_back',(0,1e9))[0]),z)),o.py('left',yl))
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=inner[:,None]&(nx[:,None]*np.sign(x[:,None])<-.35)
        f=np.where(k,B['front'](o.px('front',xi),o.py('front',y)),f); b=np.where(k,B['back'](o.px('back',xi),o.py('back',y)),b)
        c=mix(b,f,smooth(nz,-.22,.22)); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); st=getattr(cfg,'side_turn',None); ST=1. if st is None else 1-smooth(y,*st[2:])*1.; ST=0. if st is None else ST*smooth(y,cfg.world['hem']+100,cfg.world['hem']+113)*smooth(nz,-.1,.2)*(1-smooth(z,98,112)); w=np.maximum(smooth(mx,.72,.93) if st is None else smooth((mx-(.72+(st[0]-.72)*ST))/((.93-.72)+((st[1]-st[0])-(.93-.72))*ST),0,1),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-smooth(y,free+25,free+65)); c=mix(c,s,np.where(inner,0,w))
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        if SB:
            I=lambda v: np.interp(ax,*np.array(v,float).T); ax=np.abs(x); s_=np.interp(ax,RX,RZ)-z+np.maximum(np.interp(ax,RX,RT)-y_,0); w_=I(SB[1]); u=(s_-I(SB[0]))/w_; xs=np.sign(x)*np.maximum(ax,SB[4]); d0=np.interp(np.abs(xs),*np.array(SB[2],float).T); d_=np.where(u<0,d0+SB[3]+6-u*w_,np.where(u<1,d0+u*SB[3],d0+SB[3]+(u-1)*w_)).clip(1.5,None); top=np.where(x<0,np.interp(np.abs(xs),TX,BL[-1]),np.interp(np.abs(xs),TX,BL[1]))
            zr=z-np.interp(ax,RX,RZ); k=smooth(ax,58,68)*(1-smooth(ax,SB[5]-3,SB[5]+3))*smooth(y_-np.interp(ax,RX,RT),-85,-60); c=mix(c,f,k*smooth(zr,-3,4)*smooth(nz,-.35,-.2)); k=k*(1-smooth(zr,-3,4))*(1-smooth(u,1.4,2.8))*smooth(ny,-.1,.05); c=mix(c,B['back'](o.px('back',xs),o.py('back',top-d_)),k)
        c=plain_top(cfg,B,o,p,n,c)
        sf=getattr(cfg,'shoulder_side',None)
        if sf:      # (z from, to, height from, to): the stripes behind the shoulder as in the side picture
            q=np.asarray(B['left'](o.px('left',z),o.py('left',np.minimum(p[:,1],sf[3])))); ax=np.abs(x)
            if q.ndim==2 and q.shape[1]==3: k=smooth(z,sf[0]-8,sf[0])*(1-smooth(z,sf[1]-6,sf[1]+6))*smooth(p[:,1],sf[2]-6,sf[2]+4)*smooth(mx,.04,.14)*(1-smooth(p[:,1],sf[3]-7,sf[3]+2))*smooth(ax,58,68)*(1-smooth(ax,178,196))*smooth(q.max(-1),75,100)*(1-smooth(q[:,0]-q[:,1],14,30)); c=mix(c,q,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,.45,.75)*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return mix(c,B['left'](o.px('left',z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k)
    return shade

def plain_top(cfg,B,o,p,n,c):
    """sleeve_top=(x from, to on the arm, x and height from, to of a plain piece of the back picture, gain): the pictures see the top of the sleeve edge-on, there it is plain leather"""
    if not getattr(cfg,'sleeve_top',None): return c
    a0,a1,X0,X1,Y0,Y1,gain=cfg.sleeve_top; x,_,z=p.T; ax=np.abs(x); tri=lambda v,w_: np.abs((v+w_)%(2*w_)-w_); q=B['back'](o.px('back',np.sign(x)*(X0+tri(z+62,X1-X0))),o.py('back',Y1-tri(ax-a0,Y1-Y0)))*gain
    return mix(c,q,smooth(ax,a0-4,a0+12)*(1-smooth(ax,a1-35,a1))*smooth(n[:,1],.35,.8)*(1-smooth(np.maximum(np.minimum(c[:,0],c[:,1])-c[:,2],c[:,2]-c[:,0]),16,32)))

def arm_shader(cfg,reg,o,B=None,torso=None): return lady.arms(cfg,reg,o,B,arm_shader_(cfg,reg,o,B,torso),torso is not None)

def arm_shader_(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body; cf=getattr(cfg,'cuff',None)
    if cf:      # cuff=(from, end of the sleeve, slant of the end, end of the sleeve in the picture): the hem of the picture lies on the end of the sleeve, laid around it by the place and not by the direction
        b_=cfg.fitted_[1]; X_=np.arange(480,638,4.); t_=b_['tris'][np.isin(b_['part'],(1,2))]; CU={s_:[gauss(fill(v),3) for v in crossings(b_['q'],t_,0,1,X_*s_)+crossings(b_['q'],t_,0,2,X_*s_)] for s_ in(-1,1)}
    def shade(p,n,attr):
        c_=plain_top(cfg,B,o,p,n,wrap(p,n,attr))
        if torso is None: return c_
        f_=smooth(np.abs(p[:,0]),cfg.world['armpit']+4,cfg.world['armpit']+52); return mix(torso(p,n,attr),c_,f_)      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    def wrap(p,n,attr):
        x,y,z=p.T; h=attr[:,0]; c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955; yy=c+h*e; flat=smooth(np.abs(x),cfg.world['armpit']-10,cfg.world['armpit']+60); yy=mix(y[:,None],yy[:,None],flat)[:,0]; w=smooth(n[:,2],-.2,.2)
        if cf: ax=np.abs(x); y0,y1,z0,z1=(np.where(x>0,np.interp(ax,X_,CU[1][i]),np.interp(ax,X_,CU[-1][i])) for i in range(4)); u=(2*y-y0-y1)/np.maximum(y1-y0,9); v=(2*z-z0-z1)/np.maximum(z1-z0,9); th=np.arctan2(u,np.abs(v)); k=smooth(ax,500,560); e=(.25*np.sin(th)+.75*th/(np.pi/2))*.955; yy=yy*(1-k)+((y0+y1)/2+(y1-y0)/2*e)*k; w=w*(1-k)+smooth(v,-.2,.2)*k; end=cf[1]+cf[2]*u.clip(-1,1)-cf[4]*(x<0); out_=smooth(ax-end,.3,1.6); x=x+np.sign(x)*smooth(ax,cf[0],end)*(cf[3]-end)-np.sign(x)*np.maximum(ax-end,0)
        f=B['front'](o.px('front',x),o.py('front',yy)); b=B['back'](o.px('back',x),o.py('back',yy)); return mix(b,f,w)
    return shade

def fitted(cfg,reg):
    """the fitted body, worked out once (the hair needs it before the clothes are painted)"""
    if not hasattr(cfg,'fitted_'):
        o=Outline(reg)
        # the shoulder line starts where neither collar nor hair stand above it
        while cfg.neck_edge<200 and np.nanmax(o.cols(np.array([-1.,1.])*cfg.neck_edge)[:,1])>cfg.collar[1]-(12 if cfg.gender=='female' else -30): cfg.neck_edge+=4
        print('shoulder line from',cfg.neck_edge); b=fit(cfg,reg,o); cfg.fitted_=(o,b)
        if getattr(cfg,'no_collar',False): import yoke; yoke.prepare(cfg,b,o)
        if hasattr(cfg,'back_line'):      # [(height, z) in mm]: the upper back as flat as in the picture from the side; the body of the game is rounder there. Body and shoulder piece move together
            Y=np.arange(cfg.back_line[-1][0],cfg.back_line[0][0]+1,6.); L=np.array(cfg.back_line,float)[::-1]; torso=np.zeros(len(b['q']),bool); torso[np.unique(b['tris'][b['part']==0])]=True; now=gauss(fill(crossings(b['q'],b['tris'][b['part']==0],1,2,Y,torso&(np.abs(b['q'][:,0])<75))[0]),1.5); z0=-55.; k=np.clip((np.interp(Y,L[:,0],L[:,1])-z0)/np.minimum(now-z0,-1),.5,1.); k=gauss(k,1.); df=np.gradient(k,Y); print('back:',now[::4].round(),'times',k[::4].round(2))
            def flat(q,n=None):
                q=q.copy(); x,y,z=(q[...,i].copy() for i in range(3)); w=1-smooth(np.abs(x),110,185); f=1-(1-np.interp(y,Y,k))*w; s=z<z0; q[...,2]=np.where(s,z0+(z-z0)*f,z)
                if n is None: return q
                g=np.interp(y,Y,df,left=0,right=0)*w*(z-z0); return q,np.where(s[...,None],unit(np.stack([n[...,0],n[...,1]-g/f*n[...,2],n[...,2]/f],-1)),n)
            b['q'][:]=flat(b['q'])
            if 'yoke' in b: P,N,*r_=b['yoke']; b['yoke']=(*flat(P,N),*r_)
            if 'sq' in b: b['sq']=flat(b['sq'])
    return cfg.fitted_

def build(model,reg):
    cfg=reg.c; o,b=fitted(cfg,reg); q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); w=cfg.world
    if b.get('ring'): n=unit(mix(n,b['ring'][1],smooth(b['ring'][0],0,.6)))       # folds of the old hem face the way the even surface does
    import pack,yoke as yk; reserved=[(3968,3968,4096,4096)]+([(2280,1800,4070,2180)] if hasattr(cfg,'collar3d') else [])+([(2280,2200,4070,2560)] if 'yoke' in b else [])+([yk.BOX] if 'chest' in b else [])
    placed=lady.places(cfg,b,model.atlas.mask,reserved,lambda p: {0:1.1,1:1.15,2:1.15}.get(p,.8))
    X=np.arange(0,900,4.); hc={}
    for sg in(-1,1): m0,m1=crossings(q,t[~(np.isin(part,(3,4))|b['lining'])],0,1,X*sg,q[:,1]>w['bottom']-120); hc[sg]=(gauss(fill((m1-m0)/2),2),gauss(fill((m1+m0)/2),2))
    LY=np.arange(w['sole']+3,w['crotch']+10,4.); l0,l1=crossings(q,t,1,0,LY,b['vp']==6); l0,l1=gauss(fill(l0),3),gauss(fill(l1),3); legs=(LY,(l0+l1)/2,(l1-l0)/2)
    old=np.asarray(Image.open(kit.K/f'current/{kit.SKIN[cfg.name]}.png').convert('RGB')).astype(np.float32)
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
        if name=='Arms': N,attr=lady.cuff(b,q,s,tt,vi,f,N,attr)
        if name=='Body' and 'yoke' in b: import yoke; yoke.build(model,cfg,b,sh)
        lady.draw(model.atlas,name,U,T,np.column_stack([p,N,attr]),sh); done.append((name,p,T,U,W,N,attr))
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,ca)
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v))) for v in('front','back','left')}; hand=done.pop(); done+=[extra] if 'chest' in b else []; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400+min(getattr(model,'spare_',0),100)-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])
    paint_={'Body':torso,'Chest':torso,'Arms':arm_shader(cfg,reg,o,pics,torso)}      # rounding and relief move the points sideways too: painted again where they are now, otherwise prints break where two pieces or folds meet
    for n_,p,T,U,W,N,N0,at in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2): model.add(n_,p,T,U,W,lady.light(cfg,n_,p,N,hand)); model.atlas.paint(U,T,np.column_stack([p,N0,at]),paint_[n_])
    model.add('Hands',*hand[1:6])
    if 'yoke' in b: import yoke; yoke.light(model,cfg)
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

def skin_colour(cfg,reg,o):
    x=np.linspace(cfg.world['wrist']+25,cfg.world['wrist']+75,30); y=np.linspace(-12,12,12)+o.cols(np.array([cfg.world['wrist']+45.])).mean(); g=np.meshgrid(x,y); a=np.concatenate([reg.body['front'](o.px('front',sg*g[0]),o.py('front',g[1])).reshape(-1,3) for sg in(-1,1)]); return np.median(a,0)
from PIL import Image
