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
        X=np.arange(cfg.neck_edge,w['wrist']+2,4.)*sg; C=o.cols(X); C[:,1]=np.fmin(C[:,1],o.cols(X,'back')[:,1]) if hasattr(cfg,'slope') else C[:,1]; m0,m1=crossings(z['game']['pos'],z['game']['tris'],0,1,X,z['game']['pos'][:,1]>w['bottom']-120); c0,c1=(gauss(fill(C[:,i]),sm) for i in(0,1)); m0,m1=(gauss(fill(v),sm) for v in(m0,m1)); a=np.abs(X); s=(x*sg>cfg.neck_edge)&(y>w['bottom']-120)&~np.isin(vp,(5,6)); g=lambda v: np.interp(np.abs(x[s]),a,v); arm=smooth(np.abs(x[s]),w['armpit']-5,w['armpit']+45)
        cm,ct=(g(m0)+g(m1))/2,(g(c0)+g(c1))/2; r=((g(c1)-g(c0))/np.maximum(g(m1)-g(m0),10)).clip(.55,1.5); axis=np.interp(np.abs(x[s]),[abs(J[7][0]),abs(J[8][0]),w['wrist']],[J[7][2],J[8][2],J[8][2]])
        dy=ct+(y[s]-cm)*r-y[s]; top=(g(c1)-g(m1)).clip(-60,30)*smooth(y[s],g(m1)-110,g(m1)); q[s,1]+=np.clip(mix(top[:,None],dy[:,None],arm)[:,0],-60,limit)*smooth(np.abs(x[s]),cfg.neck_edge,cfg.neck_edge+28); q[s,2]+=(d[s]-axis)*(r-1)*arm
    if hasattr(cfg,'slope'): q=slope(cfg,q,p,t,vp)
    lady.hands(cfg,o,z,q)
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    if hasattr(cfg,'flush'): q=flush(cfg,q,t,vp)
    if hasattr(cfg,'soften'): q=soften(cfg,q,t,vp)
    return dict(z,q=q,vp=vp)

def soften(cfg,q,t,vp):
    """soften=[(x0,x1,y0,y1,z0,z1,rounds)...]: folds of the game's jacket (both sides) become a smooth surface; only the depth changes, so the outlines from the front and from the back stay"""
    _,k=np.unique(q.round(2),axis=0,return_inverse=True); k=k.ravel(); m=k.max()+1; T=k[t]; e=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0); e=e[e[:,0]!=e[:,1]]; e=np.r_[e,e[:,::-1]]; c=np.maximum(np.bincount(e[:,0],minlength=m),1); p=np.zeros((m,3)); p[k]=q
    for x0,x1,y0,y1,z0,z1,n in cfg.soften:
        g=lambda v,a,b,f: smooth(v,a-f,a+f)*(1-smooth(v,b-f,b+f)); w=g(np.abs(p[:,0]),x0,x1,10)*g(p[:,1],y0,y1,12)*g(p[:,2],z0,z1,12); z=p[:,2].copy()
        for _ in range(n): L=np.bincount(e[:,0],z[e[:,1]],m)/c; z=z+(L-z)*.6*w
        print('fold smoothed, moved by',np.round((z-p[:,2]).min(),1),np.round((z-p[:,2]).max(),1),'mm'); p[:,2]=z
    q=q.copy(); q[:,2]=p[k,2]; return q

def slope(cfg,q,p,t,vp):
    """slope=[(distance from the middle, height)...]: top of the bare shoulders where hair hides them in the pictures (the outline there is the one of the hair)"""
    w=cfg.world; sx,sy=np.array(cfg.slope,float).T; q=q.copy(); y0=w['bottom']-120
    for sg in(-1,1):
        X=np.arange(104.,185.,4.); _,m=crossings(q,t,0,1,X*sg,q[:,1]>y0); m=gauss(fill(m),1.5); d=(np.interp(X,sx,sy)-m)*(1-smooth(X,155,182)); ax=q[:,0]*sg; s=(ax>30)&(ax<185)&(q[:,1]>y0)&~np.isin(vp,(5,6)); a=ax[s]; top=np.interp(a,X,m); q[s,1]+=np.interp(a,X,d)*smooth(a,30,100)*smooth(q[s,1],top-90,top); print('shoulder slope',sg,'moved by',d.min().round(1),d.max().round(1),'mm')
    return q

def flush(cfg,q,t,vp):
    """flush=(y0,y1): the hem band of the game's jacket and its lower edge stand out from the body; between these heights the body runs on evenly"""
    y0,y1=cfg.flush; lo,hi=y0-60,y1+60; k=np.isin(vp,(0,5,6))&(q[:,1]>lo)&(q[:,1]<hi); T=t[k[t].all(1)]; c=(q[k,2].min()+q[k,2].max())/2; NA,NY=96,int((hi-lo)/2)+1; R=np.full((NY,NA),np.nan); g=[(i/7,j/7) for i in range(8) for j in range(8-i)]
    for u,v in g: P=q[T[:,0]]*(1-u-v)+q[T[:,1]]*u+q[T[:,2]]*v; i=np.rint((P[:,1]-lo)/2).astype(int).clip(0,NY-1); j=np.rint((np.arctan2(P[:,0],P[:,2]-c)+np.pi)/(2*np.pi)*NA).astype(int)%NA; r=np.hypot(P[:,0],P[:,2]-c); np.fmax.at(R,(i,j),r)
    for j in range(NA): R[:,j]=fill(R[:,j])
    S=np.stack([gauss(R[:,j],getattr(cfg,'flush_soft',9.)) for j in range(NA)],1); S=np.concatenate([S[:,-6:],S,S[:,:6]],1); S=np.stack([gauss(r,1.) for r in S])[:,6:-6]
    a=(np.arctan2(q[k,0],q[k,2]-c)+np.pi)/(2*np.pi)*NA; h=((q[k,1]-lo)/2).clip(0,NY-1.01); i,j=h.astype(int),a.astype(int); u,v=h-i,a-j; at=lambda M: (M[i,j%NA]*(1-v)+M[i,(j+1)%NA]*v)*(1-u)+(M[i+1,j%NA]*(1-v)+M[i+1,(j+1)%NA]*v)*u
    r=np.hypot(q[k,0],q[k,2]-c); w=smooth(q[k,1],y0-22,y0+4)*(1-smooth(q[k,1],y1-4,y1+22)); new=at(S)-np.maximum(at(R)-r-9,0); f=1+(new/r-1)*w; q=q.copy(); print('hem band evened out, moved by',np.round((r*(f-1)).min(),1),np.round((r*(f-1)).max(),1),'mm'); q[k,0]*=f; q[k,2]=c+(q[k,2]-c)*f; return q

def shoe_shader(cfg,reg,o):
    """shoes=dict(sole=mm): in the pictures most of the shoe is under the trousers; the leather goes on there"""
    P=reg.body['left']; D=P.data; G=cfg.shoes; w=cfg.world; r0,r1=int(o.py('left',w['sole']+110)),int(o.py('left',w['sole']+2)); A=D[r0:r1]; red=(A[...,0]>1.7*A[...,1])&(A[...,0]>60)&P.mask[r0:r1]; from skin import shrink
    red=shrink(red.astype(np.float32),3)>.5; col=np.nonzero(red.sum(0)>5)[0]; ys=w['sole']+G.get('sole',22.); hi=float(col.max())-7; lo=float(col.min())+5; top=np.full(D.shape[1],np.nan); bot=top.copy()
    for c in col: v=np.nonzero(red[:,c])[0]; top[c]=v.min()+1; bot[c]=v.max()
    low=np.full(D.shape[1],np.nan); M_=P.mask[r0:]
    for c in col: low[c]=np.nonzero(M_[:,c])[0].max()
    low=gauss(fill(low),3)+r0; top,bot=gauss(fill(top),3)+r0,gauss(fill(bot),3)+r0; print('shoes: leather seen from',np.round(o.h('left',lo)),'to',np.round(o.h('left',hi)),'mm, rows',top[int(lo)].round(),bot[int(lo)].round())
    def shade(p,n,a):
        x,y,z=p.T; nz=n[:,2]; xc=np.where(x>0,np.mean(cfg.foot_[1]),np.mean(cfg.foot_[0])); u=o.px('left',z); u=mix(u[:,None],(hi-12-np.abs(x-xc)*o.s['left']*1.1)[:,None],smooth(nz,.25,.8))[:,0]; m=.7*(hi-lo); e=np.mod(lo-u,2*m); u2=np.where(u<lo,lo+np.minimum(e,2*m-e),np.minimum(u,hi)); b,t_=np.interp(u2,np.arange(len(bot)),bot),np.interp(u2,np.arange(len(top)),top); h=((y-ys)/G.get('high',52.)).clip(0,.93); c=P(u2,b-1-h*(b-t_-2))
        d_=np.interp(u2,np.arange(len(low)),low); sole=P(u2,b+3+((ys-y)/(ys-w['sole'])).clip(0,1)*np.maximum(d_-3-b-3,2)); c=mix(sole,c,smooth(y,ys-1.5,ys+1.5)); dark=1-G.get('shade',.5)*smooth(y,w['sole']+55,w['sole']+105); return c*dark[:,None]
    return shade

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
    inner_=lambda e,s: s*np.max([np.roll(np.pad(s*e,3,mode='edge'),k)[3:-3] for k in range(-3,4)],0)      # folds bite into the outline: the innermost point 12 mm up and down
    ED={v:(lambda E: [gauss(inner_(fill(E.min(1)),1),1.5)+4,gauss(inner_(fill(E.max(1)),-1),1.5)-4])(o.rows(YS,v)[:,:2]) for v in('front','back')}; edge=lambda v,x,y: np.where((y>YS[0])&(y<free-20)&(np.abs(x)<cfg.world['armpit']),np.clip(x,np.interp(y,YS,ED[v][0]),np.interp(y,YS,ED[v][1])),x)      # never the background beside the figure
    SD=o.rows(YS,'left'); SD=[gauss(inner_(fill(SD[:,i]),1-2*i),2) for i in(0,1)]; hole=getattr(cfg,'side_hole',None)
    if hole:
        # the arm hole in the side picture is bent to the one that front and back picture put on the body (points in mm: z, height)
        def ring(L): L=np.array(L,float); c=L[0]; d=L[1:]-c; a=np.arctan2(d[:,1],d[:,0]); i=np.argsort(a); u=np.linspace(-np.pi,np.pi,181); r=np.interp(u,a[i],np.hypot(*d.T)[i],period=2*np.pi); r=np.convolve(np.pad(r[:-1],3,mode='wrap'),np.ones(7)/7,'valid'); return c,u,np.r_[r,r[0]]
        (c0,u0,r0),(c1,_,r1)=ring(hole[0]),ring(hole[1]); r0_=ring(hole[2])[2] if len(hole)>2 else r0      # the third: the side with x<0, where the body differs
        def bent(z,y,x): a=np.arctan2(y-c0[1],z-c0[0]); d=np.hypot(z-c0[0],y-c0[1])-np.where(x<0,np.interp(a,u0,r0_),np.interp(a,u0,r0)); r=np.interp(a,u0,r1)+np.maximum(d,-17)*np.where(d>0,getattr(cfg,'side_trim',1.),1.); w=smooth(d,12,80); return (c1[0]+r*np.cos(a))*(1-w)+z*w,(c1[1]+r*np.sin(a))*(1-w)+y*w,d
    def shade(p,n,attr):
        x,y,z=p.T; nx,ny,nz=n.T; zl=z; y_=y; yl=np.where(np.abs(x)<cfg.world['armpit']+60,np.minimum(y,free-10*np.tanh(np.maximum(free-y,0)/10)*0),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        if hole: zl,yl,dh=bent(z,y,x)
        if hasattr(cfg,'side_inset'): zl=np.where((y_>YS[0])&(y_<free),np.clip(zl,np.interp(y_,YS,SD[0])+cfg.side_inset,np.interp(y_,YS,SD[1])-cfg.side_inset),zl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); own=hole and hasattr(B['front'],'low'); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-5-s_*DN/S1; on=(ax>TX[0]-20)&(ax<RX[-1])&(y>g(RT)-DN-2); y=np.where(on,mix(y[:,None],np.clip(lay,y-30,y+60)[:,None],(1-smooth(g(RT)-y,DN*.4,DN))*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,*((92,106) if own else (cfg.world['armpit']-60,cfg.world['armpit']-15)))))[:,0],y)
        slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-6+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5+slack),y)
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        xf,xb=edge('front',xf,y),edge('back',xb,y); f=B['front'](o.px('front',xf),o.py('front',y)); b=B['back'](o.px('back',xb),o.py('back',np.where(over,y,np.minimum(y,yr)))); f=np.where(over[:,None],b*.95,f); s=B['left'](o.px('left',zl),o.py('left',yl))
        if own: import throat; f,b,s=throat.web(B,x,y,z,ny,nz,f,b,s,dh,cfg)
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=(smooth(-nx*np.sign(x),.2,.5)*(1-smooth(y,cfg.world['crotch']-25,cfg.world['crotch']+10)))
        f=mix(f,B['front'](o.px('front',xi),o.py('front',y)),k); b=mix(b,B['back'](o.px('back',xi),o.py('back',y)),k)
        c=mix(b,f,smooth(nz,-.22,.22)); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); w=np.maximum(smooth(mx,.72,.93),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-(smooth(y_,c0[1]+8,c0[1]+40) if hole else smooth(y,free+25,free+65))); c=mix(c,s,np.where(inner,0,w))
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,.45,.75)*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return mix(c,B['left'](o.px('left',z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k)
    return shade

def arm_shader(cfg,reg,o,B=None,torso=None): return lady.arms(cfg,reg,o,B,arm_shader_(cfg,reg,o,B,torso),torso is not None)

def arm_shader_(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body
    def shade(p,n,attr):
        c_=wrap(p,n,attr)
        if torso is None: return c_
        f_=smooth(np.abs(p[:,0]),cfg.world['armpit']+4,cfg.world['armpit']+52); return mix(torso(p,n,attr),c_,f_)      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    def wrap(p,n,attr):
        x,y,z=p.T; h=attr[:,0]; c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955; yy=c+h*e; flat=smooth(np.abs(x),cfg.world['armpit']-10,cfg.world['armpit']+60); yy=mix(y[:,None],yy[:,None],flat)[:,0]
        f=B['front'](o.px('front',x),o.py('front',yy)); b=B['back'](o.px('back',x),o.py('back',yy)); return mix(b,f,smooth(n[:,2],-.2,.2))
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

def tuck(hand,P,T):
    """the piece of the hand inside the end of the arm stays below the arm as it is after the thinning (its long triangles cut a little into the round, the hand came through beside the strap)"""
    out=hand.copy(); fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); C=P[T].mean(1)
    for sg in(-1,1):
        k=(P[:,0]*sg>lady.CUFF-75)&(P[:,0]*sg<lady.CUFF); a=(P[k].min(0)+P[k].max(0))/2; i=np.nonzero((hand[:,0]*sg<lady.CUFF+25)&(hand[:,0]*sg>0))[0]; e=P[P[:,0]*sg>lady.CUFF-20]; ang=lambda v: np.arctan2(v[:,2],v[:,1])
        v=(hand[i]-a)*[0,1,1]; r=np.linalg.norm(v,axis=1); d=v/np.maximum(r,1e-6)[:,None]; o=np.column_stack([hand[i,0],np.full(len(i),a[1]),np.full(len(i),a[2])]); m=(C[:,0]*sg>lady.CUFF-160)&((fn*(C-[0,a[1],a[2]])*[0,1,1]).sum(1)>0)
        ea=ang(e-a); end=np.array([(e[:,0]*sg)[np.abs((ea-b+np.pi)%(2*np.pi)-np.pi)<.3].max(initial=lady.CUFF) for b in ang(v)])      # the end of the arm is slanted
        S=lady.hit(P,T[m],o,d); to=np.where(np.isfinite(S),np.minimum(r,S-(.5+3.5*smooth(end-hand[i,0]*sg,8,26))),r); out[i]=hand[i]+d*(to-r)[:,None]; print(f'hand {sg:+d}: {int((to<r-.01).sum())} points inside the arm moved below its surface, at most {(r-to).max():.1f} mm, arm ends at {end.min():.0f} .. {end.max():.0f}')
    return out

def build(model,reg):
    cfg=reg.c; o,b=fitted(cfg,reg); q,t,part=b['q'],b['tris'],b['part']; n=normals(q,t); w=cfg.world
    if hasattr(cfg,'flush'):
        # what was the edge of the hem band lies flat in the surface now and looks outwards like it
        k=np.isin(b['vp'],(0,5,6))&(q[:,1]>cfg.flush[0]-18)&(q[:,1]<cfg.flush[1]+18); lo,hi=q[k].min(0),q[k].max(0); out=unit((q-(lo+hi)/2)/((hi-lo)/2)**2*[1,0,1]+[0,1e-9,0]); n=unit(mix(n,unit(out+[0,.2,0]),np.maximum(smooth(np.abs(n[:,1]),.38,.6),1-smooth((n*out).sum(1),.6,.85))*k))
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
        if name=='Body' and hasattr(cfg,'shoes'): oc=b['olduv'][s].mean(1); hb=q[tt][...,1].mean(1); foot=(oc[:,0]>760)&(oc[:,1]<560)&(hb<w['sole']+140); fx=q[tt[foot]][...,0].ravel(); cfg.foot_=[(fx[fx*sg>0].min(),fx[fx*sg>0].max()) for sg in(-1,1)]; model.atlas.paint(U,T[foot],np.column_stack([p,N,attr]),shoe_shader(cfg,reg,o)); print('shoes:',int(foot.sum()),'triangles')
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,ca)
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v))) for v in('front','back','left')}; hand=done.pop(); done+=[extra] if 'chest' in b else []; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])
    for n_,p,T,U,W,N in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2): model.add(n_,p,T,U,W,lady.light(cfg,n_,p,N,hand))
    ends_=[q for l,q in model.parts if l=='Arms'][-1]; hand=(hand[0],tuck(hand[1],ends_['pos']*1000,ends_['tris']),*hand[2:])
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
