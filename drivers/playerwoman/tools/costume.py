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
        X=np.arange(cfg.neck_edge,w['wrist']+2,4.)*sg; C=o.cols(X); m0,m1=crossings(z['game']['pos'],z['game']['tris'],0,1,X,z['game']['pos'][:,1]>w['bottom']-120); c0,c1=(gauss(fill(C[:,i]),sm) for i in(0,1)); m0,m1=(gauss(fill(v),sm) for v in(m0,m1)); a=np.abs(X); s=(x*sg>cfg.neck_edge)&(y>w['bottom']-120)&~np.isin(vp,(5,6)); g=lambda v: np.interp(np.abs(x[s]),a,v); arm=smooth(np.abs(x[s]),w['armpit']-5,w['armpit']+45)
        cm,ct=(g(m0)+g(m1))/2,(g(c0)+g(c1))/2; r=((g(c1)-g(c0))/np.maximum(g(m1)-g(m0),10)).clip(.55,1.5); axis=np.interp(np.abs(x[s]),[abs(J[7][0]),abs(J[8][0]),w['wrist']],[J[7][2],J[8][2],J[8][2]])
        dy=ct+(y[s]-cm)*r-y[s]; top=(g(c1)-g(m1)).clip(-60,30)*smooth(y[s],g(m1)-110,g(m1)); q[s,1]+=np.clip(mix(top[:,None],dy[:,None],arm)[:,0],-60,limit)*smooth(np.abs(x[s]),cfg.neck_edge,cfg.neck_edge+28); q[s,2]+=(d[s]-axis)*(r-1)*arm
    lady.hands(cfg,o,z,q)
    if getattr(cfg,'no_collar',False): q=flatten(cfg,q,p,t,vp)
    for a in getattr(cfg,'iron',[]): q=iron(q,t,*a)
    return dict(z,q=q,vp=vp)

def iron(q,t,at,size,rounds=8):
    """evens out a fold of the game's mesh: at = (x,y,z), size = half axes of the place in mm, on both sides"""
    _,f,k=np.unique(q.round(2),axis=0,return_index=True,return_inverse=True); k=k.ravel(); T=k[t]; e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]); e=np.unique(np.sort(e[e[:,0]!=e[:,1]],1),axis=0); e=np.r_[e,e[:,::-1]]; p=q[f].copy(); w=1-smooth(np.linalg.norm((p-[0,at[1],at[2]]-np.abs([[at[0],0,0]])*np.where(p[:,:1]>0,1,-1))/size,axis=1),.6,1.); c=np.maximum(np.bincount(e[:,0],minlength=len(p)),1); p0=p.copy()
    for _ in range(rounds): p=mix(p,np.stack([np.bincount(e[:,0],p[e[:,1],i],len(p)) for i in range(3)],1)/c[:,None],.6*w)
    print('ironed',int((w>.3).sum()),'points, up to',np.linalg.norm(p-p0,axis=1).max().round(),'mm'); return p[k]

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
        long=getattr(cfg,'hair_on_collar',False); TY=TB=np.minimum(TY,TB)-(6 if long else -3); rise=getattr(cfg,'shoulder_rise',1.6 if long else 9.)
        for i in range(len(TX)-2,-1,-1): TY[i]=min(TY[i],TY[i+1]+rise)
    RX=np.arange(60.,cfg.world['armpit']+80,8.); DN=70.; RT,RZ,RF,RB=ridge(cfg,cfg.fitted_[1],RX,DN)
    # beside the chest the side picture shows sleeve and fist: the cloth just below them goes on upwards
    XA=np.arange(cfg.world['armpit']+40,cfg.world['wrist']+60,8.); free=np.nanmin(np.r_[o.cols(XA)[:,0],o.cols(-XA)[:,0]])-getattr(cfg,'side_margin',10); print('side picture free below',round(float(free)),'mm')
    YS=np.arange(cfg.world['hem'],free+40,4.); SL=o.rows(YS); SL=[gauss(fill(SL[:,i]),2) for i in(0,1)]     # close to the outline of the front picture the side picture sees more
    low=cuffs(cfg,reg,o) if hasattr(cfg,'cuffs') else None
    def shade(p,n,attr,rows=False):
        x,y,z=p.T; nx,ny,nz=n.T; df,db,dl=low(p) if low else (0,0,0); yl=np.where(np.abs(x)<cfg.world['armpit']+60,np.minimum(y,2*free-y if getattr(cfg,'side_mirror',False) else free),y); yl=np.where(y>cfg.collar[0]-30,y,yl)
        # top of the shoulders: the pictures see it edge-on, so the cloth is laid over it from the front and from the back
        ax=np.abs(x); g=lambda v: np.interp(ax,RX,v); front=z>g(RZ); s_=np.abs(z-g(RZ))+np.maximum(g(RT)-y,0); S1=DN+np.where(front,g(RF),g(RB)).clip(5,120); lay=np.interp(ax,TX,np.minimum(TY,TB))-((lambda m: m+np.abs(s_*DN/S1*np.where(front,1,.8)-m))(np.where(front,*cfg.arm_edge)) if hasattr(cfg,'arm_edge') else 5+s_*DN/S1); on=(ax>TX[0]-20)&(ax<RX[-1]+4)&(y>g(RT)-DN-2); y=np.where(on,mix(y[:,None],np.clip(lay,y-30,y+60)[:,None],(1-smooth(g(RT)-y,DN*.4,DN))*(1-smooth(np.abs(nz),*cfg.lay) if hasattr(cfg,'lay') else 1)*smooth(ax,TX[0]-20,TX[0]+34)*(1-smooth(ax,*(cfg.world['armpit']+np.array(getattr(cfg,'lay_to',(-60,-15)))))))[:,0],y)
        zs=z+np.interp(y,cfg.side_shift['y'],cfg.side_shift['mm'])*(1-smooth(z,*cfg.side_shift['z'])) if hasattr(cfg,'side_shift') else z
        slack=90*(1-smooth(np.abs(x),TX[0]-22,TX[0]+34))**2; far=np.abs(x)>TX[0]-20; yr=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TB)-(cfg.arm_edge[1] if hasattr(cfg,'arm_edge') else 6)+slack),y); y=np.where(far,np.minimum(y,np.interp(np.abs(x),TX,TY)-5+slack),y)
        if rows: return y,yr
        if getattr(cfg,'no_collar',False) and getattr(cfg,'hair_on_collar',False) and B is reg.body:
            # bare shoulder under the hair: its top takes the skin from further out
            ax=np.abs(x); out=smooth(y,np.interp(ax,TX,TY)-34,np.interp(ax,TX,TY)-10)*(ax>70)*(ax<168)>.5; x=np.where(out,np.sign(x)*(168+(168-ax)*.25),x)
        # where hair hangs over the collar in the pictures: the cloth just below its ends
        over=(B is reg.body)&(y>ends-14)&(y>C0_+getattr(cfg,'collar_from',6))&(np.abs(x)<100); y=np.where(over,np.maximum(ends-14-(y-ends+14)*.25,C0_-20),y); xb=np.where(over,x*np.minimum(1,getattr(cfg,'collar_half',78)/np.maximum(np.abs(x),1)),x)
        # cloth beside the neck never shows the neck
        e=np.where(x>0,np.interp(y,NY,NR),np.interp(y,NY,NL)); near=(y>nk)&(e>1)&(np.abs(x)<150)&(not getattr(cfg,'no_collar',False)); xf=np.where(near,np.where(x>0,1,-1)*np.maximum(np.abs(x),e+7),x)
        f=B['front'](o.px('front',xf),o.py('front',y+df)); b=B['back'](o.px('back',xb),o.py('back',np.where(over,y,np.minimum(y,yr))+db)); f=np.where(over[:,None],b*.95,f); s=B['left'](o.px('left',zs),o.py('left',yl+dl))
        inner=(y<cfg.world['crotch']+10)&(np.sign(nx)!=np.sign(x)); lc=np.interp(y,legs[0],legs[1]); lh=np.interp(y,legs[0],legs[2]); th=np.arctan2(np.abs(nx),np.abs(nz)); xi=np.sign(x)*(lc-lh*(.25*np.sin(th)+.75*th/(np.pi/2))*.93); k=inner[:,None]&(nx[:,None]*np.sign(x[:,None])<-.35); up_=smooth(y,cfg.world['sole']+50,cfg.world['sole']+80) if low else np.ones(len(y))      # shoes: like the outer side
        f=np.where(k,mix(f,B['front'](o.px('front',xi),o.py('front',y+df)),up_),f); b=np.where(k,mix(b,B['back'](o.px('back',xi),o.py('back',y+db)),up_),b)
        throat=(getattr(cfg,'bare',None) or {}).get('skin_only',False)&(z>cfg.world.get('neckz',0.)+8)&(y>C0_-45)&(np.abs(x)<e)      # beside the throat the surface leans backwards: still the front picture
        c=mix(b,f,np.where(throat,1,smooth(nz,-.22,.22))); mx=np.abs(attr[:,2]) if attr.shape[1]>2 else np.abs(nx); mx=np.where(y<cfg.world['crotch']-60,np.maximum(mx,np.abs(nx)/np.maximum(np.hypot(nx,nz),.4)*(1-smooth(ny,.1,.35))*smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)),mx) if hasattr(cfg,'cuffs') else mx; rim=np.where(x>0,np.interp(np.minimum(y,free-6),YS,SL[1])-x,x-np.interp(np.minimum(y,free-6),YS,SL[0])); w=np.maximum(smooth(mx,.72,.93),smooth(-rim,-24,-9)*np.maximum(smooth(mx,.2,.4),smooth(-ny,.25,.5))*(y>YS[0])*smooth(-y,-free-75,-free-45)*getattr(cfg,'side_edge',1.))*(1-smooth(y,free+25,free+65)); c=mix(c,s,np.where(inner,w*(1-up_),w))
        # inside of the collar: the cloth of the collar seen from behind, in the shade
        C0,C1=cfg.collar; r=np.hypot(x,z-cfg.world.get('neckz',0.))+1e-3; q=(x*nx+(z-cfg.world.get('neckz',0.))*nz)/r; k=(not getattr(cfg,'no_collar',False))*smooth(-q,.05,.3)*smooth(y,C0-(12 if cfg.gender=='female' else 62),C0+(6 if cfg.gender=='female' else -40)); lo,hi=getattr(cfg,'collar_cloth',(C0+45,C0+68)); hi=min(hi,max(ends-14,C0-20)); lo=min(lo,hi-6); c=mix(c,B['back'](o.px('back',x*.6),o.py('back',np.clip(y,lo,hi)))*.8,k)
        # soles from below: the edge of the sole in the side picture
        k=smooth(-ny,.45,.75)*(1-smooth(y,cfg.world['sole']+30,cfg.world['sole']+60)); return mix(c,B['left'](o.px('left',z),o.py('left',cfg.world['sole'])-9-.0*y)*.75,k)
    return shade

def cuffs(cfg,reg,o):
    """the hem of the trousers: the game's cuffs reach further down than those of the pictures and would show the shoe. cuffs=dict(front=[(x,row)...] one leg, back=..., left=...) = lower edge in the body pictures;
    returns point -> how far up every picture is read there"""
    b=cfg.fitted_[1]; from pack import islands
    q,t,part=b['q'],b['tris'],b['part']; s=np.nonzero(np.isin(part,(5,6)))[0]; cloth=np.concatenate([s[i] for i in islands(b['olduv'][s],part[s]) if q[t[s[i]],1].max()>-300]); v=np.unique(t[cloth]); v=v[q[v,1]<cfg.world['sole']+160]; ax={}; E={}; A=np.linspace(-np.pi,np.pi,37)
    for g in(-1,1):
        w=q[v[q[v,0]*g>0]]; e=w[w[:,1]<w[:,1].min()+45]; c=(e.max(0)+e.min(0))/2; a=np.arctan2(w[:,0]-c[0],w[:,2]-c[2]); m=np.array([w[np.abs(np.angle(np.exp(1j*(a-k))))<.22,1].min(initial=9e9) for k in A]); m=np.where(m>1e9,np.nan,m); m=fill(m); m=np.convolve(np.r_[m[-3:-1],m,m[1:3]],np.array([1,2,3,2,1])/9,'valid'); ax[g]=c; E[g]=m
    print('trousers end at',E[1].min().round(),'..',E[1].max().round(),'mm'); K=reg.body['front'].w/1254; f=lambda n: np.array(cfg.cuffs[n],float).T*K; F,Bk,L=f('front'),f('back'),f('left')
    def at(p):
        x,y,z=p.T; g=np.where(x>0,1,-1); e=np.zeros(len(x))
        for h in(-1,1): k=x*h>0; e[k]=np.interp(np.arctan2(x[k]-ax[h][0],z[k]-ax[h][2]),A,E[h])
        w=(y>e-2)*(1-smooth(y-e,15,110)); w[y>cfg.world['sole']+260]=0; up=lambda n,u,S: (reg.inv(n,'body',np.interp(u,*S))+2.5-e)*w; near=lambda n,S: o.x0[n]-np.abs(x)*o.s[n] if S[0].mean()<o.x0[n] else o.x0[n]+np.abs(x)*o.s[n]
        return up('front',near('front',F),F),up('back',near('back',Bk),Bk),up('left',o.px('left',z),L)
    return at

def arm_shader(cfg,reg,o,B=None,torso=None): return lady.arms(cfg,reg,o,B,arm_shader_(cfg,reg,o,B,torso),torso is not None)

def arm_shader_(cfg,reg,o,B=None,torso=None):
    """sleeves and arms: the picture is laid around the arm evenly instead of being projected, so nothing smears at the edges"""
    B=B or reg.body
    def shade(p,n,attr):
        c_=wrap(p,n,attr)
        if torso is None: return c_
        f_=smooth(np.abs(p[:,0]),cfg.world['armpit']+4,cfg.world['armpit']+52); return mix(torso(p,n,attr),c_,f_)      # at the armpit the same colour as the torso: the border between the two pieces is jagged
    m_=getattr(cfg,'arm_edge',None)       # (front, back) mm that the rows stay inside of the edge of the sleeve: above it there is background
    if m_: EX=np.arange(cfg.world['armpit'],cfg.world['wrist']-24,4.); EX=np.r_[-EX[::-1],EX]; low=lambda q,s: gauss(np.min([np.roll(q*s,i) for i in range(-1,2)],0),1)*s; ED={v:[low(fill(q),s) for q,s in zip(o.cols(EX,v).T,(-1,1))] for v in('front','back')}
    def wrap(p,n,attr):
        x,y,z=p.T; h=attr[:,0]; c=attr[:,1]; th=np.arctan2(n[:,1],np.abs(n[:,2])); th=mix(th[:,None],np.arcsin(((y-c)/np.maximum(h,1)).clip(-1,1))[:,None],smooth(np.abs(x),cfg.world['wrist']-24,cfg.world['wrist']-14))[:,0] if m_ else th; e=mix(np.sin(th)[:,None],(th/(np.pi/2))[:,None],.75)[:,0]*.955; yy=c+h*e; flat=smooth(np.abs(x),cfg.world['armpit']-10,cfg.world['armpit']+60); y0=dict(zip(('front','back'),torso(p,n,attr,True) if m_ and torso else (y,y))); ys={v:mix(y0[v][:,None],yy[:,None],flat)[:,0] for v in y0}
        if m_: x=x.clip(-cfg.world['wrist']-2,cfg.world['wrist']+2)       # the end of the sleeve never shows the hand
        def ins(v):       # mirrored at the edge
            q=ys[v]
            if m_: m=m_[v!='front']; lo,hi=(np.interp(x,EX,e_) for e_ in ED[v]); q=q+2*np.maximum(lo+m-q,0)-2*np.maximum(q-hi+m,0)
            return q
        f=B['front'](o.px('front',x),o.py('front',ins('front'))); b=B['back'](o.px('back',x),o.py('back',ins('back'))); return mix(b,f,smooth(n[:,2],-.2,.2))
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
    placed=lady.places(cfg,b,model.atlas.mask,reserved,lambda p: {0:1.1,1:1.15,2:1.15}.get(p,.8))
    X=np.arange(0,900,4.); hc={}
    for sg in(-1,1): m0,m1=crossings(q,t[~(np.isin(part,(3,4))|b['lining'])],0,1,X*sg,q[:,1]>w['bottom']-120); hc[sg]=(gauss(fill((m1-m0)/2),2),gauss(fill((m1+m0)/2),2))
    LY=np.arange(w['sole']+3,w['crotch']+10,4.); l0,l1=crossings(q,t,1,0,LY,b['vp']==6); l0,l1=gauss(fill(l0),3),gauss(fill(l1),3); legs=(LY,(l0+l1)/2,(l1-l0)/2)
    old=np.asarray(Image.open(kit.K/f'current/{kit.SKIN[cfg.name]}.png').convert('RGB')).astype(np.float32)
    lady.start(cfg,reg,o,b); tone(model,cfg,reg,o); done=[]; pics=None; M=smoother(q,t[part<5],n)
    if hasattr(cfg,'collar3d'): import collar; pics=collar.plates(cfg,reg,o)
    elif hasattr(cfg,'bare'): import throat; pics=throat.shoulders(cfg,reg,o)
    if hasattr(cfg,'collar3d') and cfg.collar3d.get('inside'): collar.shape(cfg,reg,o,b)
    if getattr(cfg,'piping',None): import piping; piping.prepare(cfg,reg,o,q,t); pics=piping.without(cfg,o,pics or reg.body)
    torso=body_shader(cfg,reg,o,legs,getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9,pics)
    line=(lambda sh_: lambda p,n,a: piping.draw(cfg,sh_(p,n,a),p)) if getattr(cfg,'piping',None) else lambda sh_: sh_
    for name,parts,sh in(('Body',(0,5,6),torso),('Arms',(1,2),arm_shader(cfg,reg,o,pics,torso)),('Hands',(3,4),None)):
        s=np.isin(b.get('show',part),parts); tt=t[s]; uv=placed[s].copy()
        corner=np.concatenate([tt[...,None],np.rint(uv*8),np.repeat(b['lining'][s][:,None,None],3,1)],-1).reshape(-1,4); _,f,inv=np.unique(corner,axis=0,return_index=True,return_inverse=True); vi=tt.ravel()[f]; T=inv.reshape(-1,3); U=uv.reshape(-1,2)[f]; p=q[vi]; N=n[vi]; W=b['W'][vi]
        W=W/np.maximum(W.sum(1),1e-9)[:,None]
        if sh is None: sh,attr=lady.paint(cfg,reg,o,b,vi)
        else: sg=np.where(p[:,0]>0,1,-1); ax_=np.minimum(abs(p[:,0]),w['wrist']-18 if hasattr(cfg,'arm_edge') else 1e9); attr=np.column_stack([np.where(sg>0,np.interp(ax_,X,hc[1][i]),np.interp(ax_,X,hc[-1][i])) for i in(0,1)]+[M[vi][:,0]])
        if name=='Arms': N,attr=lady.cuff(b,q,s,tt,vi,f,N,attr)
        if name!='Hands': sh=line(sh)
        if name=='Body' and 'yoke' in b: import yoke; cfg.reg_=reg; yoke.build(model,cfg,b,sh)
        lady.draw(model.atlas,name,U,T,np.column_stack([p,N,attr]),sh); done.append((name,p,T,U,W,N,attr))
        if name=='Body' and 'chest' in b: import yoke; cp,ct,cu,cw,cn,ca=yoke.chestpart(b); model.atlas.paint(cu,ct,np.column_stack([cp,cn,ca]),sh); extra=('Chest',cp,ct,cu,cw,cn,ca)
    if hasattr(cfg,'collar3d'): import collar; collar.build(model,reg,o,b)
    import detail
    F={v:detail.Field(detail.under(cfg,v,detail.heights(cfg,o,v))) for v in('front','back','left')}; F=piping.without(cfg,o,F) if getattr(cfg,'piping',None) else F; hand=done.pop(); done+=[extra] if 'chest' in b else []; ends=getattr(model,'hair_ends',1e9) if getattr(cfg,'hair_on_collar',False) else 1e9; rest=65400-sum(len(q['tris']) for _,q in model.parts)-len(hand[2])
    for n_,p,T,U,W,N in detail.refine(cfg,reg,o,b,done,hand[1],{'Body':body_shader(cfg,reg,o,legs,ends,F),'Chest':body_shader(cfg,reg,o,legs,ends,F),'Arms':arm_shader(cfg,reg,o,F)},min(rest-100,getattr(cfg,'body_triangles',34000)),1 if 'preview' in sys.argv[1:] or '--preview' in sys.argv else 2):
        if n_=='Arms' and getattr(cfg,'tuck',0): p=tuck(p,cfg.world['wrist'],cfg.tuck,cfg)
        model.add(n_,p,T,U,W,lady.light(cfg,n_,p,N,hand))
    if getattr(cfg,'tuck',0): hand=(hand[0],reach(hand[1],hand[2],cfg),*hand[2:])
    model.add('Hands',*hand[1:6])
    if 'yoke' in b: import yoke; yoke.light(model,cfg)
    return b

def tuck(p,wrist,d,cfg):
    """the inside of the cuffs ends d mm before their edge: single points of it stuck out over the hand"""
    p=p.copy()
    for s in(-1,1):
        x=p[:,0]*s; b=(x>wrist-45)&(x<wrist+40)&(x>x.max()-60); c=(p[b].min(0)+p[b].max(0))/2; r=np.hypot(*(p[:,1:]-c[1:]).T); a=np.arctan2(p[:,1]-c[1],p[:,2]-c[2]); B=np.linspace(-np.pi,np.pi,25); near=lambda e: b&(np.abs((a-e+np.pi)%(2*np.pi)-np.pi)<.3); R=np.array([r[near(e)].max() for e in B]); E=np.array([x[near(e)&(r>.88*np.interp(e,B,R))].max() for e in B]); E=np.maximum(E,np.median(E)-6); k=b&(r<.86*np.interp(a,B,R)); n=x>np.interp(a,B,E)-d; k&=n; p[k,0]=s*(np.interp(a,B,E)-d)[k]; cfg.hem_={**getattr(cfg,'hem_',{}),s:(c,B,E)}; print('cuff: hem at',E.min().round(),'..',E.max().round(),'mm,',k.sum(),'points of the inside drawn back')
    return p

def reach(p,t,cfg):
    """the edge of the hands is a zigzag: it ends inside of the cuffs"""
    p=p.copy(); _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); T=k[t]; e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); u,n=np.unique(e,axis=0,return_counts=True); rim=np.isin(k,u[n==1]); m=0
    for s,(c,B,E) in cfg.hem_.items():
        x=p[:,0]*s; lim=np.interp(np.arctan2(p[:,1]-c[1],p[:,2]-c[2]),B,E)-cfg.tuck-1; j=rim&(x>lim)&(x<lim+30); p[j,0]=s*lim[j]; m+=j.sum()
    print('hands:',m,'points of the edge moved into the cuffs'); return p

def tone(model,cfg,reg,o):
    """bare skin in the body pictures gets the tone of the painted neck: they are lit differently from the portraits"""
    want=getattr(model,'neck_tone',None)
    if want is None: return
    C0,C1=cfg.collar; A=reg.body['front'].data; k=o.s['front']; r=int(o.py('front',C1-20)); c=int(o.x0['front']); n=max(int(5*k),3); ref=np.median(A[r-n:r+n,c-3*n:c+3*n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30); t=hue(ref)
    if not(ref[0]>ref[1]*1.1>ref[2]*1.15 and ref.sum()>150): print('chest: no bare skin at the neckline',ref.round()); return
    # the skin that touches the neckline, a little further down
    r2=int(o.py('front',C0-15)); a,b=min(r,r2)-n,max(r,r2)+n; w=A[a:b,c-int(45*k):c+int(45*k)].reshape(-1,3); s=(np.abs(hue(w)-t).sum(-1)<.08)&(w.sum(-1)>.55*ref.sum())&(w.sum(-1)<1.5*ref.sum()); have=np.median(w[s],0) if s.sum()>200 else ref; want=want*getattr(cfg,'chest_tone',1.); gain=(want/have).clip(.6,1.5); print('chest: skin',have.round(),'-> tone of the neck',want.round())
    from skin import soft
    for P in reg.body.values(): D=P.data; m=1-smooth(np.abs(hue(D)-t).sum(-1),.10,.17); m=m*smooth(D.sum(-1),.30*ref.sum(),.45*ref.sum())*(D.sum(-1)<1.6*ref.sum()); m=soft(m.astype(np.float32),1.); P.data=P.base=(D*(1+(gain-1)*m[...,None])).clip(0,255).astype(np.float32)

def skin_colour(cfg,reg,o):
    if hasattr(cfg,'hand_tone'): return np.array(cfg.hand_tone,float)
    x=np.linspace(cfg.world['wrist']+25,cfg.world['wrist']+75,30); y=np.linspace(-12,12,12)+o.cols(np.array([cfg.world['wrist']+45.])).mean(); g=np.meshgrid(x,y); a=np.concatenate([reg.body['front'](o.px('front',sg*g[0]),o.py('front',g[1])).reshape(-1,3) for sg in(-1,1)]); return np.median(a,0)
from PIL import Image
