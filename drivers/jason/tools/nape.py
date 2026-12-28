"""The neck behind and below the ear, seen from diagonally in front (head_34) and diagonally behind (head_rear): one even line from the ear down to the shoulder.
Width (front, back picture) and depth (side picture) of the neck can both be right and the corner between them still wrong: pinched below the ear, bulging further down.

driver.py: nape=dict(line=[(row,reach),...], at=33, centre=420, most=26): reach = how far the outline lies outwards in the direction `at` degrees behind the side, px of head_front, measured from the middle (0, centre).
Taken from the outline of head_34 and head_rear (mean of both, shifted so that it meets the head at the first row). Only the corner moves; the widest place and the back stay."""
from surface import *

def opts(c): o=getattr(c,'nape',None); return dict(dict(at=33.,centre=420.,most=26.),**o) if isinstance(o,dict) else None

def reach(p,o): g=np.radians(o['at']); return np.abs(p[...,0])*np.cos(g)-(p[...,2]-o['centre'])*np.sin(g)

def angle(q,o): return np.degrees(np.arctan2(-(q[...,2]-o['centre']),np.abs(q[...,0])+1e-6))

def missing(p,o,rows):
    """picture minus model per row, only from points in the corner (8 to 62 degrees behind the side); rows without such points take the value of the nearest row that has some. Also the reach of the model"""
    from costume import gauss,fill
    a=angle(p,o); s=rows[1]-rows[0]; i=np.rint((p[:,1]-rows[0])/s).astype(int); k=(i>=0)&(i<len(rows))&(a>8)&(a<62)&(p[:,2]>0); h=np.full(len(rows),np.nan); np.fmax.at(h,i[k],reach(p[k],o)); D=curve(rows,o['line'])-h; ok=np.isfinite(D); D=gauss(fill(D),.7); return np.clip(D,-o['most'],o['most']),curve(rows,o['line'])-D,ok

def move(q,o,D,H,rows,fade=1.):
    """q = points, D = way to go and H = reach of the surface per row"""
    L=o['line']; y=q[...,1]; r0,r1=L[0][0],L[-1][0]; a=angle(q,o); w=np.where(a<o['at'],smooth(a,-12,o['at']-4),1-smooth(a,o['at']+6,82)); near=smooth(reach(q,o)/np.maximum(np.interp(y,rows,H),1),.55,.85)
    m=np.interp(y,rows,D)*w*near*smooth(y,r0-25,r0+5)*(1-smooth(y,r1-10,r1+40))*fade; g=np.radians(o['at']); q=q.copy(); q[...,0]+=np.sign(q[...,0])*m*np.cos(g); q[...,2]-=m*np.sin(g); return q

def rows_(o): return np.arange(o['line'][0][0]-40,o['line'][-1][0]+60,6.)
def show(t,rows,D,ok): print(t,[(int(r),int(round(v))) for r,v,k in zip(rows,D,ok) if k][::5])

def head(reg,d,t):
    o=opts(reg.c); rows=rows_(o); e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); s=np.linspace(0,1,9)[:,None,None]; f=lambda d:(d[e[:,0]]*(1-s)+d[e[:,1]]*s).reshape(-1,3)
    for i in range(8):
        D,H,ok=missing(f(d),o,rows)
        if not i: show('nape, head: outline behind the ear, picture minus model by row',rows,D,ok)
        d=move(d,o,D,H,rows)
    return rim(reg,dents(reg,hairline(reg,d,t),t),t) if o.get('hair') else d

def pictures(reg):
    """back line (depth, head_left) and half width (head_back) of head and neck, and the hairline behind the ear (depth in head_left, half width in head_back), all by row of head_front"""
    from skin import matte,soft; from costume import gauss,fill; from PIL import Image
    c=reg.c; f=lambda v: (lambda im: ~outside(np.abs(im-im[4,4]).max(-1)<=30))(np.asarray(Image.open(Path(c.root)/f'head_{v}.png').convert('RGB')).astype(int)); S,B=f('left'),f('back'); Y=np.arange(480,970,4.); r=np.rint(curve(Y,c.side_y)).astype(int).clip(0,1253); b=np.rint(curve(Y,c.rear_y)).astype(int).clip(0,1253)
    zb=np.array([np.nonzero(S[i])[0].min() for i in r],float); w=np.array([(np.nonzero(B[i])[0].max()-np.nonzero(B[i])[0].min())/2. for i in b]); ML,MB=soft(matte(c.name,'left'),2)>.5,soft(matte(c.name,'back'),2)>.5; zh=np.full(len(Y),np.nan); xh=zh.copy()
    for k,(i,j) in enumerate(zip(r,b)):
        h,g=np.nonzero(ML[i,:640])[0],np.nonzero(MB[j])[0]
        if len(h) and len(g) and Y[k]>c.landmarks['earTop'][1]+90: zh[k]=h[np.r_[np.diff(h)>3,True]][0]; xh[k]=(g.max()-g.min())/2.
    bad=xh<.45*np.nanmax(xh); zh[bad]=xh[bad]=np.nan; return Y,gauss(zb,1.5),gauss(w,1.5),zh,xh

def hairline(reg,d,t):
    """nape=dict(hair=1): behind and below the ear the hairline has a known place: its depth is in the side picture, its distance from the middle in the back picture. The head had a dent there, seen from behind the hair was too narrow and beside it stood a strip of skin"""
    from costume import gauss
    Y,_,_,zh,xh=pictures(reg); k=np.isfinite(zh); Y,zh,xh=Y[k],gauss(zh[k],2.),gauss(xh[k],2.); e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); s=np.linspace(0,1,9)[:,None,None]; first=None; R=np.arange(Y[0],Y[-1],6.)
    for it in range(8):
        p=(d[e[:,0]]*(1-s)+d[e[:,1]]*s).reshape(-1,3); i=np.rint((p[:,1]-R[0])/6.).astype(int); j=(i>=0)&(i<len(R))&(np.abs(p[:,0])>90); j&=np.abs(p[:,2]-np.interp(p[:,1],Y,zh))<7; h=np.full(len(R),np.nan); np.fmax.at(h,i[j],np.abs(p[j,0])); D=np.interp(R,Y,xh)-h; ok=np.isfinite(D)
        if ok.sum()<4: print('hairline behind the ear: no surface found'); return d
        D=gauss(np.interp(R,R[ok],D[ok]),1.).clip(-6,30); first=D if first is None else first; y=d[:,1]; z0=np.interp(y,Y,zh); w=np.exp(-((d[:,2]-z0)/np.where(d[:,2]>z0,52.,40.))**2)*smooth(y,R[0]-30,R[0]+6)*(1-smooth(y,R[-1]-10,R[-1]+45))*smooth(np.abs(d[:,0]),90,135); d=d.copy(); d[:,0]+=np.sign(d[:,0])*np.interp(y,R,D)*w*.9
    show('nape: hairline behind the ear, picture minus model by row, before',R,first,ok); show('   left over',R,D,ok); return d

def dents(reg,d,t):
    """behind the ear the section of the head is a curve without dents: every row is filled up to its outer envelope between the back of the head and the ear"""
    from skin import fblur
    Y,_,_,zh,_=pictures(reg); z0=float(np.nanmedian(zh)); R=np.arange(500,752,6.); Z=np.arange(z0-150,z0+66,6.); e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); s=np.linspace(0,1,9)[:,None,None]; first=0
    for it in range(4):
        p=(d[e[:,0]]*(1-s)+d[e[:,1]]*s).reshape(-1,3); i=np.rint((p[:,1]-R[0])/6).astype(int); j=np.rint((p[:,2]-Z[0])/6).astype(int); k=(i>=0)&(i<len(R))&(j>=0)&(j<len(Z))&(np.abs(p[:,0])>70); H=np.full((len(R),len(Z)),np.nan); np.fmax.at(H,(i[k],j[k]),np.abs(p[k,0])); D=np.zeros(H.shape)
        for r in range(len(R)):
            ok=np.nonzero(np.isfinite(H[r]))[0]
            if len(ok)<6: continue
            hull=[]
            for u in ok:
                while len(hull)>1 and (H[r,hull[-1]]-H[r,hull[-2]])*(u-hull[-2])<=(H[r,u]-H[r,hull[-2]])*(hull[-1]-hull[-2]): hull.pop()
                hull.append(u)
            x=np.arange(len(Z)); H[r]=np.interp(x,ok,H[r,ok]); D[r]=np.interp(x,hull,H[r,hull])-H[r]
        D=fblur(D.clip(0,30).astype(np.float32),1.); first=max(first,float(D.max())); u=((d[:,1]-R[0])/6).clip(0,len(R)-1.001); v=((d[:,2]-Z[0])/6).clip(0,len(Z)-1.001); a,b=u.astype(int),v.astype(int); f,g=u-a,v-b; at=lambda M: (M[a,b]*(1-g)+M[a,b+1]*g)*(1-f)+(M[a+1,b]*(1-g)+M[a+1,b+1]*g)*f
        w=smooth(d[:,1],R[0],R[0]+36)*(1-smooth(d[:,1],R[-1]-40,R[-1]))*smooth(d[:,2],Z[0]-6,Z[0]+12)*(1-smooth(d[:,2],Z[-1]-24,Z[-1]))*(np.abs(d[:,0])>at(np.nan_to_num(H))-30); d=d.copy(); d[:,0]+=np.sign(d[:,0])*at(D)*w
    p,inv=np.unique(d.round(3),axis=0,return_inverse=True); inv=inv.ravel(); E=np.unique(np.sort(inv[np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]])],1),axis=0); n=np.bincount(E.ravel(),minlength=len(p)); a=np.degrees(np.arctan2(420-p[:,2],np.abs(p[:,0])+1e-6)); w=smooth(p[:,1],470,530)*(1-smooth(p[:,1],690,745))*smooth(a,-2,14)*(1-smooth(a,62,82))*(np.hypot(p[:,0],p[:,2]-420)>110)
    for _ in range(6): m=np.stack([np.bincount(E.ravel(),p[E[:,::-1].ravel(),k],len(p)) for k in range(3)],1)/np.maximum(n,1)[:,None]; p=p+(m-p)*(w*.5*(n>0))[:,None]*[1,.3,1]
    d=p[inv]
    print(f'nape: dents behind the ear up to {first:.0f} px deep, left over {D.max():.0f}'); return d

class Section:
    """rounded rear half of the neck by row: touches the back line of head_left, the width of head_back and the diagonal outline (line)"""
    def __init__(self,reg):
        o=opts(reg.c); self.cz=o['centre']; Y,zb,w,_,_=pictures(reg); R=np.arange(Y[0],1120.,6.); k=(Y>880)&(Y<940); fit=np.polyfit(Y[k],zb[k],1); zb=np.where(R<940,np.interp(R,Y,zb),np.polyval(fit,R)); w=np.interp(np.minimum(R,o.get('foot',930.)),Y,w); L=np.interp(R,*zip(*o['line'])); g=np.radians(o['at']); A=np.radians(np.arange(-45,90.1,1.5)); want=np.stack([w,L,self.cz-zb],1); off=want.copy(); C=np.stack([np.cos(A),np.cos(A-g).clip(0),np.sin(A).clip(0)],0); e=o.get('round',9.)
        for _ in range(12): r=((C[None]/off[:,:,None])**e).sum(1)**(-1/e); off*=(want/(r[:,None]*C[None]).max(-1))**.8
        self.R,self.A,self.r=R,A,r; self.on=o.get('wide',(-6,26))      # wide = angles (degrees behind the side) between which the section takes over; the front half stays
    def fit(self,q,k):
        """points onto the section, k = share per point (the front half stays)"""
        x,z=q[...,0],q[...,2]-self.cz; a=np.arctan2(-z,np.abs(x)+1e-6); have=np.hypot(x,z); i=((q[...,1]-self.R[0])/6.).clip(0,len(self.R)-1.001); j=((a.clip(self.A[0],np.pi/2)-self.A[0])/(self.A[1]-self.A[0])).clip(0,len(self.A)-1.001); i0,j0=i.astype(int),j.astype(int); u,v=i-i0,j-j0; r=self.r
        to=(r[i0,j0]*(1-v)+r[i0,j0+1]*v)*(1-u)+(r[i0+1,j0]*(1-v)+r[i0+1,j0+1]*v)*u; m=(to-have)*smooth(np.degrees(a),*self.on)*k; f=(have+m)/np.maximum(have,1e-6); q=q.copy(); q[...,0]*=f; q[...,2]=self.cz+z*f; return q,m

def rim(reg,d,t):
    """the lower edge of the head has the section of the neck, so that both run into each other"""
    s=Section(reg); inside=np.hypot(d[:,0],d[:,2]-s.cz)>60; o=opts(reg.c); up=smooth(d[:,1],*o.get('rim',(728,768)))
    if 'side' in o: a=np.degrees(np.arctan2(s.cz-d[:,2],np.abs(d[:,0])+1e-6)); y0,y1,a0,a1=o['side']; up=np.maximum(up,smooth(d[:,1],y0,y1)*(1-smooth(a,a0,a1)))      # side=(row, row, degrees, degrees): beside and in front of the lobe the neck reaches up to the ear, a hollow there showed as a hook between lobe and neck from behind
    d,m=s.fit(d,up*inside); print('nape: lower edge of the head onto the section of the neck, moved',m.min().round(),'..',m.max().round(),'px'); return d

def neck(reg,q,hd,ht):
    """q = rows of the neck (rows, around, 3), the first row belongs to the head. The rear half gets a section of its own in every row.
    Before, only the diagonal was pushed out: beside the middle two ridges stood 10 mm behind the back line, from the side a step below the hair"""
    k=np.ones(q.shape[:2]); k[0]=0; q,m=Section(reg).fit(q,k); print('nape, neck: rear half on the pictures, moved by',m.min().round(),'..',m.max().round(),'px'); return corner(reg,q)

def inside(model,px,seam,by=11.):
    """colour of the head a good millimetre inside its lower edge: exactly on the edge other colours of the skin are mixed in, the neck began with a thin grey line"""
    from skin import read
    _,tr=model.face; uv=np.asarray(model.face_uv); S=np.asarray(seam,float); U=uv*(4096. if uv.max()<=1.5 else 1.); S_=S*(4096. if S.max()<=1.5 else 1.); on=np.zeros(len(U),bool); I=[]
    for s in S_: i=np.nonzero(np.abs(U-s).max(1)<.02)[0]; on[i]=True; I.append(i)
    out=[]
    for s,i in zip(S_,I): t=tr[np.isin(tr,i).any(1)]; n=np.unique(t); n=n[~on[n]]; v=U[n]-s; l=np.linalg.norm(v,axis=1); v=v[(l>1)&(l<90)]; v=(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)).mean(0) if len(v) else np.zeros(2); out.append(s+v/max(np.linalg.norm(v),1e-6)*by*(np.linalg.norm(v)>.1))
    out=np.array(out); print('neck: colour read inside the edge of the head at',int((np.abs(out-S_).max(1)>1).sum()),'of',len(S_),'points'); return read(px,out[:,0]-.5,out[:,1]-.5)

def even(model,reg,o):
    """neck below the ear lobe in one tone (driver.py: neck_even=dict(z=(columns of head_left from, to), rows=(from, to), side=(-1,1), light=share)): the pictures there have different colours, a pale pink stripe ran down
    from the lobe and ended at the seam between head and neck. Only the smooth part of the colour moves, hue to that of the neck around it, brightness by `light`; hair, moles and stubble stay"""
    from project import fragments; from skin import fblur
    z0,z1=o['z']; r0,r1=o['rows']; m=o.get('soft',26.); px=model.atlas.pixels; Q=[]
    for name,g in model.parts:
        if name not in('Portrait','Neck'): continue
        uv=np.asarray(g['uv'],float)*4096; d=reg.portrait(np.asarray(g['pos'],float)*1000); t=g['tris']; c=d[t].mean(1); t=t[(c[:,2]>z0-3*m)&(c[:,2]<z1+3*m)&(c[:,1]>r0-3*m)&(c[:,1]<r1+3*m)]
        for a,b,q,s,u in fragments(uv,t): i,j,k=q.T; h=lambda v: v[i]*(1-s-u)+v[j]*s+v[k]*u; Q.append(np.column_stack([a,b,h(d[:,2]),h(d[:,1]),h(d[:,0])]))
    Q=np.concatenate(Q); Q=Q[(Q[:,0]>=0)&(Q[:,0]<4096)&(Q[:,1]>=0)&(Q[:,1]<4096)]; st=2.; W,H=int((z1-z0+6*m)/st)+1,int((r1-r0+6*m)/st)+1
    for sg in o.get('side',(-1,1)):
        q=Q[Q[:,4]*sg>0]; X,Y=q[:,0].astype(int),q[:,1].astype(int); c=px[Y,X,:3].astype(np.float32); u=((q[:,2]-z0+3*m)/st).clip(0,W-1.01); v=((q[:,3]-r0+3*m)/st).clip(0,H-1.01); i,j=np.rint(u).astype(int),np.rint(v).astype(int); l=c.sum(1); hue=c/np.maximum(l,1)[:,None]
        ok=(l>330)&(np.abs(hue[:,0]-.447)<.03)&(np.abs(hue[:,1]-.316)<.02); S=np.zeros((H,W,3),np.float32); n=np.zeros((H,W),np.float32); np.add.at(S,(j[ok],i[ok]),c[ok]); np.add.at(n,(j[ok],i[ok]),1.); S/=np.maximum(n,1)[...,None]; n=(n>0).astype(np.float32); f=lambda r: fblur(S*n[...,None],r/st)/np.maximum(fblur(n[...,None].repeat(3,2),r/st),1e-3)
        A,B=f(o.get('fine',7.)),f(o.get('wide',30.)); la,lb=A.sum(-1),B.sum(-1); T=B/np.maximum(lb,1)[...,None]*(la*(1-o.get('light',.6))+lb*o.get('light',.6))[...,None]; g=np.clip(T/np.maximum(A,1),.8,1.25); yy,xx=np.mgrid[0:H,0:W]*st; zz,rr=xx+z0-3*m,yy+r0-3*m; w=smooth(zz,z0-m,z0+m*.4)*(1-smooth(zz,z1-m*.4,z1+m))*smooth(rr,r0-m*.5,r0+m*.5)*(1-smooth(rr,r1-m,r1+m)); G=1+(g-1)*w[...,None]
        a,b=u.astype(int),v.astype(int); s,t=(u-a)[:,None],(v-b)[:,None]; e=(G[b,a]*(1-s)+G[b,a+1]*s)*(1-t)+(G[b+1,a]*(1-s)+G[b+1,a+1]*s)*t; keep=(smooth(l,250,330)*(1-smooth(np.abs(hue[:,0]-.447),.04,.06)))[:,None]; px[Y,X,:3]=(c*(1+(e-1)*keep)).clip(0,255).astype('uint8'); k=w>.8; print('neck below the lobe, side',sg,': red to blue',[round(float((A[k][:,0]/A[k][:,2]).min()),2),round(float((A[k][:,0]/A[k][:,2]).max()),2)],'->',[round(float(x),2) for x in np.percentile((T[k][:,0]/T[k][:,2]),[0,100])],'gain',np.percentile(G[k],[1,99]).round(3))

def corner(reg,q):
    """nape=dict(front=dict(at=33, reach=[(row,px)...])): front corner of the neck. Throat and width fit, but between them the neck was as full as a pipe; head_34 (far side) and head_rear show it 12 mm flatter there. reach = how far the outline lies outwards, `at` degrees in front of the side"""
    o=opts(reg.c); f=o.get('front')
    if not f: return q
    cz=o['centre']; x,z,y=q[...,0],q[...,2]-cz,q[...,1]; a=np.degrees(np.arctan2(z,np.abs(x)+1e-6)); r=np.hypot(x,z); c=np.cos(np.radians(a-f['at'])); H=np.interp(y,*zip(*f['reach'])); lim=H/np.maximum(c,.2); e=f.get('round',24.); s=(1+(r/lim)**e)**(-1/e); k=np.arange(len(q))/(len(q)-1); k=smooth(y-q[:1,:,1],f.get('start',4.),f.get('full',46.)); s=1+(s-1)*k*smooth(a,-8,6); q=q.copy(); q[...,0]*=s; q[...,2]=cz+z*s; print('nape: front corner of the neck taken in by up to %.0f px'%((1-s)*r).max()); return q
