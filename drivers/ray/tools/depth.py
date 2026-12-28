"""Depth of the face from three pictures together: x and height from head_front, the middle line from the outline of head_left, everything beside it from head_34.

steady=1: camera only from the middle line and from left/right widths; use it when the fit with the depth disagrees with the turn those widths give. rows=(from, to): the correction sets in between these rows of head_front (below the eyes, whose corner head_left shows). share: how much of it.
driver.py: depth34=1 (or depth34=dict(most=22, smooth=60, sides=20)): most = largest correction in px, smooth = reach of the correction in px, sides = largest correction of the far outline, turn = the turn of head_34 in degrees when it is known from the width of eyes, nose and mouth (jack: 39; left free, the fit gave 31 and pushed everything the wrong way).

fit(): the camera of head_34 (turn, tilt, roll, size, place; no perspective) and one depth correction for both sides of the face, taken in turns. Turn and depth look the same for one point; they are told apart because
the middle line is known from head_left, and because the near and the far half of the face must get the same correction. The camera is printed and is the one to compare the model with (cam34.py)."""
import json
from surface import *
from skin import CACHE,OVAL,matte,classes,read,centred

def cam(P,p):
    """points (right, down, to the viewer) -> pixels; p = turn, tilt, roll, size, column, row"""
    th,ph,ro,s,tx,ty=p; x,y,z=P.T; u=x*np.cos(th)+z*np.sin(th); w=-x*np.sin(th)+z*np.cos(th); v=y*np.cos(ph)+w*np.sin(ph); c,d=np.cos(ro),np.sin(ro); return np.column_stack([s*(u*c-v*d)+tx,s*(u*d+v*c)+ty])

def camera(P,Q,w,p=None,n=60,turn=None):
    p=np.array([.5,0,0,1.,600.,0.]) if p is None else p.copy(); free=np.array([turn is None,1,1,1,1,1],float); p[0]=p[0] if turn is None else turn
    for _ in range(n):
        q=cam(P,p); r=Q-q; W=np.sqrt(w/np.maximum(1,np.linalg.norm(r,axis=1)/6.)); J=np.stack([(cam(P,p+1e-4*np.eye(6)[i])-q)/1e-4 for i in range(6)],-1)*W[:,None,None]*free; p=p+np.linalg.lstsq(J.reshape(-1,6),(r*W[:,None]).ravel(),rcond=None)[0]*free
    return p

MID=[151,9,8,168,6,197,195,5,4,2,164,0,13,14,17,18,200,199,152]; PAIRS=[(133,362),(33,263),(105,334),(70,300),(129,358),(61,291),(116,345),(50,280)]
def steady(x,y,z,Q,k):
    """camera of head_34 without the depth beside the middle line: place, tilt and roll from the middle line (its depth is the outline of head_left), size and turn also from the widths between left and right points"""
    MID=[i for i in globals()['MID'] if 700<z[i]<1100]; print('middle line:',[(i,int(z[i])) for i in globals()['MID']])      # the tip of the chin lies on the edge: no depth there
    X=lambda x,y,z: np.column_stack([x*k,y*k,z*k]); M=X(0*x,y,z)[MID]; h=[abs(x[j]-x[i])/2 for i,j in PAIRS]
    def res(p): return np.concatenate([(cam(M,p)-Q[MID]).ravel()*.7]+[(Q[j]-Q[i])-(cam(X(*np.array([[a],[0.],[0.]])),p)-cam(X(*np.array([[-a],[0.],[0.]])),p))[0] for a,(i,j) in zip(h,PAIRS)])
    p=np.array([.66,0,0,.95/k,0.,0.]); p[4:]=np.median(Q[MID]-cam(M,p),axis=0)
    for _ in range(200): r=res(p); w=1/np.sqrt(np.maximum(np.abs(r),3)); J=np.stack([(res(p+1e-5*e)-r)/1e-5 for e in np.eye(6)],1); p=p-np.linalg.lstsq(J*w[:,None],r*w,rcond=None)[0]*.7
    r=np.abs(res(p)); print(f'steady camera of head_34: middle line {np.median(r[:2*len(MID)])/.7:.1f} px, widths {np.median(r[2*len(MID):]):.1f} px'); return p

def fit(reg,d,t):
    from shell import relief
    c=reg.c; o=getattr(c,'depth34'); o=o if isinstance(o,dict) else {}; most,reach,k=o.get('most',22.),o.get('smooth',60.),float(c.scale[0]); A=json.load(open(CACHE/'lm.json')); F,Q=(np.array(A[f'{c.name}_{v}'],float)[:468,:2] for v in('front','34')); q=lambda m,p: read(m,p[:,0],p[:,1])
    y=F[:,1]; x,z=centred(c,F,relief((d,t))); cl=lambda v,p: classes(c.name,v)[np.rint(p[:,1]).astype(int).clip(0,1253),np.rint(p[:,0]).astype(int).clip(0,1253)]
    wide=np.abs(F[list(OVAL),0]-c.skull_axis).max(); lm=c.landmarks; ok=(z>lm['cheek'][2]-160)&(z<lm['tip'][2]+40)&(np.abs(x)<wide*.94)&(q(matte(c.name,'front'),F)<.2)&(q(matte(c.name,'34'),Q)<.2)
    mm=lambda dz: np.column_stack([x*c.scale[0],-y*c.scale[1],(z+dz)*c.scale[0]]); dz=np.zeros(len(x)); mid=np.abs(x)<26; nose=(np.abs(x)<75)&(y>lm['radix'][1])&(y<lm['subnasal'][1]+12); a=np.abs(x); p=None; w=np.where(nose|mid,.6,1.)*ok; G=np.exp(-((a[:,None]-a[None])**2+(y[:,None]-y[None])**2)/(2*reach**2)); first=None
    fixed=steady(x,y,z,Q,k) if o.get('steady') else None
    for it in range(12):
        p=fixed if fixed is not None else camera(mm(dz)[ok],Q[ok],w[ok],p if p is not None else np.array([.5,0,0,1/k,600.,0.]),40 if it==0 else 12,np.radians(o['turn']) if 'turn' in o else None); r=Q-cam(mm(dz),p); u=(r[:,0]*np.cos(p[2])+r[:,1]*np.sin(p[2]))/(p[3]*np.sin(p[0])*k); first=r.copy() if first is None else first
        # what the points ask for, evened out; nothing at the middle line (outline of head_left) and at the nose
        use=ok&~nose&~mid&(np.abs(u)<60); g=G*(use*1.); g0=(G*((mid|nose)&ok)).sum(1)*1.5; new=(g@np.where(use,u,0)+0)/(g.sum(1)+g0+2.); dz=(dz+.7*new).clip(-most,most)
    e=lambda r: np.linalg.norm(r[ok],axis=1); r=Q-cam(mm(dz),p); print(f'depth from head_34: {ok.sum()} points, before {np.median(e(first)):.1f} px, after {np.median(e(r)):.1f} px; correction {np.percentile(dz[ok],[2,50,98]).round()} px')
    print('camera of head_34: '+json.dumps(dict(turn=round(float(np.degrees(p[0])),2),tilt=round(float(np.degrees(p[1])),2),roll=round(float(np.degrees(p[2])),2),px_per_mm=round(float(p[3]),4),col=round(float(p[4]),2),row=round(float(p[5]),2),up=round(float(c.origin[1]),3),scale=[round(float(s),5) for s in c.scale],origin=[round(float(s),3) for s in c.origin],axis=round(float(c.skull_axis),2))))
    names=dict(brow=(70,300),eye=(33,263),temple=(127,356),cheekbone=(116,345),cheek=(50,280),hollow=(187,411),mouth=(61,291),jaw=(172,397)); print('  '+', '.join(f'{n} {dz[[i,j]].mean():+.0f} (left {r[i,0]:.0f} far {r[j,0]:.0f})' for n,(i,j) in names.items()))
    # to the mesh: the same field over |x| and height, fading towards the ears
    s=ok&~nose; X=np.abs(d[:,0]); f=np.zeros(len(d))
    for i in range(0,len(d),4000): g=np.exp(-((X[i:i+4000,None]-a[s][None])**2+(d[i:i+4000,1][:,None]-y[s][None])**2)/(2*(reach*.45)**2)); f[i:i+4000]=(g@dz[s])/(g.sum(1)+.05)
    e_=np.hypot((X-lm['outerEye'][0]*.7)/90,(d[:,1]-lm['outerEye'][1])/52); f=f*smooth(e_,1.,1.9)      # the eyeballs stay where they are, so do the lids
    if o.get('rows'): f=f*o.get('share',1.)*smooth(d[:,1],*o['rows'])      # rows of head_front between which the correction sets in: nothing at the forehead
    d=d.copy(); d[:,2]+=f*smooth(X,14,60)*(1-smooth(X,wide*.92,wide*1.12))*smooth(d[:,2],lm['cheek'][2]-190,lm['cheek'][2]-60); reg.cam34=p; return d

def affine(reg):
    """the camera in portrait pixels: (x, y, z, 1) @ M"""
    c=reg.c; p=reg.cam34; P=np.array([[0,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])*[c.scale[0],-c.scale[1],c.scale[0]]; q=cam(P,p); return np.vstack([q[1:]-q[0],q[:1]])
