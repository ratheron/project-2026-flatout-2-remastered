"""Depth of the face from three pictures together: x and height from head_front, the middle line from the outline of head_left, everything beside it from head_34.

driver.py: depth34=1 (or depth34=dict(most=22, smooth=60, sides=20)): most = largest correction in px, smooth = reach of the correction in px, sides = largest correction of the far outline.

fit(): the camera of head_34 (turn, tilt, roll, size, place; no perspective) and one depth correction for both sides of the face, taken in turns. Turn and depth look the same for one point; they are told apart because
the middle line is known from head_left, and because the near and the far half of the face must get the same correction. The camera is printed and is the one to compare the model with (cam34.py)."""
import json
from surface import *
from skin import CACHE,OVAL,matte,classes,read,seat,front_row

def cam(P,p):
    """points (right, down, to the viewer) -> pixels; p = turn, tilt, roll, size, column, row"""
    th,ph,ro,s,tx,ty=p; x,y,z=P.T; u=x*np.cos(th)+z*np.sin(th); w=-x*np.sin(th)+z*np.cos(th); v=y*np.cos(ph)+w*np.sin(ph); c,d=np.cos(ro),np.sin(ro); return np.column_stack([s*(u*c-v*d)+tx,s*(u*d+v*c)+ty])

def camera(P,Q,w,p=None,n=60):
    p=np.array([.5,0,0,1.,600.,0.]) if p is None else p.copy()
    for _ in range(n):
        q=cam(P,p); r=Q-q; W=np.sqrt(w/np.maximum(1,np.linalg.norm(r,axis=1)/6.)); J=np.stack([(cam(P,p+1e-4*np.eye(6)[i])-q)/1e-4 for i in range(6)],-1)*W[:,None,None]; p=p+np.linalg.lstsq(J.reshape(-1,6),(r*W[:,None]).ravel(),rcond=None)[0]
    return p

def fit(reg,d,t):
    from shell import relief
    c=reg.c; o=getattr(c,'depth34'); o=o if isinstance(o,dict) else {}; most,reach,k=o.get('most',22.),o.get('smooth',60.),float(c.scale[0]); A=json.load(open(CACHE/'lm.json')); F,Q=(np.array(A[f'{c.name}_{v}'],float)[:468,:2] for v in('front','34')); q=lambda m,p: read(m,p[:,0],p[:,1])
    x,y=F[:,0]-c.skull_axis,F[:,1]; rl=relief((d,t)); z=seat(c,x,y,rl); y=y.copy(); y0=y.copy()
    for _ in range(4): y=y0+y-front_row(c,y,z)      # rows of the head (setting pitch), not of the front picture
    z=rl((x+400)/2,y/2); cl=lambda v,p: classes(c.name,v)[np.rint(p[:,1]).astype(int).clip(0,1253),np.rint(p[:,0]).astype(int).clip(0,1253)]
    wide=np.abs(F[list(OVAL),0]-c.skull_axis).max(); lm=c.landmarks; ok=(z>lm['cheek'][2]-160)&(np.abs(x)<wide*.94)&(q(matte(c.name,'front'),F)<.2)&(q(matte(c.name,'34'),Q)<.2)
    mm=lambda dz: np.column_stack([x*c.scale[0],-y*c.scale[1],(z+dz)*c.scale[0]]); dz=np.zeros(len(x)); mid=np.abs(x)<26; nose=(np.abs(x)<75)&(y>lm['radix'][1])&(y<lm['subnasal'][1]+12); a=np.abs(x); p=None; w=np.where(nose|mid,.6,1.)*ok; G=np.exp(-((a[:,None]-a[None])**2+(y[:,None]-y[None])**2)/(2*reach**2)); first=None
    for it in range(12):
        p=camera(mm(dz)[ok],Q[ok],w[ok],p if p is not None else np.array([.5,0,0,1/k,600.,0.]),40 if it==0 else 12); r=Q-cam(mm(dz),p); u=(r[:,0]*np.cos(p[2])+r[:,1]*np.sin(p[2]))/(p[3]*np.sin(p[0])*k); first=r.copy() if first is None else first
        # what the points ask for, evened out; nothing at the middle line (outline of head_left) and at the nose
        use=ok&~nose&~mid&(np.abs(u)<60); g=G*(use*1.); g0=(G*((mid|nose)&ok)).sum(1)*1.5; new=(g@np.where(use,u,0)+0)/(g.sum(1)+g0+2.); dz=(dz+.7*new).clip(-most,most)
    e=lambda r: np.linalg.norm(r[ok],axis=1); r=Q-cam(mm(dz),p); print(f'depth from head_34: {ok.sum()} points, before {np.median(e(first)):.1f} px, after {np.median(e(r)):.1f} px; correction {np.percentile(dz[ok],[2,50,98]).round()} px')
    print('camera of head_34: '+json.dumps(dict(turn=round(float(np.degrees(p[0])),2),tilt=round(float(np.degrees(p[1])),2),roll=round(float(np.degrees(p[2])),2),px_per_mm=round(float(p[3]),4),col=round(float(p[4]),2),row=round(float(p[5]),2),up=round(float(c.origin[1]),3),scale=[round(float(s),5) for s in c.scale],origin=[round(float(s),3) for s in c.origin],axis=round(float(c.skull_axis),2))))
    names=dict(brow=(70,300),eye=(33,263),temple=(127,356),cheekbone=(116,345),cheek=(50,280),hollow=(187,411),mouth=(61,291),jaw=(172,397)); print('  '+', '.join(f'{n} {dz[[i,j]].mean():+.0f} (left {r[i,0]:.0f} far {r[j,0]:.0f})' for n,(i,j) in names.items()))
    # to the mesh: the same field over |x| and height, fading towards the ears
    s=ok&~nose; X=np.abs(d[:,0]); f=np.zeros(len(d))
    for i in range(0,len(d),4000): g=np.exp(-((X[i:i+4000,None]-a[s][None])**2+(d[i:i+4000,1][:,None]-y[s][None])**2)/(2*(reach*.45)**2)); f[i:i+4000]=(g@dz[s])/(g.sum(1)+.05)
    d=d.copy(); d[:,2]+=f*smooth(X,14,60)*(1-smooth(X,wide*.92,wide*1.12))*smooth(d[:,2],lm['cheek'][2]-190,lm['cheek'][2]-60); reg.cam34=p; return d

def even(reg,d,t,rounds=60):
    """depth34=dict(even=rounds): the correction of the depth ends at the side of the face and leaves a fold from the cheekbone downwards (seen as a dark crescent in the light); it is ironed out there, as wide from the front as before"""
    from costume import gauss,fill
    L=reg.c.landmarks; X,y,z=np.abs(d[:,0]),d[:,1],d[:,2]; s=L['tragus'][2]+103-72*smooth(y,585,650); w=smooth(X,195,240)*smooth(z,s,s+80)*smooth(y,580,645)*(1-smooth(y,850,930)); e=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); _,k,n=np.unique(np.sort(e,1),axis=0,return_index=True,return_counts=True); edge=np.unique(e[k[n==1]]); w[edge]=0; w[np.bincount(t.ravel(),minlength=len(d))==0]=0; u=e[k]; a,b=np.r_[u[:,0],u[:,1]],np.r_[u[:,1],u[:,0]]; deg=np.maximum(np.bincount(a,minlength=len(d)),1); q=d.copy(); R=np.arange(480,960,8.)
    def hull(p):
        h=np.full(len(R),np.nan)
        for i,r in enumerate(R): k=(np.abs(p[:,1]-r)<9)&(p[:,2]>L['tragus'][2]+40); h[i]=np.abs(p[k,0]).max() if k.any() else np.nan
        return fill(h)
    h0=hull(d)
    for _ in range(int(rounds)): m=np.stack([np.bincount(a,q[b,i],len(d)) for i in range(3)],1)/deg[:,None]; q+=(m-q)*.6*w[:,None]
    r=gauss(h0/hull(q),1.5); q[:,0]*=1+(np.interp(q[:,1],R,r)-1)*w; print('fold beside the cheek ironed: points moved by up to',np.linalg.norm(q-d,axis=1).max().round(1),'px,',int((w>.1).sum()),'points, width from the front put back by',np.round([r.min(),r.max()],3)); return q

def affine(reg):
    """the camera in portrait pixels: (x, y, z, 1) @ M"""
    c=reg.c; p=reg.cam34; P=np.array([[0,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])*[c.scale[0],-c.scale[1],c.scale[0]]; q=cam(P,p); return np.vstack([q[1:]-q[0],q[:1]])
