"""Depth of the face from three pictures together: x and height from head_front, the middle line from the outline of head_left, everything beside it from head_34.

driver.py: depth34=1 (or depth34=dict(most=22, smooth=60, sides=20)): most = largest correction in px, smooth = reach of the correction in px, sides = largest correction of the far outline.

fit(): the camera of head_34 (turn, tilt, roll, size, place; no perspective) and one depth correction for both sides of the face, taken in turns. Turn and depth look the same for one point; they are told apart because
the middle line is known from head_left, and because the near and the far half of the face must get the same correction. The camera is printed and is the one to compare the model with (cam34.py)."""
import json
from surface import *
from skin import CACHE,OVAL,matte,classes,read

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
    x,y=F[:,0]-c.skull_axis,F[:,1]; z=relief((d,t))((x+400)/2,y/2); cl=lambda v,p: classes(c.name,v)[np.rint(p[:,1]).astype(int).clip(0,1253),np.rint(p[:,0]).astype(int).clip(0,1253)]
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

def affine(reg):
    """the camera in portrait pixels: (x, y, z, 1) @ M"""
    c=reg.c; p=reg.cam34; P=np.array([[0,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])*[c.scale[0],-c.scale[1],c.scale[0]]; q=cam(P,p); return np.vstack([q[1:]-q[0],q[:1]])

def outline(reg,q,wt,wide,behind,before,side=-1,rows=None,most=55.,rounds=7,reach=80.,name='',centre=None):
    """q = portrait points; the outline of the model in head_34 onto the one of the picture. side -1: near side = back corner of hair and neck, which no straight view sees; +1: far side = front corner of the hair.
    wt = 0..1 per point; wide, behind, before = limits per point (half width, smallest and largest z), so that front, side and back view stay as they are. Both sides of the head get the same.
    centre = depth of the axis per point: every point moves along the ray from there, so that the skin cannot fold"""
    from PIL import Image,ImageFilter; from costume import gauss,fill
    c=reg.c; p=reg.cam34; m=matte(c.name,'34'); cl=classes(c.name,'34'); M=(m>.5)|(cl==1)|(cl==2)|(cl==3); M=np.array(Image.fromarray((M*255).astype('uint8')).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9)))>0      # single strands do not count
    R=np.arange(rows[0],rows[1],5.); edge=np.full(len(R),np.nan)
    for i,r in enumerate(R):
        k=np.nonzero(M[int(r)])[0]
        if len(k)<40: continue
        runs=np.split(k,np.nonzero(np.diff(k)>14)[0]+1); k=max(runs,key=len); e=k[0] if side<0 else k[-1]; o=cl[int(r),np.arange(e+4*side,e+20*side,side).clip(0,1253)]      # the head is one piece, spots in the background do not count
        if (o==4).mean()<.3: edge[i]=e      # cloth in front of it: the real edge is hidden there
    q=q.copy(); sg=np.where(q[:,0]<0,-1.,1.); X=np.column_stack([side*np.abs(q[:,0]),q[:,1],q[:,2]]); sc=np.array([c.scale[0],-c.scale[1],c.scale[0]]); k_=p[3]*c.scale[0]; D=np.array([np.cos(p[0]),0,np.sin(p[0])])*side; wd=np.maximum(wide,np.abs(X[:,0])); zb=np.minimum(behind,X[:,2]); zf=np.maximum(before,X[:,2]); first=None; soft_=smooth(np.abs(X[:,0]),8,45); zc=np.full(len(X),float(np.median(X[:,2]))) if centre is None else np.asarray(centre,float)
    for it in range(rounds):
        uv=cam(X*sc,p); u=uv[:,0]*side; h=np.full(len(R),np.nan); i=np.rint((uv[:,1]-R[0])/5.).astype(int); ok=(i>=0)&(i<len(R))
        for j in(-1,0,1): w_=ok&(i+j>=0)&(i+j<len(R)); np.fmax.at(h,i[w_]+j,u[w_])
        need=edge*side-h; first=need.copy() if first is None else first
        if not np.isfinite(need).any(): return q
        i=np.arange(len(R)); far=np.abs(i[:,None]-i[np.isfinite(need)][None]).min(1); n_=gauss(fill(need),2.).clip(-8,most)*(1-smooth(far*5.,0,150)); s=np.interp(uv[:,1],R,n_,left=0,right=0)*smooth(uv[:,1],R[0],R[0]+25)*(1-smooth(uv[:,1],R[-1]-30,R[-1]))*smooth(u-np.interp(uv[:,1],R,gauss(fill(h),1.)),-reach,-6)*wt*soft_/k_*.8; r=np.hypot(X[:,0],X[:,2]-zc)+1e-6; ex,ez=X[:,0]/r,(X[:,2]-zc)/r; far_=((np.abs(ex)/wd)**20+(np.abs(ez)/np.maximum(np.where(ez<0,zc-zb,zf-zc),8.))**20)**(-1/20); r2=np.minimum(r+s/np.maximum(ex*D[0]+ez*D[2],.45),np.maximum(r,far_)); X[:,0]=ex*r2; X[:,2]=zc+ez*r2
    print(f'outline in head_34, {name} (px, picture minus model): before',[round(float(v)) if np.isfinite(v) else None for v in first[::8]],'after',[round(float(v)) if np.isfinite(v) else None for v in need[::8]]); q[:,0]=sg*np.abs(X[:,0]); q[:,2]=X[:,2]; return q

def square(c,names=('34','rear')):
    """how square is the cross-section of the hair above the ears? The widths of front, back and side picture allow everything between an ellipse (2) and a box (20); the whole width in an oblique picture says which it is.
    A width does not depend on where a fitted camera puts the head: the single edge in head_34 does, it asked for corners outside of the box. Returns the exponent of the superellipse"""
    m={v:matte(c.name,v)>.5 for v in('front','back','left',*names)}; top={v:np.nonzero(m[v].sum(1)>40)[0][0] for v in m}; N=np.array([1.8,2,2.2,2.4,2.7,3,3.5,4,5,7,10,20]); t=np.linspace(0,np.pi/2,300); out={v:[] for v in names}
    def run(a): k=np.nonzero(a)[0]; k=max(np.split(k,np.nonzero(np.diff(k)>14)[0]+1),key=len); return k[-1]-k[0]+1.
    for r in range(130,int(c.landmarks['browPeak'][1])-150-int(top['front']),20):
        w={v:run(m[v][r+top[v]]) for v in m}; a,b=(w['front']+w['back'])/4,w['left']/2
        if w['front']<.9*w['back']: continue      # from here on the front picture shows the face between the hair
        for v,th,sc in(('34',None,None),('rear',np.radians(29.),1.)):
            if v not in names: continue
            if th is None: th,sc=c.cam34_[0],c.cam34_[3]*c.scale[0]
            W=[2*np.max((np.cos(t)*np.cos(th)*a+np.sin(t)*np.sin(th)*b)*(np.cos(t)**n+np.sin(t)**n)**(-1/n)) for n in N]; out[v].append(np.interp(w[v]/sc,W,N))
    print('cross-section of the hair, exponent of the superellipse (2 = ellipse):',{v:np.round(q,1).tolist() for v,q in out.items()}); return float(np.median(np.concatenate(list(out.values()))))

def fuller(q,wt,wide,back,centre,n):
    """points of the back half out to the superellipse with half width wide, end at depth back, middle at depth centre, exponent n (all per point); along the ray from the middle, nothing goes inwards"""
    q=q.copy(); x,z=q[:,0],q[:,2]-centre; r=np.hypot(x,z)+1e-6; ex,ez=np.abs(x)/r,np.abs(z)/r; R=((ex/wide)**n+(ez/np.maximum(centre-back,20))**n)**(-1/n); k=1+np.minimum(np.maximum(R/r,1)-1,.35)*wt*(1-np.clip(z/60,0,1))*np.clip(r/60-1,0,1);      # not at the axis (crown): there every point would fly outwards
    q[:,0]=x*k; q[:,2]=centre+z*k; return q
