"""Collars as a piece of their own: a band around the neck with an opening in front, given by its lower and its upper edge.
driver.py: no_collar=True and collar3d=dict(low=[...],top=[...],fold=True|False,back=False if hair hides it behind)
Points of the edges from the front to the back: (half width from the middle, y) in body_front.png (at the back: body_back.png) and (x, y) in body_left.png,
in pixels of a picture 1254 wide."""
from surface import *
from PIL import Image,ImageFilter

def curve3(P,m):
    """smooth line through the points P, m places at even distances"""
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:,:3],axis=0),axis=1))]; h=np.diff(d)[:,None]; s=np.diff(P,axis=0)/h; t=np.empty_like(P); t[1:-1]=(s[:-1]*h[1:]+s[1:]*h[:-1])/(h[1:]+h[:-1]); t[0]=s[0]; t[-1]=s[-1]
    x=np.linspace(0,d[-1],m); i=np.clip(np.searchsorted(d,x,side='right')-1,0,len(h)-1); u=((x-d[i])/h[i,0])[:,None]; H=h[i]; return (2*u**3-3*u**2+1)*P[i]+(u**3-2*u**2+u)*H*t[i]+(-2*u**3+3*u**2)*P[i+1]+(u**3-u**2)*H*t[i+1]

def edges(cfg,reg,o,m=49):
    """lower and upper edge as (x,y,z in mm, then the places in the pictures: half width, y, x and y in the side picture)"""
    k=reg.body['front'].w/1254; out={}
    for e in('low','top'):
        q=np.array(cfg.collar3d[e],float); w=np.column_stack([q[:,0]*k/o.s['front'],reg.inv('front','body',q[:,1]*k),o.h('left',q[:,2]*k)]); a=np.column_stack([w,q]); l=a*[-1,1,1,-1,1,1,1]; out[e]=curve3(np.r_[l,a[-2::-1]],m)
    # the neck of the skeleton does not stand exactly where the one of the picture does: behind it the collar keeps its distance
    L=cfg.landmarks; a,b=reg.world(np.array([L['nape'],L['neckBack']],float)); T=out['top'][m//2]; back=np.interp(T[1],[b[1],a[1]],[b[2],a[2]])-getattr(cfg,'collar_gap',13.); dz=back-T[2]; dz+=cfg.collar3d.get('move',0.); f=min(out['top'][0,2],out['low'][0,2])
    for e in out: v=out[e]; v[:,2]+=dz*smooth(-v[:,2],-f,-T[2]-15)
    print('collar moved at the back by',round(dz),'mm'); return out

def edges_mm(cfg,m=49):
    """collar3d['mm']: the edges given directly in mm, from front to back, with their places in the PORTRAITS (much sharper than the body pictures):
    (x, y, z, half width and row in head_front, column and row in head_left, half width and row in head_back)"""
    out={}
    for e in cfg.collar3d['mm']: a=np.array(cfg.collar3d['mm'][e],float); l=a*[-1,1,1,-1,1,1,1,-1,1]; out[e]=curve3(np.r_[l,a[-2::-1]],m)
    return out

def portraits(cfg,reg):
    """head pictures with nothing but the collar, collar3d['area'] = its outline in each of them"""
    from project import inpaint
    from PIL import ImageDraw
    out={}
    for v,q in cfg.collar3d['area'].items():
        P=reg.head[v]; im=Image.new('L',(P.w,P.h)); ImageDraw.Draw(im).polygon([tuple(map(float,p)) for p in q],fill=255); m=np.asarray(im.filter(ImageFilter.MinFilter(5)))>0; Q=P.__class__.__new__(P.__class__); Q.__dict__.update(P.__dict__); Q.data=inpaint(P.data,m.astype(np.float32)); out[v]=Q
    return out

def zones(cfg,reg,grow=9):
    """where the collar is in the body pictures (0..1), a little larger"""
    if hasattr(cfg,'collar_zone'): return cfg.collar_zone
    from PIL import ImageDraw
    low,top=(np.array(cfg.collar3d[e],float) for e in('low','top')); Z={}; ax=reg.c; grow=cfg.collar3d.get('grow',grow)
    for v in('front','back','left'):
        P=reg.body[v]; k=P.w/1254; im=Image.new('L',(P.w,P.h)); d=ImageDraw.Draw(im); m=cfg.marks[v]
        if v=='left': poly=[[(x*k,y*k) for x,y in np.r_[top[:,2:],low[::-1,2:]]]]
        else:
            i=slice(0,4) if v=='front' else slice(2,5); x0=cfg.collar_x0[v]; poly=[[(x0+g*x*k,y*k) for x,y in np.r_[top[i,:2],low[i,:2][::-1]]] for g in(-1,1)]
            if v=='back' and not cfg.collar3d.get('back',True): poly=[]
        for q in poly: d.polygon(q,fill=255)
        n=int(grow*k)*2+1; Z[v]=np.asarray(im.filter(ImageFilter.MaxFilter(n))).astype(np.float32)/255
    cfg.collar_zone=Z; return Z

def plates(cfg,reg,o):
    """the body pictures with cloth and skin going on under the collar"""
    from project import inpaint
    cfg.collar_x0=dict(o.x0); L=reg.head['front'].data; cfg.skin_=np.median(L[int(cfg.landmarks['cheek'][1])-20:int(cfg.landmarks['cheek'][1])+20,int(cfg.skull_axis)-170:int(cfg.skull_axis)-130].reshape(-1,3),0); Z=zones(cfg,reg); out={}
    for v,P in reg.body.items():
        q=P.__class__.__new__(P.__class__); q.__dict__.update(P.__dict__); hole=Z[v]>.5
        if v=='front' and hole.any():
            k=P.w/1254; yy,xx=np.mgrid[0:P.h,0:P.w]; x0=cfg.collar_x0['front']; e=np.array(cfg.collar3d['low'],float); bottom=np.where(hole.any(0),P.h-1-hole[::-1].argmax(0),0); side=(np.abs(xx-x0)>max(e[0,0]-9,26)*k)&(np.abs(xx-x0)<150*k)&(yy<bottom[None]); hole=hole|side
            # cloth only: the skin beside the opening is left out, inside of the collar it is dark
            y,x=np.nonzero(hole); a,b,c,d=max(y.min()-60,0),y.max()+90,max(x.min()-60,0),x.max()+60; w=q.data[a:b,c:d]; h=hole[a:b,c:d]; u=w/np.maximum(w.sum(-1,keepdims=True),30); t=cfg.skin_/cfg.skin_.sum(); bare=(np.abs(u-t).sum(-1)<.12)&(w.max(-1)>90); yy=np.arange(a,b)[:,None]; low=yy>np.array(cfg.collar3d['low'],float)[:,1 if v!='left' else 3].min()*P.w/1254-4; far=np.asarray(Image.fromarray(h.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(6*P.w/1254)*2+1)))>0; ok=(~far)&P.mask[a:b,c:d]&~bare&low; ring=ok&(np.asarray(Image.fromarray(h.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(24*P.w/1254)*2+1)))>0); cw_=np.median(w[ring],0) if ring.sum()>200 else None; ok=ring&(np.abs(w-cw_).sum(-1)<105) if cw_ is not None else ok; f=inpaint(w,ok.astype(np.float32)); q.data=P.data.copy(); 
            # its weave: mirrored from the cloth below
            from skin import fblur
            g=np.where(ok[...,None],w,f); fine=g-fblur(g,6*P.w/1254); last=np.where(far.any(0),h.shape[0]-1-far[::-1].argmax(0),0); r=np.arange(h.shape[0])[:,None]; g_=int(13*P.w/1254); src=(last+3+np.abs((last-r)%(2*g_)-g_)).clip(0,h.shape[0]-1); cc=np.broadcast_to(np.arange(h.shape[1])[None],h.shape); good=ok[src,cc]; q.data[a:b,c:d]=np.where(far[...,None],f*.88+fine[src,cc]*good[...,None],w)
            if v=='front': q.data,q.moved=onward(P.data,q.data,np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(cfg.collar3d.get('edge',7)*k)*2+1)))>0,x0,k,cfg.collar3d.get('mirror',46),'mirror' in cfg.collar3d,cfg.collar3d.get('zip'))
        elif v=='back' and cfg.collar3d.get('mirror_back') and hole.any(): q.data,q.moved=beneath(P.data,hole,P.w/1254,cfg.collar3d['mirror_back'])
        elif v=='left' and cfg.collar3d.get('mirror_left') and hole.any(): q.data,q.moved=beneath(P.data,np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*P.w/1254)*2+1)))>0,P.w/1254,cfg.collar3d['mirror_left'])
        out[v]=q
    return out

def beneath(A,hole,k,deep):
    """the cloth right below the collar, mirrored upwards column by column"""
    from skin import read,soft
    H,W=hole.shape; on=hole.any(0); r0=np.where(on,H-1-hole[::-1].argmax(0),-1)+int(2*k); yy,xx=np.mgrid[0:H,0:W]; m=on[None]&(yy<=r0[None]); n=int(deep*k); t=r0[None]-yy; src=r0[None]+n-np.abs(t%(2*n)-n)+1; w=soft(np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MaxFilter(3))).astype(np.float32)/255,1.); w=np.where(on[None],w,0); new=A[src.clip(0,H-1),xx]; return mix(A,new,w).astype(np.float32),[np.zeros((H,W),np.float32),np.where(w>0,src-yy,0).astype(np.float32),smooth(w,.4,.95).astype(np.float32)]

def onward(A,B,hole,x0,k,deep=46,columns=False,zip_=None):
    """under the collar in front: the picture below, mirrored and sheared so that zip and edges run on in their own direction"""
    from skin import soft,read
    out=(A if zip_ else B).copy(); H,W=hole.shape; R=[]; L=range(-int(10*k),int(10*k)+1)
    for sg in(-1,1):
        zone=np.zeros_like(hole); a,b=sorted((int(x0),int(x0+sg*150*k))); zone[:,a:b]=hole[:,a:b]; a,b=sorted((int(x0+sg*2*k),int(x0+sg*62*k))); rows=np.nonzero(zone[:,a:b].any(1))[0]
        if not len(rows): continue
        r0=int(rows.max())+int(2*k); c=np.arange(int(x0+sg*22*k),int(x0+sg*84*k),sg); g=lambda r: (lambda s: s-np.convolve(np.pad(s,15,mode='edge'),np.ones(31)/31,'valid'))(A[r-2:r+3][:,c].mean((0,2))); E=np.zeros(61); m=np.linspace(-.35,.35,61)
        for d in(10,18,26,34):       # direction of the edges below: the shift between two rows, the same on both sides
            p,q_=g(r0+int(4*k)),g(r0+int((4+d)*k)); s=np.array([np.mean((np.roll(q_,-i)-p)[int(11*k):-int(11*k)]**2) for i in L]); E+=np.interp(m*d*k,list(L),s)/(np.mean(p**2)+1)
        R.append((sg,zone,r0,E))
    if not R: return out,None
    m=float(np.linspace(-.35,.35,61)[sum(r[3] for r in R).argmin()])
    mv=[np.zeros((H,W),np.float32) for _ in range(3)]
    for sg,zone,r0,_ in R:
        if zip_:      # zip=dict(at=((row, distance from the middle),...) downwards, slope, shade): zip and shirt go on in this direction up to the neck, in the shade of the collar
            zr,zd=np.array(zip_['at'],float).T*k; Z=lambda r: np.where(r<zr[0],zd[0]+(zr[0]-r)*zip_['slope'],np.interp(r,zr,zd)); on=zone.any(0); low_=np.where(on,H-1-zone[::-1].argmax(0),-1).astype(float); ins=low_[on][-1 if sg<0 else 0]; X=np.arange(W); d=(X-x0)*sg; low_=np.where((d>14*k)&(d<150*k)&~on&(d<60*k),ins,low_)+int(2*k)
            yy,xx=np.mgrid[0:H,0:W]; m_=((d>14*k)&(d<150*k))[None]&(yy<low_[None])&(yy>low_.max()-110*k); yy,xx=np.nonzero(np.asarray(Image.fromarray(m_.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*k)*2+1)))>0); n=int(deep*k); r0=low_[xx]; t=r0-yy; src=r0+n-np.abs(t%(2*n)-n)+1; xs=xx+sg*(Z(src)-Z(yy.astype(float))); src=np.maximum(src,low_[np.rint(xs).astype(int).clip(0,W-1)]+1); xs=xx+sg*(Z(src)-Z(yy.astype(float)))
            dd=(xx-x0)*sg/k; new=read(A,xs,src)*(1-zip_['shade']*smooth(t,2*k,24*k)*(1-smooth(dd,50,64)))[:,None]; w=soft(m_.astype(np.float32),1.2*k)[yy,xx]*smooth(dd,15,20)*(1-smooth(dd,104,130)); out[yy,xx]=out[yy,xx]*(1-w)[:,None]+new*w[:,None]; mv[0][yy,xx]=xs-xx; mv[1][yy,xx]=src-yy; mv[2][yy,xx]=smooth(w,.4,.95); continue
        yy,xx=np.nonzero(np.asarray(Image.fromarray(zone.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*k)*2+1)))>0); n=int(deep*k); r0=(np.where(zone.any(0),H-1-zone[::-1].argmax(0),0)+int(2*k))[xx] if columns else r0; t=r0-yy; t=n-np.abs(t%(2*n)-n); src=r0+t+1; xs=xx+sg*m*(src-yy); new=read(A,xs,src.astype(float)); w=soft(np.asarray(Image.fromarray(zone.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(2*k)*2+1))).astype(np.float32)/255,1.2*k)[yy,xx]; fade=1-smooth(np.abs(xx-x0)/k,104,130); out[yy,xx]=out[yy,xx]*(1-fade*w)[:,None]+new*(fade*w)[:,None]; mv[0][yy,xx]=xs-xx; mv[1][yy,xx]=src-yy; mv[2][yy,xx]=smooth(fade*w,.4,.95)
    return out,mv

def own(cfg,reg):
    """the body pictures with nothing but the collar: skin, hair and jacket beside it take its colours"""
    from project import inpaint
    from PIL import ImageDraw
    low,top=(np.array(cfg.collar3d[e],float) for e in('low','top')); out={}
    for v,P in reg.body.items():
        k=P.w/1254; im=Image.new('L',(P.w,P.h)); d=ImageDraw.Draw(im)
        if v=='left': polys=[[(x*k,y*k) for x,y in np.r_[top[:,2:],low[::-1,2:]]]]
        else: i=slice(0,4) if v=='front' else slice(2,5); polys=[[(cfg.collar_x0[v]+g*x*k,y*k) for x,y in np.r_[top[i,:2],low[i,:2][::-1]]] for g in((-1,) if v=='front' else (-1,1))]+([[(cfg.collar_x0[v]+g*x*k,y*k) for g,x,y in((-1,*top[3,:2]),(1,*top[3,:2]),(1,*low[3,:2]),(-1,*low[3,:2]))]] if v=='back' else [])
        for q in polys: d.polygon(q,fill=255)
        m=np.asarray(im.filter(ImageFilter.MinFilter(int(1.5*k)*2+1)))>0; w=P.data; u=w/np.maximum(w.sum(-1,keepdims=True),30); t=cfg.skin_/cfg.skin_.sum(); bare=(np.abs(u-t).sum(-1)<cfg.collar3d.get('bare',.12))&(w.max(-1)>70); bare=np.asarray(Image.fromarray(bare.astype('uint8')*255).filter(ImageFilter.MaxFilter(5)))>0; ok=m&P.mask&~bare
        q=P.__class__.__new__(P.__class__); q.__dict__.update(P.__dict__)
        if ok.sum()>200: y,x=np.nonzero(m); a,b,c,d_=max(y.min()-80,0),y.max()+80,max(x.min()-80,0),x.max()+80; q.data=P.data.copy(); q.data[a:b,c:d_]=inpaint(w[a:b,c:d_],ok[a:b,c:d_].astype(np.float32))
        out[v]=q
    return out

def surface(P,b,cfg):
    """nearest point of the body and its direction outwards"""
    from shell import closest
    q,t=(b['sq'],b['st']) if 'sq' in b else (b['q'],b['tris'][b['part']==0]); C=q[t].mean(1); k=(C[:,1]>cfg.collar[0]-190)&(np.abs(C[:,0])<240); t=t[k]; C=C[k]; n=normals(q,b['st'] if 'sq' in b else b['tris']); out=np.empty_like(P); N=np.empty_like(P)
    for i in range(0,len(P),500):
        p=P[i:i+500]; g=np.argpartition(((p[:,None]-C[None])**2).sum(-1),24,axis=1)[:,:24]; c,w=closest(p[:,None],q[t[g]]); r=np.linalg.norm(c-p[:,None],axis=-1); j=r.argmin(1); z=np.arange(len(p)); out[i:i+500]=c[z,j]; N[i:i+500]=unit((n[t[g[z,j]]]*w[z,j][...,None]).sum(1))
    return out,N

def shape(cfg,reg,o,b):
    if hasattr(cfg,'collar_'): return cfg.collar_
    c=cfg.collar3d; E=edges_mm(cfg) if 'mm' in c else edges(cfg,reg,o); low,top=E['low'],E['top']; fold=c.get('fold',True); s,n=surface(low[:,:3],b,cfg); low=low.copy(); low[:,:3]=s+n*(4. if fold else -3.)-[0,0 if fold else c.get('sink',9),0]; rows=c.get('rows',9); f=np.linspace(0,1,rows)[:,None]
    if c.get('tuck'): m_=len(low); i_=np.minimum(np.arange(m_),np.arange(m_)[::-1]); v_=low[:,[0,2]]-[0,(top[0,2]+top[len(top)//2,2])/2]; low[:,[0,2]]-=unit(v_)*(c['tuck']*smooth(i_,0,3))[:,None]      # the sewn-on edge lies a little further in than the cloth it stands on: it does not come out again on the other side
    A=mix(low,top,f); th=c.get('thick',3.5)
    mid=np.array([0,0,(top[0,2]+top[len(top)//2,2])/2]); out=unit((A[...,:3]-mid)*[1,0,1]); A[...,:3]+=out*c.get('bulge',5. if fold else 2.)*np.sin(np.pi*f)[...,None]     # a little round
    s,n=surface(A[:,:,:3].reshape(-1,3),b,cfg); d=((A[...,:3].reshape(-1,3)-s)*n).sum(1); g=3. if fold else 0.; inside=(d<g)&(np.linalg.norm(A[...,:3].reshape(-1,3)-s,axis=1)<45); inside&=np.repeat(f[:,0]<.55,A.shape[1]); q=A[...,:3].reshape(-1,3).copy(); q[inside]=(s+n*(g-c.get('under',0.)))[inside]; A[1:-1,:,:3]=q.reshape(A[...,:3].shape)[1:-1]
    # over the edge and down on the inside
    T=A[-1]; e=T.copy(); e[:,1]+=th*.5; e[:,:3]-=out[-1]*th*.5; i0=T.copy(); i0[:,:3]-=out[-1]*th; r=np.linalg.norm((low[:,:3]-mid)[:,[0,2]],axis=1); F=low.copy(); R=np.linalg.norm((T[:,:3]-mid)[:,[0,2]],axis=1); k=np.minimum(R-th-2,r-th)/np.maximum(r,1); F[:,[0,2]]=(low[:,:3]-mid)[:,[0,2]]*k[:,None]+mid[[0,2]]; F[:,1]=np.minimum(low[:,1],T[:,1]-25)-(12 if fold else 2); m_=len(T); e_=np.minimum(np.arange(m_),np.arange(m_)[::-1]); e_=np.exp(-(e_/5.)**2); s_,n_=surface(low[:,:3],b,cfg); F[:,:3]=mix(F[:,:3],low[:,:3]-out[0]*1.5+[0,1.5,0],e_); I=mix(i0,F,np.linspace(0,1,6)[:,None])
    if 'inner' in E:      # the inside has its own lower edge, close to the neck: seen from the front it is a panel from the neck to the open corner
        near_=1-.75*e_[:,None]; i0=T.copy(); i0[:,:3]-=out[-1]*th*near_; e=T.copy(); e[:,1]+=th*.45; e[:,:3]-=out[-1]*th*.5*near_; F=E['inner'].copy(); F[:,:3]=mix(F[:,:3],low[:,:3]-out[0]*.8+[0,.5,0],np.exp(-(np.minimum(np.arange(m_),np.arange(m_)[::-1])/1.2)**2)); I=mix(i0,F,np.linspace(0,1,9)[:,None])
    G=np.concatenate([A,e[None],I]); cfg.collar_=(G,rows); return cfg.collar_

def build(model,reg,o,b,box=(2280,1800,4070,2150)):
    from project import inpaint
    cfg=reg.c; c=cfg.collar3d; G,rows=shape(cfg,reg,o,b); P=G[...,:3]; h,m,_=P.shape; near='mm' in c; B=portraits(cfg,reg) if near else own(cfg,reg); k_=B['front'].w/1254; ang=np.degrees(np.arctan2(np.abs(P[:,:,0]),P[:,:,2]-(P[rows-1,0,2]+P[rows-1,m//2,2])/2)); row=np.broadcast_to(np.arange(h)[:,None],(h,m)); attr=np.concatenate([G[...,3:],ang[...,None],row[...,None]],-1)
    T=grid(h,m); n=normals(P.reshape(-1,3),T).reshape(h,m,3); mid=np.array([0,0,(P[rows-1,0,2]+P[rows-1,m//2,2])/2]); flip=((n*(P-mid)*[1,0,1])[:rows].sum())<0; back=c.get('back',True); lim=c.get('from',0.); a0,a1=c.get('turn',(38,62)); b0,b1=c.get('rear',(112,138))
    def shade(p,nn,a):
        x,yf,z,ys,an,rw=a.T; inner=rw>rows-.5; dark=np.where(inner,.62-.12*np.clip((rw-rows)/6,0,1),1.); u=k_*x; y=yf*k_; f=B['front'](o.x0['front']-np.abs(u),y); s=B['left'](np.maximum(z,lim)*k_,ys*k_); r=B['back'](o.x0['back']-u,y); w1=smooth(an,a0,a1); w2=smooth(an,b0,b1)*back; return mix(mix(f,s,w1),r,w2)*dark[:,None]
    def shade_near(p,nn,a):
        # outside: side picture, at the back the back picture; inside: what the front picture shows of it, behind the neck in the shade
        x,yf,z,ys,xb,yb,an,rw=a.T; inner=rw>rows-.5; d=np.clip((rw-rows)/6,0,1); s=B['left'](z,ys); r=B['back'](cfg.back_axis-xb,yb); f=B['front'](cfg.skull_axis-np.abs(x),yf); w=smooth(an,*c.get('behind',(84,112))); return np.where(inner[:,None],mix(f*(1-.18*d)[:,None],r*(.8-.3*d)[:,None],w),mix(s,r,smooth(an,b0,b1)))
    if near: shade=shade_near
    v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=-1).mean(1))]; model.patch('Collar',P,box,shade,None,flip,v=v/v[-1],attr=attr)
    if c.get('teeth'): teeth(model,cfg,reg,G,rows)

def teeth(model,cfg,reg,G,rows,box=(2280,2156,2640,2178)):
    """the open zip along the front edge of the collar, from the corner down to the neckline. collar3d['teeth']=dict(line=((half width, row) in head_front.png,...) from the stop downwards, half=half its width in pixels, wide=mm, out=(sideways, up, forward))"""
    c=cfg.collar3d['teeth']; q=np.array(c['line'],float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; B=reg.head['front']
    for sg,col in((-1,0),(1,-1)):
        A=G[:rows,col,:3][::-1]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(A,axis=0),axis=1))]; n=22; f=np.linspace(0,l[-1],n); E=np.stack([np.interp(f,l,A[:,i]) for i in range(3)],-1); e=unit(np.gradient(E,axis=0)); d=np.array(c['out'],float)*[sg,1,1]; d=unit(d-(e*d).sum(1,keepdims=True)*e); t=unit(np.cross(e,d)); t*=np.sign(t[:,2:]); w=c['wide']; b=E-d*.8
        P=np.stack([b+t*.6,b+d*w+t*.5,b+d*w-t*.5,b-t*.6],1); s=f/.253; m=L[-1]-3; lo=26.; r_=(s-m)%(2*(m-lo)); s=np.where(s<m,s,np.where(r_<m-lo,m-r_,2*lo-m+r_)); x=np.interp(s,L,q[:,0]); y=np.interp(s,L,q[:,1]); h=unit(np.stack([np.interp(s+4,L,q[:,0])-np.interp(s-4,L,q[:,0]),np.interp(s+4,L,q[:,1])-np.interp(s-4,L,q[:,1])],-1)); h=np.stack([h[:,1],-h[:,0]],-1); h*=np.sign(h[:,1:]); k=np.array([-1,1,1,-1.])[None]*c['half']; at=np.stack([x[:,None]+h[:,:1]*k,y[:,None]+h[:,1:]*k],-1); T=grid(n,4); back=(normals(P.reshape(-1,3),T).reshape(n,4,3)[:,:2]*t[:,None]).sum()<0
        model.patch('Collar',P.transpose(1,0,2),box,lambda p,nn,a: B(cfg.skull_axis-a[:,0],np.minimum(a[:,1],B.h-2)),None,not back,v=np.array([0.,1.,1.,0.]),attr=at.transpose(1,0,2))
    print('zip on the collar:',round(l[-1]),'mm')
