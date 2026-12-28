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
        q=np.array(cfg.collar3d[e],float); more=cfg.collar3d.get('portrait'); q=np.column_stack([q,np.array(more[e],float)]) if more else q; w=np.column_stack([q[:,0]*k/o.s['front'],reg.inv('front','body',q[:,1]*k),o.h('left',q[:,2]*k)]); w[:,0]*=np.interp(q[:,0],(38,62),cfg.collar3d.get('slim',(1.,1.)));      # (behind, in front)
        a=np.column_stack([w,q]); l=a*([-1,1,1,-1,1,1,1]+[1,1,-1,1]*bool(more)); out[e]=curve3(np.r_[l,a[-2::-1]],m)
    # the neck of the skeleton does not stand exactly where the one of the picture does: behind it the collar keeps its distance
    L=cfg.landmarks; a,b=reg.world(np.array([L['nape'],L['neckBack']],float)); T=out['top'][m//2]; back=np.interp(T[1],[b[1],a[1]],[b[2],a[2]])-getattr(cfg,'collar_gap',13.); dz=back-T[2]; dz+=cfg.collar3d.get('move',0.); f=min(out['top'][0,2],out['low'][0,2])
    for e in out: v=out[e]; v[:,2]+=dz*smooth(-v[:,2],-f,-T[2]-15)
    print('collar moved at the back by',round(dz),'mm'); return out

def zones(cfg,reg,grow=9):
    """where the collar is in the body pictures (0..1), a little larger"""
    if hasattr(cfg,'collar_zone'): return cfg.collar_zone
    from PIL import ImageDraw
    low,top=(np.array(cfg.collar3d[e],float) for e in('low','top')); Z={}; ax=reg.c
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
            if v=='front': q.data,q.moved=onward(P.data,q.data,np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(7*k)*2+1)))>0,x0,k)
        if v=='back' and hole.any() and cfg.collar3d.get('behind'): q.data,q.moved=behind(P.data,hole,cfg.collar_x0['back'],P.w/1254)
        out[v]=q
    return out

def behind(A,hole,x0,k):
    """back picture: the cloth just below the collar, mirrored, in the place of the collar and of what stands beside it"""
    from skin import soft
    H,W=hole.shape; hole=np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*k)*2+1)))>0; r0=np.where(hole.any(0),H-1-hole[::-1].argmax(0),0); c=np.nonzero(r0)[0]; r=np.interp(np.arange(W),c,r0[c]); r=np.convolve(np.pad(r,9,mode='edge'),np.ones(19)/19,'valid'); yy,xx=np.mgrid[0:H,0:W]; n=13*k; m=34*k; t=r[None]-yy; src=np.rint(np.interp(x0,np.arange(W),r)+3*k+n-np.abs(np.mod(t,2*n)-n)).astype(int).clip(0,H-1); xs=np.rint(x0+np.abs(np.mod(xx-x0+m,4*m)-2*m)-m).astype(int).clip(0,W-1); zone=(yy<r[None]+1)&(yy>r[None]-90*k)&(xx>=c.min())&(xx<=c.max()); w=soft(zone.astype(np.float32),k); return A*(1-w[...,None])+A[src,xs]*w[...,None],[(xs-xx).astype(np.float32),(src-yy).astype(np.float32),smooth(w,.4,.95)]

def onward(A,B,hole,x0,k):
    """under the collar in front: the picture below, mirrored and sheared so that zip and edges run on in their own direction"""
    from skin import soft,read
    out=B.copy(); H,W=hole.shape; R=[]; L=range(-int(10*k),int(10*k)+1)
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
        yy,xx=np.nonzero(np.asarray(Image.fromarray(zone.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*k)*2+1)))>0); n=int(46*k); t=r0-yy; t=n-np.abs(t%(2*n)-n); src=r0+t+1; xs=xx+sg*m*(src-yy); new=read(A,xs,src.astype(float)); w=soft(np.asarray(Image.fromarray(zone.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(2*k)*2+1))).astype(np.float32)/255,1.2*k)[yy,xx]; fade=1-smooth(np.abs(xx-x0)/k,104,130); out[yy,xx]=out[yy,xx]*(1-fade*w)[:,None]+new*(fade*w)[:,None]; mv[0][yy,xx]=xs-xx; mv[1][yy,xx]=src-yy; mv[2][yy,xx]=smooth(fade*w,.4,.95)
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
    c=cfg.collar3d; E=edges(cfg,reg,o); low,top=E['low'],E['top']; fold=c.get('fold',True); s,n=surface(low[:,:3],b,cfg); low=low.copy(); foot=c.get('foot',(4.,0) if fold else (-3.,9)); low[:,:3]=s+n*foot[0]-[0,foot[1],0]
    if c.get('even'): M_=low[::-1,:3]*[-1,1,1]; k_=low[:,1]>M_[:,1]+1.; low[k_,:3]=M_[k_]; print('collar foot:',int(k_.sum()),'points stood higher than on the other side')      # single points caught the wrong fold: a hole under the collar
    rows=c.get('rows',9); f=np.linspace(0,1,rows)[:,None]; A=mix(low,top,f); th=c.get('thick',3.5)
    mid=np.array([0,0,(top[0,2]+top[len(top)//2,2])/2]); out=unit((A[...,:3]-mid)*[1,0,1]); A[...,:3]+=out*c.get('bulge',5. if fold else 2.)*np.sin(np.pi*f)[...,None]     # a little round
    s,n=surface(A[:,:,:3].reshape(-1,3),b,cfg); d=((A[...,:3].reshape(-1,3)-s)*n).sum(1); g=3. if fold else 0.; inside=(d<g)&(np.linalg.norm(A[...,:3].reshape(-1,3)-s,axis=1)<45); inside&=np.repeat(f[:,0]<.55,A.shape[1]); q=A[...,:3].reshape(-1,3).copy(); q[inside]=(s+n*g)[inside]; A[1:-1,:,:3]=q.reshape(A[...,:3].shape)[1:-1]
    # over the edge and down on the inside
    T=A[-1]; e=T.copy(); e[:,1]+=th*.5; e[:,:3]-=out[-1]*th*.5; i0=T.copy(); i0[:,:3]-=out[-1]*th; r=np.linalg.norm((low[:,:3]-mid)[:,[0,2]],axis=1); F=low.copy(); R=np.linalg.norm((T[:,:3]-mid)[:,[0,2]],axis=1); k=np.minimum(R-th-2,r-th)/np.maximum(r,1); F[:,[0,2]]=(low[:,:3]-mid)[:,[0,2]]*k[:,None]+mid[[0,2]]; F[:,1]=np.minimum(low[:,1],T[:,1]-25)-(12 if fold else 2); m_=len(T); e_=np.minimum(np.arange(m_),np.arange(m_)[::-1]); e_=np.exp(-(e_/5.)**2); s_,n_=surface(low[:,:3],b,cfg); F[:,:3]=mix(F[:,:3],low[:,:3]-out[0]*1.5+[0,1.5,0],e_); 
    if c.get('portrait'): A[...,7:]=mix(low[:,7:],top[:,7:],f*.955); i0[:,7:]=A[-1][:,7:]      # the piping lies on the edge itself
    I=mix(i0,F,np.linspace(0,1,6)[:,None]); G=np.concatenate([A,e[None],I]); cfg.collar_=(G,rows); return cfg.collar_

def leather(reg,p):
    """the inside of the collar as head_front shows it: (colour, 1 = the picture shows leather there)"""
    if not hasattr(reg,'leather_'):
        from skin import classes,matte,shrink,fblur; from project import inpaint
        c=reg.c; m=shrink(((classes(c.name,'front')==4)&(matte(c.name,'front')<.2)&reg.head['front'].mask).astype(np.float32),9); reg.leather_=(inpaint(reg.head['front'].original.astype(np.float32),(m>.5).astype(np.float32)),fblur(m,3))
    from skin import read
    d=reg.portrait(p); u,v=d[:,0]+reg.c.skull_axis,d[:,1]; return read(reg.leather_[0],u,v),np.clip(read(reg.leather_[1],u,v)*1.6-.4,0,1)*(v<1246)

def build(model,reg,o,b,box=(2280,1800,4070,2180)):
    from project import inpaint
    cfg=reg.c; c=cfg.collar3d; G,rows=shape(cfg,reg,o,b); P=G[...,:3]; h,m,_=P.shape; B=own(cfg,reg); k_=B['front'].w/1254; ang=np.degrees(np.arctan2(np.abs(P[:,:,0]),P[:,:,2]-(P[rows-1,0,2]+P[rows-1,m//2,2])/2)); row=np.broadcast_to(np.arange(h)[:,None],(h,m)); attr=np.concatenate([G[...,3:],ang[...,None],row[...,None]],-1)
    T=grid(h,m); n=normals(P.reshape(-1,3),T).reshape(h,m,3); mid=np.array([0,0,(P[rows-1,0,2]+P[rows-1,m//2,2])/2]); flip=((n*(P-mid)*[1,0,1])[:rows].sum())<0; back=c.get('back',True); lim=c.get('from',0.); a0,a1=c.get('turn',(38,62)); b0,b1=c.get('rear',(112,138))
    def close(p,nn,a):
        """the collar as the portraits show it (head_left, head_back): four times as sharp"""
        lx,ly,bx,by,an,rw=a[:,4:].T; m=c['portrait']; g=np.array(m.get('gain',(1.,1.)))*np.where(rw>rows-.5,m.get('inside',.62)-.12*np.clip((rw-rows)/6,0,1),1.)[:,None]; H=reg.head; q=mix(H['left'](lx,ly)*g[:,:1],H['back'](cfg.back_axis-bx,by)*g[:,1:],smooth(an,b0,b1)*back)
        if c.get('lining'): f_,w_=leather(reg,p); q=mix(q,f_*c['lining'],np.maximum(w_,.75)*smooth(rw,rows+.1,rows+.9)*(1-smooth(an,118,140)))      # its inside straight from the front picture
        return q
    def shade(p,nn,a):
        x,yf,z,ys,an,rw=a.T; inner=rw>rows-.5; dark=np.where(inner,.62-.12*np.clip((rw-rows)/6,0,1),1.); u=k_*x; y=yf*k_; f=B['front'](o.x0['front']-np.abs(u),y); s=B['left'](np.maximum(z,lim)*k_,ys*k_); r=B['back'](o.x0['back']-u,y); w1=smooth(an,a0,a1); w2=smooth(an,b0,b1)*back; return mix(mix(f,s,w1),r,w2)*dark[:,None]
    v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=-1).mean(1))]; model.patch('Collar',P,box,close if c.get('portrait') else shade,None,flip,v=v/v[-1],attr=attr)
