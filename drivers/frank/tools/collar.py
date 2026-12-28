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
        q=np.array(cfg.collar3d[e],float); h_=cfg.collar3d.get('head'); w=np.column_stack([q[:,0]*k/o.s['front'],reg.inv('front','body',q[:,1]*k),o.h('left',q[:,2]*k)]); w=np.array(cfg.collar3d['mm'][e],float) if cfg.collar3d.get('mm') else w; a=np.column_stack([w,q]+([np.array(h_[e],float)] if h_ else [])); l=a*([-1,1,1,-1,1,1,1]+([1,1,1,1,-1,1] if h_ else [])); out[e]=curve3(np.r_[l,a[-2::-1]],m)
    # the neck of the skeleton does not stand exactly where the one of the picture does: behind it the collar keeps its distance
    if cfg.collar3d.get('mm'): return out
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
        if (v=='front' or v in cfg.collar3d.get('clean',())) and hole.any():
            k=P.w/1254; yy,xx=np.mgrid[0:P.h,0:P.w]; x0=cfg.collar_x0[v]; e=np.array(cfg.collar3d['low'],float); bottom=np.where(hole.any(0),P.h-1-hole[::-1].argmax(0),0); side=(np.abs(xx-x0)>max(e[0,0]-9,26)*k)&(np.abs(xx-x0)<150*k)&(yy<bottom[None]); hole=hole|side if v=='front' else hole
            # cloth only: the skin beside the opening is left out, inside of the collar it is dark
            y,x=np.nonzero(hole); a,b,c,d=max(y.min()-60,0),y.max()+90,max(x.min()-60,0),x.max()+60; w=q.data[a:b,c:d]; h=hole[a:b,c:d]; u=w/np.maximum(w.sum(-1,keepdims=True),30); t=cfg.skin_/cfg.skin_.sum(); bare=(np.abs(u-t).sum(-1)<.12)&(w.max(-1)>90); yy=np.arange(a,b)[:,None]; low=yy>np.array(cfg.collar3d['low'],float)[:,1 if v!='left' else 3].min()*P.w/1254-4; far=np.asarray(Image.fromarray(h.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(6*P.w/1254)*2+1)))>0; ok=(~far)&P.mask[a:b,c:d]&~bare&low; ring=ok&(np.asarray(Image.fromarray(h.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(24*P.w/1254)*2+1)))>0); cw_=np.median(w[ring],0) if ring.sum()>200 else None; ok=ring&(np.abs(w-cw_).sum(-1)<105) if cw_ is not None else ok; f=inpaint(w,ok.astype(np.float32)); q.data=P.data.copy(); 
            # its weave: mirrored from the cloth below
            from skin import fblur,soft
            g=np.where(ok[...,None],w,f); fine=g-fblur(g,6*P.w/1254); last=np.where(far.any(0),h.shape[0]-1-far[::-1].argmax(0),0); r=np.arange(h.shape[0])[:,None]; g_=int(13*P.w/1254); src=(last+3+np.abs((last-r)%(2*g_)-g_)).clip(0,h.shape[0]-1); cc=np.broadcast_to(np.arange(h.shape[1])[None],h.shape); good=ok[src,cc]; q.data[a:b,c:d]=np.where(far[...,None],f*.88+fine[src,cc]*good[...,None],w)
            if v=='back': m_=soft(np.asarray(Image.fromarray(far.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*k)*2+1))).astype(np.float32)/255,4*k); q.data[a:b,c:d]=mix(w,f+fine[src,cc]*good[...,None],m_)      # without a visible border
            if v=='front': q.data,q.moved=onward(shirt(cfg,P,x0,k),q.data if not cfg.collar3d.get('shirt') else np.where(hole[...,None],q.data,shirt(cfg,P,x0,k)),np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(7*k)*2+1)))>0,x0,k,cfg.collar3d.get('opening'),cfg.collar3d.get('mirror',46))
        out[v]=q
    return out

def shirt(cfg,P,x0,k):
    """beside the neck of the model no skin of the picture: the shirt goes on. collar3d shirt=(first row, last row, half width)"""
    from project import inpaint
    if not cfg.collar3d.get('shirt'): return P.data
    a,b,h=(int(v*k) for v in cfg.collar3d['shirt']); c=slice(int(x0)-h,int(x0)+h); w=P.data[a:b,c]; u=w/np.maximum(w.sum(-1,keepdims=True),30); t=cfg.skin_/cfg.skin_.sum(); m=(np.abs(u-t).sum(-1)<.2)&(w.max(-1)>70); m=np.asarray(Image.fromarray(m.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(3*k)*2+1)))>0; red=~m&(w[...,0]>1.6*w[...,1]) if cfg.collar3d.get('red',True) else ~m
    out=P.data.copy(); out[a:b,c]=np.where(m[...,None],inpaint(w,red.astype(np.float32)),w); return out

def onward(A,B,hole,x0,k,line=None,mirror=46):
    """under the collar in front: the picture below, mirrored and sheared so that zip and edges run on in their own direction"""
    from skin import soft,read
    out=B.copy(); H,W=hole.shape; R=[]; L=range(-int(10*k),int(10*k)+1)
    for sg in(-1,1):
        zone=np.zeros_like(hole); a,b=sorted((int(x0),int(x0+sg*150*k))); zone[:,a:b]=hole[:,a:b]; a,b=sorted((int(x0+sg*2*k),int(x0+sg*62*k))); rows=np.nonzero(zone[:,a:b].any(1))[0]
        if not len(rows): continue
        r0=int(rows.max())+int(2*k)
        if line: zone[rows.min():r0+1,a:b]=True       # one straight border below which the picture speaks
        c=np.arange(int(x0+sg*22*k),int(x0+sg*84*k),sg); g=lambda r: (lambda s: s-np.convolve(np.pad(s,15,mode='edge'),np.ones(31)/31,'valid'))(A[r-2:r+3][:,c].mean((0,2))); E=np.zeros(61); m=np.linspace(-.35,.35,61)
        for d in(10,18,26,34):       # direction of the edges below: the shift between two rows, the same on both sides
            p,q_=g(r0+int(4*k)),g(r0+int((4+d)*k)); s=np.array([np.mean((np.roll(q_,-i)-p)[int(11*k):-int(11*k)]**2) for i in L]); E+=np.interp(m*d*k,list(L),s)/(np.mean(p**2)+1)
        R.append((sg,zone,r0,E))
    if not R: return out,None
    m=float(np.linspace(-.35,.35,61)[sum(r[3] for r in R).argmin()])
    mv=[np.zeros((H,W),np.float32) for _ in range(3)]
    for sg,zone,r0,_ in R:
        yy,xx=np.nonzero(np.asarray(Image.fromarray(zone.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(4*k)*2+1)))>0); n=int(mirror*k); t=r0-yy; t=n-np.abs(t%(2*n)-n); src=r0+t+1; xs=xx+sg*m*(src-yy)
        if line: L_=np.array(line,float).T; at=lambda r: np.interp(r/k,*L_)*k; g_=smooth(np.abs(xx-x0),4*k,20*k); xs=xx+sg*(at(src)-at(yy))*g_
        new=read(A,xs,src.astype(float)); w=soft(np.asarray(Image.fromarray(zone.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(2*k)*2+1))).astype(np.float32)/255,1.2*k)[yy,xx]; fade=1-smooth(np.abs(xx-x0)/k,104,130); out[yy,xx]=out[yy,xx]*(1-fade*w)[:,None]+new*(fade*w)[:,None]; mv[0][yy,xx]=xs-xx; mv[1][yy,xx]=src-yy; mv[2][yy,xx]=smooth(fade*w,.4,.95)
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

def own_head(cfg,reg):
    """the portraits with nothing but the collar. collar3d head=dict(low=[...],top=[...]): the same five places as low and top: (half width, y) in head_front, (x, y) in head_left, (half width, y) in head_back"""
    from project import inpaint
    from PIL import ImageDraw
    low,top=(np.array(cfg.collar3d['head'][e],float) for e in('low','top')); out={}; o=cfg.collar3d['head'].get('least',165)
    for v,i,j in(('front',slice(0,4),(0,1)),('left',slice(0,5),(2,3)),('back',slice(2,5),(4,5))):
        P=reg.head[v]; im=Image.new('L',(P.w,P.h)); d=ImageDraw.Draw(im); q=np.r_[top[i][:,j],low[i][::-1][:,j]]; ax={'front':cfg.skull_axis,'back':cfg.back_axis}.get(v)
        for g in((1,) if v=='left' else (-1,) if v=='front' else (-1,1)): d.polygon([(x if v=='left' else ax+g*x,y) for x,y in q],fill=255)
        w=P.data; ok=(w.min(-1)>o)&(w.max(-1)-w.min(-1)<34)&(np.asarray(im.filter(ImageFilter.MaxFilter(9)))>0); ok=np.asarray(Image.fromarray(ok.astype('uint8')*255).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(17 if v=='back' and cfg.collar3d.get('curve') else 9)))>0; r=P.__class__.__new__(P.__class__); r.__dict__.update(P.__dict__); r.data=inpaint(w,ok.astype(np.float32)); r.fine=None; out[v]=r
    return out

def surface(P,b,cfg):
    """nearest point of the body and its direction outwards"""
    from shell import closest
    q,t=(b['sq'],b['st']) if 'sq' in b else (b['q'],b['tris'][b['part']==0]); C=q[t].mean(1); k=(C[:,1]>cfg.collar[0]-190)&(np.abs(C[:,0])<240); t=t[k]; C=C[k]; n=normals(q,b['st'] if 'sq' in b else b['tris']); out=np.empty_like(P); N=np.empty_like(P)
    for i in range(0,len(P),500):
        p=P[i:i+500]; g=np.argpartition(((p[:,None]-C[None])**2).sum(-1),24,axis=1)[:,:24]; c,w=closest(p[:,None],q[t[g]]); r=np.linalg.norm(c-p[:,None],axis=-1); j=r.argmin(1); z=np.arange(len(p)); out[i:i+500]=c[z,j]; N[i:i+500]=unit((n[t[g[z,j]]]*w[z,j][...,None]).sum(1))
    return out,N

def even_(d,k):
    """how far the points were pushed out of the body, evened along the collar (first axis): no notches in its outline"""
    d=np.array(d,float)
    for _ in range(k): d[1:-1]=(d[:-2]+2*d[1:-1]+d[2:])/4
    return d

def shape(cfg,reg,o,b):
    if hasattr(cfg,'collar_'): return cfg.collar_
    c=cfg.collar3d; E=edges(cfg,reg,o); low,top=E['low'],E['top']; fold=c.get('fold',True); s,n=surface(low[:,:3],b,cfg); low=low.copy(); low[:,:3]=low[:,:3]+even_(s+n*(4. if fold else -3.)-[0,0 if fold else 9,0]-low[:,:3],c.get('even',0)); rows=c.get('rows',9); f=np.linspace(0,1,rows)[:,None]; A=mix(low,top,f); th=c.get('thick',3.5)
    mid=np.array([0,0,(top[0,2]+top[len(top)//2,2])/2]); out=unit((A[...,:3]-mid)*[1,0,1]); MM=bool(c.get('mm')); A[...,:3]+=(unit(out+np.array([0,.8,0])) if MM else out)*c.get('bulge',5. if fold else 2.)*np.sin(np.pi*f)[...,None]     # a little round
    s,n=surface(A[:,:,:3].reshape(-1,3),b,cfg); d=((A[...,:3].reshape(-1,3)-s)*n).sum(1); g=3. if fold else 0.; inside=(d<g)&(np.linalg.norm(A[...,:3].reshape(-1,3)-s,axis=1)<45); j_=np.minimum(np.arange(A.shape[1]),np.arange(A.shape[1])[::-1]); inside&=(f<.55+(np.exp(-(j_/5.)**2)[None] if MM else 0)).ravel(); q=A[...,:3].reshape(-1,3).copy(); q[inside]=(s+n*g)[inside]; q=q.reshape(A[...,:3].shape); q=A[...,:3]+even_((q-A[...,:3]).swapaxes(0,1),c.get('even',0)).swapaxes(0,1); A[1:None if MM else -1,:,:3]=q[1:None if MM else -1]
    if c.get('curve'): j_=np.minimum(np.arange(A.shape[1]),np.arange(A.shape[1])[::-1]); d_=np.where((np.arange(A.shape[1])<A.shape[1]//2)[None,:,None],A[:,3:4,:3]-A[:,:1,:3],A[:,-4:-3,:3]-A[:,-1:,:3]); A[...,:3]+=unit(d_)*(c['curve'][0]*6.75*f*f*(1-f)*np.exp(-(j_/4.)**2)[None])[...,None]
    # over the edge and down on the inside
    T=A[-1]; e=T.copy(); e[:,1]+=th*.5; e[:,:3]-=out[-1]*th*.5; i0=T.copy(); i0[:,:3]-=out[-1]*th; r=np.linalg.norm((low[:,:3]-mid)[:,[0,2]],axis=1); F=low.copy(); R=np.linalg.norm((T[:,:3]-mid)[:,[0,2]],axis=1); k=np.minimum(R-th-2,r-th)/np.maximum(r,1); F[:,[0,2]]=(low[:,:3]-mid)[:,[0,2]]*k[:,None]+mid[[0,2]]; F[:,1]=np.minimum(low[:,1],T[:,1]-25)-(12 if fold else 2); m_=len(T); e_=np.minimum(np.arange(m_),np.arange(m_)[::-1]); e_=np.exp(-(e_/5.)**2); s_,n_=surface(low[:,:3],b,cfg); F[:,:3]=mix(F[:,:3],low[:,:3]-out[0]*1.5+[0,1.5,0],e_); 
    if c.get('curve'): e[:,3:]=A[-2][:,3:]; i0[:,3:]=A[-3][:,3:]
    I=mix(i0,F,np.linspace(0,1,6)[:,None]); G=np.concatenate([A,e[None],I]); 
    if c.get('curve'): u_=np.linspace(1,0,6)[:,None]; G[rows+1:rows+7,:,:3]+=unit(d_[:1])*(c['curve'][0]*6.75*u_*u_*(1-u_)*np.exp(-(j_/4.)**2)[None])[...,None]
    
    if c.get('bow'): j_=np.minimum(np.arange(m_),np.arange(m_)[::-1]); G=G.copy(); b_=(c['curve'][1]*6.75*f*f*(1-f) if c.get('curve') else c['bow']*4*f*(1-f))*np.exp(-(j_/4.)**2)[None]; G[:rows,:,8]-=b_; G[:rows,:,10]-=b_      # the front edge of the collar is not straight in the portrait
    cfg.collar_=(G,rows); return cfg.collar_

def tip(G,rows,b,cfg,round_=9.,thick=2.5):
    """collar3d tip=(round_, thick): the points in front get a round corner (starting round_ mm before it) and the outer edge a real edge, thick mm deep, instead of ending like paper"""
    G=G.copy(); m=G.shape[1]; j=np.minimum(np.arange(m),np.arange(m)[::-1]); L=np.maximum(np.linalg.norm(G[-1,:,:3]-G[rows+1,:,:3],axis=1),1.); G[rows+1:,:,:3]=G[rows+1:rows+2,:,:3]+(G[rows+1:,:,:3]-G[rows+1:rows+2,:,:3])*(1-.9*round_/L*np.exp(-(j/1.3)**2))[None,:,None]      # the inner layer stays behind the round corner
    a=np.array([0,.2,.45,.7]); at=lambda A,x: A[np.floor(x).astype(int)]*(1-x%1)[:,None,None]+A[np.minimum(np.floor(x).astype(int)+1,len(A)-1)]*(x%1)[:,None,None]; G=at(G,np.r_[a,np.arange(1,len(G))]); rows+=3; G=at(G.swapaxes(0,1),np.r_[a,np.arange(1,m-1),(m-1-a)[::-1]]).swapaxes(0,1)
    for H in(G,G[:,::-1]):
        da,db=H[0,1]-H[0,0],H[1,0]-H[0,0]; da,db=da/np.linalg.norm(da[:3]),db/np.linalg.norm(db[:3]); s,t=(np.clip(1-np.r_[0,np.cumsum(np.linalg.norm(np.diff(l,axis=0),axis=1))]/round_,0,1) for l in(H[0,:9,:3],H[:9,0,:3])); H[:9,:9]+=(round_/4*(t[:,None]*s[None])**2)[...,None]*(da+db)
    m=G.shape[1]; j=np.minimum(np.arange(m),np.arange(m)[::-1]); left=(np.arange(m)<m//2)[:,None]; side=unit(np.where(left,G[0,6,:3],G[0,-7,:3])-G[0,:,:3]+1e-6); into=unit(unit(G[2,:,:3]-G[0,:,:3])+side*np.exp(-j/2.)[:,None]); s,n=surface(G[0,:,:3],b,cfg); e=G[0].copy(); e[:,:3]+=into*thick*.7-n*thick; return np.concatenate([e[None],G]),rows+1      # the edge turns inwards under the collar

def hang(model,near=14.,far=50.):
    """what lies under the collar moves with the collar. The jacket hung on the arms by up to 3 %, the collar did not: with the hands on the wheel shirt and zip came through the collar on both sides of the neck. A rule of the place alone, so parts that meet stay together"""
    C=[q for n,q in model.parts if n=='Collar']
    if not C: return
    c=np.concatenate([q['pos'] for q in C])*1000; w=np.concatenate([q['W'] for q in C]).astype(float); most=0.
    for n,q in model.parts:
        if n not in('Yoke','Chest','Body','Arms'): continue
        p=q['pos']*1000; W=q['W'].astype(float).copy(); v=np.nonzero((p>c.min(0)-far).all(1)&(p<c.max(0)+far).all(1))[0]
        for i in range(0,len(v),300):
            j=v[i:i+300]; d=((p[j][:,None]-c[None])**2).sum(-1); g=np.argpartition(d,6,axis=1)[:,:6]; r=np.sqrt(np.take_along_axis(d,g,1)); a=1/(r+2); a/=a.sum(1)[:,None]; to=(w[g]*a[...,None]).sum(1); W[j]+=(to-W[j])*(1-smooth(r.min(1),near,far))[:,None]
        W/=W.sum(1)[:,None]; most=max(most,np.abs(W-q['W']).max()); q['W']=W.astype(q['W'].dtype)
    print(f'collar: clothes under it hang on it, weights changed by up to {most:.2f}')

def build(model,reg,o,b,box=(2280,1800,4070,2180)):
    from project import inpaint
    cfg=reg.c; c=cfg.collar3d; G,rows=shape(cfg,reg,o,b); G,rows=tip(G,rows,b,cfg,*c['tip']) if c.get('tip') else (G,rows); P=G[...,:3]; h,m,_=P.shape; B=own(cfg,reg); k_=B['front'].w/1254; ang=np.degrees(np.arctan2(np.abs(P[:,:,0]),P[:,:,2]-(P[rows-1,0,2]+P[rows-1,m//2,2])/2)); row=np.broadcast_to(np.arange(h)[:,None],(h,m)); col=np.broadcast_to(np.minimum(np.arange(m),np.arange(m)[::-1])[None],(h,m)); attr=np.concatenate([G[...,3:],col[...,None],ang[...,None],row[...,None]],-1)
    T=grid(h,m); n=normals(P.reshape(-1,3),T).reshape(h,m,3); mid=np.array([0,0,(P[rows-1,0,2]+P[rows-1,m//2,2])/2]); flip=((n*(P-mid)*[1,0,1])[:rows].sum())<0; back=c.get('back',True); lim=c.get('from',0.); a0,a1=c.get('turn',(38,62)); b0,b1=c.get('rear',(112,138))
    H=own_head(cfg,reg) if c.get('head') else None
    def shade(p,nn,a):
        x,yf,z,ys=a.T[:4]; an,rw=a.T[-2:]; inner=rw>rows-.5; in_=c.get('inside',(.62,.12)); dark=np.where(inner,in_[0]-in_[1]*np.clip((rw-rows)/6,0,1),1-.2*np.clip(np.maximum(2.2-rw,1.1-a[:,-3]),0,1) if c.get('tip') else 1.); u=k_*x; y=yf*k_; f=B['front'](o.x0['front']-np.abs(u),y); s=B['left'](np.maximum(z,lim)*k_,ys*k_); r=B['back'](o.x0['back']-u,y); w1=smooth(an,a0,a1)
        if H: hx,hy,lz,ly,bx,by=a.T[4:10]; f=H['front'](cfg.skull_axis-hx,hy); s=H['left'](lz,ly); r=H['back'](cfg.back_axis-bx,by)
        w2=smooth(an,b0,b1)*back; return mix(mix(f,s,w1),r,w2)*dark[:,None]
    v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=-1).mean(1))]; model.patch('Collar',P,box,shade,None,flip,v=v/v[-1],attr=attr)
    if c.get('under'):      # under=(from,to,back): underside of the front flap between these half widths (mm), in front of this depth (mm). The game does not draw what faces away: from behind one looked under the collar into the open
        a_,b_,z_=c['under']; q=model.parts[-1][1]; p=q['pos']*1000; m_=p[q['tris']].mean(1); y_=q['normal'][q['tris']].mean(1)[:,1]; k=(np.abs(m_[:,0])>a_)&(np.abs(m_[:,0])<b_)&(m_[:,2]>z_)&(y_>-.2); j,i=np.unique(q['tris'][k],return_inverse=True); model.add('Collar',p[j],i.reshape(-1,3)[:,::-1],q['uv'][j]*4096,q['W'][j],-q['normal'][j]); print('collar: underside',int(k.sum()),'triangles')
