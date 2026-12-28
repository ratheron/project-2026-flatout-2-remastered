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
    if 'mm' in cfg.collar3d:      # the edges in the world, measured in the portraits; the places in the pictures follow from them (seen)
        for e in('low','top'): a=np.array(cfg.collar3d['mm'][e],float); a=np.column_stack([a,np.zeros((len(a),4)),np.zeros((len(a),6 if cfg.collar3d.get('head') else 0))]); out[e]=curve3(np.r_[a*np.r_[-1.,np.ones(a.shape[1]-1)],a[-2::-1]],m)
        return out
    for e in('low','top'):
        q=np.array(cfg.collar3d[e],float); w=np.column_stack([q[:,0]*k/o.s['front'],reg.inv('front','body',q[:,1]*k),o.h('left',q[:,2]*k)]); a=np.column_stack([w,q]); H_=np.array(c_h[e],float) if (c_h:=cfg.collar3d.get('head')) else np.zeros((len(q),0)); a=np.column_stack([a,H_]); l=a*([-1,1,1,-1,1,1,1]+[-1,1,1,1,-1,1][:H_.shape[1]]); out[e]=curve3(np.r_[l,a[-2::-1]],m)
    # the neck of the skeleton does not stand exactly where the one of the picture does: behind it the collar keeps its distance
    L=cfg.landmarks; a,b=reg.world(np.array([L['nape'],L['neckBack']],float)); T=out['top'][m//2]; back=np.interp(T[1],[b[1],a[1]],[b[2],a[2]])-getattr(cfg,'collar_gap',13.); dz=back-T[2]; dz+=cfg.collar3d.get('move',0.); f=min(out['top'][0,2],out['low'][0,2])
    for e in out: v=out[e]; v[:,2]+=dz*smooth(-v[:,2],-f,-T[2]-15)
    print('collar moved at the back by',round(dz),'mm'); return out

def seen(cfg,reg,P):
    """places of the points P (mm) in the portraits: half width and row in front, column and row beside, distance from the axis and row behind"""
    d=reg.portrait(P.reshape(-1,3)); row=d[:,1]; low=lambda v: np.where(v>1238,1238+13*np.tanh((v-1238)/40.),v); return np.column_stack([np.abs(d[:,0]),low(row),d[:,2],low(curve(row,cfg.side_y)),-d[:,0],low(curve(row,cfg.rear_y))]).reshape(P.shape[:2]+(6,))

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
        lined=cfg.collar3d.get({'front':'open','back':'open_back'}.get(v))
        if lined: hole=shut(cfg,P,v,lined)
        if (v=='front' or lined) and hole.any():
            k=P.w/1254; yy,xx=np.mgrid[0:P.h,0:P.w]; x0=cfg.collar_x0[v]; e=np.array(cfg.collar3d['low'],float); bottom=np.where(hole.any(0),P.h-1-hole[::-1].argmax(0),0); side=(np.abs(xx-x0)>max(e[0,0]-9,26)*k)&(np.abs(xx-x0)<150*k)&(yy<bottom[None]); hole=hole|side if v=='front' else hole
            # cloth only: the skin beside the opening is left out, inside of the collar it is dark
            y,x=np.nonzero(hole); a,b,c,d=max(y.min()-60,0),y.max()+90,max(x.min()-60,0),x.max()+60; w=q.data[a:b,c:d]; h=hole[a:b,c:d]; u=w/np.maximum(w.sum(-1,keepdims=True),30); t=cfg.skin_/cfg.skin_.sum(); bare=(np.abs(u-t).sum(-1)<.12)&(w.max(-1)>90); yy=np.arange(a,b)[:,None]; low=yy>np.array(cfg.collar3d['low'],float)[:,1 if v!='left' else 3].min()*P.w/1254-4; far=np.asarray(Image.fromarray(h.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(6*P.w/1254)*2+1)))>0; ok=(~far)&P.mask[a:b,c:d]&~bare&low; ring=ok&(np.asarray(Image.fromarray(h.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(24*P.w/1254)*2+1)))>0); cw_=np.median(w[ring],0) if ring.sum()>200 else None; ok=ring&(np.abs(w-cw_).sum(-1)<105) if cw_ is not None else ok; f=inpaint(w,ok.astype(np.float32)); q.data=P.data.copy(); 
            # its weave: mirrored from the cloth below
            from skin import fblur
            g=np.where(ok[...,None],w,f); fine=g-fblur(g,6*P.w/1254); last=np.where(far.any(0),h.shape[0]-1-far[::-1].argmax(0),0); r=np.arange(h.shape[0])[:,None]; g_=int(13*P.w/1254); src=(last+3+np.abs((last-r)%(2*g_)-g_)).clip(0,h.shape[0]-1); cc=np.broadcast_to(np.arange(h.shape[1])[None],h.shape); good=ok[src,cc]; q.data[a:b,c:d]=np.where(far[...,None],f*.88+fine[src,cc]*good[...,None]*(0 if lined else 1),w)
            if v=='front' and not cfg.collar3d.get('open'): q.data,q.moved=onward(P.data,q.data,np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(7*k)*2+1)))>0,x0,k)
            if lined: far=np.asarray(Image.fromarray(hole.astype('uint8')*255).filter(ImageFilter.MaxFilter(int(6*k)*2+1)))>0; yy,xx=np.mgrid[0:P.h,0:P.w].astype(np.float32); tri=lambda v,at,n: at*k+np.abs(np.mod(v,2*n*k)-n*k); X,Y,n_=cfg.collar3d.get('weave',{}).get(v,(602,312,48) if v=='front' else (600,248,26)); q.moved=((tri(xx,X,n_)-xx)*far,(tri(yy,Y,n_)-yy)*far,far.astype(np.float32))      # weave = plain cloth in the front picture for the inside of the collar
        out[v]=q
    return out

def shut(cfg,P,v,line):
    """open, open_back = [(half width, y)...] from the middle outwards: in front the jacket ends at the lower edge of the collar, where its zip turns outwards; what is above it lies inside of the collar"""
    from PIL import ImageDraw
    k=P.w/1254; im=Image.new('L',(P.w,P.h)); d=ImageDraw.Draw(im); q=np.array(line,float)
    for g in(-1,1): d.polygon([(cfg.collar_x0[v]+g*x*k,y*k) for x,y in np.r_[[[q[0,0],150]],q,[[q[-1,0],150]]]],fill=255)
    return np.asarray(im)>0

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

def portraits(cfg,reg,B,o):
    """the collar in the portraits (four times finer than in the body pictures), cloth only, in the tone of the body pictures"""
    from project import inpaint; from skin import classes,shrink
    out={}
    for v in('front','left','back'):
        P=reg.head[v]; ok=shrink(((classes(cfg.name,v)==4)&P.mask).astype(np.float32),5)>.5; y0=int(np.nonzero(ok.any(1))[0][0])-20; q=P.__class__.__new__(P.__class__); q.__dict__.update(P.__dict__); q.fine=None; q.data=P.data.copy(); q.data[y0:]=inpaint(P.data[y0:],ok[y0:].astype(np.float32)); d=B[v]; e=np.array(cfg.collar3d['top'],float); k=d.w/1254; at=(e[2,2:] if v=='left' else np.array([cfg.collar_x0[v]/k-(e[2,0] if v=='front' else 0),e[2 if v=='front' else 4,1]]))*k+[0,14*k]; n=int(6*k); have=np.median(P.data[ok],0); x,y=(int(i) for i in at); want=np.median(d.data[y-n:y+n,x-n:x+n].reshape(-1,3),0); g=(want/np.maximum(have,1)).clip(.75,1.3); g=np.full(3,cfg.collar3d['tone'][v]) if 'tone' in cfg.collar3d else g; q.data*=g; print('collar from the portrait',v,'tone',g.round(2)); out[v]=q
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
    c=cfg.collar3d; E=edges(cfg,reg,o); low,top=E['low'],E['top']; fold=c.get('fold',True); s,n=surface(low[:,:3],b,cfg); low=low.copy(); low[:,:3]=s+n*(4. if fold else -3.)-[0,0 if fold else 9,0]; rows=c.get('rows',9); f=np.linspace(0,1,rows)[:,None]; A=mix(low,top,f); th=c.get('thick',3.5)
    mid=np.array([0,0,(top[0,2]+top[len(top)//2,2])/2]); out=unit((A[...,:3]-mid)*[1,0,1]); A[...,:3]+=out*c.get('bulge',5. if fold else 2.)*np.sin(np.pi*f)[...,None]     # a little round
    s,n=surface(A[:,:,:3].reshape(-1,3),b,cfg); d=((A[...,:3].reshape(-1,3)-s)*n).sum(1); g=3. if fold else 0.; inside=(d<g)&(np.linalg.norm(A[...,:3].reshape(-1,3)-s,axis=1)<45); inside&=np.repeat(f[:,0]<.55,A.shape[1]); q=A[...,:3].reshape(-1,3).copy(); q[inside]=(s+n*g)[inside]; A[1:-1,:,:3]=q.reshape(A[...,:3].shape)[1:-1]
    # over the edge and down on the inside
    T=A[-1]; e=T.copy(); e[:,1]+=th*.5; e[:,:3]-=out[-1]*th*.5; i0=T.copy(); i0[:,:3]-=out[-1]*th; r=np.linalg.norm((low[:,:3]-mid)[:,[0,2]],axis=1); F=low.copy(); R=np.linalg.norm((T[:,:3]-mid)[:,[0,2]],axis=1); k=np.minimum(R-th-2,r-th)/np.maximum(r,1); F[:,[0,2]]=(low[:,:3]-mid)[:,[0,2]]*k[:,None]+mid[[0,2]]; F[:,1]=np.minimum(low[:,1],T[:,1]-25)-(12 if fold else 2); m_=len(T); e_=np.minimum(np.arange(m_),np.arange(m_)[::-1]); e_=np.exp(-(e_/5.)**2); s_,n_=surface(low[:,:3],b,cfg); F[:,:3]=mix(F[:,:3],low[:,:3]-out[0]*1.5+[0,1.5,0],e_); I=mix(i0,F,np.linspace(0,1,6)[:,None]); G=np.concatenate([A,e[None],I]); cfg.collar_=(G,rows); return cfg.collar_

def onto(cfg,a,rows,P,inside):
    """the edge of the collar a few mm beside its edge in the pictures would be painted with smeared cloth: every column is shifted so that its edge lies `inside` px within the cloth of the picture, less and less further down"""
    from scipy.ndimage import distance_transform_edt; from skin import classes; from costume import gauss
    e=rows-1; m=P.shape[1]; s_=np.linalg.norm(P-P[e:e+1],axis=-1)/abs(float(np.ravel(cfg.scale)[0])); rep=[]
    for v,i,ax,sg in(('front',0,cfg.skull_axis,-1),('left',2,0,1),('back',4,cfg.back_axis,1)):
        k=shrink_(classes(cfg.name,v)==4,inside); _,(yi,xi)=distance_transform_edt(~k,return_indices=True); u=(ax+sg*np.abs(a[e,:,i]) if v!='left' else a[e,:,i]); w=a[e,:,i+1]; x,y=np.rint(u).astype(int).clip(0,1253),np.rint(w).astype(int).clip(0,1253); dx,dy=(xi[y,x]-u)*(~k[y,x]),(yi[y,x]-w)*(~k[y,x]); L=np.hypot(dx,dy); f=np.minimum(1,45/np.maximum(L,1e-6))*(L<110); dx,dy=(gauss(d*f,1.5) for d in(dx,dy)); w_=1-smooth(s_,8,np.maximum(110,3*np.hypot(dx,dy))[None]); q=np.sign(a[...,i])+(a[...,i]==0) if v!='left' else 1; a[...,i]+=dx[None]*w_*(sg*q if v!='left' else 1); a[...,i+1]+=dy[None]*w_; rep.append(f'{v} {np.hypot(dx,dy).max():.0f}')
    print('collar: paint moved onto the edge of the cloth by up to px',', '.join(rep)); return a

def shrink_(m,k):
    from PIL import Image,ImageFilter
    return np.asarray(Image.fromarray((m*255).astype('uint8')).filter(ImageFilter.MinFilter(int(k)*2+1)))>0

def build(model,reg,o,b,box=(2280,1800,4070,2180)):
    from project import inpaint
    cfg=reg.c; c=cfg.collar3d; G,rows=shape(cfg,reg,o,b); P=G[...,:3]; h,m,_=P.shape
    if c.get('lip'):     # lip = height (mm) of the front edge that carries the zip: the last strip of the collar stands upright and faces forward, seen from in front it would only be a line
        for e,f in((0,1),(m-1,m-2)): E,u=P[:,e].copy(),unit(P[:,e]-P[:,f]); w=np.array([0,1.,0])-u*u[:,1:2]; w=unit(w)*c['lip']/2; P[:,e]=E-w; P[:,f]=E-u*.8+w
    B=own(cfg,reg); k_=B['front'].w/1254; pics=portraits(cfg,reg,B,o) if c.get('head') else None; in0,in1=c.get('inside',(.62,.12)); ang=np.degrees(np.arctan2(np.abs(P[:,:,0]),P[:,:,2]-(P[rows-1,0,2]+P[rows-1,m//2,2])/2)); row=np.broadcast_to(np.arange(h)[:,None],(h,m)); attr=np.concatenate([G[...,3:],ang[...,None],row[...,None]],-1)
    if 'mm' in c and pics:
        attr[...,4:10]=a_=seen(cfg,reg,P)
        if c.get('hem'): a_=onto(cfg,a_,rows,P,c['hem'])
        if 'edge' in c:      # edge = the front edge with its zip in head_front, (half width, row) from the tip inwards: the same line on the model, whatever its slope there
            raw=reg.portrait(P.reshape(-1,3)).reshape(P.shape); e=raw[:rows,0]; e=e[np.argsort(np.abs(e[:,0]))]; t_=np.array(sorted(c['edge']),float); hw=a_[...,0]; r0=np.interp(hw,np.abs(e[:,0]),e[:,1]); up=r0-raw[...,1]; a_[...,1]=raw[...,1]+(np.interp(hw,t_[:,0],t_[:,1])-r0)*(1-smooth(up,0,170)); a_[...,3]=np.where(a_[...,2]>600,np.minimum(a_[...,3],1200),a_[...,3]); er=np.interp(hw,t_[:,0],t_[:,1])-34*np.maximum((np.arange(h)>rows+1)[:,None],smooth(np.minimum(np.cumsum(sg_:=np.r_['1',np.zeros((h,1)),np.linalg.norm(np.diff(P,axis=1),axis=-1)],1),np.cumsum(sg_[:,::-1],1)[:,::-1]-sg_),2.5,6)); a_[...,1]=er-np.abs(er-a_[...,1])
            if 'zip' in c:       # zip=((half width, row) there and back again): the piece of head_front with the teeth, laid along the whole front edge at its real width
                zl=np.array(sorted(c['zip']),float); z0,z1=zl[0,0],zl[-1,0]; hz=z0+np.abs((hw-z0+z1-z0)%(2*(z1-z0))-(z1-z0)); d_=np.minimum(np.cumsum(sg_,1),np.cumsum(sg_[:,::-1],1)[:,::-1]-sg_); w_=1-smooth(d_,11,14); zr=np.interp(hz,zl[:,0],zl[:,1])-.75*d_/abs(cfg.scale[1]); a_[...,1]=a_[...,1]*(1-w_)+zr*w_; a_[...,0]=hw*(1-w_)+hz*w_
            attr[...,4:10]=a_
    T=grid(h,m); n=normals(P.reshape(-1,3),T).reshape(h,m,3); mid=np.array([0,0,(P[rows-1,0,2]+P[rows-1,m//2,2])/2]); flip=((n*(P-mid)*[1,0,1])[:rows].sum())<0; back=c.get('back',True); lim=c.get('from',0.); a0,a1=c.get('turn',(38,62)); b0,b1=c.get('rear',(112,138))
    def shade(p,nn,a):
        x,yf,z,ys,*hd,an,rw=a.T; inner=rw>rows-.5; dark=np.where(inner,in0-in1*np.clip((rw-rows)/6,0,1),1.); u=k_*x; y=yf*k_; f=B['front'](o.x0['front']-np.abs(u),y); s=B['left'](np.maximum(z,lim)*k_,ys*k_); r=B['back'](o.x0['back']-u,y); w1=smooth(an,a0,a1); w2=smooth(an,b0,b1)*back; low_=lambda q: 1249-np.abs(1249-q)
        if pics: f=pics['front'](cfg.skull_axis-np.abs(hd[0]),low_(hd[1])); s=pics['left'](hd[2],low_(hd[3])); r=pics['back'](cfg.back_axis+hd[4],low_(hd[5]))
        return mix(mix(f,s,w1),r,w2)*dark[:,None]
    v=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=-1).mean(1))]; model.patch('Collar',P,box,shade,None,flip,v=v/v[-1],attr=attr)
