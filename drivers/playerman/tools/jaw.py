"""The jaw from the front as in head_front.png: one curve from below the ear to the chin, and a neck that comes out of it at its full width.

driver.py: jaw_front=1 (or jaw_front=dict(most=.12, split=2, ring=.97, rows=(1085,1190))): most = largest change of a radius (share), split = how often the edges along the jaw are halved, ring = width of the upper end of
the neck behind the jaw corner (share of the neck in the picture), rows = to the first row the neck is as wide as in the picture, from the second on as set in neck=dict(side=).

line(): both sides get the mean of both sides of the picture (the pictures are turned by one or two degrees). The edge is measured and moved along rays from the middle of the face, because it runs from upright to level."""
from surface import *
from PIL import Image

def opts(c): o=getattr(c,'jaw_front',None); return None if not o else dict(dict(most=.12,split=2,ring=.97,rows=(1085,1190)),**(o if isinstance(o,dict) else {}))

A=np.radians(np.arange(0,91,1.))
def picture(reg):
    """(middle row, radius of the edge of the face by angle, rows, half width of jaw and neck by row) in px of head_front"""
    if hasattr(reg,'jaw_'): return reg.jaw_
    from skin import classes,matte,OVAL,CACHE; from costume import gauss,fill
    import json; from PIL import ImageDraw,ImageFilter
    c=reg.c; ax=float(c.skull_axis); cl=classes(c.name,'front'); m=matte(c.name,'front'); L=c.landmarks; F=np.array(json.load(open(CACHE/'lm.json'))[f'{c.name}_front'],float)[list(OVAL),:2]
    im=Image.new('L',(1254,1254)); ImageDraw.Draw(im).polygon([tuple(p) for p in F],fill=255); inside=np.array(im)>0; near=np.array(im.filter(ImageFilter.MaxFilter(31)))>0
    face=((cl==3)&(m<.4))|(inside&((cl==1)|(m>=.4))); skin=face|((cl==2)&(m<.4)); hair=((cl==1)|(m>=.4))&~inside      # a beard belongs to the face
    cy=float((getattr(c,'ear_',None) or {}).get('front',(0,L['lobe'][1]))[1])+15; R=np.arange(40,460,.5); out=[]
    for s in(-1,1):
        q=np.full(len(A),np.nan); lm=np.full(len(A),np.nan); e=F-[ax,cy]; k=(e[:,0]*s>0)&(e[:,1]>-30); o=np.argsort(np.arctan2(e[k,1],e[k,0]*s)); lm=np.interp(A,np.arctan2(e[k,1],e[k,0]*s)[o],np.hypot(*e[k].T)[o])
        for i,a in enumerate(A):
            u=np.rint(ax+s*R*np.cos(a)).astype(int).clip(0,1253); v=np.rint(cy+R*np.sin(a)).astype(int).clip(0,1253); h=np.nonzero(face[v,u]&near[v,u])[0]
            if len(h) and not hair[v[min(h.max()+12,len(R)-1)],u[min(h.max()+12,len(R)-1)]]: q[i]=R[h.max()]
        d_=q-lm; d_[np.abs(d_-np.nanmedian(d_))>30]=np.nan; out.append(lm+(gauss(fill(d_),2.) if np.isfinite(d_).any() else 0))      # hair over the edge: the face points, moved by the usual difference
    r=gauss((out[0]+out[1])/2,1.5); rows=np.arange(cy,1254.,3.); w=np.full(len(rows),np.nan)
    for i,y in enumerate(rows):
        g=[]
        for s in(-1,1): x=np.rint(ax+s*np.arange(0,420)).astype(int).clip(0,1253); on=skin[int(y),x]; off=np.nonzero(~on)[0]; g.append(off[0] if len(off) and off[0]>80 and not hair[int(y),x[min(off[0]+6,419)]] else np.nan)
        w[i]=np.mean(g)
    reg.jaw_=(cy,r,rows,gauss(fill(w),2.) if np.isfinite(w).any() else None); return reg.jaw_

def radius(d,t,cy,back):
    """largest radius of the head by angle, seen from the front"""
    from costume import gauss,fill
    e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); s=np.linspace(0,1,9)[:,None,None]; p=(d[e[:,0]]*(1-s)+d[e[:,1]]*s).reshape(-1,3); p=p[(p[:,1]>cy-2)&(p[:,2]>back)]; a=np.arctan2(p[:,1]-cy,np.abs(p[:,0])); r=np.hypot(p[:,0],p[:,1]-cy); i=np.rint(np.degrees(a)).astype(int).clip(0,90); h=np.full(91,np.nan); np.fmax.at(h,i,r); return fill(h)

def line(reg,d,t,uv,ring):
    """d, t = head in portrait points, ring = points where the neck begins"""
    from skin import finer
    c=reg.c; o=opts(c); cy,goal,rows,w=picture(reg); L=c.landmarks; back=min(L['jawCorner'][2],L['cheek'][2])-70; d=d.copy(); ring=np.asarray(ring)
    # upper end of the neck behind the jaw corner: as far out as the neck in the picture, the skin around it follows
    if w is not None:
        q=d[ring]; k=np.interp(q[:,1],rows,w)*o['ring']; far=np.abs(q[:,0]).max(); on=smooth(np.abs(q[:,0]),far*.72,far*.95)*(q[:,1]>cy); mv=(np.maximum(k-np.abs(q[:,0]),0)*on); X=np.column_stack([np.abs(d[:,0]),d[:,1],d[:,2]]); Q=np.column_stack([np.abs(q[:,0]),q[:,1],q[:,2]]); f=np.zeros(len(d))
        for i in range(0,len(d),4000): g=np.exp(-((X[i:i+4000,None]-Q[None])**2).sum(-1)/(2*32.**2)); f[i:i+4000]=(g@mv)/(g.sum(1)+1e-9)*np.minimum(g.max(1)*1.3,1)
        d[:,0]+=np.sign(d[:,0])*f; print('neck behind the jaw corner: out by up to',mv.max().round(),'px')
    # more points along the edge, so that it can be round; the seam to the neck stays as it is
    seam=np.zeros(len(d),bool); seam[ring]=True
    for _ in range(int(o['split'])):
        h=radius(d,t,cy,back); a=np.arctan2(d[:,1]-cy,np.abs(d[:,0])); r=np.hypot(d[:,0],d[:,1]-cy); s=(d[:,1]>cy-45)&(d[:,2]>back)&(r>.8*np.interp(a,A,h))&~np.r_[seam,np.zeros(len(d)-len(seam),bool)]; n0=len(t); at=np.column_stack([d[:,0],d[:,1],d[:,2]]); d,t,uv=finer(d,t,uv,s,1,at,14.)
    first=None
    for it in range(5):
        h=radius(d,t,cy,back); q=np.clip(goal/h,1-o['most'],1+o['most'])-1; first=goal-h if first is None else first; a=np.arctan2(np.maximum(d[:,1]-cy,0),np.abs(d[:,0])); r=np.hypot(d[:,0],np.maximum(d[:,1]-cy,0)); up=1-smooth(cy-d[:,1],0,90); wt=smooth(r/np.interp(a,A,h),.5,.93)*up*smooth(np.abs(d[:,0]),6,55)*smooth(d[:,2],back-90,back-10)*np.interp(a,A,q)*.9; d[:,0]*=1+wt; d[:,1]+=np.maximum(d[:,1]-cy,0)*wt
    h=radius(d,t,cy,back); print('jaw from the front, picture minus model by angle 0..90 (px): before',np.round(first[::10]),'after',np.round((goal-h)[::10])); return d,t,uv

def neck(reg,q,f):
    """q = rows of the neck in portrait points (rows, around, 3), f = share of the way down: as wide as in the picture from the first row below the jaw on"""
    o=opts(reg.c); cy,_,rows,w=picture(reg)
    if w is None: return q
    q=q.copy(); y=q[:,:,1]; H=np.zeros(len(rows))
    for b in range(q.shape[1]): i=np.argsort(y[:,b]); v=np.interp(rows,y[i,b],np.abs(q[i,b,0]),left=0,right=0); H=np.maximum(H,v)
    k=np.where(H>60,w/np.maximum(H,1),1.); j=np.nonzero(H>60)[0]; k[:j[0]]=k[j[0]]; k=1+(np.clip(k,.85,1.25)-1)*(1-smooth(rows,*o['rows'])); print('neck from the front, picture minus model by row (px):',[(int(rows[i]),int(w[i]-H[i])) for i in range(j[0],len(rows),14) if rows[i]<o['rows'][0]])
    q[:,:,0]*=1+(np.interp(y,rows,k)-1)*smooth(np.broadcast_to(np.asarray(f).reshape(-1,1),y.shape),0,.045)
    if hasattr(reg,'cam34') and o.get('corner',1):      # the back corner of the neck as round as the hair above it (mane.py)
        import depth; s=q.shape; Q=q.reshape(-1,3); F=np.broadcast_to(np.asarray(f).reshape(-1,1),y.shape).ravel(); Y=Q[:,1]; back=np.full(len(rows),1e4)
        for b in range(s[1]): i=np.argsort(q[:,b,1]); back=np.minimum(back,np.interp(rows,q[i,b,1],q[i,b,2],left=1e4,right=1e4))
        W_=np.interp(Y,rows,np.maximum(w,H*k)); q=depth.fuller(Q,smooth(F,0,.05)*(1-smooth(Y,*o['rows'])),W_,np.interp(Y,rows,back),np.interp(Y,rows,back)+1.03*W_,o.get('square',2.4)).reshape(s)
    return q

def neck_soft(model,reg):
    """neck_soft = mm: between throat and side the tube of the neck has a groove that the pictures do not show as a line, the light drew a dark fold there. The surface directions are evened over that length, the shape and the seam to the head stay"""
    s=float(getattr(reg.c,'neck_soft',0) or 0)
    if not s: return
    head=np.concatenate([q['pos'] for n,q in model.parts if n=='Portrait'])*1000
    for name,q in model.parts:
        if name!='Neck': continue
        P=q['pos']*1000; N=q['normal']; H=head[(head[:,1]>P[:,1].min()-5)&(head[:,1]<P[:,1].max()+5)]; d=np.concatenate([np.sqrt(((P[i:i+400,None]-H[None])**2).sum(-1)).min(1) for i in range(0,len(P),400)]) if len(H) else np.full(len(P),99.); w=smooth(d,1.5,14); a=np.degrees(np.arctan2(np.abs(P[:,0]),P[:,2]-np.median(P[:,2]))); w*=smooth(a,8,25)*(1-smooth(a,120,150))
        D=((P[:,None]-P[None])**2).sum(-1); g=np.exp(-D/2/s**2)*((N@N.T)>.2); m=g@N; m/=np.maximum(np.linalg.norm(m,axis=1),1e-9)[:,None]; v=N+(m-N)*w[:,None]; v/=np.linalg.norm(v,axis=1)[:,None]; print(f'neck: surface directions evened over {s:.0f} mm, by up to {np.degrees(np.arccos((v*N).sum(1).clip(-1,1))).max():.0f} degrees'); q['normal']=v.astype(N.dtype)
