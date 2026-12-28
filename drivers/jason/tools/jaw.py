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
    r=gauss((out[0]+out[1])/2,1.5); reg.jawside_=(cy,gauss((out[1]-out[0])/2,3.)); rows=np.arange(cy,1254.,3.); w=np.full(len(rows),np.nan)
    for i,y in enumerate(rows):
        g=[]
        for s in(-1,1): x=np.rint(ax+s*np.arange(0,420)).astype(int).clip(0,1253); on=skin[int(y),x]; off=np.nonzero(~on)[0]; g.append(off[0] if len(off) and off[0]>80 and not hair[int(y),x[min(off[0]+6,419)]] else np.nan)
        w[i]=np.mean(g)
    reg.jaw_=(cy,r,rows,gauss(fill(w),2.) if np.isfinite(w).any() else None); return reg.jaw_

def column(reg,x,y,z,u):
    """columns u of head_front for painting: the picture is turned by a degree or two, so on one side its cheek ends before that of the model and on the other one after it. Towards the edge the columns go with the edge of their own side"""
    cy,r,*_=picture(reg); cy,half=reg.jawside_; a=np.degrees(np.arctan2(np.maximum(y-cy,0),np.abs(x)+1e-6)); w=smooth(np.hypot(x,np.maximum(y-cy,0))/np.interp(a,np.degrees(A),r),.55,.93)*smooth(y,cy-150,cy-20)*smooth(z,reg.c.landmarks['jawCorner'][2]-90,reg.c.landmarks['jawCorner'][2]-20)
    s=np.interp(a,np.degrees(A),half); print('front picture: right side reaches further than the left one by (px, angle 0..90)',(2*half[::15]).round().astype(int).tolist()); return u+(x+reg.c.skull_axis+s-u)*w*(1-smooth(a,50,80))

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
    # the seam runs along the edge of the jaw below the jaw corner: an uneven seam is a corner in the jaw line
    def even(d,times):
        q=d[ring]; w=smooth(q[:,2],back+18,back+48)[:,None]; p=q.copy()
        for _ in range(times): p=p+w*.5*((np.roll(p,1,0)+np.roll(p,-1,0))/2-p)
        mv=p-q; f=np.zeros_like(d)
        for i in range(0,len(d),4000): g=np.exp(-((d[i:i+4000,None]-q[None])**2).sum(-1)/(2*13.**2)); f[i:i+4000]=(g@mv)/(g.sum(1)[:,None]+1e-9)*np.minimum(g.max(1),1)[:,None]
        f[ring]=mv; return d+f,np.linalg.norm(mv,axis=1).max()
    if o.get('even'): d,far=even(d,int(o['even'])); print('seam of the neck evened along the jaw by up to',far.round(1),'px')
    # more points along the edge, so that it can be round; the seam to the neck stays as it is
    seam=np.zeros(len(d),bool); seam[ring]=True
    for _ in range(int(o['split'])):
        h=radius(d,t,cy,back); a=np.arctan2(d[:,1]-cy,np.abs(d[:,0])); r=np.hypot(d[:,0],d[:,1]-cy); s=(d[:,1]>cy-45)&(d[:,2]>back)&(r>.8*np.interp(a,A,h))&~np.r_[seam,np.zeros(len(d)-len(seam),bool)]; n0=len(t); at=np.column_stack([d[:,0],d[:,1],d[:,2]]); d,t,uv=finer(d,t,uv,s,1,at,14.)
    first=None
    for it in range(9 if o.get('even') else 5):
        if o.get('even') and it<5: d,_=even(d,2)
        h=radius(d,t,cy,back); q=np.clip(goal/h,1-o['most'],1+o['most'])-1; first=goal-h if first is None else first; a=np.arctan2(np.maximum(d[:,1]-cy,0),np.abs(d[:,0])); r=np.hypot(d[:,0],np.maximum(d[:,1]-cy,0)); up=1-smooth(cy-d[:,1],0,90); wt=smooth(r/np.interp(a,A,h),.5,.93)*up*smooth(np.abs(d[:,0]),6,55)*smooth(d[:,2],back-90,back-10)*np.interp(a,A,q)*.9; d[:,0]*=1+wt; d[:,1]+=np.maximum(d[:,1]-cy,0)*wt
    h=radius(d,t,cy,back); g_=np.abs(goal-h)[22:62]; print('jaw line between 22 and 62 degrees: off by at most',g_.max().round(1),'px'); print('jaw from the front, picture minus model by angle 0..90 (px): before',np.round(first[::10]),'after',np.round((goal-h)[::10])); return d,t,uv

def again(reg,d,t):
    """after all other steps (rounding() of the far cheek moves points of the jaw edge out again): only the last fit to the edge"""
    o=opts(reg.c); cy,goal,*_=picture(reg); L=reg.c.landmarks; back=min(L['jawCorner'][2],L['cheek'][2])-70; d=d.copy(); first=None
    for it in range(6):
        h=radius(d,t,cy,back); q=np.clip(goal/h,1-o['most'],1+o['most'])-1; first=goal-h if first is None else first; a=np.arctan2(np.maximum(d[:,1]-cy,0),np.abs(d[:,0])); r=np.hypot(d[:,0],np.maximum(d[:,1]-cy,0)); wt=smooth(r/np.interp(a,A,h),.5,.93)*(1-smooth(cy-d[:,1],0,40))*smooth(np.abs(d[:,0]),6,55)*smooth(d[:,2],back-90,back-10)*np.interp(a,A,q)*.9; d[:,0]*=1+wt; d[:,1]+=np.maximum(d[:,1]-cy,0)*wt
    i=slice(22,62); print('jaw edge after the other steps: was off by up to',np.abs(first[i]).max().round(1),'now',np.abs((goal-radius(d,t,cy,back))[i]).max().round(1),'px'); return d

def neck(reg,q,f):
    """q = rows of the neck in portrait points (rows, around, 3), f = share of the way down: as wide as in the picture from the first row below the jaw on"""
    o=opts(reg.c); cy,_,rows,w=picture(reg)
    if w is None: return q
    q=q.copy(); y=q[:,:,1]; H=np.zeros(len(rows))
    for b in range(q.shape[1]): i=np.argsort(y[:,b]); v=np.interp(rows,y[i,b],np.abs(q[i,b,0]),left=0,right=0); H=np.maximum(H,v)
    k=np.where(H>60,w/np.maximum(H,1),1.); j=np.nonzero(H>60)[0]; k[:j[0]]=k[j[0]]; k=1+(np.clip(k,.85,1.25)-1)*(1-smooth(rows,*o['rows'])); print('neck from the front, picture minus model by row (px):',[(int(rows[i]),int(w[i]-H[i])) for i in range(j[0],len(rows),14) if rows[i]<o['rows'][0]])
    q[:,:,0]*=1+(np.interp(y,rows,k)-1)*smooth(np.broadcast_to(np.asarray(f).reshape(-1,1),y.shape),0,.045); return q

def soft(model,reg):
    """jaw_front=dict(soft=9.): the surface directions turn evenly around the rear edge of the jaw (9 mm). The edge itself is right, but the directions tipped over within 4 mm there and the light drew a thin bright line down the cheek. Shape and texture stay"""
    o=getattr(reg.c,'jaw_front',None); s=o.get('soft',0) if isinstance(o,dict) else 0
    if not s: return
    L=reg.c.landmarks
    for name,q in model.parts:
        if name!='Portrait': continue
        P=q['pos']*1000; d=reg.portrait(P); N=q['normal']; y0,y1=L['tragus'][1],L['chin'][1]; a=np.abs(d[:,0]); w=smooth(d[:,1],y0-30,y0+40)*(1-smooth(d[:,1],y1-60,y1+10))*smooth(a,125,165)*smooth(d[:,2],L['tragus'][2]+45,L['tragus'][2]+75)*(1-smooth(d[:,2],715,775)); k=np.nonzero(w>0)[0]; new=N.copy(); worst=0.
        for sg in(-1,1):
            i=k[d[k,0]*sg>0]; j=np.nonzero((d[:,0]*sg>90)&(d[:,1]>y0-90)&(d[:,1]<y1+60)&(d[:,2]>L['tragus'][2]+25)&(d[:,2]<840))[0]
            if not len(i): continue
            g=np.exp(-((P[i][:,None]-P[j][None])**2).sum(-1)/2/s**2)*((N[i]@N[j].T)>.1); m=g@N[j]; m/=np.maximum(np.linalg.norm(m,axis=1),1e-9)[:,None]; v=N[i]+(m-N[i])*w[i][:,None]; v/=np.linalg.norm(v,axis=1)[:,None]; worst=max(worst,float(np.degrees(np.arccos((v*N[i]).sum(1).clip(-1,1))).max())); new[i]=v
        q['normal']=new; print(f'jaw: surface directions evened over {s} mm at {len(k)} points, by up to {worst:.0f} degrees')
