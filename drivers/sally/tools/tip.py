"""Tip of the nose in 34, by depth only: nothing moves in the front view, and the middle line (profile) stays as midline.py laid it.

Seen at 32 degrees the outline of the nose is not the profile but the largest x*cos+z*sin of every height. The landmarks give a ridge with a flat top, 12 mm wide: above the tip the nose stood 2 mm too far out in 34,
and right under the tip the surface dropped at once: a pointed, hanging tip instead of a round one.
  line    ((height mm, mm in the picture plane of head_34), ...): the outline of the nose against the far cheek, read off r/reg34.jpg (head_34 laid over the model by the points of the face)
  above   what stands out over that line goes back (soft), upwards of .. fully from; gone .. fully below the bridge
  lobe    cross-sections under the tip as half ellipses that touch the line: from the rim of the nostril up to the tip. The nostril keeps its place and its paint in front view, it only gets its real depth
          (long arch in 34 and from the side)
  fill_line  ((height, mm, spread in height, half width), ...): forwards, evens out a notch of the profile
  ramp    (inner x, outer x, lower height, upper height, mm behind the tip): the opening of the nostril gets its depth, no paint
driver.py: nose_tip=dict(line=..., turn=32, rim=(724.4,4.3), ...)"""
from surface import *

def build(model,reg):
    c=reg.c; o=getattr(c,'nose_tip',None)
    if not o: return
    from skin import finer
    from nose import surface_z
    i0=next(i for i,(n,_) in enumerate(model.parts) if n=='Portrait'); q=model.parts[i0][1]; G=np.column_stack([q['pos']*1000,q['normal'],q['uv'],q['W']]); t=q['tris']; n0=len(t); ry,rx=o['rim']; l=np.array(sorted(o['line']),float); line=lambda y: np.interp(y,l[:,0],l[:,1]); A=np.radians(o.get('turn',32.)); C,S=np.cos(A),np.sin(A); zc=-10.
    front=surface_z(G[:,:3],t,0,24,ry-12,ry+40)
    def near(d,b): x,y,z=G[:,:3].T; a=np.abs(x); return (a<b[0]+d)&(y>b[1]-d)&(y<b[2]+d)&(z>front(x,y)-3)&np.isin(np.arange(len(G)),t)
    for l_,b,k in((2.,(10.5,ry-6,ry+14),2),(1.1,(10,ry-3.5,ry+5),3)):
        for _ in range(k): G,t,_n=finer(G,t,G[:,:1],near(0,b),1,G[:,:3],l_)
    p=G[:,:3].copy(); x,y,z=p.T; a=np.abs(x); on=smooth(z,front(x,y)-2.5,front(x,y)-1.); w=o.get('soft',.35); y1,y2,y3,y4=o.get('above',(728.5,731.5,751.,758.))
    e=a*C+(z-zc)*S-line(y); dz=-w*np.logaddexp(0,e/w)/S*smooth(y,y1,y2)*(1-smooth(y,y3,y4))*(1-smooth(a,11,14))
    # below the tip: half ellipse of depth b that touches the line; z0 = middle line
    z0=front(0*x,y); b=o.get('round',9.); drop=o.get('drop',.8); h=line(y-drop)-(z0-b-zc)*S; r=np.sqrt(np.maximum(h*h-(b*S)**2,.01))/C; r=np.minimum(r,o.get('most',9.)); E=z0-b+b*np.sqrt(np.maximum(1-(a/r)**2,0)); up=np.where(a<r,np.maximum(E-z,0),0)*(1-smooth(a,o.get('side',(5.2,7.))[0],o.get('side',(5.2,7.))[1])); up=o.get('up',4.)*np.tanh(up/o.get('up',4.))
    wall=smooth(y,ry-.45,ry+.25); wall=np.where(a<rx,np.maximum(wall,1-smooth(a,rx-.9,rx)),wall); low=smooth(y,ry-o.get('down',4.5),ry-o.get('down',4.5)+3.); dz+=up*wall*low*(1-smooth(y,y1,y2+1.5))*o.get('fill',1.)
    for h_,mm,wy,wx in o.get('fill_line',()): dz+=mm*np.exp(-((y-h_)/wy)**2/2)*(1-smooth(a,wx*.4,wx))      # a hollow in the middle line that the picture does not have
    if o.get('ramp'):      # the opening runs forwards along the inner wall instead of lying flat at the back: the paint of the front picture stays where it is seen from the front, and from the side it becomes a long arch
        x0,x1,yb,yt,far_=o['ramp']; h0=line(np.maximum(y,ry)-drop)-(z0-b-zc)*S; r0=np.minimum(np.sqrt(np.maximum(h0*h0-(b*S)**2,.01))/C,o.get('most',9.)); zin=np.minimum(z0-b+b*np.sqrt(np.maximum(1-np.minimum(x0/r0,1)**2,0)),front(0*x,0*y+ry+1)-far_); u_=np.clip((a-x0)/(x1-x0),0,1); zr=zin+(z-zin)*u_; g_=smooth(y,yb,yb+(yt-yb)*.55)*(1-smooth(y,yt,yt+.8))*smooth(a,x0-1.2,x0); add=np.maximum(zr-z,0)*g_*(a<x1); dz=np.where(add>.01,np.maximum(dz,add),dz)
    dz*=on; p[:,2]+=dz; N=G[:,3:6]; E_=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); f=smooth(np.abs(dz),.02,.25)
    for _ in range(2): g=np.zeros(len(p)); np.maximum.at(g,E_[:,0],f[E_[:,1]]); np.maximum.at(g,E_[:,1],f[E_[:,0]]); f=np.maximum(f,g)
    N=unit(mix(unit(N),normals(p,t),f)); model.parts[i0]=('Portrait',dict(pos=p/1000,normal=N,uv=G[:,6:8],W=G[:,8:],tris=t)); print(f'nose tip: {dz.min():.1f} .. {dz.max():.1f} mm in depth, triangles {n0} -> {len(t)}')

def lips(model,reg):
    """midline.py lifts the hidden edge of the lower lip by up to 1.7 mm, but its paint stayed: a ragged pale strip between the lips. The triangles at that edge get what head_front shows at the place where they are now
    (the lower part of the upper lip), like the whole face is painted. No point moves."""
    o=getattr(reg.c,'lip_paint',None)
    if not o: return
    from project import fragments
    from portrait import front_x
    q=next(q for n,q in model.parts if n=='Portrait'); p=q['pos']*1000; t=q['tris']; k=np.nonzero((np.abs(p[:,0])<3)&(np.abs(p[:,1]-o['line'])<14)&(p[:,2]>p[:,2].max()-45))[0]; c_=np.bincount(t.ravel(),minlength=len(p)); m=k[c_[k].argmax()]
    if c_[m]<14: print('lips: no cavity found'); return
    r=np.setdiff1d(np.unique(t[(t==m).any(1)]),[m]); T_=t[np.isin(t,r).any(1)&~(t==m).any(1)]; lo=np.array([v for v in r if (lambda n: len(n) and p[n,1].mean()<p[v,1])(np.setdiff1d(T_[(T_==v).any(1)],r))],int); px=model.atlas.pixels; H,W=px.shape[:2]; uv=q['uv']*[W,H]
    fan=(t==m).any(1); up_=np.setdiff1d(r,lo); near_=lo
    for _ in range(o.get('rows',3)): near_=np.setdiff1d(np.unique(t[np.isin(t,near_).any(1)&~fan]),up_)      # some rows down, as far as they reach over the line
    tri=t[fan|(np.isin(t,near_).all(1)&(p[t][:,:,1].max(1)>o['line']-.4))]; n_=0
    for X,Y,T,s,w in fragments(uv,tri):
        a,b,c=T.T; P=p[a]*(1-s-w)[:,None]+p[b]*s[:,None]+p[c]*w[:,None]; d=reg.portrait(P); v=reg.head['front'](front_x(reg.c,*d.T),d[:,1]); g=(X>=0)&(X<W)&(Y>=0)&(Y<H); px[Y[g],X[g],:3]=np.asarray(v)[g,:3].clip(0,255).astype('uint8'); n_+=int(g.sum())
    print(f'lips: {len(tri)} triangles at the edge of the lower lip painted for the place where they are, {n_} px; edge heights',p[lo,1].round(1).min(),p[lo,1].round(1).max(),'picture rows',reg.portrait(p[lo])[:,1].round().min(),reg.portrait(p[lo])[:,1].round().max())
