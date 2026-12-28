"""Depth of the corners of the mouth and of the cheek around them. head_front gives their place and the width of the mouth, only head_left their depth. When they lie too far back, lips and moustache get too long from the side and he seems to smile.
Idea and first version (corner of the mouth alone, after the painting): jason. Here several marks that both pictures show, and before the painting, so that the side picture lands on the right place.
driver.py: mouth_depth=dict(points=[(half width and row in head_front, column in head_left), ...], still=[(half width, row), ...], reach=55). points: corner of the mouth, tip of the moustache, moles; still: places that are right already.
x and y stay, so the front view does not change. Hook: portrait.py, before the painting: d=corner.fit(reg,d,t)"""
from surface import *

def depth(P,T,x,y):
    """foremost surface at (x,y)"""
    a,b,d=P[T[:,0]],P[T[:,1]],P[T[:,2]]; n=(b[:,0]-a[:,0])*(d[:,1]-a[:,1])-(d[:,0]-a[:,0])*(b[:,1]-a[:,1]); n=np.where(np.abs(n)<1e-9,1e-9,n); u=((x-a[:,0])*(d[:,1]-a[:,1])-(d[:,0]-a[:,0])*(y-a[:,1]))/n; v=((b[:,0]-a[:,0])*(y-a[:,1])-(x-a[:,0])*(b[:,1]-a[:,1]))/n; k=(u>=0)&(v>=0)&(u+v<=1); return (a[k,2]+u[k]*(b[k,2]-a[k,2])+v[k]*(d[k,2]-a[k,2])).max() if k.any() else np.nan

def fit(reg,d,t):
    o=reg.c.mouth_depth; at=np.array(o['points'],float); still=np.array(o.get('still',[]),float).reshape(-1,2); s=o.get('reach',55.); d=d.copy(); inner=lambda x: smooth(x,*o.get('inner',(12.,85.))); c=np.vstack([at[:,:2],still]); near=lambda sg,x,y: np.nanmedian([depth(d,t,sg*(x+a),y+b) for a in(-3,0,3) for b in(-3,0,3)])
    K=lambda x,y: inner(x)[:,None]*np.exp(-((x[:,None]-c[None,:,0])**2+(y[:,None]-c[None,:,1])**2)/(2*s*s)); A=K(c[:,0],c[:,1]); rep=[]
    for sg in(-1,1):
        first=None
        for _ in range(3):
            need=np.r_[[z-near(sg,x,y) for x,y,z in at],np.zeros(len(still))]; first=need.copy() if first is None else first
            w=np.linalg.solve(A.T@A+.02*np.eye(len(c)),A.T@need); k=np.nonzero((d[:,0]*sg>0)&(d[:,2]>600))[0]; d[k,2]+=(K(np.abs(d[k,0]),d[k,1])@w)*smooth(d[k,2],620,700)
        rep.append(' '.join(f'{a:+.0f}->{b:+.0f}' for a,b in zip(first[:len(at)],[z-near(sg,x,y) for x,y,z in at])))
    print('corners of the mouth: depth missing against head_left in px, right side '+rep[0]+', left side '+rep[1]); return d
