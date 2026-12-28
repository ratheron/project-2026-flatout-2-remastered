"""Depth of the corners of the mouth (all characters). The front picture gives their place and the width of the mouth, only the side picture their depth. When they lie too far back the line of the lips gets too long from the side and he seems to smile.
Measured: corner = landmark 61 (his right; 291 left) of cache/lm.json. Place in head_front, column in head_left = depth. Compared with the depth of the finished surface at the place in head_front.
Hook: portrait.py, after midline.hook: `if getattr(cfg,'mouth_depth',None): import corner; corner.hook(model,reg)`; driver.py mouth_depth=1 or dict(extra=px, inner=.12, out=85, up=80, down=95). x and y stay, so the front view does not change"""
import json
from surface import *
CACHE=Path(__file__).resolve().parent/'cache'

def depth(P,T,x,y):
    """foremost surface at (x,y)"""
    a,b,d=P[T[:,0]],P[T[:,1]],P[T[:,2]]; n=(b[:,0]-a[:,0])*(d[:,1]-a[:,1])-(d[:,0]-a[:,0])*(b[:,1]-a[:,1]); n=np.where(np.abs(n)<1e-9,1e-9,n); u=((x-a[:,0])*(d[:,1]-a[:,1])-(d[:,0]-a[:,0])*(y-a[:,1]))/n; v=((b[:,0]-a[:,0])*(y-a[:,1])-(x-a[:,0])*(b[:,1]-a[:,1]))/n; k=(u>=0)&(v>=0)&(u+v<=1); return (a[k,2]+u[k]*(b[k,2]-a[k,2])+v[k]*(d[k,2]-a[k,2])).max() if k.any() else np.nan

def places(c):
    lm=json.load(open(CACHE/'lm.json')); f,l=(np.array(lm[f'{c.name}_{v}'],float) for v in('front','left')); return [(f[i,0]-c.skull_axis,f[i,1]) for i in(61,291)],float(l[61,0])

def hook(model,reg):
    c=reg.c; o=c.mouth_depth if isinstance(c.mouth_depth,dict) else {}; at,z=places(c); z+=o.get('extra',0.); s=abs(float(np.ravel(c.scale)[0]))
    for name,q in model.parts:
        if name!='Portrait': continue
        P=q['pos']*1000; T=q['tris']; d=reg.portrait(P); n0=normals(P,T); rep=[]
        for sg,(x,y) in zip((-1,1),at):
            x=abs(x); near=lambda: np.nanmedian([depth(d,T,sg*(x+a),y+b) for a in(-3,0,3) for b in(-3,0,3)]); first=near()
            for _ in range(2):
                D=z-near(); u=np.abs(d[:,0])-x; w=smooth(np.abs(d[:,0]),x*o.get('inner',.12),x)*(1-smooth(u,0,o.get('out',85.)))*np.where(d[:,1]<y,1-smooth(y-d[:,1],12,o.get('up',80.)),1-smooth(d[:,1]-y,14,o.get('down',95.)))*(d[:,0]*sg>0)*smooth(d[:,2],600,700); d=d.copy(); d[:,2]+=D*w
            if o.get('drop'): u=np.abs(d[:,0])-x; w=smooth(np.abs(d[:,0]),x*.3,x*.97)*(1-smooth(u,14,62))*np.where(d[:,1]<y,1-smooth(y-d[:,1],6,52),1-smooth(d[:,1]-y,6,60))*(d[:,0]*sg>0)*smooth(d[:,2],600,700); d[:,1]+=o['drop']*w      # drop=px: from the side the corner of the mouth lies lower than head_front says, otherwise he smirks
            rep.append('%+.1f -> %+.1f'%((first-z)*s,(near()-z)*s))
        P2=reg.world(d); n1=normals(P2,T); mv=np.linalg.norm(P2-P,axis=1); f=smooth(mv,.02,.3)[:,None]; N=q['normal']+(n1-n0)*f; q.update(pos=np.where(mv[:,None]>1e-6,P2,P)/1000,normal=N/np.maximum(np.linalg.norm(N,axis=1),1e-9)[:,None]); print('corners of the mouth, depth against head_left in mm (- = too far back), right and left:',', '.join(rep),'moved by up to %.1f mm'%mv.max())
