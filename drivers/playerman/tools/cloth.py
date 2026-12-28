"""Tone of the dark cloth of the jacket as in the head pictures, with their weave.

The pictures show the cloth equally bright from all sides. On the model the light of the game comes from the front above, so collar and back came out nearly black. The painted cloth gets lighter by the part that the light takes away there.
Inserts of leather on the shoulders (body pictures) are twice as bright as the cloth: `leather` keeps that share of the difference. The shoulder ring next to the collar comes from the body pictures, five times coarser than the head pictures: it gets the weave of head_back.
driver.py: cloth=dict(even=.9, leather=.6, weave=.8). Hook: Atlas.paint calls atlas.after(points, directions, colours); costume.build sets it."""
from surface import *
from PIL import Image

def weave(cfg):
    """light and dark of the threads without the shade of the folds, from the flat middle of the collar in head_back"""
    from skin import fblur
    y0,y1,x0,x1=cfg.cloth.get('patch',(1010,1130,500,750)); a=np.asarray(Image.open(Path(cfg.root)/'head_back.png').convert('RGB')).astype(np.float32).mean(-1); b=fblur(a,7.); q=((a-b)/np.maximum(b,12.))[y0:y1,x0:x1]; return np.clip(q,-.7,1.2)

def start(model,cfg,threads=False):
    o=getattr(cfg,'cloth',None); model.atlas.after=None
    if not o: return
    hem=cfg.world['hem']; C0=cfg.collar[0]; nz=cfg.world.get('neckz',0.); k=abs(float(np.ravel(cfg.scale)[0])); W=weave(cfg) if threads else None; tile=lambda i,n: np.abs((i%(2*n-2))-(n-1))      # to and fro, without an edge
    def look(u,v):
        h,w=W.shape; u,v=u/k,v/k; i,j=np.floor(u),np.floor(v); a,b=u-i,v-j; g=lambda y,x: W[tile(y,h).astype(int),tile(x,w).astype(int)]; return (g(j,i)*(1-a)+g(j,i+1)*a)*(1-b)+(g(j+1,i)*(1-a)+g(j+1,i+1)*a)*b
    def after(p,n,c):
        c=c[:,:3].astype(np.float64); L=c.mean(1); dark=(1-smooth(L,85,125))*(1-smooth(np.ptp(c,axis=1)/np.maximum(L,20),.28,.45))*smooth(p[:,1],hem-1,hem+5)
        top=smooth(p[:,1],C0-95,C0-60); to=np.where(L>40,40+(L-40)*(1-(1-o.get('leather',.6))*top),L)
        light=.62+.38*np.clip(.85*n[:,2]+.45*n[:,1],0,1); g=(1.17/light**.42)**o.get('even',.9)
        if W is not None:
            a=n**4; a/=a.sum(1,keepdims=True); x,y,z=p.T; t=look(x,y)*a[:,2]+look(z,y)*a[:,0]+look(x,z)*a[:,1]; r=np.hypot(x,z-nz); w=smooth(np.degrees(np.arctan2(np.abs(x),z-nz)),50,75)*(1-smooth(r,92,112))*o.get('weave',.8); g=g*(1+t*w)
        lea=smooth(L,42,62)*top; g=g*(1+(o.get('shoulder',1.)-1)*top*smooth(n[:,2],-.15,.3)) if threads is False else g; m=1+(to/np.maximum(L,1)*(g*(1-lea)+lea)-1)*dark; return c*m[:,None]
    model.atlas.after=after
