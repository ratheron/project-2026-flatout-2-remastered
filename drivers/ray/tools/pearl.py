"""Single round curls on the outline of curly hair (Ray): found in the pictures, cut out one by one for the cards of mane.curls."""
import numpy as np
from PIL import Image,ImageFilter

def find(name,pictures,views=('front','34','left','back','rear'),radii=range(8,16)):
    """-> [(picture, column, row, radius, score, direction away from the hair in radians)], best first"""
    from skin import matte,soft
    ang=np.linspace(0,2*np.pi,33)[:-1]; out=[]; op=lambda m,s,f: np.asarray(Image.fromarray((m*255).astype('uint8')).filter(f(s))).astype(float)/255
    for v in views:
        m=matte(name,v); S=m.shape[0]; b=(m>.5).astype(np.float32); core=op(op(b,41,ImageFilter.MinFilter),41,ImageFilter.MaxFilter); Y,X=np.nonzero((b>0)&(core<.5)); k=(X>30)&(X<S-31)&(Y>30)&(Y<S-31); X,Y=X[k],Y[k]; ring=lambda r: np.stack([b[np.rint(Y+r*np.sin(a)).astype(int),np.rint(X+r*np.cos(a)).astype(int)] for a in ang],1)
        free=np.stack([1-ring(r+4).mean(1) for r in radii]); q=np.stack([ring(r).mean(1) for r in radii])*2+free; i=q.argmax(0); s=q.max(0); fr=free[i,np.arange(len(X))]; P=pictures[v]; g=soft(m,14.); gy,gx=np.gradient(g); used=[]
        for j in np.argsort(-s):
            if s[j]<2.35 or len(used)>=40: break
            x,y=int(X[j]),int(Y[j]); c=P[y-9:y+10,x-9:x+10].reshape(-1,3).mean(0)
            if fr[j]<.45 or c[0]-c[2]>22 or c.sum()>270 or any((x-u[1])**2+(y-u[2])**2<22**2 for u in used): continue
            used.append((v,x,y,int(radii[i[j]]),float(s[j]),float(np.arctan2(-gy[y,x],-gx[y,x]))))
        out+=used
    return sorted(out,key=lambda u:-u[4])
