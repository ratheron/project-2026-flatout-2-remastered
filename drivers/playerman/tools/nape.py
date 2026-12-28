"""Outline of the neck behind the ear: one line from the hairline to the collar.
Head and neck are fitted for themselves; at the seam below the ear the outline ran in, out and in again (1.6 mm, his right side), seen from diagonally in front and behind.

driver.py: nape_line=dict(rows=(558,510)): heights in mm (world) between which the outline becomes one curve. Per side and per direction behind the ear the outline of head and neck together is measured, the target runs
from the point and slope at the upper height to the point and slope at the lower one. Head and neck get the same way to go, so no gap opens between them."""
from surface import *

def line(model,reg):
    o=reg.c.nape_line; y1,y0=o['rows']; I=[i for i,(n,_) in enumerate(model.parts) if n in('Portrait','Neck')]; P=[model.parts[i][1]['pos']*1000 for i in I]; T=[model.parts[i][1]['tris'] for i in I]; k=np.cumsum([0]+[len(p) for p in P]); p=np.concatenate(P).astype(float); t=np.concatenate([a+b for a,b in zip(T,k)]); old=p.copy()
    A=np.arange(0.,81.,5.); Y=np.arange(y0-16,y1+16.1,2.); e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); m=(old[e,1].max(1)>Y[0])&(old[e,1].min(1)<Y[-1]); e=e[m]; g=np.radians(A); zc=o.get('centre',-20.); g3=np.exp(-np.arange(-6,7)**2/2/3.**2); g3/=g3.sum()
    def outline(sg):
        """reach of the section at every height (where the edges cross it) in every direction"""
        u,v=p[e[:,0]],p[e[:,1]]; H=np.zeros((len(Y),len(A)))
        for i,h in enumerate(Y):
            k_=(u[:,1]-h)*(v[:,1]-h)<=0; a_,b_=u[k_],v[k_]; f=((h-a_[:,1])/np.where(np.abs(b_[:,1]-a_[:,1])<1e-6,1,b_[:,1]-a_[:,1])).clip(0,1)[:,None]; q=a_+(b_-a_)*f; q=q[q[:,0]*sg>25]; H[i]=(q[:,:1]*sg*np.cos(g)-(q[:,2:]-zc)*np.sin(g)).max(0)
        return H
    for sg in(-1,1):
        a_=lambda H,y: np.array([np.polyfit(Y[np.abs(Y-y)<7],H[np.abs(Y-y)<7,a],1) for a in range(len(A))]); H=outline(sg); top,low=a_(H,y1),a_(H,y0); L=y1-y0; u=((Y-y0)/L).clip(0,1)[:,None]; v1,v0=np.polyval(top.T,y1),np.polyval(low.T,y0); G=(2*u**3-3*u**2+1)*v0+(u**3-2*u**2+u)*L*low[:,0]+(-2*u**3+3*u**2)*v1+(u**3-u**2)*L*top[:,0]; edge=smooth(Y,y0-2,y0+5)*(1-smooth(Y,y1-5,y1+2)); first=(G-H)*edge[:,None]
        for it in range(5):
            D=((G-outline(sg))*edge[:,None]).clip(-3,3)*.7; D=np.stack([np.convolve(np.pad(r,6,mode='edge'),g3,'valid') for r in D])
            x,y,z=p.T; a=np.degrees(np.arctan2(-(z-zc),np.abs(x)+1e-6)); r=np.hypot(x,z-zc); fy=((y-Y[0])/2.).clip(0,len(Y)-1.001); fa=(a/5.).clip(0,len(A)-1.001); i,j=fy.astype(int),fa.astype(int); fy,fa=fy-i,fa-j; w=lambda F: F[i,j]*(1-fy)*(1-fa)+F[i+1,j]*fy*(1-fa)+F[i,j+1]*(1-fy)*fa+F[i+1,j+1]*fy*fa
            mv=w(D)*smooth(a,*o.get('side',(-4.,10.)))*(1-smooth(a,62,82))*smooth(r/np.maximum(w(G),1),.6,.85)*(x*sg>25); p[:,0]+=np.sign(x)*mv*np.cos(np.radians(a)); p[:,2]-=mv*np.sin(np.radians(a))
        b=np.abs(A-30).argmin(); last=(G-outline(sg))*edge[:,None]; print('neck: outline behind the ear,','right' if sg<0 else 'left','side, 30 degrees, curve minus model by height',[(int(h),round(float(q),1),round(float(l),1)) for h,q,l in zip(Y[8:-6:2],first[8:-6:2,b],last[8:-6:2,b])],'left over between 10 and 60 degrees',np.abs(last[:,2:13]).max().round(1))
    # light: the normals turn as far as the surface did, over the seam too
    _,w=np.unique(np.round(old,2),axis=0,return_inverse=True); w=w.ravel(); f=lambda q: normals(np.stack([np.bincount(w,q[:,c])/np.bincount(w) for c in range(3)],1),w[t])[w]; dn=f(p)-f(old); near=np.abs(p-old).max(1); near=np.maximum(near,0)
    hit=np.unique(t[(near[t]>.02).any(1)])
    for i,a,b in zip(I,k,k[1:]):
        n,q=model.parts[i]; q=dict(q,pos=(p[a:b]/1000).astype(q['pos'].dtype)); z=np.zeros(len(p)); z[hit]=1; q['normal']=unit(q['normal']+dn[a:b]*z[a:b,None]); model.parts[i]=(n,q)
    print('neck: moved by up to',np.linalg.norm(p-old,axis=1).max().round(1),'mm')
