"""Corners of the skull (short hair). Front, side and back picture fix the outline in the middle and at the sides, not the corners between them; those are seen by head_34 and head_rear only.
Every height is changed around its own middle, most at 45 degrees, not at all straight in front, behind and at the sides: the outlines from the front, the side and the back stay as they are.
driver.py: skull=dict(front=((rows),(mm)), back=((rows),(mm)) = how far the corner goes outwards (- = inwards), fill=(row from, row to, share) = dents between forehead and hair at the temples filled up to the outer envelope)
How to measure it: jason/r/s/skull.py and rearcam.py (outline row by row against head_34 and head_rear), hull.py (cross-sections with the outline rays of both pictures)"""
from surface import *

def section(d,t,y):
    o=[]
    for i,j in((0,1),(1,2),(2,0)): a,b=d[t[:,i]],d[t[:,j]]; k=(a[:,1]-y)*(b[:,1]-y)<0; w=((y-a[k,1])/(b[k,1]-a[k,1]))[:,None]; o.append(a[k]+(b[k]-a[k])*w)
    return np.concatenate(o)

def envelope(p):
    """outer envelope of points (x,z), counter-clockwise"""
    p=p[np.lexsort((p[:,1],p[:,0]))]
    def half(q):
        h=[]
        for a in q:
            while len(h)>1 and (h[-1][0]-h[-2][0])*(a[1]-h[-2][1])-(h[-1][1]-h[-2][1])*(a[0]-h[-2][0])<=0: h.pop()
            h.append(a)
        return h
    return np.array(half(p)[:-1]+half(p[::-1])[:-1])

def corners(reg,d,t):
    c=reg.c; o=c.skull; mm=abs(float(c.scale[0])); d=d.copy(); start=d.copy(); Y=np.arange(20,771,15.); F=np.linspace(-np.pi/2,np.pi/2,121); Z0=[]; R=[]; E=[]
    for y in Y:
        s=section(d,t,y); s=s[:,[0,2]]
        if len(s)<8: Z0.append(np.nan); R.append(np.full(121,np.nan)); E.append(np.full(121,np.nan)); continue
        a=np.abs(s[:,0]); z0=np.median(s[a>a.max()-6,1]) if y<395 else np.nan; Z0.append(z0); R.append(s); E.append(None)
    Z0=np.array(Z0); ok=np.isfinite(Z0); Z0=np.interp(Y,Y[ok],Z0[ok]).clip(500,610); Z0=np.convolve(np.pad(Z0,3,mode='edge'),np.ones(7)/7,'valid'); z0=np.interp(d[:,1],Y,Z0)
    if o.get('fill'):
        r0,r1,share=o['fill']; G=np.zeros((len(Y),121))
        for i,y in enumerate(Y):
            if not r0-60<y<r1+60 or len(R[i])<8: continue
            s=R[i]; s=np.concatenate([s,s*[-1,1]]); h=envelope(s); h=np.r_[h,h[:1]]-[0,Z0[i]]; q=np.column_stack([np.cos(F),np.sin(F)]); u=h[1:]-h[:-1]
            for k,v in enumerate(q):      # where the ray from the middle leaves the envelope
                e=v[0]*u[:,1]-v[1]*u[:,0]; e=np.where(np.abs(e)<1e-9,1e-9,e); r=(h[:-1,0]*u[:,1]-h[:-1,1]*u[:,0])/e; w=(h[:-1,0]*v[1]-h[:-1,1]*v[0])/e; m=(w>=-1e-6)&(w<=1+1e-6)&(r>0); G[i,k]=r[m].max() if m.any() else 0
        f=np.arctan2(d[:,2]-z0,np.abs(d[:,0])); r=np.hypot(d[:,0],d[:,2]-z0); iy=((d[:,1]-Y[0])/15).clip(0,len(Y)-1.001); a=iy.astype(int); w=iy-a; k=((f+np.pi/2)/np.pi*120).clip(0,119.999); b=k.astype(int); v=k-b; g=(G[a,b]*(1-v)+G[a,b+1]*v)*(1-w)+(G[a+1,b]*(1-v)+G[a+1,b+1]*v)*w; on=smooth(d[:,1],r0-40,r0)*(1-smooth(d[:,1],r1,r1+35))*smooth(f,.02,.18)*(1-smooth(f,1.0,1.25))*(g>0); n=1+share*on*(np.maximum(g/np.maximum(r,1),1)-1); n=np.where(r>120,n,1.); d[:,0]*=n; d[:,2]=z0+(d[:,2]-z0)*n; print('skull: dents at the temples filled by up to %.1f mm'%(np.abs(n-1)*r*mm).max())
    f=np.arctan2(d[:,2]-z0,np.abs(d[:,0])); r=np.hypot(d[:,0],d[:,2]-z0); w=np.sin(2*f)**2; q=np.where(f>0,np.interp(d[:,1],*o['front']),np.interp(d[:,1],*o['back']))*w/mm; n=np.where(r>90,1+q/np.maximum(r,1),1.); d[:,0]*=n; d[:,2]=z0+(d[:,2]-z0)*n
    print('skull: corners moved by %.1f .. %.1f mm; half width from the front changed by at most %.1f mm'%(q.min()*mm,q.max()*mm,max(abs(np.abs(d[np.abs(d[:,1]-y)<12,0]).max()-np.abs(start[np.abs(start[:,1]-y)<12,0]).max()) for y in range(80,700,30))*mm)); return d
