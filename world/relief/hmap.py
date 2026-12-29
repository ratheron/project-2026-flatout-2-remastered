"""Height of a tiling texture from the predicted slopes (normals.py) and, for grains and thin cracks, from its own brightness. All periodic, in texels (height / texel)."""
import numpy as np; from PIL import Image
L=np.array([.3,.59,.11],np.float32)
def freq(h,w): return np.fft.fftfreq(h)[:,None],np.fft.rfftfreq(w)[None]
def integrate(s):
    h,w=s.shape[:2]; fy,fx=freq(h,w); a,b=2j*np.pi*fx,2j*np.pi*fy; d=(np.abs(a)**2+np.abs(b)**2); d[0,0]=1; F=(np.conj(a)*np.fft.rfft2(s[...,0])+np.conj(b)*np.fft.rfft2(s[...,1]))/d; F[0,0]=0; return F
def gauss(h,w,sig): fy,fx=freq(h,w); return np.exp(-2*np.pi**2*sig**2*(fx*fx+fy*fy))
def height(rgb,nz,join=48,micro=.6,msig=2.5,coarse=1.0):
    """rgb float 0..1 (h,w,3), nz the slopes. join = sigma in texels where the coarse pass takes over from the crops. -> height in texels"""
    h,w=rgb.shape[:2]; c,f=nz['coarse'].astype(np.float32),nz['fine'].astype(np.float32); g=gauss(h,w,join); H=integrate(c-c.mean((0,1)))*g*coarse+integrate(f-f.mean((0,1)))*(1-g)
    l=np.log(.06+rgb@L); lf=np.fft.rfft2(l); hp=np.fft.irfft2(lf*(gauss(h,w,.5)-gauss(h,w,msig)),s=(h,w)); hp=np.tanh(hp/(2.2*hp.std()))*2.2                   # grains and hairline cracks: bright stands out
    return np.fft.irfft2(H,s=(h,w)).astype(np.float32)+micro*hp.astype(np.float32)
def slope(H): return np.sqrt(((np.roll(H,-1,1)-H)**2+(np.roll(H,-1,0)-H)**2).mean())
def clay(H,sun=(-.5,-.6,.62),k=1):
    gx,gy=(np.roll(H,-1,1)-np.roll(H,1,1))/2*k,(np.roll(H,-1,0)-np.roll(H,1,0))/2*k; s=np.array(sun)/np.linalg.norm(sun); n=1/np.sqrt(1+gx*gx+gy*gy); return np.clip((-gx*s[0]-gy*s[1]+s[2])*n,0,1)
def octaves(H,n=10):
    h,w=H.shape; F=np.fft.rfft2(H); out=[]; prev=1.0; s=1.0
    for k in range(n-1): q=gauss(h,w,s); out.append(np.fft.irfft2(F*(prev-q),s=(h,w)).astype(np.float32)); prev=q; s*=2
    F=F*prev; F[0,0]=0; out.append(np.fft.irfft2(F,s=(h,w)).astype(np.float32)); return out
def level(b,k):
    """Lines that run through the whole picture (border between two walls in one picture, a ledge) at most k x as strong as the rest of the surface: else the one line eats the range and shows as a white ledge"""
    for ax in (1,0): p=np.median(b,ax,keepdims=True); r=b-p; q=np.sqrt((r*r).mean(ax,keepdims=True))+1e-9; m=np.median(q); r=r*np.minimum(1,2.5*m/q); b=r+np.tanh(p/(k*m))*k*m
    return b
def balance(H,target,core=.8,quiet=True,cap=10,limit=0,lines=0):
    """Every octave of size (1-2, 2-4, 4-8 ... texels) gets the wanted steepness (rms). Weak wobble is damped, clear edges and cracks stay (core)."""
    o=np.zeros_like(H); was=[]
    for b,t in zip(octaves(H,len(target)),target):
        if lines: b=level(b,lines)
        sd=b.std()+1e-9; was.append(slope(b)); c=b*b/(b*b+(core*sd)**2)*b if core else b; c=np.tanh(c/(limit*sd))*limit*sd if limit else c; c-=c.mean();        # limit: single deep cracks and edges not higher than limit x the rms, else they look drawn from afar
        o+=c*min(t/max(slope(c),1e-6),cap)      # cap: what is not there is not invented
    if not quiet: print('  steepness per octave before',*[f'{x:.3f}' for x in was])
    return o

def strips(H,size,most=2):
    """Pictures made of level strips: the normals sometimes hold a step at a strip border over a part of the width only (a lens-shaped bump, black on the wall). Forms larger than size texels: the median of the row stays, what departs from it is held under most x its median"""
    h,w=H.shape; b=np.fft.irfft2(np.fft.rfft2(H)*gauss(h,w,size),s=(h,w)).astype(np.float32); P=np.median(b,1,keepdims=True).astype(np.float32); r=b-P; m=most*np.median(np.abs(r))+1e-6; q=np.tanh(r/m)*m
    f=H-b; c=np.abs(r)>m; k=np.fft.irfft2(np.fft.rfft2(c.astype(np.float32))*gauss(h,w,size),s=(h,w)); k=np.clip(k*2,0,1); fm=2.5*f.std(); f=f*(1-k)+k*np.tanh(f/fm)*fm*.6        # the sharp edge of the bump sits in the fine part
    return f+P+q
def joint_depth(H,ax,r=8):
    c=np.ones(H.shape,bool)
    for k in range(1,r+1): c&=(H<=np.roll(H,k,ax))&(H<=np.roll(H,-k,ax))
    return (np.minimum(np.roll(H,r,ax),np.roll(H,-r,ax))-H)[c]
def joints(H,want=.9,r=8,rows=slice(None),most=3):
    """Brickwork: the normals give upright joints too little depth and balance() damps the weaker ones further. Raises what runs upright (waves along u, up to 64 texels long) until upright joints are want x as deep as the level ones; never more than most times"""
    h,w=H.shape; fy,fx=freq(h,w); F=np.fft.rfft2(H); q=fx*fx/np.maximum(fx*fx+fy*fy,1e-12)*(1-gauss(h,w,10)); X=np.fft.irfft2(F*q,s=(h,w)).astype(np.float32)
    dy=joint_depth(H[rows],0,r); t=np.median(dy[dy>0]); lev=np.percentile(dy[dy>t*.25],75); f=lambda k: (lambda d: np.percentile(d[d>t*.25],75))(joint_depth((H+k*X)[rows],1,r))/lev; a,b=0,most-1
    was=f(0)
    if was>=want: return H,was,was,1
    for _ in range(9): k=(a+b)/2; a,b=(k,b) if f(k)<want else (a,k)
    return H+k*X,was,f(k),1+k
