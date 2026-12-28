"""Brings the light and dark contrast of the three grass grounds up to the original's, level by level, without more flicker than today's picture.  lawnfix.py <from variant> <to variant> [key=value ...] [track]
 Brightness of a level = wide light (as it is) + a x middle grain (the original's own, 0.6 to 5 texels) + b x fine grain (blades or single texels). For each level the b with the allowed flicker and the a with
 the original's contrast are looked for on the picture as the screen shows it (lawnstd.st). Colour, alpha, wide light and mean stay."""
import sys,numpy as np; from pathlib import Path; from lawnstd import *; sys.path.insert(0,str(Path.home()/"fo2work/world26")); import bc1; bc1.FS=[[] for _ in range(16)]; from tuft import enc; import struct,tempfile,os;     # no dither inside the blocks: it would flicker
from scipy.ndimage import gaussian_filter as gf0, zoom, maximum_filter as maxf
def B(a,s,m): return gf0(a*m,s,mode='wrap')/(gf0(m,s,mode='wrap')+1e-4)
def grassmask(y):
    n=y.shape[0]; g=lambda a,s: gf0(a,s,mode='wrap'); x=np.arange(n)[None,:].repeat(n,0); w=np.clip((338-x)/10+.5,0,1); t=np.clip((174-g(y,1.8))/9,0,1)*(x>300)*(x<402); t=g(maxf(t,5,mode='wrap'),1.); return np.clip(g(np.maximum(w,t),.8),0,1)
def back(raw,part,s):                                  # what the card gets: one level coded and read again
    h=bytearray(raw[:128]); struct.pack_into('<II',h,12,s,s); struct.pack_into('<I',h,28,1); f=tempfile.NamedTemporaryFile(delete=False,suffix='.dds'); f.write(bytes(h)+part); f.close(); X=levels(f.name)[1][0]; os.unlink(f.name); return X[...,:3]
def scale(m,s): n=m.shape[0]; return m if s==n else (zoom(m,s/n,order=1,mode='grid-wrap',grid_mode=True).clip(0,1) if s>n else m.reshape(s,n//s,s,n//s).mean((1,3)))
def go(t,f,src,dst,p):
    r=Path(f'data/tracks/{t}/textures/{f}.dds'); A=levels(O/r)[1]; raw=(P/src/r).read_bytes(); N=levels(P/src/r)[1]; oL,tL,nL=L_('orig',r),L_('today',r),[np.dstack([l[...,:3],np.full(l.shape[:2],255.,np.float32)]) for l in N]
    y0=A[0][...,:3]@Yv; n0=y0.shape[0]; m0=grassmask(y0) if t=='nascar' else np.ones((n0,n0)); g=grass(A[0][...,:3]) if t=='nascar' else np.ones((n0,n0),np.float32); out=[]; off=128
    for k,I in enumerate(N):
        size=max(1,(I.shape[0]+3)//4)*max(1,(I.shape[1]+3)//4)*16; own=raw[off:off+size]; off+=size; s=I.shape[0]; rho=n0/s
        if s<p['small']: out.append(own); continue
        M=mask(g,rho,n0); so,fo=(st(oL,rho,n0,M)[i] for i in (0,2)); tf=st(tL,rho,n0,M)[2]*(p['tfl'] if s>n0 else 1.); ft=tf*p['fl']; want=so*(p['top'] if s>n0 else 1.); m=scale(m0,s); y=I[...,:3]@Yv; J=A[k-(len(N)-len(A))][...,:3]@Yv if s<=n0 else None
        e=max(s/n0,1.); lo=B(y,p['wide']*e,m)
        if J is None: q=y0-B(y0,p['wide'],m0); q=B(y0,p['tmid'],m0)-B(y0,p['wide'],m0); q=zoom(q,s//n0,order=3,mode='grid-wrap',grid_mode=True); hi=y-B(y,p['tmid']*e,m)
        L=list(nL); T_=I if J is None else A[k-(len(N)-len(A))]; mn=(T_[...,:3]*m[...,None]).sum((0,1))/m.sum();     # far levels: the original's own mean
        
        def pic(a,b):
            F=lo+a*q+b*hi; X=I[...,:3]*(np.clip(F,2,None)/np.clip(y,2,None))[...,None]
            for _ in range(4): X=X.clip(0,255); X=X*(1+(mn/((X*m[...,None]).sum((0,1))/m.sum())-1)); 
            return X.clip(0,255)*m[...,None]+I[...,:3]*(1-m[...,None])
        def see(X): L[k]=np.dstack([X,np.full(X.shape[:2],255.)]).astype(np.float32); return st(L,rho,n0,M)
        def solve(mid,lim,a,b):
            nonlocal q,hi
            if J is not None: q=B(J,mid,m)-B(J,p['wide'],m); hi=J-B(J,mid,m)
            for _ in range(p['it']):
                v=see(pic(a,b))
                if v[2]>lim: b=b*max(.6,(lim/v[2])**1.3)
                elif v[2]<lim*.98 and b<p['bmax']: b=min(max(b,.02)*min(1.35,(lim/v[2])),p['bmax'])
                a=float(np.clip(max(a,.05)*np.clip(goal/v[0],.7,1.4)**1.2,.0,p['amax'] if J is not None else p['tmax']))
            return a,b
        if J is None and p['soft']:                   # close up: the drawn blades themselves, a little softer and stronger, plus some of the original's own grain
            best=None
            for sg in np.arange(.25,1.15,.08):
                w=B(y,sg,m); c=1.
                def soft(c): d=c*(w-lo)+p['soft']*q; T_=p['tail']; return lo+(np.where(d>0,T_*np.tanh(d/T_),d) if T_ else d)      # tail: no single light tufts
                def picc(c):
                    F=soft(c); X=I[...,:3]*(np.clip(F,2,None)/np.clip(y,2,None))[...,None]
                    for _ in range(4): X=X.clip(0,255); X=X*(1+(mn/((X*m[...,None]).sum((0,1))/m.sum())-1))
                    return X.clip(0,255)*m[...,None]+I[...,:3]*(1-m[...,None])
                for _ in range(4): v=see(picc(c)); c=float(np.clip(c*np.clip(want/v[0],.7,1.4)**1.3,.3,4))
                part=enc(np.dstack([picc(c),I[...,3]]).astype(np.float32)); v=see(back(raw,part,s)); best=(part,c,sg,v)
                if v[2]<=tf*.995: break
            part,c,sg,v=best; out.append(part); print(f'{t} {s}: blades x{c:.2f} softened {sg:.2f} px, std {v[0]/so:.2f} flicker {v[2]/fo:.2f} (limit {tf/fo:.2f}) mean {v[3]:.1f}',flush=True); continue
        lim=ft; goal=want; mid=p['mid']; a,b=1.,.6
        for rep in range(9):
            if J is None and p['ta']: a,b=p['ta'],p['tb']                # close up: fixed shares of the original's grain and of the blades
            else: a,b=solve(mid,lim,a,b)
            part=enc(np.dstack([pic(a,b),I[...,3]]).astype(np.float32)); v=see(back(raw,part,s)); ok=v[2]<=tf*.995 and abs(v[0]/want-1)<.03
            if ok or (J is None and p['ta']): break
            goal*=float(np.clip(want/v[0],.93,1.07)); 
            if v[2]>tf*.995:
                if b<.06 and J is not None: mid+=.06
                else: lim*=max(.85,ft/v[2])
        out.append(part); print(f'{t} {s}: mid {mid:.2f} a {a:.2f} b {b:.2f} std {v[0]/so:.2f} flicker {v[2]/fo:.2f} (today {tf/fo:.2f}) mean {v[3]:.1f}',flush=True)
    b_=raw[:128]+b''.join(out); assert len(b_)==len(raw); d=P/dst/r; d.parent.mkdir(parents=True,exist_ok=True); d.write_bytes(b_)
if __name__=='__main__':
    p=dict(mid=.6,tmid=.4,tmax=3.,tfl=1.,soft=0.,ta=0.,tb=.6,tail=0.,wide=5.,fl=.97,top=.95,small=128,amax=3.,bmax=1.3,it=7); p.update({k:(int(v) if k in('it','small') else float(v)) for k,v in (a.split('=') for a in sys.argv[3:] if '=' in a)}); only=[a for a in sys.argv[3:] if '=' not in a]
    for t,f in (('nascar','sdm_side_grass'),('stunt','sdm_terrain_grass'),('arena','sdm_terrain_grass')):
        if not only or t in only: go(t,f,sys.argv[1],sys.argv[2],p)
