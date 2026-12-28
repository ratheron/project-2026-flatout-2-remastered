"""lawnstd.py variants... : light and dark contrast (std of the brightness), flicker and mean of the three grass grounds as on the screen, relative to the original; for the Speedway only the grass. Bands: all | without patches larger than 16 texels"""
import sys; from plants import *; from scipy.ndimage import gaussian_filter as gf, maximum_filter as maxf; T=H/'fdet/ground'; RHO=(.25,.35,.5,.7,1.,1.41,2.,4.)
def L_(v,r): L=levels({'orig':O,'today':T}.get(v,P/v)/r)[1]; return [np.dstack([l[...,:3],np.full(l.shape[:2],255.,np.float32)]) for l in L]
def grass(o0):
    n=o0.shape[0]; y=o0@Yv; x=np.arange(n)[None,:].repeat(n,0); return ((x<322)&(x>6)).astype(np.float32)
def view(L,rho,n0,dx=0.,N=640): return draw(L,rho,n0,dx,N)[0]@Yv
def mask(a,rho,n0,N=640):
    X,Y=np.meshgrid(np.arange(N)-N/2,np.arange(N)-N/2); c,s=np.cos(.31),np.sin(.31); x,y=(X*c-Y*s)*rho/n0+.5,(X*s+Y*c)*rho/n0+.5; return bil(a[...,None],x,y)[...,0]>.98
def st(L,rho,n0,M):
    p=view(L,rho,n0); q=view(L,rho,n0,-.5); f=np.fft.rfftfreq(q.shape[1]); b=np.fft.irfft(np.fft.rfft(q,axis=1)*np.exp(2j*np.pi*f*.5),q.shape[1],axis=1); k=M.copy(); k[:8]=k[-8:]=False; k[:,:8]=k[:,-8:]=False
    w=k.astype(float); s=16/rho; lo=gf(p*w,s)/np.maximum(gf(w,s),1e-3); return p[k].std(),(p-lo)[k].std(),np.abs(p-b)[k].mean(),p[k].mean()
if __name__=='__main__':
    vs=sys.argv[1:]
    for t,f in (('stunt','sdm_terrain_grass'),('arena','sdm_terrain_grass'),('nascar','sdm_side_grass')):
        r=Path(f'data/tracks/{t}/textures/{f}.dds'); V={v:L_(v,r) for v in ['orig','today']+vs if v in('orig','today') or (P/v/r).exists()}; o0=V['orig'][0][...,:3]; g=grass(o0) if t=='nascar' else np.ones(o0.shape[:2],np.float32)
        for rho in RHO:
            M=mask(g,rho,512); S={v:st(L,rho,512,M) for v,L in V.items()}; a=S['orig']; print(f'{t:6s} {rho:4g} orig std {a[0]:4.1f} fine {a[1]:4.1f} fl {a[2]:4.1f} mean {a[3]:5.1f} | '+' | '.join(f'{v} std {s[0]/a[0]:.2f} fine {s[1]/a[1]:.2f} fl {s[2]/a[2]:.2f} mean {s[3]-a[3]:+.1f}' for v,s in S.items() if v!='orig'))
