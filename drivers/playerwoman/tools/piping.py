"""Coloured piping along the top of the sleeves (player woman): drawn along the arm instead of read from the pictures.

Both body pictures see the top of the sleeve at a grazing angle: read from there the piping smears over the shoulder, runs in steps and appears twice. Here the leather is read
as if there were no piping (above the line: the leather below it, turned over), and the line is drawn on the surface where the pictures show it: so far below the upper edge of the sleeve, with the colour of the picture, interrupted where the picture interrupts it.

driver.py: piping=dict(first=138, width=2.6)      first: |x| in mm where the line begins at the seam of the shoulder; width in mm
"""
from surface import *
from costume import crossings,fill,gauss

def prepare(cfg,reg,o,q,t):
    O=cfg.piping if isinstance(cfg.piping,dict) else {}; w=cfg.world; x0=O.get('first',138.); X=np.arange(x0-8,w['wrist']+30,2.); sel=q[:,1]>w['shoulder']-150; G={}; rows={}; edge=w['armpit']+26
    for sg in(-1,1):
        lo,hi=crossings(q,t,0,1,X*sg,sel); za,zb=crossings(q,t,0,2,X*sg,sel); lo,hi,za,zb=(gauss(fill(v),9) for v in(lo,hi,za,zb)); i=int(np.argmin(abs(X-edge))); h=(hi-lo)/2; hz=(zb-za)/2; zc=(za+zb)/2
        for v in(h,hz,zc): v[:i]=v[i]
        for v in('front','back'):
            A=reg.body[v].data[...,:3].astype(float); top=fill(o.cols(X*sg,v)[:,1]); row=np.zeros(len(X)); s=np.zeros(len(X)); col=np.zeros((len(X),3))
            for k,x in enumerate(X*sg):
                c=int(np.rint(o.px(v,x))); r0=int(o.py(v,top[k])); S=A[r0:r0+34,c]; red=S[:,0]-S[:,1:].max(1); m=int(red.argmax()); u=np.arange(max(m-2,0),min(m+3,34)); g=np.maximum(red[u],1e-3); row[k]=r0+(g*u).sum()/g.sum(); s[k]=red[m]; col[k]=S[m]
            ok=(s>45)&(X>=x0); y=reg.inv(v,'body',np.interp(X,X[ok],row[ok])); d=gauss(top-y,7).clip(1); rows[sg,v]=np.interp(X,X[ok],row[ok]); a=np.arcsin(((h-d)/h).clip(-.2,.985)); a=a if v=='front' else np.pi-a
            G[sg,v]=(hi-h,h,zc,hz,a,gauss(ok*1.,.6)); print(f'piping {v} {sg:+d}: {ok.mean():.2f} of the arm, {d[::60].round(1).tolist()} mm below the edge, starts {X[ok][0]:.0f}, colour',np.median(col[ok],0).round().tolist()); G['col']=np.median(col[ok],0)
    G['X']=X; G['x0']=x0; G['rows']=rows; G['w']=O.get('width',2.6); cfg.piping_=G

class Without:
    """reads a body picture as if there were no piping: above the line the leather from below it, turned over"""
    def __init__(self,B,cfg,o,v): self.B=B; self.G=cfg.piping_; self.o=o; self.v=v
    def __getattr__(self,n): return getattr(self.__dict__['B'],n)
    def __call__(self,x,y):
        h=self.o.h(self.v,x); G=self.G; r=np.where(h>0,*(np.interp(abs(h),G['X'],G['rows'][s,self.v]) for s in(1,-1)))+3.5; return self.B(x,np.where((abs(h)>G['x0'])&(y<r)&(y>r-60),r+(r-y)*.7,y))

def without(cfg,o,B): return {v:Without(b,cfg,o,v) if v in('front','back') else b for v,b in B.items()}

def draw(cfg,c,p):
    """c colours, p points in mm -> colours with the clean line"""
    G=cfg.piping_; ax=np.abs(p[:,0]); k=np.nonzero((ax>G['x0']-14)&(p[:,1]>cfg.world['shoulder']-150))[0]
    if not len(k): return c
    c=np.array(c,float); C=c[k]; ex=np.maximum(C[:,0]-C[:,1:3].max(1)-3,0); skin=(C[:,1]>C[:,2]+14)&(C[:,1]>75); ex=np.where(skin,0,ex); C[:,0]-=ex; C*=(1-.3*smooth(ex,12,60))[:,None]
    for sg in(-1,1):
        s=p[k,0]*sg>0
        for v in('front','back'):
            yc,h,zc,hz,a,on=(np.interp(ax[k][s],G['X'],q) for q in G[sg,v]); t=np.arctan2((p[k][s,1]-yc)/h,(p[k][s,2]-zc)/hz); L=(t-a)*(h+hz)/2; b=G['w']/2; f=(1-smooth(abs(L),b*.8,b*1.35))*on*(1-smooth(C[s].mean(1),70,105)); D=C[s]*(1-.45*(1-smooth(abs(L),b,b*2.6))*on*(1-smooth(C[s].mean(1),70,105)))[:,None]; C[s]=D*(1-f[:,None])+G['col']*(.72+.42*np.cos((L/b*1.1).clip(-1.5,1.5)))[:,None]*f[:,None]
    c[k]=C; return c
