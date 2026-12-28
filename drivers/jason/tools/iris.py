"""A round iris where the front picture shows an angular one (the lower lid cuts it off straight, with a corner at both ends). Only the paint of the eyes, no point moves.

driver.py: round_iris={side:dict(iris=(x,y,r),pupil=(x,y,r))} in pixels of head_front, side 1 = right in the picture, -1 = left; build_driver.py: `import iris; iris.hook(cfg)` before eyeball.build.
eyeball.py stays as it is: it asks Look for the shape (unchanged here) and for the colour at a place of the picture; only the colour is another one.
- border: in every direction of the lower half the border of the picture is brought to the circle; the pattern between pupil and border is stretched with it, the highlights stay where they are
- the dark ring and its softness are measured at the sides, where the picture shows the true border, and are the same all round; where the lid lies over the border the picture has no ring
- pupil: a circle too, below the highlights
- the white keeps its colour; under the upper lid the lower half is mirrored, as in eyeball.py"""
import eyeball
from surface import *
from eyeball import read,depth

class Round(eyeball.Look):
    def __init__(self,cfg,plate,side,o):
        super().__init__(cfg,plate,side,o); m=cfg.round_iris[side]; self.X,self.Y,self.R=m['iris']; self.p=m['pupil']; self.o=o; P=plate.data; L=self.L; R=self.R
        a=self.A=np.arange(-30,211,2.); c,s=np.cos(np.radians(a))[:,None],np.sin(np.radians(a))[:,None]; r=np.arange(.78*R,1.16*R,.1)[None]; at=lambda q: read(L,self.X+q*c,self.Y+q*s)
        st=at(r+1.3)-at(r-1.3); e=r[0][st.argmax(1)]; top=smooth(s[:,0],-.12,.12); w=top*np.clip(st.max(1),0,60)+1e-3; e=np.array([np.median(e[np.abs(a-x)<=4]) for x in a]); k=np.exp(-((a[:,None]-a)/5.)**2)*w; e=(k*e).sum(1)/k.sum(1); self.edge=R+(e-R)*top
        D=depth(self.X+(self.edge-.5)*c[:,0],self.Y+(self.edge-.5)*s[:,0],self.line); self.lid=(1-smooth(D,1.2,3.5))*smooth(s[:,0],.3,.5)      # 1 = here not the iris ends but the lid begins
        # colour across the border where the picture shows it, from the white (-5 px) into the iris (9 px)
        d=self.d=np.arange(-5,9.1,.1); ok=(self.lid<.05)&(s[:,0]>.12); C=read(P,self.X+(self.edge[ok][:,None]-d)*c[ok],self.Y+(self.edge[ok][:,None]-d)*s[ok]); M=np.median(C,0); g=M@np.float32([.3,.59,.11]); i=np.nonzero((d>.5)&(d<4))[0]; i=i[g[i].argmin()]; self.d0=float(d[i]); self.dark=M[i]; t=np.clip((g[-1]-g)/(g[-1]-g[i]),0,1); t[:i]=1; t=np.minimum.accumulate(t); k=np.exp(-(np.arange(-20,21)/8.)**2); self.ring=np.convolve(np.pad(t,20,mode='edge'),k/k.sum(),'valid'); al=np.clip((g[:i+1].max()-g)/(g[:i+1].max()-g[i]),0,1); al[i:]=1; self.al=np.maximum.accumulate(al)
        far=np.maximum(self.edge,R)+4.5; x,y=self.X+far*c[:,0],self.Y+far*s[:,0]; w=smooth(depth(x,y,self.line),2.5,4.5); q=read(P,x,y)/np.maximum(self.patch(self.white,x,y),1.); k=np.exp(-((a[:,None]-a)/7.)**2)*w; self.tint=((k@q+.5)/(k.sum(1)[:,None]+.5)).clip(.8,1.15)      # the white beside the iris as bright as the picture has it
        x,y,q=self.p; u,v=np.meshgrid(np.arange(x-q,x+q,.5),np.arange(y+1.5,y+q-2,.5)); k=np.hypot(u-x,v-y)<q-2.5; c_=read(P,u[k],v[k]); l=c_.sum(1); self.black=np.median(c_[l<=np.quantile(l,.5)],0); print(f'eye {side:+d}: border of the iris in the picture {self.edge[top>.9].min():.1f} .. {self.edge[top>.9].max():.1f} px, now a circle of {R:.1f}; dark ring {self.d0:.1f} px inside, {self.dark.round()} beside {M[-1].round()}, pupil {self.black.round()}')
    def under(self,u,v):
        """colour of the iris in the lower half and at the sides, without white"""
        x,y=u-self.X,v-self.Y; r=np.maximum(np.hypot(x,y),1e-3); a=(np.degrees(np.arctan2(y,x))+90)%360-90; f=lambda w: np.interp(a,self.A,w); e,k,s=f(self.edge),f(self.lid),y/r; r0=self.R*(.53-.15*smooth(s,.35,.7)); end=e-3*k
        q=np.where(r>r0,r0+(r-r0)*(end-r0)/(self.R-r0),r); own=e-q; q=np.minimum(q,e-np.maximum(self.d0,3*k)); own=(e-q)*(1-k)+9*k; g=lambda d: np.interp(d,self.d,self.ring); c=mix(self.plate(self.X+x/r*q,self.Y+y/r*q),self.dark,((g(self.R-r)-g(own))/np.maximum(1-g(own),.25)).clip(-.4,1))
        px,py,pr=self.p; m=(1-smooth(np.hypot(u-px,v-py),pr-1.5,pr+1.5))*smooth(v-py,-.5,2.5); c0=self.plate(u,v); high=np.maximum(smooth(c0[:,2],45,90),smooth(c0[:,2]-c0[:,0],3,10)*smooth(pr+1-np.hypot(u-px,v-py),0,1.5))*(r<r0+1); return mix(mix(c,self.black,m),c0,high)
    def colour(self,u,v,front):
        u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float)); base=super().colour(u,v,front); r=np.hypot(u-self.X,v-self.Y); near=r<self.R+8
        if not near.any(): return base
        u,v,r,b=u[near],v[near],r[near],base[near]; f=np.broadcast_to(front,near.shape)[near]; s=(v-self.Y)/np.maximum(r,1e-3); an=(np.degrees(np.arctan2(v-self.Y,u-self.X))+90)%360-90; a=np.interp(self.R-r,self.d,self.al); white=self.patch(self.white,u,v)*np.stack([np.interp(an,self.A,self.tint[:,i]) for i in range(3)],-1); far=np.maximum(np.interp(an,self.A,self.edge),self.R)
        low=mix(mix(white,b,smooth(r-far,2.,4.8)),self.under(u,v),a)      # lower half and sides
        D=self.patch(self.D,u,v); k=1-(1-self.o['shade'])*(1-smooth(D,-1.5,6.)); top=mix(mix(white,self.under(u,2*self.Y-v)*k[:,None],a),self.plate(u,v),self.patch(self.see,u,v)*np.where(r<1.03*self.R,1,f))      # under the upper lid
        out=np.array(base,dtype=float); out[near]=mix(mix(top,b,smooth(r-self.R,2.,5.)),low,smooth(s,-.42,-.18)*smooth(r,1.,4.)+(v>self.Y)*(1-smooth(r,1.,4.))); return out

def hook(cfg):
    if getattr(cfg,'round_iris',None): eyeball.Look=Round
