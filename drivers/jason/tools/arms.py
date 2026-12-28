"""Skin of bare arms and hands (driver.py: arm_skin=dict(...), without it nothing changes).
costume.tone() lifts the skin of the body pictures to the painted neck. It measures at the neckline in the shade of the chin and leaves out everything brighter than 1.6 times that, so on the arms the
shaded skin became brighter than the lit skin: islands with hard edges. The arms of body_front have the tone of the neck already. So tone() leaves the arms alone, and here front and back picture go
to one tone (`tone` or the middle of the arms in body_front) with the light of both pictures laid evenly around the arm, weaker by `light`. Only the smooth part of the colour moves: veins, hairs and the edges of
the ink stay as they are, black ink, cloth and leather are left out. `seam`: along the upper and the lower edge of the arm the two pictures show the same tattoo at slightly different places; there both are moved
along the arm (at most `most` mm, each half) until the lines meet."""
from surface import *
TH=np.radians(np.arange(-90,91,3.)); ETH=(np.sin(TH)*.25+TH/(np.pi/2)*.75)*.955

def gauss(a,s,axis=0):
    k=int(3*s)+1; w=np.exp(-.5*(np.arange(-k,k+1)/s)**2); w/=w.sum(); return np.apply_along_axis(lambda v: np.convolve(np.pad(v,k,mode='edge'),w,'valid'),axis,a)

def isskin(c):
    """how much a colour is bare skin: neither ink nor flames nor cloth"""
    s=np.maximum(c.sum(-1),1); r,g=c[...,0]/s,c[...,1]/s; return smooth(s,150,230)*(1-smooth(np.abs(r-.447),.022,.045))*(1-smooth(np.abs(g-.316),.012,.026))

def tinted(c): return smooth((c[...,0]-c[...,2])/(c[...,0]+1),.17,.36)*smooth(c[...,0],58,96)      # 0 = black ink, leather, cloth

class Arms:
    def __init__(self,cfg,reg,o,XE,E,cuff):
        self.a=a=dict(dict(tone=None,light=.5,seam=True,most=9.,start=20.,flat=(11.,4.)),**cfg.arm_skin); self.reg,self.o,self.XE,self.E,self.cuff=reg,o,XE,E,cuff; self.X=X=np.arange(XE[0],cuff+7,2.); self.shift={}
        xx,ee=np.meshgrid(X,ETH,indexing='ij'); C={k:self.raw(*k,xx,ee) for k in E}; K={k:isskin(v) for k,v in C.items()}; K={k:v*(gauss(gauss(v,1.2),1.2,1)>.72) for k,v in K.items()}
        q=np.concatenate([C['front',s][K['front',s]>.6] for s in(-1,1)]); self.tone=np.median(q,0) if a['tone'] is None else np.array(a['tone'],float); print('arms: skin of body_front',np.median(q,0).round(),'back',np.median(np.concatenate([C['back',s][K['back',s]>.6] for s in(-1,1)]),0).round(),'-> tone',self.tone.round())
        sm=lambda v,k,s: gauss(gauss(v*k[...,None],s[0]),s[1],1); self.S={}; self.hem={(s,up): max(float(X[np.nonzero(tinted(C[v,s][:,j].mean(1))>.5)[0][0]]) for v in('front','back')) for s in(-1,1) for up,j in((-1,slice(1,8)),(1,slice(-8,-1)))}; self.hands={}
        j_=(X>cuff-24)&(X<cuff-8); self.band={s:min((1-tinted(C[v,s][j_])).mean() for v in('front','back'))>.85 for s in(-1,1)}; print('arms: wrist band right, left',self.band[-1],self.band[1])
        for k in E:
            n=d=0
            for f,w in((1,1.),(2.5,.03),(7,.0008)): s=(a['flat'][0]*f,a['flat'][1]*f); n=n+w*sm(C[k],K[k],s); d=d+w*sm(np.ones_like(C[k]),K[k],s)
            self.S[k]=n/np.maximum(d,1e-9)
        self.G={}; self.edge={}
        for s in(-1,1):
            # once around the arm: front from below to above, then the back from above to below
            R=np.concatenate([self.S['front',s],self.S['back',s][:,-2:0:-1]],1)/self.tone; m=R.shape[1]; R=np.tile(R,(1,3,1)); R=gauss(gauss(R,8.,1),22.)[:,m:2*m]; L=1+(R-1)*a['light']; n=len(ETH); T={'front':L[:,:n],'back':np.concatenate([L[:,:1],L[:,:n-2:-1]],1)}
            for v in('front','back'): self.G[v,s]=(self.tone*T[v]/np.maximum(self.S[v,s],20)).clip(.6,1.8); self.edge[v,s]=T[v][-6:].mean(0)
            print('arm',s,'hem below and above',self.hem[s,-1],self.hem[s,1],'mm; gain front',np.percentile(self.G['front',s],[2,50,98]).round(2),'back',np.percentile(self.G['back',s],[2,50,98]).round(2))
        if a['seam']: self.meet()
    def raw(self,v,s,ax,e): lo,hi=(np.interp(ax,self.XE,self.E[v,s][i]) for i in(0,1)); return self.reg.body[v](self.o.px(v,ax*s),self.o.py(v,(lo+hi)/2+(hi-lo)/2*e))
    def at(self,A,ax,e):
        """value of a map (place on the arm, height) between its points"""
        i=((ax-self.X[0])/2).clip(0,len(self.X)-1.001); j=np.interp(e,ETH,np.arange(len(ETH))).clip(0,len(ETH)-1.001); a,b=i.astype(int),j.astype(int); i,j=(i-a)[...,None],(j-b)[...,None]; return (A[a,b]*(1-j)+A[a,b+1]*j)*(1-i)+(A[a+1,b]*(1-j)+A[a+1,b+1]*j)*i
    def gain(self,c,g): return c*(1+(g-1)*tinted(c)[...,None])
    def place(self,v,s,ax,e):
        """where the picture is read: along the arm a little to the side near the edges"""
        x=ax
        for up in((-1,1) if self.shift else ()): x=x+(.5 if v=='front' else -.5)*np.interp(ax,self.X,self.shift[s,up])*smooth(e*up,.25,.9)
        return x
    def at_wrist(self,WR,v,s,a,p,e):
        """the same for the last centimetres of the arm and for the hand inside it (tools/grip.py): e by the place around the arm, so that both move alike"""
        y=WR.row(v,s,a,p)[0]; U,lo,hi=WR.A[s,v]; lo,hi=np.interp(a,U,lo),np.interp(a,U,hi); e_=((y-(lo+hi)/2)/np.maximum((hi-lo)/2,1)).clip(-1,1); return self.place(v,s,a,e+(e_-e)*smooth(a,self.cuff-62,self.cuff-46))
    def behind_hem(self,x,e): t=(e+1)/2; h=lambda s: self.hem[s,-1]*(1-t)+self.hem[s,1]*t; m=np.where(x<0,h(-1),h(1)); return smooth(np.abs(x),m+3,m+25)
    def skin(self,v,x,e,c):
        """colour c, read for the places x (+ = his left arm), in the common tone"""
        g=np.ones((len(x),3))
        for s in(-1,1): k=x*s>0; g[k]=self.at(self.G[v,s],x[k]*s,e[k])
        return self.gain(c,g)
    def look(self,v,s,ax,e): return self.gain(self.raw(v,s,self.place(v,s,ax,e),e),self.at(self.G[v,s],ax,e))
    def hand(self,v,s,start,end,Y,l,h):
        """the smooth part of the colour of a hand in its picture, over place and height"""
        U=np.arange(start-6,end-2,3.); f=np.linspace(.03,.97,40); uu,ff=np.meshgrid(U,f,indexing='ij'); y=np.interp(uu,Y,l)+ff*(np.interp(uu,Y,h)-np.interp(uu,Y,l)); c=self.reg.body[v](self.o.px(v,uu*s),self.o.py(v,y)); k=isskin(c); k*=gauss(gauss(k,1.),1.,1)>.6; n=d=0
        for z,w in((1,1.),(3,.02)): q=lambda a: gauss(gauss(a,6.5*z),8.*z,1); n=n+w*q(c*k[...,None]); d=d+w*q(np.repeat(k[...,None],3,2))
        S=n/np.maximum(d,1e-9); L=1+(S/self.tone-1)*self.a.get('hand_light',.35); self.hands[v,s]=(U,S,L,Y,l,h); print('hand',s,v,'skin',np.median(c[k>.6],0).round() if (k>.6).any() else None,'gain',np.percentile(self.tone*L/S,[2,50,98]).round(2))
    def picture(self,v):
        """the hands of picture v in the common tone, read by pixels (fingers and nails, tools/grip.py)"""
        def P(x,y):
            u=self.o.h(v,x); c=np.zeros((len(u),3),np.float32)
            for s in(-1,1):
                k=u*s>0
                if k.any(): c[k]=self.handskin(v,s,u[k]*s,np.asarray(self.reg.inv(v,'body',y[k])),np.full(k.sum(),1e4),np.zeros(k.sum()),self.reg.body[v](x[k],y[k]))
            return c
        return P
    def handskin(self,v,s,u,row,a,e,c):
        """u, row = place in the picture (mm), a = place on the model: at the wrist the light of the arm goes over into that of the hand"""
        U,S,L,Y,l,h=self.hands[v,s]; f=(row-np.interp(u,Y,l))/np.maximum(np.interp(u,Y,h)-np.interp(u,Y,l),1); i=((u-U[0])/3).clip(0,len(U)-1.001); j=((f-.03)/.94*39).clip(0,38.999); p,q=i.astype(int),j.astype(int); i,j=(i-p)[:,None],(j-q)[:,None]; r=lambda A:(A[p,q]*(1-j)+A[p,q+1]*j)*(1-i)+(A[p+1,q]*(1-j)+A[p+1,q+1]*j)*i
        T=np.column_stack([np.interp(e,ETH,self.edge[v,s][:,k]) for k in range(3)]); T=mix(T,r(L),smooth(a,self.cuff-4,self.cuff+45)); c=self.gain(c,(self.tone*T/np.maximum(r(S),20)).clip(.65,1.6)); g=self.a.get('crease',.5); q=(c.sum(-1)/(self.tone*T).sum(-1)).clip(.12,1); c=self.gain(c,np.repeat(np.where(q<1,q**(g-1),1.)[:,None],3,1))      # creases of the fist lie on the open fingers: softer, along one curve without a limit
        if not self.band[s]: return c
        l=c.sum(-1)[:,None]; w=.85*smooth((c[:,0]-c[:,2])/(c[:,0]+1),.17,.36)*(1-smooth(a,self.cuff+12,self.cuff+42)); return c+(self.tone*T*l/(self.tone*T).sum(-1)[:,None]-c)*w[:,None]      # skin in the shade of the wrist band: dark, but not orange
    def meet(self):
        X=self.X; most=self.a['most']; D=np.arange(-2*most,2*most+.1,1.5)
        for s in(-1,1):
            for up in(-1,1):
                F={}
                for v in('front','back'): c=np.mean([self.gain(self.raw(v,s,X,np.full(len(X),up*e)),self.at(self.G[v,s],X,np.full(len(X),up*e))) for e in(.86,.89,.92,.95)],0); l=c.sum(-1)/self.tone.sum(); F[v]=np.column_stack([l,2*(c[:,0]-c[:,1])/self.tone[0]])
                on=X>self.hem[s,up]+self.a['start']; q=lambda v,x: np.column_stack([np.interp(x,X,F[v][:,i]) for i in(0,1)]); cost=np.stack([np.minimum(((q('front',X+d/2)-q('back',X-d/2))**2).sum(1),.5)*on for d in D],1); pen=(np.abs(D[:,None]-D[None])/2.)**2*.03; pen[np.abs(D[:,None]-D[None])>1.6]=9; J=cost[0]+(D!=0)*9.; B=[]
                for i in range(1,len(X)): Q=J[:,None]+pen; b=Q.argmin(0); B.append(b); J=Q[b,np.arange(len(D))]+cost[i]+.002*(D/most)**2
                k=[int(J.argmin())]
                for b in B[::-1]: k.append(int(b[k[-1]]))
                u=gauss(D[np.array(k[::-1])],3.)*smooth(X,self.hem[s,up]+4,self.hem[s,up]+self.a['start']+10)*smooth(self.cuff-X,0,16); self.shift[s,up]=u; r=lambda u: float(np.sqrt(((q('front',X+u/2)-q('back',X-u/2))[on]**2).mean())); print('arm',s,'above' if up>0 else 'below','pictures apart by',np.percentile(u,[2,50,98]).round(1),'mm; difference at the edge',round(r(0*u),3),'->',round(r(u),3))
