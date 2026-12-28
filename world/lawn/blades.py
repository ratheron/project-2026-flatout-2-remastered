# A lawn seen from above, rendered blade by blade: every blade stands on the ground, leans a little and gets lighter towards its tip; higher
# parts cover lower ones, so the gaps are dark roots and no blade lies loose. Seamless. px = pixels of the picture per centimetre.
import numpy as np, sys
from PIL import Image
import lawn
from lawn import N,R,O,load,blur
SS=2; M=N*SS
def render(px,seed,dens=2.1,height=6.5,width=0.5,lean=0.62):
    r=np.random.default_rng(seed); p=px*SS; area=(M/p)**2; n=int(area*dens*1.0)
    # tufts: blades stand in small groups that lean apart
    m=int(np.sqrt(n/7)); nt=m*m; c=M/m; tx=(np.arange(nt)%m+r.uniform(0,1,nt))*c; ty=(np.arange(nt)//m+r.uniform(0,1,nt))*c; t=np.arange(n)%nt; ang=r.uniform(0,2*np.pi,n); off=r.uniform(0,1,n)**0.5*c*0.75
    x=tx[t]+np.cos(ang)*off; y=ty[t]+np.sin(ang)*off
    a=ang+r.normal(0,0.8,n); h=height*r.normal(1,0.2,n).clip(0.5,1.5); le=lean*r.normal(1,0.35,n).clip(0.15,1.9); w=width*r.uniform(0.7,1.25,n)*p; b=r.normal(0,1,n); curl=r.normal(0,0.35,n)
    lum=np.full(M*M,0.10,np.float32); steps=int(max(18,height*p*lean*1.5))
    for i in range(steps):                                       # from the root to the tip: later (higher) parts cover earlier ones
        z=(i+0.5)/steps; d=h*le*p*(0.35*z+0.65*z*z); an=a+curl*z; cx=x+np.cos(an)*d; cy=y+np.sin(an)*d
        half=w/2*np.minimum(1,(1-z)*2.6)**0.8; k=max(1,int(np.ceil(half.max())))
        for s in range(-k,k+1):                                   # across the blade: a light edge and a darker one, like a fold
            on=np.abs(s)<=half+0.3; q=s/np.maximum(half,0.5)
            v=(0.2+0.66*z**0.8)*(1+0.2*b*z)*(1+0.2*q*np.sin(an-0.9))
            ix=np.round(cx-np.sin(an)*s).astype(np.int64)%M; iy=np.round(cy+np.cos(an)*s).astype(np.int64)%M
            lum[(iy*M+ix)[on]]=v[on]
    a=lum.reshape(M,M); return a.reshape(N,SS,N,SS).mean((1,3))
def make(track,px,seed,contrast,patch=0.6,**kw):
    o=load(R+f'work/original/data/tracks/{track}/textures/sdm_terrain_grass.dds')[...,0]; g=np.asarray(Image.fromarray(o).resize((N,N),Image.BICUBIC))
    low=blur(g,48); low=g.mean()+(low-low.mean())*patch; L=render(px,seed,**kw); L=L-blur(L,60); L/=L.std(); L=np.where(L<0,1.9*np.tanh(L/1.9),2.6*np.tanh(L/2.6))
    x=low+L*contrast; 
    for _ in range(3): x=np.clip(x+g.mean()-np.clip(x,0,255).mean(),0,255)
    a=load(R+f'assets/data/tracks/{track}/textures/sdm_terrain_grass.dds')[...,3]; a2=np.empty(N*N,np.float32)
    a2[np.argsort((x+np.random.default_rng(1).random(x.shape)).ravel())]=np.sort(a.ravel()); a2=a2.reshape(N,N)
    Image.fromarray(np.dstack([x,x,x,a2]).round().astype(np.uint8),'RGBA').save(O+f'{track}_b.png'); print(track,x.mean().round(1),x.std().round(1),flush=True); return x
# The canal has a lawn of the same kind; its settings were not kept.
if __name__=='__main__':
    from PIL import ImageDraw,ImageFont
    f=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',28); W=Image.new('RGB',(3*1290,2*730)); d=ImageDraw.Draw(W)
    q=dict(stunt=make('stunt',2048/1200,3,42,dens=0.62,height=13,width=1.15,lean=0.75),arena=make('arena',2048/600,4,50,patch=0.3,dens=0.95,height=11.5,width=0.95,lean=0.75))
    T=dict(stunt=(0.16,0.80,0.33),arena=(0.42,0.36,0.10)); V=dict(stunt=(0.55,0.9),arena=(1.1,1.8))
    for i,t in enumerate(q):
        x=q[t]; c=np.repeat(np.repeat(x[:360,:640],2,0),2,1)
        for j,(n,im) in enumerate((('straight down, 2x',np.clip(c[...,None]*np.array(T[t]),0,255).astype(np.uint8)),('close',lawn.view(x,rep=V[t][0],W=1280,H=720,tint=T[t])),('from the car',lawn.view(x,rep=V[t][1]*3,W=1280,H=720,tint=T[t])))):
            W.paste(Image.fromarray(im),(j*1290,i*730)); d.rectangle((j*1290+8,i*730+8,j*1290+420,i*730+50),fill=(0,0,0)); d.text((j*1290+18,i*730+9),f'{t}: {n}',font=f,fill='white')
    W.save(O+'blades.jpg',quality=90)
