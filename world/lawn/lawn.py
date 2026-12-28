# A regular short lawn for the grey grass textures of stunt, arena and canal: the short crisp blades of the derby grass, smaller and laid
# in all directions, with the original's own light and dark patches, brightness and shine. Seamless.
# usage: python world/lawn/blades.py (that is the version in the package; this file has the helpers and the first idea). Needs assets/ and work/original/ of the four tracks.
import numpy as np, sys
from pathlib import Path
from PIL import Image
R=str(Path(__file__).resolve().parents[2]).replace('\\','/')+'/'; O=R+'work/lawn/'; N=2048; Path(O).mkdir(parents=True,exist_ok=True)
def load(p): return np.asarray(Image.open(p).convert('RGBA')).astype(np.float32)
def blur(a,s):                                                  # periodic gaussian
    f=np.fft.fftfreq(a.shape[0])[:,None]; g=np.fft.fftfreq(a.shape[1])[None,:]
    return np.fft.ifft2(np.fft.fft2(a)*np.exp(-2*(np.pi*s)**2*(f*f+g*g))).real.astype(np.float32)
def shrink(a,k): return a.reshape(a.shape[0]//k,k,a.shape[1]//k,k).mean((1,3))
def lawn(k,seed):                                               # k: how much smaller the blades get
    s=shrink(load(R+'assets/data/tracks/derby/textures/dm_grass.dds')[...,0],k); n=s.shape[0]; s=s-blur(s,n/40); s/=np.sqrt(blur(s*s,n/30))+4     # even: no patches that repeat
    r=np.random.default_rng(seed); out=None; w=None
    for i in range(6):                                          # six layers, turned and shifted, swapped along soft random borders
        t=np.rot90(s,i%4); t=t[:,::-1] if i&1 else t; t=np.tile(np.roll(t,tuple(r.integers(0,n,2)),(0,1)),(k,k))
        m=blur(r.standard_normal((N,N)).astype(np.float32),26); m/=m.std()
        out=t if out is None else np.where(m>w,t,out); w=m if w is None else np.maximum(w,m)
    return out
def make(track,k,seed,contrast):
    o=load(R+f'work/original/data/tracks/{track}/textures/sdm_terrain_grass.dds'); g=np.asarray(Image.fromarray(o[...,0]).resize((N,N),Image.BICUBIC))
    low=blur(g,40); L=lawn(k,seed); L=L/L.std(); L=np.tanh(L*0.75)/0.6
    x=low+L*contrast; x+=g.mean()-np.clip(x,0,255).mean(); x=np.clip(x,0,255)
    a=load(R+f'assets/data/tracks/{track}/textures/sdm_terrain_grass.dds')[...,3]       # the same amount of shine, on the light blades
    a2=np.empty(N*N,np.float32); a2[np.argsort((x+np.random.default_rng(1).random(x.shape)).ravel())]=np.sort(a.ravel()); a2=a2.reshape(N,N)
    im=np.dstack([x,x,x,a2]).round().astype(np.uint8); Image.fromarray(im,'RGBA').save(O+f'{track}_k{k}.png'); print(track,k,x.mean().round(1),x.std().round(1),a2.mean().round(1)); return x
def view(x,rep=3.0,h=0.32,W=900,H=620,tint=(0.16,0.80,0.33)):   # a look across the ground, supersampled
    S=3; ys,xs=np.mgrid[0:H*S,0:W*S].astype(np.float32); ys=(ys/S)/H; xs=(xs/S)/W-0.5; d=h/(ys*0.9+0.12); u=xs*d*2.2*rep/2+0.3; v=d*rep/2
    n=x.shape[0]; a=v*n; b=u*n; i=np.floor(a).astype(int); j=np.floor(b).astype(int); fa=a-i; fb=b-j; p=(x[i%n,j%n]*(1-fb)+x[i%n,(j+1)%n]*fb)*(1-fa)+(x[(i+1)%n,j%n]*(1-fb)+x[(i+1)%n,(j+1)%n]*fb)*fa; p=p.reshape(H,S,W,S).mean((1,3)); return np.clip(p[...,None]*np.array(tint)*1.05,0,255).astype(np.uint8)
if __name__=='__main__':
    from PIL import ImageDraw,ImageFont
    f=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',28); T=['stunt','arena','canal']; C=dict(stunt=44,arena=44,canal=34)
    K=[2,4]; sheet=Image.new('RGB',(4*910,3*630)); d=ImageDraw.Draw(sheet)
    for j,t in enumerate(T):
        q=[('original',load(R+f'work/original/data/tracks/{t}/textures/sdm_terrain_grass.dds')[...,0]),('first version',load(R+f'assets/data/tracks/{t}/textures/sdm_terrain_grass.dds')[...,0])]+[(f'new, blades 1/{k}',make(t,k,7+j,C[t])) for k in K]
        for i,(n,x) in enumerate(q): sheet.paste(Image.fromarray(view(x)),(i*910,j*630)); d.rectangle((i*910+8,j*630+8,i*910+330,j*630+48),fill=(0,0,0)); d.text((i*910+16,j*630+8),f'{t}: {n}',font=f,fill='white')
    sheet.save(O+'preview.jpg',quality=90)
