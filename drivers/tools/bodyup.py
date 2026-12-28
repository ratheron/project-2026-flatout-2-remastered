"""On the lab: the body pictures four times larger with SeedVR2, in tiles; low frequencies (colour, light) stay those of the picture. Saved three times as large.
usage: bodyup.py tiles|join <dir> name...      <dir>/in/<name>.png -> <dir>/out/<name>.png"""
import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
P,T,S=32,512,4
def load(d,n): a=np.asarray(Image.open(d/"in"/(n+".png")).convert("RGB")); h,w=a.shape[:2]; return np.pad(a,((0,-h%T),(0,-w%T),(0,0)),mode="edge"),h,w      # whole tiles
def boxes(a):
    bg=a[0,0].astype(int)
    for y in range(0,a.shape[0],T):
        for x in range(0,a.shape[1],T):
            if (np.abs(a[y:y+T,x:x+T].astype(int)-bg).max(-1)>16).mean()>.002: yield y,x
def tiles(d,N):
    o=d/"tiles"; o.mkdir(exist_ok=True)
    for n in N:
        a,_,_=load(d,n); q=np.pad(a,((P,P),(P,P),(0,0)),mode="reflect")
        for y,x in boxes(a):
            if not (d/"tiles_out"/f"{n}__{y}_{x}.png").exists(): Image.fromarray(q[y:y+T+2*P,x:x+T+2*P]).save(o/f"{n}__{y}_{x}.png")
    print(len(list(o.glob("*.png"))),"tiles")
def blur(a,s):
    import torch, torch.nn.functional as F
    t=torch.from_numpy(a).permute(2,0,1)[None]; k=int(3*s)+1; w=torch.exp(-.5*(torch.arange(-k,k+1)/s)**2); w=(w/w.sum()).float()
    for v in(w[None,None,:,None],w[None,None,None]): t=F.conv2d(F.pad(t,(0,0,k,k) if v.shape[2]>1 else (k,k,0,0),mode="replicate"),v.expand(3,1,*v.shape[2:]),groups=3)
    return t[0].permute(1,2,0).numpy()
def join(d,N):
    (d/"out").mkdir(exist_ok=True)
    for n in N:
        a,h0,w0=load(d,n); h,w=a.shape[:2]; Q=P*S; up=np.asarray(Image.fromarray(a).resize((w*S,h*S),Image.BICUBIC)).astype(np.float32); acc=np.zeros((h*S+2*Q,w*S+2*Q,3),np.float32); ws=np.zeros(acc.shape[:2]+(1,),np.float32); R=16*S
        for y,x in boxes(a):
            im=Image.open(d/"tiles_out"/f"{n}__{y}_{x}.png").convert("RGB"); want=(T+2*P)*S; b=np.asarray(im if im.size==(want,want) else im.resize((want,want),Image.LANCZOS)).astype(np.float32); q=Q-R//2; b=b[q:-q,q:-q]; r=np.minimum(1,np.minimum(np.arange(len(b))+.5,len(b)-np.arange(len(b))-.5)/R); m=(r[:,None]*r[None])[...,None].astype(np.float32); y0,x0=y*S+q,x*S+q; acc[y0:y0+len(b),x0:x0+len(b)]+=b*m; ws[y0:y0+len(b),x0:x0+len(b)]+=m
        acc=acc[Q:-Q,Q:-Q]; ws=ws[Q:-Q,Q:-Q]; o=np.where(ws>1e-3,acc/np.maximum(ws,1e-3),up); k=np.minimum(ws,1); o=o*k+up*(1-k); o=o-blur(o,10.)+blur(up,10.); im=Image.fromarray((o[:h0*S,:w0*S]+.5).clip(0,255).astype(np.uint8)).resize((w0*3,h0*3),Image.LANCZOS); im.save(d/"out"/(n+".png"),compress_level=2); print("joined",n,im.size,"mean difference to the picture %.1f"%np.abs(o-up).mean(),flush=True)
if __name__=="__main__": {"tiles":tiles,"join":join}[sys.argv[1]](Path(sys.argv[2]),sys.argv[3:])
