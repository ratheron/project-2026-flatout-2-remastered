"""DXT1 with dithering for smooth pictures (skies), on the CPU: every block takes the pair of end colours whose line passes closest to the block's mean colour,
then the rest is spread inside the block. Smooth gradients stay free of bands.
bc1.py test <png> <out.dds> | skies <width of the sides> <width of the top>   final/global~skybox~*.png -> dds/ with mips; faces that are the same picture become links"""
import sys, struct, itertools, numpy as np, torch
from pathlib import Path
from PIL import Image
torch.set_num_threads(10)
def q565(c): s=torch.tensor([31.,63.,31.]); return (c/255*s)
def un565(q): r,g,b=q.unbind(-1); r,g,b=r.long(),g.long(),b.long(); return torch.stack([(r<<3|r>>2),(g<<2|g>>4),(b<<3|b>>2)],-1).float()
FS=[[] for _ in range(16)]
for y in range(4):
    for x in range(4):
        n=[(x+1,y,7.),(x-1,y+1,3.),(x,y+1,5.),(x+1,y+1,1.)]; n=[(a,b,w) for a,b,w in n if 0<=a<4 and b<4]; FS[y*4+x]=[(b*4+a,w/16) for a,b,w in n]
CAND=torch.tensor(list(itertools.product((0,1),repeat=6)),dtype=torch.float32)
def blocks(B):
    """B [N,16,3] 0..255 -> 8 bytes per block"""
    N=B.shape[0]; m=B.mean(1); d=B-m[:,None]; C=d.transpose(1,2)@d+torch.eye(3)*1e-3; v=torch.ones(N,3)*torch.tensor([.3,.59,.11])
    for _ in range(6): v=(C@v[...,None])[...,0]; v=v/v.norm(dim=1,keepdim=True).clamp(min=1e-9)
    p=(d*v[:,None]).sum(2); lo,hi=p.min(1).values,p.max(1).values; a=(m+v*lo[:,None]).clamp(0,255); b=(m+v*hi[:,None]).clamp(0,255); qa,qb=q565(a),q565(b); swap=qa>qb; mn=torch.minimum(qa,qb); mx=torch.maximum(qa,qb); fl=torch.stack([qa.floor(),qb.floor()],1)      # each end rounds down or up in every channel
    top=torch.tensor([31.,63.,31.]); best=torch.full((N,),1e18); E0=torch.zeros(N,3); E1=torch.zeros(N,3)
    for c in CAND:
        e0=torch.minimum(fl[:,0]+c[:3],top); e1=torch.minimum(fl[:,1]+c[3:],top); u0,u1=un565(e0),un565(e1); L=u1-u0; l2=(L*L).sum(1).clamp(min=1e-6); t=((m-u0)*L).sum(1)/l2; o=((m-u0-L*t.clamp(0,1)[:,None])**2).sum(1)
        tp=((B-u0[:,None])*L[:,None]).sum(2)/l2[:,None]; tq=(tp*3).round().clamp(0,3)/3; e=((B-u0[:,None]-L[:,None]*tq[...,None])**2).sum(2).mean(1); cost=o*6+e; k=cost<best; best=torch.where(k,cost,best); E0=torch.where(k[:,None],e0,E0); E1=torch.where(k[:,None],e1,E1)
    code=lambda e: (e[:,0].long()<<11)|(e[:,1].long()<<5)|e[:,2].long(); c0,c1=code(E0),code(E1); sw=c0<c1; E0,E1=torch.where(sw[:,None],E1,E0),torch.where(sw[:,None],E0,E1); c0,c1=code(E0),code(E1); same=c0==c1
    u0,u1=un565(E0),un565(E1); pal=torch.stack([u0,u1,(2*u0+u1)/3,(u0+2*u1)/3],1); X=B.clone(); idx=torch.zeros(N,dtype=torch.long)
    for i in range(16):
        dd=((X[:,i,None]-pal)**2).sum(2); j=dd.argmin(1); j=torch.where(same,torch.zeros_like(j),j); er=(X[:,i]-pal[torch.arange(N),j]).clamp(-24,24); idx|=j<<(2*i)
        for n,w in FS[i]: X[:,n]+=er*w
    out=np.zeros(N,dtype=[("a","<u2"),("b","<u2"),("i","<u4")]); out["a"]=c0.numpy(); out["b"]=c1.numpy(); out["i"]=idx.numpy().astype(np.uint32); return out
def encode(a):
    h,w=a.shape[:2]; H,Wd=(h+3)//4*4,(w+3)//4*4; a=np.pad(a,((0,H-h),(0,Wd-w),(0,0)),mode="edge"); t=torch.from_numpy(a).float().reshape(H//4,4,Wd//4,4,3).permute(0,2,1,3,4).reshape(-1,16,3); return b"".join(blocks(p).tobytes() for p in t.split(65536))
lin=lambda x: np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4); enc=lambda x: np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055)
def half(a):
    h,w=a.shape[:2]; l=lin(a/255.); l=l.reshape(max(h//2,1),2 if h>1 else 1,max(w//2,1),2 if w>1 else 1,3).mean((1,3)); return (enc(l)*255).astype(np.float32)
def dds(a,mips=True):
    h,w=a.shape[:2]; M=[a.astype(np.float32)]
    while mips and max(M[-1].shape[:2])>1: M.append(half(M[-1]))
    P=[encode(m) for m in M]; hd=struct.pack("<4s7I44x2I4s5I5I",b"DDS ",124,0x1007|0x80000|(0x20000 if mips else 0),h,w,len(P[0]),0,len(P) if mips else 0,32,4,b"DXT1",0,0,0,0,0,0x1000|(0x400008 if mips else 0),0,0,0,0); assert len(hd)==128; return hd+b"".join(P)
if __name__=="__main__":
    if sys.argv[1]=="test": Path(sys.argv[3]).write_bytes(dds(np.asarray(Image.open(sys.argv[2]).convert("RGB")),False))
    else:
        import os
        W=Path(__file__).parent; O=W/"dds"; O.mkdir(exist_ok=True); done={}
        for f in sorted((W/"final").glob("global~skybox~*.png")):
            i=f.stat().st_ino; g=O/(f.stem+".dds")
            if g.exists() and g.stat().st_mtime>f.stat().st_mtime and len(sys.argv)<5: done.setdefault(i,g); continue
            tmp=g.with_suffix(".tmp"); tmp.unlink(missing_ok=True)
            if i in done: os.link(done[i],tmp)
            else:
                a=np.asarray(Image.open(f).convert("RGB")).astype(np.float32); s=int(sys.argv[3 if f.stem.endswith("_u") else 2])
                while a.shape[1]>s: a=half(a)
                tmp.write_bytes(dds(a))
            os.replace(tmp,g); done.setdefault(i,g); print(g.name,g.stat().st_size,flush=True)
