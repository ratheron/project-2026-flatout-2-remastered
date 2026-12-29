"""Puts a relief into the alpha of a picture that has none (DXT1 -> DXT5). The colour blocks stay as they are, bit for bit; the size on disk and in memory doubles.
Alpha: levels down to 256 pixels = fine heights, from 128 on = broad ones (8 times the range), the last level (1 x 1) = the code of the range, see shaders/relief.hlsli.
Pictures whose alpha is in use (gloss) only get the mark in their last level: same size, relief from their own brightness.
usage (as module): pack(area, name, out, metres, ...)  mark(area, name, out)"""
import struct, sys, numpy as np; from pathlib import Path; from PIL import Image; from dds import find, load; import hmap
def levels(b): h,w,n=struct.unpack_from('<2I',b,12)+struct.unpack_from('<I',b,28); return w,h,n,b[84:88].decode()
def fix3(col):
    """DXT5 has no three-colour blocks: swap the ends and point the pixels to the nearest of the four colours"""
    c0,c1=col[:,0].astype(np.uint32),col[:,1].astype(np.uint32); bad=np.nonzero(c0<c1)[0]
    if len(bad):
        e=lambda c: np.stack([(c>>11&31)*255/31,(c>>5&63)*255/63,(c&31)*255/31],-1); a,b=e(c0[bad]),e(c1[bad]); old=np.stack([a,b,(a+b)/2,a*0],1); new=np.stack([b,a,(2*b+a)/3,(b+2*a)/3],1); ix=col[bad,2].astype(np.uint32)|col[bad,3].astype(np.uint32)<<16; r=np.zeros(len(bad),np.uint32)
        for k in range(16): p=old[np.arange(len(bad)),ix>>(2*k)&3]; r|=(np.abs(new-p[:,None]).sum(-1).argmin(1).astype(np.uint32)<<(2*k))
        col[bad]=np.stack([c1[bad],c0[bad],r&0xffff,r>>16],1).astype(np.uint16)
    return col,len(bad)
def alpha_blocks(a):
    h,w=a.shape; H,W=max(4,(h+3)//4*4),max(4,(w+3)//4*4); a=np.pad(a,((0,H-h),(0,W-w)),'edge') if (H,W)!=(h,w) else a; B=a.reshape(H//4,4,W//4,4).transpose(0,2,1,3).reshape(-1,16).astype(np.int32); hi,lo=B.max(1),B.min(1); f=(hi[:,None]-B)*7/np.maximum(hi-lo,1)[:,None]; k=np.rint(f).astype(np.uint64); ix=np.where(k==0,0,np.where(k==7,1,k+1)).astype(np.uint64); bits=np.zeros(len(B),np.uint64)
    for i in range(16): bits|=ix[:,i]<<np.uint64(3*i)
    o=np.zeros((len(B),8),np.uint8); o[:,0]=hi; o[:,1]=lo; o[:,2:]=np.frombuffer(bits.astype('<u8').tobytes(),np.uint8).reshape(-1,8)[:,:6]; return o
def write(src,alphas,out):
    b=Path(src).read_bytes(); w,h,n,f=levels(b); assert f=='DXT1' and n==len(alphas),(f,n,len(alphas)); o=128; body=[]; bad=0
    for l in range(n):
        lw,lh=max(1,w>>l),max(1,h>>l); k=((lw+3)//4)*((lh+3)//4); col,c=fix3(np.frombuffer(b,'<u2',4*k,o).reshape(-1,4).copy()); o+=8*k; bad+=c if l==0 else 0; body.append(np.concatenate([alpha_blocks(alphas[l]),np.frombuffer(col.astype('<u2').tobytes(),np.uint8).reshape(-1,8)],1).tobytes())
    hd=bytearray(b[:128]); hd[84:88]=b'DXT5'; struct.pack_into('<I',hd,20,struct.unpack_from('<I',hd,20)[0]*2); Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_bytes(bytes(hd)+b''.join(body)); return bad
def half(a): return (a[::2,::2]+a[1::2,::2]+a[::2,1::2]+a[1::2,1::2])/4 if min(a.shape)>1 else (a.reshape(-1,2).mean(1).reshape((1,-1) if a.shape[0]==1 else (-1,1)) if max(a.shape)>1 else a)
def bands(H,gain):
    """gain per octave of size: 1-2, 2-4, 4-8, ... texels"""
    h,w=H.shape; F=np.fft.rfft2(H); out=np.zeros_like(F); prev=1.0; s=1.0
    for g in gain[:-1]: q=hmap.gauss(h,w,s); out+=F*(prev-q)*g; prev=q; s*=2
    out+=F*prev*gain[-1]; out[0,0]=0; return np.fft.irfft2(out,s=(h,w)).astype(np.float32)
def pack(area,name,out,metres,gain=(1,)*8,micro=.25,core=.8,detail=False,coarse=1.0,flat=None,cap=10,quiet=False,light=0,joints=None,limit=0,strips=False,lines=0):
    src=find(area,name); b=src.read_bytes(); w,h,n,f=levels(b); im=Image.open(f'tmp/tx/{area}_{name}.png').convert('RGB'); assert im.size==(w,h),(im.size,w,h); rgb=np.asarray(im).astype(np.float32)/255; H=hmap.height(rgb,np.load(f'tmp/nm/{area}_{name}.npz'),micro=micro,coarse=coarse,join=48*w/2048); cov=1 if not hasattr(flat,'cover') else flat.cover(H.shape); H=flat(H) if cov<1 else H; H=hmap.balance(H,tuple(g*cov**.5 for g in gain),core,True,cap,limit,lines)
    if strips: H=hmap.strips(H,8*w/2048)
    if joints: H,j0,j1,jk=hmap.joints(H,rows=slice(*[int(v*h) for v in joints])); print(f'  {name}: upright joints {j0:.2f} -> {j1:.2f} of the level ones (x{jk:.2f})')
    if flat is not None: H=flat(H,rgb) if flat.__code__.co_argcount>1 else flat(H)
    st=hmap.slope(H); H*=metres/w; g=hmap.gauss(h,w,12*w/2048); B=np.fft.irfft2(np.fft.rfft2(H)*g,s=(h,w)).astype(np.float32); S=H-B; need=2*max(np.percentile(np.abs(S),99.7),np.percentile(np.abs(B),99.8)/8)
    x=int(np.clip(np.ceil(np.log2(need/.01)/22.5*255),1,100 if detail else 88)); li=int(np.clip(round(light/.03),-2,1))+2; x+=(li-x)%4; x-=4*(x>(100 if detail else 88)); code=x if detail else 153+x; R=.01*2**(22.5*x/255); enc=lambda v,r: np.clip(np.rint((.5+.5*np.tanh(v/r*2*.98)/.98)*255),0,255) if False else np.clip(np.rint((.5+v/r)*255),0,255)
    A=[]; s_,b_=S,B
    for l in range(n):
        big=max(max(1,w>>l),max(1,h>>l)); A.append(enc(s_,R) if big>=256 else enc(b_,8*R)); s_,b_=half(s_),half(b_)
    A[-1][:]=code; bad=write(src,A,Path(out)/f'{name}.dds')
    if not quiet: print(f'{name} {w}x{h} tile {metres} m, slope {st:.2f}, fine range {R*100:.1f} cm (std {S.std()*100:.2f}), broad {B.std()*100:.1f} cm std, clipped {(np.abs(S)>R/2).mean()*100:.2f}/{(np.abs(B)>4*R).mean()*100:.2f} %, code {code}, blocks refitted {bad}, {b.__len__()/2**20:.1f} -> {(Path(out)/(name+".dds")).stat().st_size/2**20:.1f} MB')
def mark(area,name,out,gain=1):
    src=find(area,name); b=bytearray(src.read_bytes()); w,h,n,f=levels(b); assert f in('DXT3','DXT5'); p=len(b)-16
    want=128+sum(max(1,((w>>l)+3)//4)*max(1,((h>>l)+3)//4)*16 for l in range(n)); assert max(w,h)>>(n-1)==1,'no full set of levels'; print(name,w,h,f,n,'levels, size as expected',want==len(b)); p=want-16; v=16-gain; b[p:p+8]=bytes([v*17])*8 if f=='DXT3' else bytes([v*17]*2)+b'\0'*6; Path(out).mkdir(parents=True,exist_ok=True); (Path(out)/f'{name}.dds').write_bytes(b)
