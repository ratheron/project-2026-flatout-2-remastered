"""mips.py <orig dds> <mod dds> <sheet>: every mip level of both, same size side by side: contrast, colour, share of solid texels"""
import sys,struct,numpy as np; from pathlib import Path; from PIL import Image, ImageDraw
def levels(p):
    b=Path(p).read_bytes(); h,w=struct.unpack_from('<II',b,12); n=max(1,struct.unpack_from('<I',b,28)[0]); cc=b[84:88]; o=128; L=[]
    if cc not in (b'DXT1',b'DXT3',b'DXT5'): raise SystemExit(f'{p} {cc}')
    bs=8 if cc==b'DXT1' else 16
    for i in range(n):
        W,H=max(1,w>>i),max(1,h>>i); bw,bh=(W+3)//4,(H+3)//4; d=np.frombuffer(b,np.uint8,bw*bh*bs,o).reshape(-1,bs); o+=bw*bh*bs; c=d[:,-8:]; e=c[:,:4].copy().view('<u2').astype(np.int32)
        def rgb(v): r,g,q=v>>11,(v>>5)&63,v&31; return np.stack([(r<<3)|(r>>2),(g<<2)|(g>>4),(q<<3)|(q>>2)],-1).astype(np.float32)
        a,z=rgb(e[:,0]),rgb(e[:,1]); four=(e[:,0]>e[:,1])|(bs==16); P=np.stack([a,z,np.where(four[:,None],(2*a+z)/3,(a+z)/2),np.where(four[:,None],(a+2*z)/3,0)],1); x=c[:,4:].copy().view('<u4')[:,0]
        k=np.stack([(x>>(2*j))&3 for j in range(16)],1); C=np.take_along_axis(P,k[...,None].astype(np.int64),1); A=np.where((k==3)&~four[:,None],0,255).astype(np.float32)
        if cc==b'DXT3': u=d[:,:8].copy().view('<u8')[:,0]; A=np.stack([((u>>np.uint64(4*j))&np.uint64(15)).astype(np.float32)*17 for j in range(16)],1)
        if cc==b'DXT5':
            s=d[:,:2].astype(np.float32); u=np.concatenate([d[:,2:8],np.zeros((len(d),2),np.uint8)],1).copy().view('<u8')[:,0]; j=np.stack([((u>>np.uint64(3*t))&np.uint64(7)).astype(np.int64) for t in range(16)],1); g=s[:,:1]>s[:,1:]
            T8=np.concatenate([s]+[((7-t)*s[:,:1]+t*s[:,1:])/7 for t in range(1,7)],1); T6=np.concatenate([s]+[((5-t)*s[:,:1]+t*s[:,1:])/5 for t in range(1,5)]+[np.zeros((len(s),1)),np.full((len(s),1),255.)],1); A=np.take_along_axis(np.where(g,T8,T6),j,1)
        I=np.concatenate([C,A[...,None]],-1).reshape(bh,bw,4,4,4).transpose(0,2,1,3,4).reshape(bh*4,bw*4,4)[:H,:W]; L.append(I)
    return cc.decode(),L
def stat(I):
    y=I[...,:3]@np.array([.299,.587,.114],np.float32); m=I[...,3]>127; d=np.abs(4*y-np.roll(y,1,0)-np.roll(y,-1,0)-np.roll(y,1,1)-np.roll(y,-1,1)); s=m&np.roll(m,1,0)&np.roll(m,-1,0)&np.roll(m,1,1)&np.roll(m,-1,1)
    if s.sum()<8: return None
    return dict(mean=y[m].mean(),std=y[m].std(),lap=d[s].mean(),cov=m.mean(),rgb=I[m][:,:3].mean(0).round().astype(int).tolist(),p99=np.percentile(y[m],99),p5=np.percentile(y[m],5),soft=((I[...,3]>16)&(I[...,3]<240)).mean())
if __name__=='__main__':
    ca,A=levels(sys.argv[1]); cb,B=levels(sys.argv[2]); print(ca,A[0].shape,len(A),'|',cb,B[0].shape,len(B))
    for I in B:
        J=[x for x in A if x.shape==I.shape]
        for t,q in (('orig',J[0] if J else None),('mod ',I)):
            if q is not None and (s:=stat(q)): print(f"{q.shape[0]:5d} {t} mean {s['mean']:5.1f} std {s['std']:5.1f} lap {s['lap']:5.1f} p5 {s['p5']:5.1f} p99 {s['p99']:5.1f} solid {100*s['cov']:5.1f}% soft {100*s['soft']:4.1f}% rgb {s['rgb']}")
