"""The five large font pictures of the game itself (zoom_platform.bfs: 7936x7936 and the like, 191 MB in memory on every track, about a quarter used) packed tightly. Blocks of 4x4 pixels are copied as they are, so every letter keeps its bytes; only the places in the .abc tables change.
Around every letter 8 pixels stay as they were (the card reads a little past the edge of a letter when it filters): what lies there in the old picture is copied, and no other letter comes nearer. Empty blocks are the empty block of the old picture.
The new files get names of their own (OWN + old name) and a fonts.bed that asks for them: a font mod that brings only a picture, made for the game's table, can then never be read with ours.
usage: fonts.py folder-with-the-old-fonts-and-fonts.bed out-folder      (both hold data/global/fonts)"""
import re,sys,struct,hashlib,numpy as np; from pathlib import Path
S,O=(Path(a)/'data/global/fonts' for a in sys.argv[1:3]); O.mkdir(parents=True,exist_ok=True); A=B=0; M,GAP=2,8; OWN='p2026_'; bed=(S/'fonts.bed').read_bytes().decode('latin1')
# md5 of the fonts the package was made from. Another one: the game has new fonts
MADE_FROM={'hud_numbers.abc':'59571e7e75a06293e9d208dd6291b630',
           'hud_numbers.dds':'fcacf2a908c80ef345e244b9c7c1e91f',
           'tradegothic_lt_bugbear_14.abc':'a5d00ccc7de86f0204db13c7a4483046',
           'tradegothic_lt_bugbear_14.dds':'b545c11b7113f4c9361a0014c49df99e',
           'tradegothic_lt_bugbear_14_hud.abc':'a5d00ccc7de86f0204db13c7a4483046',
           'tradegothic_lt_bugbear_14_hud.dds':'53c6ebbff8e547f9339b517603338760',
           'tradegothic_lt_bugbear_16.abc':'188b23b86d655469fbceb6494d4ae8a0',
           'tradegothic_lt_bugbear_16.dds':'2b4f03c6ea65682c50d5652974553f64',
           'tradegothic_lt_bugbear_20.abc':'a4f69f7984252c1cb2977fcbf6ed1dd5',
           'tradegothic_lt_bugbear_20.dds':'4e5252d8b4130f3e7c32613e582f37e8'}
for k,v in MADE_FROM.items():
    if hashlib.md5((S/k).read_bytes()).hexdigest()!=v: print(f'NEW FONT IN THE GAME: {k} is not the file the package was made from, test every language again')
def alphas(bl):      # alpha of DXT5 blocks, n x 4 x 4
    k=bl.reshape(-1,16); a0,a1=k[:,0].astype(int),k[:,1].astype(int); T=np.zeros((len(k),8),int); T[:,0],T[:,1]=a0,a1; m=a0>a1
    for i in range(1,7): T[:,i+1]=((7-i)*a0+i*a1)//7
    for i in range(1,5): T[:,i+1]=np.where(m,T[:,i+1],((5-i)*a0+i*a1)//5)
    T[:,6]=np.where(m,T[:,6],0); T[:,7]=np.where(m,T[:,7],255); bits=sum(k[:,2+i].astype(np.uint64)<<np.uint64(8*i) for i in range(6)); return np.take_along_axis(T,np.stack([(bits>>np.uint64(3*i))&np.uint64(7) for i in range(16)],1).astype(int),1).reshape(-1,4,4)
def pack(R,W):      # rectangles in blocks, highest first, lowest free place of a skyline
    sky=np.zeros(W,int); P={}
    for (w,h,k) in sorted(R,key=lambda r:(-r[1],-r[0],r[2])): v=np.lib.stride_tricks.sliding_window_view(sky,w).max(1); x=int(v.argmin()); y=int(v[x]); P[k]=(x,y); sky[x:x+w]=y+h
    return P,int(sky.max())
for n in ('hud_numbers','tradegothic_lt_bugbear_14','tradegothic_lt_bugbear_14_hud','tradegothic_lt_bugbear_16','tradegothic_lt_bugbear_20'):
    t=(S/(n+'.abc')).read_bytes(); d=(S/(n+'.dds')).read_bytes(); h,w=struct.unpack_from('<2I',d,12); assert d[84:88]==b'DXT5' and w%4==h%4==0 and len(d)>=128+w*h; bl=np.frombuffer(d,np.uint8,w*h,128).reshape(h//4,w//4,16)
    last=struct.unpack_from('<H',t,20)[0]; p=22+2*(last+1); cnt=struct.unpack_from('<I',t,p)[0]; q=p+4; assert len(t)-q==cnt*24; g=np.frombuffer(t,'<f4,<f4,<f4,<f4,<i2,<i2,<i2,<i2',cnt,q); px=np.stack([g[f'f{i}'] for i in range(4)],1).astype(np.float64)*[w,h,w,h]; r=px.round().astype(int)
    u,k=np.unique(bl.reshape(-1,16),axis=0,return_counts=True); empty=u[k.argmax()]; assert not alphas(empty).any(); ink=alphas(bl).reshape(h//4,w//4,4,4).transpose(0,2,1,3).reshape(h,w)>0
    U={}; at=[]      # copied area in blocks -> empty blocks to add on each side
    for x in r:
        near=ink[max(x[1]-GAP,0):x[3]+GAP,max(x[0]-GAP,0):x[2]+GAP].sum()>ink[x[1]:x[3],x[0]:x[2]].sum(); m=GAP if near else M; a=(max((x[0]-m)//4,0),max((x[1]-m)//4,0),min(-(-(x[2]+m)//4),w//4),min(-(-(x[3]+m)//4),h//4)); at.append(a)
        if a in U: continue
        i=np.argwhere(ink[a[1]*4:a[3]*4,a[0]*4:a[2]*4]); H,W_=(a[3]-a[1])*4,(a[2]-a[0])*4; side=(0,0,0,0) if not len(i) else tuple(max(0,-(-(GAP-M-v)//4)) for v in (i[:,1].min(),i[:,0].min(),W_-1-i[:,1].max(),H-1-i[:,0].max())); U[a]=side
    R=[(a[2]-a[0]+s[0]+s[2],a[3]-a[1]+s[1]+s[3],a) for a,s in U.items()]; area=sum(x[0]*x[1] for x in R); best=None; mw=max(x[0] for x in R)
    for W in range(-(-max(mw,int(area**.5*.7))//64)*64,int(area**.5*1.7)+64,64):
        P,Hh=pack(R,W); Hh=-(-Hh//4)*4
        if W<=2048 and Hh<=2048 and (best is None or W*Hh<best[0]): best=(W*Hh,W,Hh,P)
    _,W,H,P=best; out=np.tile(empty,(H,W,1)); nt=bytearray(t)
    for a,s in U.items(): x,y=P[a]; x+=s[0]; y+=s[1]; out[y:y+a[3]-a[1],x:x+a[2]-a[0]]=bl[a[1]:a[3],a[0]:a[2]]
    for i,a in enumerate(at): x,y=P[a]; dx,dy=(x+U[a][0]-a[0])*4,(y+U[a][1]-a[1])*4; struct.pack_into('<4f',nt,q+i*24,(px[i,0]+dx)/(W*4),(px[i,1]+dy)/(H*4),(px[i,2]+dx)/(W*4),(px[i,3]+dy)/(H*4))
    hd=bytearray(d[:128]); struct.pack_into('<I',hd,8,0x81007); struct.pack_into('<3I',hd,12,H*4,W*4,W*H*16); struct.pack_into('<I',hd,28,1); struct.pack_into('<I',hd,108,0x1000)      # one level, as the game takes it (it loads fonts with "no smaller copies")
    (O/(OWN+n+'.dds')).write_bytes(bytes(hd)+out.tobytes()); (O/(OWN+n+'.abc')).write_bytes(nt); bed,k=re.subn(r'"('+n+r')\.(tga|abc)"',r'"'+OWN+r'\1.\2"',bed,flags=re.I); assert k in (2,4),(n,k); A+=w*h; B+=W*H*16
    print(f'{n}: {cnt} letters, {len(U)} places, {sum(1 for s in U.values() if any(s))} with extra space, {w}x{h} -> {W*4}x{H*4}, {w*h/2**20:.1f} -> {W*H*16/2**20:.1f} MB, filled {100*area/(W*H):.0f} %, empty block {empty.tobytes().hex()}',flush=True)
(O/'fonts.bed').write_bytes(bed.encode('latin1'))
print('together %.1f -> %.1f MB'%(A/2**20,B/2**20))
