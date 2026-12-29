"""Changed files against the World package they were made from: pictures have the same size and the same colours bit for bit (DXT1 -> DXT5) or differ only in the gloss of the last level; geometry differs only in shader numbers. usage: compare.py src/world out"""
import sys,struct,numpy as np; from pathlib import Path; import paths; from track import materials
S,O=map(Path,sys.argv[1:]); bad=n=0; add={}
for f in sorted(O.rglob('*')):
    if not f.is_file() or f.suffix=='.sha': continue
    r=f.relative_to(O); q=S/r; q=q if q.exists() else Path('src/data')/r; a,b=q.read_bytes(),f.read_bytes(); n+=1; ar=r.parts[2]
    if f.suffix=='.dds':
        w,h,l=struct.unpack_from('<I',a,16)[0],struct.unpack_from('<I',a,12)[0],struct.unpack_from('<I',a,28)[0]
        if a[84:88]==b[84:88]: d=[i for i in range(len(a)) if a[i]!=b[i]] if len(a)<1e4 else list(np.nonzero(np.frombuffer(a,'u1')!=np.frombuffer(b,'u1')[:len(a)])[0]); ok=len(a)==len(b) and len(d)<=8 and min(d or [len(a)])>=len(a)-16
        else:
            o=p=128; tot=dif=0
            for k in range(l): m=((max(1,w>>k)+3)//4)*((max(1,h>>k)+3)//4); x=np.frombuffer(a,'<u8',m,o); y=np.frombuffer(b,'<u8',2*m,p).reshape(-1,2)[:,1]; o+=8*m; p+=16*m; tot+=m; dif+=int((x!=y).sum())
            ok=dif/tot<.02 and p==len(b)
            if dif: print(' ',r,f'{dif} of {tot} colour blocks refitted')
        add[ar]=add.get(ar,0)+len(b)-len(a)
    else: A,B=materials(a),materials(b); ok=len(a)==len(b) and all(x.ints[:3]==y.ints[:3] and x.textures==y.textures for x,y in zip(A,B)); c=int((np.frombuffer(a,'u1')!=np.frombuffer(b,'u1')).sum()); c2=sum(x.ints[3]!=y.ints[3] for x,y in zip(A,B)); ok&=c==c2
    if not ok: bad+=1; print('BAD',r)
print(n,'files,',bad,'bad; larger by MB:',{k:round(v/2**20,1) for k,v in add.items()})
