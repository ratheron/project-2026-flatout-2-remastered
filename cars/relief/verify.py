"""Checks every packed picture against its source: same file size, same colour blocks, header, mark in the smallest level; and that no car mixes two height maps.
usage: verify.py folder-with-data-cars source-folder-with-car_N"""
import hashlib, re, sys, numpy as np; from pathlib import Path
R=Path(sys.argv[1]); S={"":Path(sys.argv[2])}; bad=[]; n=0; total=0; H={}
def levels(b): h,w,m=[int.from_bytes(b[o:o+4],"little") for o in (12,16,28)]; return w,h,max(1,m)
for sub,src in S.items():
    for f in sorted((R/sub/"data/cars").glob("car_*/*_damaged.dds")):
        a=f.read_bytes(); b=(src/f.parent.name/f.name).read_bytes(); n+=1; total+=len(a); w,h,m=levels(a); W,_,_=levels(b); t=f"{sub or 'new'}/{f.parent.name}/{f.name}"
        if a[84:88]!=b"DXT5": bad.append((t,"format",a[84:88]))
        skip=0
        if len(a)!=len(b):
            if W==2*w: skip=max(1,(W+3)//4)**2*16
            else: bad.append((t,"size",len(a),len(b))); continue
        x=np.frombuffer(a[128:],np.uint8); y=np.frombuffer(b[128+skip:],np.uint8); k=(max(1,w//4)*max(1,h//4))*16; p=x[:k].reshape(-1,16)[:,8:]; q=y[:k].reshape(-1,16)[:,8:]
        d=float((p!=q).any(1).mean())
        if d>0: bad.append((t,"colour blocks changed",round(d,5)))
        H.setdefault((sub,f.parent.name),set()).add(hashlib.md5(x[:k].reshape(-1,16)[:,:8].tobytes()).hexdigest()); tail=x[-16:]
        if tail[8:10].tobytes()!=y[-16:][8:10].tobytes(): c=int.from_bytes(tail[8:10].tobytes(),"little"); H.setdefault("mark",set()).add(hex(c))
        else: bad.append((t,"no mark"))
print(n,"files",round(total/1e9,2),"GB; marks",H.pop("mark",None)); print("cars whose skins carry different heights:",[k for k,v in H.items() if len(v)>1]); print("cars new",len([1 for k in H if k[0]==""]),"old",len([1 for k in H if k[0]])); print("problems",bad[:20],len(bad))
