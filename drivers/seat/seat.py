"""How a driver sits in a car, worked out from the game's files. Coordinates = the game's (x right, y up, z forwards), metres.
data/drivers/interior/{male,female}_hands_N.bsa hold the whole body for 101 steering positions, N = DriverAnimId; DriverLoc is the place of the seat.
Both are in data/database/flatout2.db. Compared with the bones in the running game: the same to the millimetre.
Folders: FO2_DATA = the game's data folder, unpacked (cars/*/body.bgm, drivers/interior, database), FO2_DRIVERS = the driver models to look at"""
import os, re, struct, sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parents[1]/"python"),str(H)]
from fo2.bgm import read_bgm, surface_mesh, layout
DATA=Path(os.environ.get("FO2_DATA","work/original/data")); DRIVERS=Path(os.environ.get("FO2_DRIVERS","assets/data/drivers/ragdoll"))
NAMES=["lower_torso","upper_leg_l","lower_leg_l","upper_leg_r","lower_leg_r","upper_torso","head","upper_arm_l","lower_arm_l","upper_arm_r","lower_arm_r"]
def seats():
    """by the number of the car's folder: name, loc, anim, list (its place in the game's list, from 0)"""
    d=(DATA/"database/flatout2.db").read_bytes(); i=0x6e4b; cur={}; cars={}; at=lambda o: d[o:max(o,d.find(b"\0",o,o+120))].decode("latin1")
    while i<0x4e000 and len(cars)<45:
        r,t,s,f,x=struct.unpack_from("<IBBHI",d,i)
        if not(0<r and i+r<len(d) and x==10 and 1<=t<=16): i+=1; continue
        n=at(i+r); v=d[i+12:i+12+s]; i+=12+s
        if n=="DriverAnimId": cur["anim"]=struct.unpack("<i",v)[0]
        if n=="DriverLoc": cur["loc"]=struct.unpack("<3f",v)
        if n=="Name": cur["name"]=v.rstrip(b"\0").decode("latin1")
        if n=="DataPath" and (m:=re.search(rb"Car_(\d+)",v)): cars[int(m[1])]=cur; cur={}
    order=[2,6,23,13,20,8,14,17,18,1,3,5,19,4,7,33,16,24,26,10,28,30,31,9,21,27,12,32,22,15,11,34,25,29,38,35,36,37,39,40,41,42,43,44,45]
    for k,c in cars.items(): c["list"]=order.index(k)
    return cars
SEATS=seats()
def anim(gender,n):
    d=(DATA/f"drivers/interior/{gender}_hands_{n}.bsa").read_bytes(); ver,k,z,length,rate=struct.unpack_from("<5I",d,0); o=20; B=[]
    for _ in range(k):
        c,p=struct.unpack_from("<Ii",d,o); o+=8; m=np.frombuffer(d,"<f4",16,o).reshape(4,4).astype(float); o+=64; f=np.frombuffer(d,"<f4",8*c,o).reshape(c,8).astype(float); o+=32*c; B.append((p,m,f))
    assert o==len(d),(o,len(d)); return B
def quat(q):                                       # row vectors: v' = v @ M
    x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],[2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],[2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)]])
def skin(B,frame):
    """(11,4,4) matrices from the model's rest pose to the seat"""
    G=[]; S=[]
    for p,m,f in B:
        a=f[min(frame,len(f)-1)]; L=np.eye(4); L[:3,:3]=quat(a[4:8]); L[3,:3]=a[1:4]; g=L if p<0 else L@G[p]; G.append(g); S.append(m@g)
    return np.array(S)
def driver(path):
    b=read_bgm(path); v,t=surface_mesh(b,0); l=layout(b,0); by=np.ascontiguousarray(v[:,l["color"]]).view(np.uint8).reshape(-1,4)
    return dict(p=v[:,:3].astype(float),n=v[:,l["normal"]:l["normal"]+3].astype(float),uv=v[:,l["uv0"]:l["uv0"]+2].astype(float),t=t,by=by,mat=b.materials[b.surfaces[0].material].textures[0])
def sit(m,S,loc=(0,0,0)):
    by=m["by"]; w=by[:,1:2]/255.; w2=by[:,3:4]/255.; P=np.c_[m["p"],np.ones(len(m["p"]))]; f=lambda i: np.einsum("nj,njk->nk",P,S[i])[:,:3]; return f(by[:,0])*w+f(by[:,2])*w2+np.asarray(loc)
def rd(d,o):
    e=d.index(b"\0",o); return d[o:e].decode("latin1"),e+1
def car(n,root=None):
    b=read_bgm((root or DATA/"cars")/f"car_{n}/body.bgm"); t=b.tail; M=[]; J={}; o=4
    for _ in range(struct.unpack_from("<I",t,0)[0]): o+=8; _,o=rd(t,o); o+=28; k=struct.unpack_from("<I",t,o)[0]; o+=4+4*k
    k=struct.unpack_from("<I",t,o)[0]; o+=4
    for _ in range(k):
        o+=4; nm,o=rd(t,o); _,o=rd(t,o); fl,g=struct.unpack_from("<Ii",t,o); o+=8; m=np.frombuffer(t,"<f4",16,o).reshape(4,4); o+=64; c=struct.unpack_from("<I",t,o)[0]; o+=4; ids=struct.unpack_from(f"<{c}i",t,o); o+=4*c; M.append((nm,m,ids))
    k=struct.unpack_from("<I",t,o)[0]; o+=4
    for _ in range(k): o+=4; nm,o=rd(t,o); _,o=rd(t,o); o+=4; J[nm]=np.frombuffer(t,"<f4",16,o).reshape(4,4); o+=64
    out=[]
    for nm,m,ids in M:
        for lod,i in enumerate(ids[:1]):
            for si in b.model_surfaces[i]:
                s=b.surfaces[si]; mt=b.materials[s.material]; v,tr=surface_mesh(b,si); l=layout(b,si); p=v[:,:3].astype(float)@m[:3,:3]+m[3,:3]
                out.append(dict(part=nm,mat=mt.name,tex=Path(mt.textures[0]).stem.lower(),shader=mt.shader,alpha=mt.alpha,p=p,n=v[:,l["normal"]:l["normal"]+3]@m[:3,:3] if "normal" in l else None,uv=v[:,l["uv0"]:l["uv0"]+2] if "uv0" in l else None,t=tr))
    return out,J
