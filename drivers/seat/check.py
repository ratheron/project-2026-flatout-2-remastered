"""Where a driver's head or hair comes through the car: every car, every driver, several steering positions. From the middle of the skull a ray goes to every
visible bit of head and hair; one that crosses the car's outer skin (paint, frame, glass) on its way ends outside.
  gcc -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC -o ray.so ray.c -lm      (once, on the Linux PC)
  python check.py                 own models: mm outside the skin (cm2)      python check.py shared      the shared ones, male.bgm and female.bgm
  python check.py lower           how much lower each man has to sit in the cars found (mm)"""
import os, sys, ctypes; from multiprocessing import Pool; from pathlib import Path; import numpy as np; from PIL import Image
import seat; from seat import DRIVERS
WHO={"playerman":"male_1","jack":"male_2","jason":"male_3","ray":"male_4","frank":"male_5","playerwoman":"female_1","sofia":"female_2","katie":"female_3","sally":"female_4"}
def head(who,kind):
    """samples (points on visible head and hair) of a driver in rest pose, with the bone bytes"""
    s=WHO[who]; g=s.split("_")[0]; k=int(s[-1]); D=DRIVERS; m=seat.driver(D/(f"{s}.bgm" if kind=="own" else f"{g}.bgm")); t=m["t"]
    if kind=="shared": u=np.floor(m["uv"][:,0]+1e-4)[t[:,0]]; t=t[(u==k)|(u==0)]
    hw=np.where(m["by"][:,0]==6,m["by"][:,1],0)+np.where(m["by"][:,2]==6,m["by"][:,3],0); t=t[(hw[t]>127).all(1)]
    a=np.asarray(Image.open(D/f"{s}.dds").convert("RGBA"))[...,3]; H,W=a.shape
    # corners, middles of the edges and the centre of each triangle
    B=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3,1/3,1/3]]); uv=np.einsum("bk,tkj->tbj",B,m["uv"][t]).reshape(-1,2); al=a[np.clip(((uv[:,1]%1)*H).astype(int),0,H-1),np.clip(((uv[:,0]%1)*W).astype(int),0,W-1)]
    area=np.linalg.norm(np.cross(m["p"][t[:,1]]-m["p"][t[:,0]],m["p"][t[:,2]]-m["p"][t[:,0]]),axis=1)/2
    return m,t,B,al>=128,area,g
def tris(n,centre,r=.75):
    ps,_=seat.car(n); P=[];K=[]
    for p in ps:
        if p["part"] in("body_shadow","steering_wheel_lo") or p["shader"] not in(5,8,11,12,6,7): continue
        q=p["p"][p["t"]]; near=(np.linalg.norm(q-centre,axis=2).min(1)<r)|((q.min(1)<centre+.3)&(q.max(1)>centre-.3)).all(1); P.append(q[near]); K+=[(p["part"],p["mat"],{5:"paint",6:"glass",7:"interior"}.get(p["shader"],"frame"))]*int(near.sum())
    return (np.concatenate(P) if P else np.zeros((0,3,3))),K
_L=ctypes.CDLL(str(Path(__file__).parent/"ray.so")) if (Path(__file__).parent/"ray.so").exists() else None
def cross(o,d,T):
    """nearest crossing per ray (as part of the way) for the triangles T, and which triangle"""
    d=np.ascontiguousarray(d,np.float32); T=np.ascontiguousarray(T,np.float32); o=np.asarray(o,np.float32); b=np.empty(len(d),np.float32); w=np.empty(len(d),np.int32); p=lambda x: x.ctypes.data_as(ctypes.c_void_p); _L.cross(p(o),p(d),len(d),p(T),len(T),p(b),p(w)); return b,w
CENTRE={"male":np.array([0,.60,.0]),"female":np.array([0,.75,-.01])}
def skull(m,t,g):                                 # middle of the head: half way between left/right and front/back of the head at eye height
    p=m["p"][np.unique(t)]; return np.array([0,CENTRE[g][1],np.median(p[:,2])])
def one(a):
    n,kind,frames,whos=a; out=[]
    for who in whos:
        m,t,B,vis,area,g=head(who,kind); s=seat.SEATS[n]; A=seat.anim(g,s["anim"]); c0=skull(m,t,g)
        for fr in frames:
            S=seat.skin(A,fr); P=seat.sit(m,S,s["loc"]); c=(np.r_[c0,1]@S[6])[:3]+s["loc"]; T,K=tris(n,c); X=np.einsum("bk,tkj->tbj",B,P[t]).reshape(-1,3); X_=X[vis]; tr=np.repeat(np.arange(len(t)),len(B))[vis]
            shell=np.array([k[2]!="interior" for k in K],bool); r=dict(car=n,who=who,frame=fr,kind=kind)
            for nm,sel in(("out",shell),("lining",~shell)):
                if not sel.any(): r[nm]=dict(mm=0,cm2=0); continue
                b,w=cross(c,X_-c,T[sel]); hit=b<1; dep=np.where(hit,(1-b)*np.linalg.norm(X_-c,axis=1),0)*1000; k=[x for x,y in zip(K,sel) if y]; q=dep>2
                r[nm]=dict(mm=round(float(dep.max()),1),cm2=round(float((np.bincount(tr[q],minlength=len(t))/len(B)*area).sum()*1e4),1))
                if q.any(): j=int(dep.argmax()); r[nm].update(at=np.round(X_[j],3).tolist(),part="/".join(k[w[j]]),parts=sorted({f"{k[w[i]][0]}:{k[w[i]][2]}" for i in np.nonzero(q)[0]}))
            out.append(r)
    return out
def lower(a):
    n,who=a; m,t,B,vis,area,g=head(who,"own"); s=seat.SEATS[n]; A=seat.anim(g,s["anim"]); c0=skull(m,t,g); best=0
    for fr in range(0,101,10):
        S=seat.skin(A,fr); P=seat.sit(m,S,s["loc"]); c=(np.r_[c0,1]@S[6])[:3]+s["loc"]; T,K=tris(n,c); T=T[[k[2]!="interior" for k in K]]; X=np.einsum("bk,tkj->tbj",B,P[t]).reshape(-1,3)[vis]; q=0
        up=X[X[:,1]>c[1]]; 
        while q<60:
            b,_=cross(c-[0,q/1000,0],up-c,T)
            if not ((b<1)&((1-np.minimum(b,1))*np.linalg.norm(up-c,axis=1)>.0005)).any(): break
            q+=1
        best=max(best,q)
    return n,who,best
if __name__=="__main__":
    kind=sys.argv[1] if len(sys.argv)>1 else "own"; whos=list(WHO); cars=sorted(seat.SEATS); os.nice(10)
    with Pool(12) as p: R=[r for q in p.imap(one,[(n,"own" if kind=="lower" else kind,(0,25,50,75,100),[w]) for n in cars for w in whos]) for r in q]
    print("%-20s"%"car"+"".join("%13s"%w for w in whos)); found=[]
    for n in cars:
        row=[max((r for r in R if r["car"]==n and r["who"]==w),key=lambda r:r["out"]["mm"])["out"] for w in whos]
        if any(r["mm"]>2 for r in row): found.append(n); print("%-20s"%f'{n} {seat.SEATS[n]["name"]}'+"".join("%13s"%(f'{r["mm"]:.0f} ({r["cm2"]:.0f})' if r["mm"]>2 else "-") for r in row))
    if kind=="lower":
        men=whos[:5]
        with Pool(12) as p: L={(n,w):q for n,w,q in p.imap_unordered(lower,[(n,w) for n in found for w in men])}
        print("mm lower, until nothing is outside (car = place in the game's list)")
        for n in found: print("%-20s"%f'{seat.SEATS[n]["list"]} {seat.SEATS[n]["name"]}'+"".join("%13d"%L[n,w] for w in men))
