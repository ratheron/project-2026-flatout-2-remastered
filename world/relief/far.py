"""Loose things that stand far from the road on a layout: how many of the largest levels of their pictures can never be seen there. For every placed thing: texels per metre of its surfaces (largest 5 %) against pixels per metre at 3840x2160 from the nearest point of the racing line,
taken 20 m nearer (a car may leave the line). module: far(L) -> {picture: (levels, nearest metre, texels per metre)}; only pictures that nothing fixed uses"""
import sys; from paths import WORLD as S,GAME as E; import lay,cam,struct,numpy as np,unused; from fo2.w32 import read_w32,surface_triangles; from pathlib import Path
low=lambda x:x.lower().rsplit('.',1)[0]; PX=3840/(2*np.tan(np.radians(40)))
def size(a,t,l,n):
    for p in (S/a/t/l/'textures'/(n+'.dds'),S/a/'textures'/(n+'.dds'),E/a/'textures'/(n+'.dds')):
        if p.exists(): h=p.open('rb').read(128); return struct.unpack_from('<2I',h,12)[::-1],p
    return None,None
def far(L):
    a,t,l=lay.split(L); w=read_w32(S/a/t/l/'geometry/track_geom.w32'); _,fixed,_,_=unused.unused(L); P=np.array(cam.path(str(lay.est(L)))); P=P.reshape(len(P),-1)[:,:3]; dens={}; R={}
    for p in w.props:
        d=np.linalg.norm(P-p.matrix[3,:3],axis=1).min(); sc=np.linalg.norm(p.matrix[:3,:3],axis=1).max()
        for m in p.models:
            for si in w.models[m].surfaces:
                q=surface_triangles(w,si)
                if si not in dens:
                    if q is None or not len(q[0]): dens[si]=0
                    else:
                        X,U=q; X=np.asarray(X,float).reshape(-1,3,3); U=np.asarray(U,float).reshape(-1,3,2); A=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)/2; u,v=U[:,1]-U[:,0],U[:,2]-U[:,0]; B=np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/2; k=A>1e-6; o=np.argsort(np.where(k,np.sqrt(B/np.maximum(A,1e-9)),0)); c=np.cumsum(A[o]); r=np.sqrt(B/np.maximum(A,1e-9))[o]; dens[si]=float(r[min(np.searchsorted(c,.05*c[-1]),len(r)-1)])      # texture widths per metre where it is coarsest: 95 % of the area is finer
                for x in w.materials[w.surfaces[si].material].textures:
                    n=low(x)
                    if n and n not in fixed: v=R.setdefault(n,[1e9,1e9]); v[0]=min(v[0],d); px=PX/max(d-20,5); v[1]=min(v[1],dens[si]/sc/px if dens[si] else 1e9)
    out={}
    for n,(d,r) in R.items():
        s,p=size(a,t,l,n)
        if s and d>=40 and r<1e8: tpp=r*min(s); k=int(np.floor(np.log2(max(tpp,1)))); out[n]=(min(k,3),d,tpp,p)
    return out
if __name__=='__main__':
    for L in sys.argv[1:]:
        t=0
        for n,(k,d,r,p) in sorted(far(L).items(),key=lambda x:-x[1][3].stat().st_size): mb=p.stat().st_size/2**20; g=mb*(1-4.**-k); t+=g; print(f'{L} {n:32s} {mb:5.2f} MB nearest {d:4.0f} m, texels per pixel there {r:6.2f}, levels to drop {k}, saves {g:.2f}')
        print(L,'together %.1f MB'%t)
