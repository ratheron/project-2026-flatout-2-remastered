"""How closed are the spruce crowns: share of covered pixels inside the outline, seen from the side, mean of four directions, 5 cm per pixel.
Outline = widest extent within 1.5 m above and below (so gaps between tiers count as holes), from 8 % of the crown height up. Second number: covered area against the area covered today.
usage: crowns.py out.csv name=layout-folder,branch-picture ...   (first = today)"""
import sys,os,numpy as np; from PIL import Image; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from track import *; from track import _Reader
V=[(a.split("=")[0],*a.split("=")[1].split(",")) for a in sys.argv[2:]]; R_=ai_routes(Path("tmp/lab/t0")); way=np.concatenate([np.concatenate([c[:-1]+(c[1:]-c[:-1])*t for t in np.linspace(0,1,4,endpoint=False)]) for _,_,c in R_])[:,[0,2]]
def load(f,p):
    w=w32edit.read(Path(f)/"geometry/track_geom.w32"); r=_Reader(bytes(w.tail)); r.skip(4+36*len(w.batches)); r.skip(4*r.u32()); r.skip(28*r.u32()); n=r.u32(); T=np.frombuffer(r.bytes(116*n),"<f4").reshape(n,29); a=np.asarray(Image.open(p).convert("RGBA").resize((1024,1024),Image.BOX))[...,3]; return w,T,T.view("<i4"),a
D=[(n,*load(f,p)) for n,f,p in V]; _,w0,T0,I0,_=D[0]; sp=np.array([k for k in range(len(T0)) if I0[k,0]==0 and I0[k,24]>=0 and I0[k,25]<0]); dist=np.array([np.hypot(way[:,0]-T0[k,16],way[:,1]-T0[k,18]).min() for k in sp]); rng=np.random.default_rng(4); near=rng.choice(sp[dist<20],10,replace=False); mid=rng.choice(sp[(dist>30)&(dist<55)],10,replace=False); far=rng.choice(sp[(dist>65)&(dist<140)],10,replace=False)
S=.05
def cover(w,I,al,k,X0,Y0,box=None):
    out=[]; vb,t=w32edit.surface_triangles(w,I[k,24]); f=w.streams[vb].floats(); P=f[:,:3][t]; U=f[:,4:6][t]; c=P.mean(1); m=np.hypot(c[:,0]-T0[k,16],c[:,2]-T0[k,18])<box[0]; m&=(P[:,:,1].max(1)<box[2]+3)                      # young trees that hang on the same surface stay out
    P,U=P[m],U[m]
    if I[k,23]>=0: vb2,t2=w32edit.surface_triangles(w,I[k,23]); P2=w.streams[vb2].floats()[:,:3][t2]
    else: P2=np.zeros((0,3,3))
    for a in np.arange(4)*np.pi/4+.2:
        H=int((box[2]-box[1])/S)+60; W=int(2*box[0]/S)+20; g=np.zeros((H,W),bool); ax=np.array([np.cos(a),0,np.sin(a)])
        for Q,uv in ((P,U),(P2,None)):
            x=((Q-[T0[k,16],0,T0[k,18]])@ax+box[0])/S+10; y=(box[2]+1.5-Q[:,:,1])/S
            for i in range(len(Q)):
                xa,xb,ya,yb=max(int(x[i].min()),0),min(int(x[i].max())+1,W-1),max(int(y[i].min()),0),min(int(y[i].max())+1,H-1)
                if xb<=xa or yb<=ya: continue
                M=np.array([[x[i,1]-x[i,0],x[i,2]-x[i,0]],[y[i,1]-y[i,0],y[i,2]-y[i,0]]]); de=M[0,0]*M[1,1]-M[0,1]*M[1,0]
                if abs(de)<1e-6: continue
                gx,gy=np.meshgrid(np.arange(xa,xb+1)+.5-x[i,0],np.arange(ya,yb+1)+.5-y[i,0]); s=(M[1,1]*gx-M[0,1]*gy)/de; q=(M[0,0]*gy-M[1,0]*gx)/de; ins=(s>=0)&(q>=0)&(s+q<=1)
                if uv is None: g[ya:yb+1,xa:xb+1]|=ins; continue
                u=uv[i,0]+s[...,None]*(uv[i,1]-uv[i,0])+q[...,None]*(uv[i,2]-uv[i,0]); u=np.mod(u,1); g[ya:yb+1,xa:xb+1]|=ins&(al[(u[...,1]*1023).astype(int),(u[...,0]*1023).astype(int)]>110)
        rows=np.nonzero(g.any(1))[0]; L=np.where(g.any(1),g.argmax(1),W); Rr=np.where(g.any(1),W-1-g[:,::-1].argmax(1),0); n=int(1.5/S); L2=np.array([L[max(0,j-n):j+n+1].min() for j in range(H)]); R2=np.array([Rr[max(0,j-n):j+n+1].max() for j in range(H)]); top,bot=rows[0],int((box[2]+1.5-box[1]-.08*(box[2]-box[1]))/S); X=np.arange(W)[None]; o=(X>=L2[:,None])&(X<=R2[:,None]); o[:top]=False; o[bot:]=False; out.append((g[top:bot][o[top:bot]].mean(),(g[top:bot]).sum()))
    return np.mean(out,0)
res={}; f=open(sys.argv[1],"w"); f.write("group,tree,"+",".join(f"{n} closed,{n} area" for n,*_ in D)+"\n")
for gn,G in (("near",near),("middle",mid),("far",far)):
    A=[]
    for k in G:
        vb,t=w32edit.surface_triangles(w0,I0[k,24]); v=w0.streams[vb].floats()[np.unique(t),:3]; rad=np.hypot(v[:,0]-T0[k,16],v[:,2]-T0[k,18]); box=(np.percentile(rad,99)*1.35+.4,v[:,1].min(),v[:,1].max()); q=[cover(w,I,al,k,0,0,box) for _,w,_,I,al in D]; A.append(q); f.write(f"{gn},{k},"+",".join(f"{c:.3f},{a:.0f}" for c,a in q)+"\n")
    A=np.array(A); r=A[:,:,1]/A[:,:1,1]; print(gn,"| closed: "+", ".join(f"{n} {A[:,j,0].mean():.2f} (lowest {A[:,j,0].min():.2f})" for j,(n,*_) in enumerate(D)),"| covered area against today: "+", ".join(f"{n} {r[:,j].mean():.2f} (lowest {r[:,j].min():.2f})" for j,(n,*_) in enumerate(D)),"| trees below today:",", ".join(f"{n} {int(((A[:,j,0]<A[:,0,0]-.005)).sum())}" for j,(n,*_) in enumerate(D)))
