import sys, numpy as np
from pathlib import Path
H=Path.home(); sys.path.insert(0,str(H/"repos/project-2026-flatout-2-remastered/python"))
from fo2 import preview_track as P
for lay_ in "abc":
    lay=P.Layout(H/f"fo2work/tracks-src/desert/desert1/{lay_}")
    for o in P.pick(lay,"traffic_light",6):
        print(lay_,o[0]); 
        for si in o[1]:
            t=lay.triangles(si); 
            if t is None: print("  surface",si,"skipped"); continue
            p,uv,rgb=t; u=uv%1*64; n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); ar=np.linalg.norm(n,axis=1)/2; n=n/(2*ar[:,None]+1e-9); c=u.mean(1)
            vis=(c[:,1]<12.5)
            print("  surface",si,lay.sem.materials[lay.w.surfaces[si].material].name,"tris",len(p),"uv range",uv.reshape(-1,2).min(0).round(2),uv.reshape(-1,2).max(0).round(2),"in the painted strip:",vis.sum(),"area %.3f of %.3f"%(ar[vis].sum(),ar.sum()))
            if lay_=="a":
                for k in np.where(vis)[0][:14]: print("     n",n[k].round(2),"pos",p[k].mean(0).round(2),"uv",u[k].round(0).tolist())
