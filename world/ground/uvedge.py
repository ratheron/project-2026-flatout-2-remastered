import sys, numpy as np
from pathlib import Path
from collections import defaultdict
H=Path.home(); sys.path.insert(0,str(H/"repos/project-2026-flatout-2-remastered/python"))
from fo2 import preview_track as P
lay=P.Layout(H/"fo2work/tracks-src/desert/desert1/a"); o=P.pick(lay,"traffic_light",1)[0]; p,uv,_=lay.triangles(o[1][0]); u=uv*64
# lowest lamp, front side (+z): faces painted from the strip
k=(u[...,1].max(1)<13.6)&(p[...,1].max(1)<-.25)&(p[...,2].min(1)>.2)&(np.abs(p[...,0]).max(1)<.2); print(k.sum(),"faces")
for t,q in zip(u[k],p[k]): print([(round(float(a),2),round(float(b),2),"z%.3f"%z[2],"x%.2f y%.2f"%(z[0],z[1])) for (a,b),z in zip(t,q)])
