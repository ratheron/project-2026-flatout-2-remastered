"""traffic_light: sun shades turned outwards like in the original (left rim peaks left, right rim peaks right)"""
import j7, shutil
from j7 import *
from scipy.interpolate import PchipInterpolator as PI, CubicSpline as CS
s=Path(j7.__file__).read_text().split('def light3(h="CA09834A9C7C"):')[1].split("\nJOBS7=")[0]; a=s.index("    # sun visors"); b=s.index("    o=groove(o,16,12.6"); s=s[:a]+'''    # sun visors, each turned to its side; q = left visor's own x (the right one is its mirror image)
    from scipy.ndimage import distance_transform_edt as edt
    from matplotlib.path import Path as MP
    for side in (0,1):
        q=xx if side==0 else 8.8+(56.6-xx)*(19.3/21.3)
        fx=CS([8.8,10.6,13.0,16.4,20.0,24.0,28.1],[12.1,10.75,9.6,9.1,9.45,10.5,12.0])
        t_=np.linspace(0,1,9); hb=np.array([(8.8,12.1),(11.4,8.6),(14.8,4.9),(18.8,2.1),(23.0,1.05),(27.0,2.3),(29.4,5.3),(29.6,8.6),(28.1,12.0)]); tt=np.linspace(0,1,240); bk=np.stack([CS(t_,hb[:,0])(tt),CS(t_,hb[:,1])(tt)],1)
        rq=np.linspace(8.8,28.1,400); rim=np.stack([rq,fx(rq)],1); poly=MP(np.concatenate([bk,rim[::-1]])); ins_=poly.contains_points(np.stack([q.ravel(),yy.ravel()],1)).reshape(q.shape)
        fr=fx(q.clip(8.8,28.1)); inr=(q>8.8)&(q<28.1); dn=edt(ins_)/Z; dk=np.full(q.shape,9.)
        from scipy.spatial import cKDTree
        near=(q>7)&(q<31)&(yy<14); P_=np.stack([q[near],yy[near]],1); dr=np.full(q.shape,9.); dr[near]=cKDTree(rim).query(P_)[0]; dk[near]=cKDTree(bk).query(P_)[0]
        m=gaussian_filter(ins_.astype(np.float32),1.6); v=np.exp(-dr/3.2); w=((q-8.8)/20.8).clip(0,1)      # w: outer edge -> inner edge
        sh=1.06-.40*v-.20*w**1.6-.10*np.exp(-(dk/.8)**2); o=o*(1-m[...,None])+o*sh[...,None]*np.array([.98,.95,.88])*m[...,None]
        o=o*(1-.24*np.exp(-(dk/.22)**2)*(yy<fr+.2))[...,None]; o=o+20*np.exp(-((dk-.42)/.20)**2)[...,None]*ins_[...,None]*(w<.55)[...,None]
        und=np.exp(-((yy-fr)/1.0)**2)*(yy>fr)*gaussian_filter(inr.astype(np.float32),5); o=o*(1-.34*und)[...,None]
        o=put(o,dr-.40,(54,49,48),.96); o=o+24*np.exp(-((dr-.12)/.10)**2)[...,None]*((yy<fr)&inr)[...,None]
'''+s[b:]
h="CA09834A9C7C"; R=O; (T/"straight.png").exists() or shutil.copy(R/f"{h}_a.png",T/"straight.png")
ns=dict(vars(j7),CS=CS); exec('def L3(h="CA09834A9C7C"):'+s,ns); ns["L3"](); (R/f"{h}_b.png").replace(R/f"{h}_a.png"); print("J11 DONE")
