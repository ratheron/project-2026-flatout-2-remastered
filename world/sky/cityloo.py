"""cityloo.py: the city's porta potty from the finished picture of arena or forest. All three originals are the same drawing, the city's with much more contrast and
clipped whites. The change of colour is fitted on the original pixel pairs (straight matrix, clipped pixels left out) and applied to the finished picture; whites roll off softly, so the slats stay visible."""
import sys; from ridge import *
from scipy.ndimage import gaussian_filter as G, zoom
T="tracks~{}~textures~constructiontoilet.png"; O=lambda s: np.asarray(Image.open(W/f"orig/data/tracks/{s}/textures/constructiontoilet.dds").convert("RGB")).astype(float); F=lambda s: np.asarray(Image.open(W/"final"/T.format(s)).convert("RGB")).astype(float)
def fit(s):
    x=np.c_[O(s).reshape(-1,3),np.ones(128*128)]; y=O("city").reshape(-1,3); M=np.zeros((4,3)); r=[]
    for c in range(3):
        k=(y[:,c]>6)&(y[:,c]<246)
        for _ in range(4): M[:,c]=np.linalg.lstsq(x[k],y[k,c],rcond=None)[0]; e=np.abs(x@M[:,c]-y[:,c]); k=(y[:,c]>6)&(y[:,c]<246)&(e<3*np.median(e[k])+4)
        r.append(np.sqrt(np.mean((np.clip(x@M[:,c],0,255)-y[:,c])**2)))
    return M,r
def soft(v,k=205.): return np.where(v>k,255-(255-k)*np.exp(-(v-k)/(255-k)),v)
if __name__=="__main__":
    R={}
    for s in ("arena","forest"): M,r=fit(s); R[s]=M; print(s,"error after the fit (levels, r g b)",np.round(r,1)); print(M.round(2))
    s=sys.argv[1]; f=F(s); h=f.shape[0]; v=(np.c_[f.reshape(-1,3),np.ones(h*h)]@R[s]).reshape(h,h,3); o=O("city")
    low=lambda z,q: np.stack([G(z[...,c],q,mode="nearest") for c in range(3)],-1); small=np.asarray([v[i::8,j::8] for i in range(8) for j in range(8)]).mean(0)
    d=np.clip(o,0,255)-np.clip(small,0,255); k=((o>6)&(o<246)).astype(float); q=low(d*k,2.5)/np.maximum(low(k,2.5),.05); q=np.clip(q,-25,25)*np.minimum(1,low(k,2.5)*2)
    v+=np.stack([zoom(q[...,c],h/128,order=1) for c in range(3)],-1); p=np.clip(soft(v),0,255)
    b=np.asarray(Image.fromarray(p.astype(np.uint8)).resize((128,128),Image.BOX)).astype(float); print("mean new",p.reshape(-1,3).mean(0).round(1),"original",o.reshape(-1,3).mean(0).round(1),"error at 128 px",np.sqrt(((b-o)**2).mean((0,1))).round(1))
    Image.fromarray(p.round().astype(np.uint8)).save(sys.argv[2])
