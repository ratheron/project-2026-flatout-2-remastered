"""Metres per tile (median u, v), mirrored share and steep share, per area over all layouts. usage: tiles.py area texture...  -> dict in tmp/tiles_<area>.json"""
import sys,json,numpy as np,lay
def tiles(a,names=None):
    R={}
    for L in lay.AREAS[a]:
        for g in lay.groups(lay.scene(L)):
            if g['alpha'] or g['shader'] not in(0,1,2,28,29,31) or (names and g['tex'] not in names): continue
            gr=g['shader'] in(1,2,28,29); q=g['V'][g['T']].astype(float); P=q[...,:3]; U=q[...,9:11] if gr else q[...,7:9]; e1,e2=P[:,1]-P[:,0],P[:,2]-P[:,0]; d1,d2=U[:,1]-U[:,0],U[:,2]-U[:,0]; det=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]; ar=np.linalg.norm(np.cross(e1,e2),axis=1)/2; k=(np.abs(det)>1e-9)&(ar>.01)
            if not k.any(): continue
            Tu=(e1*d2[:,1:2]-e2*d1[:,1:2])[k]/det[k,None]; Tv=(e2*d1[:,:1]-e1*d2[:,:1])[k]/det[k,None]; N=np.cross(e1,e2)[k]; R.setdefault(g['tex'],[]).append(np.c_[np.linalg.norm(Tu,axis=1),np.linalg.norm(Tv,axis=1),ar[k],det[k]<0,np.abs(N[:,1])/np.linalg.norm(N,axis=1)<.5])
    o={}
    for t,x in R.items():
        x=np.concatenate(x); w=x[:,2]; m=lambda c,f=.5:float(np.interp(f,np.cumsum(w[np.argsort(x[:,c])])/w.sum(),np.sort(x[:,c]))); o[t]=dict(u=round(m(0),2),v=round(m(1),2),u1=round(m(0,.1),1),u9=round(m(0,.9),1),area=int(w.sum()),mir=round(float(w[x[:,3]>0].sum()/w.sum()),2),steep=round(float(w[x[:,4]>0].sum()/w.sum()),2))
    return o
if __name__=='__main__':
    for a in sys.argv[1:]: o=tiles(a); json.dump(o,open(f'tmp/tiles_{a}.json','w'))
