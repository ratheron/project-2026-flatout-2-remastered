"""the light and the cut-out of the kit's material without Blender: ras.view(folder or (m,png), yaw, box in px of the 1400 px pictures of view_shot.py, scale) -> picture (uint8), part index, position in mm, normal
yaw 0 front, -29 head_34, -90 left, 180 back, -142 rear"""
import numpy as np; from pathlib import Path; from PIL import Image; from project import fragments
C=np.array([0,737.,-10.]); A=1400/317.; L=np.array([-.25,.45,.85]); YAW={'front':0,'34':-29,'left':-90,'back':180,'rear':-142}
lin=lambda v: np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4); srgb=lambda v: np.where(v<=.0031308,v*12.92,1.055*np.maximum(v,1e-9)**(1/2.4)-.055)
LUT=lin(np.arange(256)/255.).astype(np.float32)
class M:
    def __init__(s,d,alpha=True):
        d=Path(d); m=np.load(d/'katie.npz'); q=np.load(d/'katie.parts.npz',allow_pickle=True); s.p=m['pos']*1000.; s.n=m['normal'].astype(float); s.uv=m['uv']*4096.; s.t=m['tris']; s.part=np.repeat(np.arange(len(q['tris'])),q['tris']); s.names=[str(n) for n in q['names']]; s.T=np.array(Image.open(d/'katie.png').convert('RGBA'))
def of(parts,pixels):
    s=M.__new__(M); i=0; P=[];N=[];U=[];T=[];K=[]
    for k,(n,q) in enumerate(parts): P.append(q['pos']*1000.); N.append(q['normal']); U.append(q['uv']*4096.); T.append(q['tris']+i); K.append(np.full(len(q['tris']),k)); i+=len(q['pos'])
    s.p,s.n,s.uv,s.t,s.part=map(np.concatenate,(P,N,U,T,K)); s.names=[n for n,_ in parts]; s.T=pixels; return s
def tex(T,u):
    x,y=u[:,0]-.5,u[:,1]-.5; i,j=np.floor(y).astype(int),np.floor(x).astype(int); f,g=(y-i)[:,None],(x-j)[:,None]; at=lambda a,b: T[a%4096,b%4096]; c=lambda a,b: np.column_stack([LUT[at(a,b)[:,:3]],at(a,b)[:,3]/255.]); return (c(i,j)*(1-g)+c(i,j+1)*g)*(1-f)+(c(i+1,j)*(1-g)+c(i+1,j+1)*g)*f
def view(m,yaw=0,box=(0,0,1400,1400),scale=1.,ss=2,cull=True,hide=()):
    if not isinstance(m,M): m=M(m)
    yaw=YAW.get(yaw,yaw); a=np.radians(yaw); k=scale*ss; W,H=int(round((box[2]-box[0])*k)),int(round((box[3]-box[1])*k)); p=m.p-C; right=np.array([np.cos(a),0,-np.sin(a)]); fw=np.array([np.sin(a),0,np.cos(a)])
    u=np.column_stack([(700+p@right*A-box[0])*k,(700-p[:,1]*A-box[1])*k]); z=p@fw; t=m.t; q=u[t]; area=(q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1])-(q[:,1,1]-q[:,0,1])*(q[:,2,0]-q[:,0,0]); ok=(q.max(1)>0).all(1)&(q.min(1)<[W,H]).all(1)&((area<0) if cull else (area!=0))
    if hide: ok&=~np.isin(np.array(m.names,dtype=object)[m.part],hide)
    idx=np.nonzero(ok)[0]; Z=np.full(W*H,-1e9); F=np.full(W*H,-1); S_=np.zeros((W*H,2),np.float32); tt=np.column_stack([np.arange(len(idx))]*3)
    # triangles as own points, so that fragments gives the number of the triangle
    Q=u[t[idx]].reshape(-1,2); tl=np.arange(len(Q)).reshape(-1,3)
    if len(idx):
        for x,y,tr,s,w in fragments(Q,tl,600000):
            g=(x>=0)&(y>=0)&(x<W)&(y<H); x,y,tr,s,w=x[g],y[g],tr[g,0]//3,s[g],w[g]; f=idx[tr]; i,j,l=t[f].T; zz=z[i]*(1-s-w)+z[j]*s+z[l]*w; at=y*W+x; n_=zz>Z[at]; at,zz,f,s,w=at[n_],zz[n_],f[n_],s[n_],w[n_]
            if not len(at): continue
            i,j,l=t[f].T; uv=m.uv[i]*(1-s-w)[:,None]+m.uv[j]*s[:,None]+m.uv[l]*w[:,None]; al=m.T[(uv[:,1]).astype(int)%4096,(uv[:,0]).astype(int)%4096,3]; h=al>127; at,zz,f,s,w=at[h],zz[h],f[h],s[h],w[h]; o=np.argsort(zz); at,zz,f,s,w=at[o],zz[o],f[o],s[o],w[o]; Z[at]=np.maximum(Z[at],0*Z[at]-1e9); Z[at]=zz; F[at]=f; S_[at,0]=s; S_[at,1]=w
    hit=np.nonzero(F>=0)[0]; f=F[hit]; s,w=S_[hit].T; i,j,l=t[f].T; mixv=lambda V: V[i]*(1-s-w)[:,None]+V[j]*s[:,None]+V[l]*w[:,None]; n=mixv(m.n); n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]; c=tex(m.T,mixv(m.uv))[:,:3]*(LO+(HI-LO)*np.clip(n@L,0,1))[:,None]
    I=np.full((W*H,3),.2159); I[hit]=c; I=I.reshape(H//ss,ss,W//ss,ss,3).mean((1,3)); pic=(srgb(I.clip(0,1))*255+.5).astype('uint8'); K=np.full(W*H,-1); K[hit]=m.part[f]; Pp=np.full((W*H,3),np.nan,np.float32); Pp[hit]=mixv(m.p); Nn=np.zeros((W*H,3),np.float32); Nn[hit]=n; r=lambda V: V.reshape(H,W,*V.shape[1:])[::ss,::ss]; return pic,r(K),r(Pp),r(Nn)
LO,HI=.62,1.
