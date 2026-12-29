"""Cameras for view.cpp: matrices as the game has them (109 degrees), sun of the track, sky box. cam(eye, target, sun, like) -> bytes of a .dyn file"""
import struct, numpy as np
SUN={'desert1':(250,180,-10),'city1':(150,400,250)}
LIKE='view/like.dyn'
def cam(e,t,sun,like=LIKE):
    b=open(like,'rb').read(); e,t=np.array(e,float),np.array(t,float); f=(t-e)/np.linalg.norm(t-e); r=np.cross([0,1,0],f); r/=np.linalg.norm(r); u=np.cross(f,r); row=lambda v,k:np.r_[v*k,-v@e*k]; s=np.array(sun,float); s/=np.linalg.norm(s)
    c3=row(f,1); c2=c3*1.00111; c2[3]-=.5006; C=np.concatenate([row(r,.71512),row(u,1.27133),c2,c3,np.r_[e,0],np.r_[s,0]]).astype('<f4'); keep,o,m=[],100,struct.unpack_from('<I',b,96)[0]
    for _ in range(m):
        k,=struct.unpack_from('<i',b,o+68); z=bytearray(b[o:o+136+24*k]); o+=len(z)
        if z.startswith(b'sky'):
            old=np.frombuffer(b,'<f4',24).astype(float)[:16].reshape(4,4); O=np.frombuffer(bytes(z[72:136]),'<f4').astype(float).reshape(4,4); q=[0,1,3]; N=C[:16].astype(float).reshape(4,4)      # the sky goes with the eye
            M=np.zeros((4,4)); M[np.ix_(q,[0,1,2])]=N[q][:,:3]@np.linalg.inv(old[q][:,:3])@O[q][:,:3]; M[2]=M[3]*.9999; M=M.astype('<f4')
            z[72:136]=M.tobytes(); keep.append(bytes(z))
    return C.tobytes()+struct.pack('<I',len(keep))+b''.join(keep)
def path(lay):
    """main route: racing line, resampled every metre: points and direction"""
    import paths; from track import ai_routes
    c=ai_routes(lay)[0][2].astype(float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[c,c[:1]],axis=0),axis=1))]; n=int(d[-1]); x=np.arange(n); p=np.stack([np.interp(x,d,np.r_[c[:,i],c[0,i]]) for i in range(3)],1); return p
def chase(p,k,back=5.5,up=2.0,ahead=14):
    n=len(p); a=p[(k-3)%n]; b=p[(k+3)%n]; f=b-a; f/=np.linalg.norm(f); e=p[k]-f*back; e[1]+=up; t=p[(k+ahead)%n].copy(); t[1]+=.6; return e,t
