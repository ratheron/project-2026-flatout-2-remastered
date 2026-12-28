"""Depth of the cheeks, jaw flanks and temples (all characters). Front and side outline say nothing about it, only the 3/4 view shows it. If it is wrong the face looks like a wedge in the 3/4 view: nose and mouth reach the far outline,
from diagonally behind eye, nose and lips stick out behind the cheek. skin.rounding cannot repair that, its camera is fitted to the model itself.
Here the camera of head_34 comes from the PICTURES alone: points that are the same place in head_front (x), head_left (column = depth) and head_34. Then every face point has a depth from head_34 and from head_left, and the surface goes there
along its own direction. Middle line, eyes, nose, lips, the outline from the front, ear and neck stay.
driver.py: rounding=False; cheeks=dict(sure={name:((x,y) in head_front,(x,y) in head_left,(x,y) in head_34)}, share=.8 = weight of head_34 against head_left, amount=1., soft=60., on=(names of the sure points the surface has to pass through))"""
import json
from surface import *
CACHE=Path(__file__).resolve().parent/'cache'
SEEN=(61,33,129,4,2)      # face points that are sharp in all three pictures: corner of mouth and eye, wing, tip and foot of the nose
PAIR=((33,263),(133,362),(61,291),(129,358),(70,300),(105,334),(107,336),(159,386),(145,374),(160,387),(158,385),(153,380),(144,373),(246,466),(37,267),(40,270),(39,269),(185,409),(84,314),(181,405),(91,321),(146,375),(98,327),(64,294),(48,278),(115,344),(131,360),(198,420),(188,412),(122,351),(63,293),(66,296),(46,276),(53,283),(52,282),(65,295),(55,285))
FACE=((50,280),(205,425),(187,411),(207,427),(117,346),(118,347),(101,330),(36,266),(216,436),(212,432),(202,422),(214,434),(192,416),(213,433),(147,376),(123,352),(116,345),(104,333),(69,299),(68,298),(103,332),(67,297),(109,338),(135,364),(169,394),(170,395),(210,430),(211,431),(136,365),(150,379),(149,378),(54,284),(71,301),(139,368),(34,264),(227,447),(137,366),(138,367),(140,369),(32,262),(57,287),(43,273),(106,335),(182,406),(177,401))

def camera(c):
    """affine camera of head_34 on (x,y,z,1), portrait px, z = column of head_left, from the pictures alone. The points of the near half lie almost on one line (the further back, the further out), turn and depth can be exchanged there:
    only the distance of left and right points of the face says how far it is turned"""
    lm={k:np.array(v,float)[:468,:2] for k,v in json.load(open(CACHE/'lm.json')).items() if k.startswith(c.name+'_')}; F,L,Q=(lm[f'{c.name}_{v}'] for v in('front','left','34')); o=c.cheeks; ax=c.skull_axis
    X=[(F[i,0]-ax,F[i,1],L[i,0],1) for i in SEEN]; U=[Q[i] for i in SEEN]
    for f,l,q in o['sure'].values(): X.append((f[0]-ax,f[1],l[0],1)); U.append(q)
    X=np.array(X,float); U=np.array(U,float); I,J=np.array(PAIR).T; D=np.column_stack([F[J]-F[I],np.zeros((len(I),2))]); H=np.concatenate([X,D]); B=np.concatenate([U,Q[J]-Q[I]]); M=np.zeros((4,2))
    for k in(0,1):
        w=np.ones(len(H))
        for _ in range(40): M[:,k]=np.linalg.lstsq(H*w[:,None],B[:,k]*w,rcond=None)[0]; w=1/np.maximum(np.abs(H@M[:,k]-B[:,k]),4)**.5
    return M,(F,L,Q),np.abs(X@M-U)

def nearest(P,T,q):
    """nearest point of the surface to every q and the direction of the surface there (outwards, to larger z or away from the middle)"""
    a,b,d=P[T[:,0]],P[T[:,1]],P[T[:,2]]; n=np.cross(b-a,d-a); l=np.linalg.norm(n,axis=1); k=l>1e-6; a,b,d,n=a[k],b[k],d[k],n[k]/l[k][:,None]; out=[]; N=[]
    def edge(p,u,v): e=v-u; s=(((p-u)*e).sum(1)/np.maximum((e*e).sum(1),1e-9)).clip(0,1); return u+e*s[:,None]
    for p in q:
        h=((p-a)*n).sum(1); s=p-h[:,None]*n; v0,v1,v2=b-a,d-a,s-a; d00=(v0*v0).sum(1); d01=(v0*v1).sum(1); d11=(v1*v1).sum(1); d20=(v2*v0).sum(1); d21=(v2*v1).sum(1); e=np.maximum(d00*d11-d01*d01,1e-9); v=(d11*d20-d01*d21)/e; w=(d00*d21-d01*d20)/e; m=(v>=0)&(w>=0)&(v+w<=1)
        C=np.stack([np.where(m[:,None],s,1e6),edge(p,a,b),edge(p,b,d),edge(p,d,a)]); r=np.linalg.norm(C-p,axis=2); i,j=np.unravel_index(r.argmin(),r.shape); out.append(C[i,j]); N.append(n[j]*(np.sign(n[j]@[np.sign(p[0]),0,1]) or 1))
    return np.array(out),np.array(N)

def targets(c):
    """depth of every pair of face points: the MIDDLE of a pair in head_34 depends on the depth only, not on the width"""
    M,(F,L,Q),left=camera(c); o=c.cheeks; I,J=np.array(FACE).T; x=(F[J,0]-F[I,0])/2; y=(F[I,1]+F[J,1])/2; z4=((Q[I,0]+Q[J,0])/2-M[3,0]-M[0,0]*((F[I,0]+F[J,0])/2-c.skull_axis)-M[1,0]*y)/M[2,0]; s=o.get('share',.8); T=np.column_stack([-x,y,z4*s+L[I,0]*(1-s)])
    K=np.array([(f[0]-c.skull_axis,f[1],l[0]) for k,(f,l,_) in o['sure'].items() if k in o.get('on',())]).reshape(-1,3); return M,T,K,left

def fix(reg,d,t):
    from skin import Spline
    c=reg.c; o=c.cheeks; mm=abs(float(c.scale[0])); M,T,K,left=targets(c); L=c.landmarks; print('cheeks: camera of head_34 from the pictures alone, points off by',left.mean(1).round(1),'px, turned by %.0f degrees'%np.degrees(np.arctan2(M[2,0],M[0,0])))
    A=np.concatenate([T,np.repeat(K,3,0)]); A[:,0]=-np.abs(A[:,0]); start=d.copy(); eye=L['outerEye'][1]; mo=o.get('mouth',725)
    for it in range(o.get('rounds',3)):
        near=t[(d[t,0].min(1)<30)&(d[t,2].max(1)>480)]; S,N=nearest(d,near,A); V=(A-S).clip(-60,60)
        if it==0: first=V.copy(); sg=(V*N).sum(1)*mm
        q=d[np.unique(near)]; q=q[q[:,0]<8]; x,y,z=-q[:,0],q[:,1],q[:,2]; w_=np.zeros(len(q),bool); hold=(x<26)|((y>eye-26)&(y<eye+26)&(x<176)&(x>30))|((x<72)&(y>eye)&(y<655))|((np.abs(y-mo)<40)&(x<98))
        r=np.rint(y/12).astype(int); wide=np.array([x[r==k].max() if (r==k).any() else 0 for k in range(r.max()+1)]); hold|=(x>wide[r]-5)&(y>eye)&(z<700); hold|=z<575; hold|=y<150; hold|=y>np.interp(z,(560,690,860,960),(800,850,905,905)); H=q[hold]; H=H[::max(len(H)//420,1)]
        g=Spline(np.concatenate([S,H]),np.concatenate([V,np.zeros_like(H)]),o.get('soft',60.)); e=np.column_stack([-np.abs(d[:,0]),d[:,1],d[:,2]]); k=(d[:,2]>470)&(d[:,1]>90)&(d[:,1]<940); D=np.zeros_like(d); D[k]=g(e[k])*o.get('amount',1.)
        f=smooth(d[:,2],500,585)*smooth(np.abs(d[:,0]),4,34)*smooth(d[:,1],120,240)*(1-smooth(d[:,1],np.interp(d[:,2],(560,690,860,960),(800,850,905,905)),np.interp(d[:,2],(560,690,860,960),(850,895,935,935)))); D*=f[:,None]; D[:,0]*=np.where(d[:,0]>0,-1,1); d=d+D
    S,_=nearest(d,t[(d[t,0].min(1)<30)&(d[t,2].max(1)>480)],A); a,b=(np.linalg.norm(v,axis=1)*mm for v in(first,A-S)); print('cheeks: distance of the face points of the pictures from the surface, mm: median %.1f -> %.1f, 90%% %.1f -> %.1f; moved by up to %.1f mm'%(np.median(a),np.median(b),np.percentile(a,90),np.percentile(b,90),np.linalg.norm(d-start,axis=1).max()*mm)); return d
