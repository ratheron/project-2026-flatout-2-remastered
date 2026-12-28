"""Seams that no pose opens. Shoulder piece, chest, neck, collar and arms are pieces of their own that only lie ON the body; with weights of their own they lift off it when an arm goes down. Two steps, for the finished model of any driver:
  1. every point that lies on (or up to a few mm above or below) a piece under it gets the two weights with which it follows the place it lies on, tried in many poses; its neighbours in the same piece follow little by little
  2. the edge that lies hidden below another piece (the opening of the body under the shoulder piece, for example) is held to the underside of that piece: it follows it in every pose and closes the seam from behind. Only above the waist: hems swing
  3. only in a box that is asked for (BARE: the bare shoulders of sally): an edge that lies on top goes 4 mm below the surface it lies on where both pieces show the same plain colour (skin on skin): nobody sees where they cross
Other edges that are to be seen do not move, picture and triangles stay as they are. Hair, head, ears and eyes are left out: they are meant to slide; so are hems that swing apart.
    m=seal(m,parts,gender,kit,picture)      m: pos (m), normal, tris, uv, W; parts: name per point; lock: points that must stay (they lie on points of the head, which is not in m); picture and box (smallest and largest |x|,y,z): only for step 3"""
import sys; from pathlib import Path; import numpy as np
FREE=('Portrait','Hair','HairIn','Ear','Eyes','Lock','Strands','Hands')
BARE=dict(sally=((.04,.575,-.16),(.22,.66,.05)))
AS_IS=dict(playerman=('Collar',),frank=('Collar',))       # these collars open further when they follow what lies below them (walking)
THIN=dict(playerman=2,jack=1,jason=1,ray=0,frank=0,playerwoman=1,sofia=0,katie=1,sally=0)       # after thinning (shared.py): how far the step goes, by measurement (gap.py)
RANK=dict(Body=0,Arms=1,Chest=2,Yoke=3,Neck=4,Collar=5)

def rz(w): w=np.radians(w); return np.array([[np.cos(w),-np.sin(w),0],[np.sin(w),np.cos(w),0],[0,0,1.]])
def ry(w): w=np.radians(w); return np.array([[np.cos(w),0,np.sin(w)],[0,1,0],[-np.sin(w),0,np.cos(w)]])
def rx(w): w=np.radians(w); return np.array([[1,0,0],[0,np.cos(w),-np.sin(w)],[0,np.sin(w),np.cos(w)]])
def poses(kit):
    """the poses of the game and arms in all directions"""
    o=[kit.POSES[k] for k in('seat','arms_up','walk')]
    for a in(-75,-62,-35,30): o.append({7:rz(a),9:rz(-a)}); o.append({7:rz(-a),9:rz(a)})
    for a in(-60,45): o+= [{7:ry(a),9:ry(-a)},{7:ry(a)@rz(-45),9:ry(-a)@rz(45)},{7:ry(a)@rz(45),9:ry(-a)@rz(-45)}]
    o+=[{7:rz(-62)},{9:rz(62)},{5:rx(12)},{5:ry(20),6:ry(30)},{1:rx(-82),3:rx(-82)},{1:rx(-40),3:rx(30)}]; return o
def bones(kit,g):
    """rotation and shift of every bone in every pose: (poses,11,3,3), (poses,11,3)"""
    J=kit.joints(g); RR=[];TT=[]
    for P in poses(kit):
        R=[None]*11; T=[None]*11
        for i in range(11):
            L=P.get(i,np.eye(3)); q=kit.PARENT[i]
            if q<0: R[i]=L; T[i]=J[i]-L@J[i]
            else: R[i]=R[q]@L; T[i]=R[q]@J[i]+T[q]-R[i]@J[i]
        RR.append(R); TT.append(T)
    return np.array(RR),np.array(TT)

def weld(p): return np.unique(np.round(p*1e4).astype(int),axis=0,return_inverse=True)[1].ravel()
def pieces(p,t):
    """number of the piece per point (joined where points lie on the same place)"""
    inv=weld(p); f=inv[t]; l=np.arange(inv.max()+1)
    while True:
        m=l[f].min(1); n=l.copy()
        for i in range(3): np.minimum.at(n,f[:,i],m)
        n=n[n]
        if (n==l).all(): return l[inv],inv
        l=n
def near(P,a,b,c):
    """weights of the corners for the place on the triangle a,b,c nearest to P"""
    ab,ac,ap=b-a,c-a,P-a; d1,d2=(ab*ap).sum(1),(ac*ap).sum(1); bp=P-b; d3,d4=(ab*bp).sum(1),(ac*bp).sum(1); cp=P-c; d5,d6=(ab*cp).sum(1),(ac*cp).sum(1); vc=d1*d4-d3*d2; vb=d5*d2-d1*d6; va=d3*d6-d5*d4; e=1e-24; s=1/(va+vb+vc+e); u=np.column_stack([1-(vb+vc)*s,vb*s,vc*s]); o=np.zeros(len(P)); i=o+1
    def put(k,x,y,z): u[k]=np.column_stack([x,y,z])[k]
    t=(d4-d3)/(d4-d3+d5-d6+e); put((va<=0)&(d4-d3>=0)&(d5-d6>=0),o,1-t,t); t=d2/(d2-d6+e); put((vb<=0)&(d2>=0)&(d6<=0),1-t,o,t); t=d1/(d1-d3+e); put((vc<=0)&(d1>=0)&(d3<=0),1-t,t,o); put((d6>=0)&(d5<=d6),o,o,i); put((d3>=0)&(d4<=d3),o,i,o); put((d1<=0)&(d2<=0),i,o,o); return u
def attach(q,n,V,N,reach):
    """nearest place on the triangles V (k,3,3) with normals N, not facing away: triangle, corner weights, distance"""
    lo,hi=V.min(1)-reach,V.max(1)+reach; best=np.full(len(q),9.); tri=np.zeros(len(q),int); bar=np.zeros((len(q),3))
    for i in range(0,len(q),400):
        x=q[i:i+400]; z=np.nonzero(((x.max(0)>=lo)&(x.min(0)<=hi)).all(1))[0]
        if not len(z): continue
        k=(x[:,None]>=lo[z][None]).all(-1)&(x[:,None]<=hi[z][None]).all(-1)&(n[i:i+400]@N[z].T>.2); a,b=np.nonzero(k); b=z[b]
        if not len(a): continue
        u=near(x[a],V[b,0],V[b,1],V[b,2]); d=np.linalg.norm((V[b]*u[:,:,None]).sum(1)-x[a],axis=1); o=np.lexsort((d,a)); a,b,u,d=a[o],b[o],u[o],d[o]; f=np.r_[True,a[1:]!=a[:-1]]; j=a[f]+i; best[j],tri[j],bar[j]=d[f],b[f],u[f]
    return tri,bar,best
def frame(A,B,C): a=B-A; n=np.cross(a,C-A); a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12); n=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-18); return np.stack([a,np.cross(n,a),n],-2)
def move(p,W2,RR,TT):
    """points in all poses with two bones each (a,wa,b,wb): (poses,n,3)"""
    a,wa,b,wb=W2; f=lambda i: np.einsum('knij,nj->kni',RR[:,i],p)+TT[:,i]; return f(a)*wa[None,:,None]+f(b)*wb[None,:,None]
def label(L,p,uv):
    """'Body' that lies on the hair of the skin is hair (Sally)"""
    L=np.asarray(L).astype(object).copy(); k=(L=='Body')&(p[:,1]>.40)&(uv[:,0]*4096>2200)&(uv[:,1]*4096<1300); return L,k

def rims(p,t,inv):
    """places on open edges (True per place)"""
    T=inv[t]; ok=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2]); e=np.sort(T[ok][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,c=np.unique(e,axis=0,return_counts=True); o=np.zeros(inv.max()+1,bool); o[u[c==1]]=True; return o
def fit(x,T,B,w2,own,RR,TT,p):
    """points x that lie on triangles T (corner weights B): the two weights with which they follow the place in all poses; where they should be; per pose and point how far they are from it"""
    r=np.arange(len(x)); V0=p[T]; off=np.einsum('nij,nj->ni',frame(V0[:,0],V0[:,1],V0[:,2]),x-(V0*B[:,:,None]).sum(1)); Q=np.stack([move(p[T[:,j]],[q[T[:,j]] for q in w2],RR,TT) for j in range(3)],2); goal=(Q*B[None,:,:,None]).sum(2)+np.einsum('knij,kni->knj',frame(Q[:,:,0],Q[:,:,1],Q[:,:,2]),np.broadcast_to(off,(len(RR),*off.shape)))
    have=np.concatenate([np.stack([w2[0][T],w2[2][T]],-1).reshape(len(T),-1),own[0][:,None],own[2][:,None]],1); at=np.einsum('kbij,nj->knbi',RR,x)+TT[:,None]; E0=np.full(len(x),1e9); a,b,w0=own[0].copy(),own[2].copy(),own[1].copy()
    for i in range(have.shape[1]):
        for j in range(i+1,have.shape[1]):
            A,C=have[:,i],have[:,j]; pa,pb=at[:,r,A],at[:,r,C]; df=pa-pb; w=((df*(goal-pb)).sum((0,2))/np.maximum((df**2).sum((0,2)),1e-12)).clip(0,1); w=np.rint(w*255)/255; E=((pa*w[:,None]+pb*(1-w[:,None])-goal)**2).sum(-1).mean(0); g=E<E0*.98; E0[g]=E[g]; a[g],b[g],w0[g]=A[g],C[g],w[g]
    N=frame(Q[:,:,0],Q[:,:,1],Q[:,:,2])[:,:,2]; return (a,w0,b,1-w0),goal,N

def plain(im,p,vn,fn,uv,t,inv,own,oth,places,reach):
    """places of an edge around which the piece (triangles own) and what lies below it (oth) have the same colour and no pattern"""
    from PIL import Image
    a=np.asarray(Image.fromarray(im[...,:3]).resize((1024,1024),Image.BOX)).astype(float); ok=np.zeros(inv.max()+1,bool); near_=np.isin(inv[t[own]],places).any(1); ring=np.unique(inv[t[own[near_]]]); T=own[np.isin(inv[t[own]],ring).any(1)]; B=np.array([[1,1,1],[4,1,1],[1,4,1],[1,1,4]],float); B/=B.sum(1,keepdims=True)
    x=np.concatenate([(p[t[T]]*b[None,:,None]).sum(1) for b in B]); n=np.concatenate([(vn[t[T]]*b[None,:,None]).sum(1) for b in B]); w=np.concatenate([(uv[t[T]]*b[None,:,None]).sum(1) for b in B]); n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]; c=look(a,w); tri,bar,d=attach(x,n,p[t[oth]],fn[oth],reach); e=look(a,(uv[t[oth[tri]]]*bar[:,:,None]).sum(1)); on=d<reach; P=np.zeros((inv.max()+1,3)); P[inv]=p
    for q in places:
        k=((x-P[q])**2).sum(1)<.022**2
        if k.sum()<4 or (k&on).sum()<3: continue
        if np.abs(c-e)[k&on].mean(1).max()<13 and np.ptp(c[k],0).max()<38 and np.ptp(e[k&on],0).max()<38: ok[q]=True
    return ok
def look(im,uv):
    """colour at places of the picture, between the pixels"""
    s=im.shape[0]; x,y=(uv*s-.5).clip(0,s-1.001).T; i,j=y.astype(int),x.astype(int); a,b=(y-i)[:,None],(x-j)[:,None]; g=lambda i,j: im[i,j,:3]; return (g(i,j)*(1-b)+g(i,j+1)*b)*(1-a)+(g(i+1,j)*(1-b)+g(i+1,j+1)*b)*a

def seal(m,L,gender,kit,im=None,box=None,as_is=(),lock=None,reach=.005,spread=.035,under=.012,apart=.009,talk=''):
    p=np.asarray(m['pos'],float).copy(); t=m['tris']; L,hair=label(L,p,m['uv']); comp,inv=pieces(p,t); use=np.zeros(len(p),bool); use[t]=True; RR,TT=bones(kit,gender); a,wa,b,wb=kit.two(m['W']); w2=[a,wa/255.,b,wb/255.]; ids=np.unique(comp[use]); r_=np.arange
    # pieces that take part, in the order body, arms, chest, shoulder piece, neck, collar
    P=[]
    for c in ids:
        k=use&(comp==c); n,q=np.unique(L[k].astype(str),return_counts=True); nm=n[q.argmax()]
        if nm in FREE or hair[k].mean()>.6 or nm not in RANK: continue
        P.append((RANK[nm]-(1e-6*k.sum() if nm=='Body' else 0),nm,c,k))
    P.sort(key=lambda x:x[0]); edge=rims(p,t,inv); fn=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1),1e-18)[:,None]; vn=np.asarray(m['normal'],float); vn=vn/np.maximum(np.linalg.norm(vn,axis=1),1e-9)[:,None]; fn*=np.sign(np.sign((fn*vn[t[:,0]]).sum(1)).sum()); note=[]; uv=np.asarray(m['uv'],float); stay=np.zeros(inv.max()+1,bool); stay[inv[np.isin(L,FREE)&use]]=True      # places the head, the hair or the ears share with a piece
    if lock is not None: stay[inv[lock]]=True
    one=lambda k: np.nonzero(k)[0][np.unique(inv[k],return_index=True)[1]]      # one point per place
    for i,(rk,nm,c,k) in enumerate(P):
        base=[x[2] for x in P[:i]]
        if not base or nm in as_is: continue
        ti=np.nonzero(np.isin(comp[t[:,0]],base))[0]; v=one(k)
        if nm=='Neck': e_=p[v[edge[inv[v]]]]; v=v[np.array([np.min(((e_-x)**2).sum(1)) for x in p[v]])<.015**2] if len(e_) else v[:0]
        v=v[~stay[inv[v]]]
        if not len(v): continue
        tri,bar,d=attach(p[v],vn[v],p[t[ti]],fn[ti],reach); on=d<reach
        if not on.any(): continue
        y=v[on]; T=t[ti[tri[on]]]; own=[q[y] for q in w2]; (ba,bw,bb,bc),goal,_=fit(p[y],T,bar[on],w2,own,RR,TT,p); e0=np.linalg.norm(move(p[y],own,RR,TT)-goal,axis=-1).max(0)*1000
        r=r_(len(y)); nW=np.zeros((len(y),11)); np.add.at(nW,(r,ba),bw); np.add.at(nW,(r,bb),bc); s=1-np.clip((d[on]-.6*reach)/(.4*reach),0,1)
        # change of the weights, spread over the rest of the piece: held on the attached points, dying away with the distance
        full=np.zeros((inv.max()+1,11)); cur=np.zeros_like(full); w=one(k); np.add.at(cur,(inv[w],w2[0][w]),w2[1][w]); np.add.at(cur,(inv[w],w2[2][w]),w2[3][w]); hold=np.zeros(len(full)); hold[inv[y]]=s; full[inv[y]]=(nW-cur[inv[y]])*s[:,None]; hold[stay]=1; full[stay]=0; fixed=full.copy()
        f=inv[t[comp[t[:,0]]==c]]; e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); e=np.unique(np.sort(e,1),axis=0); pos=np.zeros((len(full),3)); pos[inv]=p; ln=np.linalg.norm(pos[e[:,0]]-pos[e[:,1]],axis=1); ew=1/np.maximum(ln,1e-3); den=np.zeros(len(full)); np.add.at(den,e[:,0],ew); np.add.at(den,e[:,1],ew); med=np.median(ln); damp=1/(1+(med/spread)**2)
        for _ in range(int(3*spread/med)+8):
            z=np.zeros_like(full); np.add.at(z,e[:,0],full[e[:,1]]*ew[:,None]); np.add.at(z,e[:,1],full[e[:,0]]*ew[:,None]); z=z/np.maximum(den,1e-9)[:,None]*damp; full=fixed+z*(1-hold[:,None])
        new=(cur+full).clip(0); new/=np.maximum(new.sum(1,keepdims=True),1e-9); idx=np.nonzero(k)[0]; na,qa,nb,qb=kit.two(new[inv[idx]]); w2[0][idx],w2[1][idx],w2[2][idx],w2[3][idx]=na,qa/255.,nb,qb/255.
        e1=np.linalg.norm(move(p[y],[q[y] for q in w2],RR,TT)-goal,axis=-1).max(0)*1000; note.append(f'{nm} on what lies below: {len(y)} points, moved apart by up to {e0.max():.1f} mm (95%: {np.quantile(e0,.95):.1f}) -> {e1.max():.1f} ({np.quantile(e1,.95):.1f})')
    # hidden edges are held to the underside of the piece above them
    e=np.sort(inv[t][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); e=np.unique(e[e[:,0]!=e[:,1]],axis=0); new=[]; done=np.zeros(inv.max()+1,bool)
    for rk,nm,c,k in P:
        if nm=='Collar': continue
        v=one(k); v=v[~stay[inv[v]]]; y=v[edge[inv[v]]]; ti=np.nonzero(np.isin(comp[t[:,0]],[x[2] for x in P if x[2]!=c and x[1]!='Collar']))[0]
        if not len(y) or not len(ti): continue
        z=one(k&np.isin(inv,np.unique(e[np.isin(e,inv[y]).any(1)]))); tri,bar,d=attach(p[z],vn[z],p[t[ti]],fn[ti],under); n=fn[ti[tri]]; foot=(p[t[ti[tri]]]*bar[:,:,None]).sum(1); h=((p[z]-foot)*n).sum(1); side=np.linalg.norm(p[z]-foot-n*h[:,None],axis=1); hid=(d<under)&(h<-.00005)&(side<.0006)&(p[z][:,1]>(.2 if gender=='male' else .36)); H=np.zeros(inv.max()+1); H[inv[z]]=np.where((d<under)&(side<.0006),h,0.); up=np.zeros(len(H),bool); q=H>0; np.logical_or.at(up,e[:,0],q[e[:,1]]); np.logical_or.at(up,e[:,1],q[e[:,0]])      # up: a neighbour lies above, the surfaces cross there
        pos=np.zeros((len(H),3)); pos[inv]=p; low=np.zeros(len(H))      # there the point comes up only as far as the crossing moves by 1 mm
        for x,y in((e[:,0],e[:,1]),(e[:,1],e[:,0])): g=(H[x]<0)&(H[y]>0); x,y=x[g],y[g]; l=np.linalg.norm(pos[x]-pos[y],axis=1); f=np.minimum(H[y]/(H[y]-H[x])+.001/np.maximum(l,1e-4),1); np.minimum.at(low,x,-H[y]*(1-f)/f)
        y=v[edge[inv[v]]]
        g=np.nonzero(hid&edge[inv[z]])[0]
        if im is not None and box is not None:
            x=np.column_stack([np.abs(p[z][:,0]),p[z][:,1:]]); f=np.nonzero(edge[inv[z]]&(d<reach)&(h>-.00005)&(side<.0006)&((x>box[0])&(x<box[1])).all(1))[0]
            if len(f):
                ok=plain(im,p,vn,fn,uv,t,inv,np.nonzero(comp[t[:,0]]==c)[0],ti,inv[z[f]],reach+.001); f=f[ok[inv[z[f]]]]; note.append(f'{nm}: {len(f)} points of its edge that lie on top of plain colour go below it')
                if len(f): y=z[f]; T=t[ti[tri[f]]]; w,goal,N=fit(p[y],T,bar[f],w2,[q[y] for q in w2],RR,TT,p); dv=move(p[y],w,RR,TT)-goal; ok=np.linalg.norm(dv,axis=-1)[:5].max(0)<apart; new.append((y[ok],foot[f][ok]-n[f][ok]*.004,[q[ok] for q in w]))
        if not len(g): continue
        y=z[g]; T=t[ti[tri[g]]]; own=[q[y] for q in w2]; e0=None; w,goal,N=fit(p[y],T,bar[g],w2,own,RR,TT,p); dv=move(p[y],w,RR,TT)-goal; ok=np.linalg.norm(dv,axis=-1)[:5].max(0)<apart; need=np.clip(.0005+(dv*N).sum(-1)[:5].max(0),.0005,.005); to=np.where(up[inv[y]],np.maximum(np.minimum(low[inv[y]],-need),np.minimum(h[g],-need)),-need); new.append((y[ok],foot[g][ok]+n[g][ok]*to[ok][:,None],[q[ok] for q in w])); note.append(f'{nm}: {int(ok.sum())} of {int(edge[inv[one(k)]].sum())} points of its edge lie hidden and are held to the underside of the piece above (before {np.median(-h[g])*1000:.1f} mm below it, now {np.median(-to)*1000:.1f}; {int(up[inv[y]].sum())} where the surfaces cross); {int((~ok).sum())} swing apart and stay')
    q=p.copy(); at=inv
    for y,x,w in new:
        sh=np.zeros((inv.max()+1,3)); sh[inv[y]]=x-p[y]; own=np.full(inv.max()+1,-1); own[inv[y]]=r_(len(y)); j=np.nonzero((own[inv]>=0)&(comp==comp[y[0]]))[0]; o=own[inv[j]]; q[j]=p[j]+sh[inv[j]]
        for i in range(4): w2[i][j]=w[i][o]
    for x in note: print('seams:',talk,x)
    W=np.zeros((len(p),11)); r=r_(len(p)); np.add.at(W,(r,w2[0]),w2[1]); np.add.at(W,(r,w2[2]),w2[3]); return dict(m,W=W.astype(np.asarray(m['W']).dtype),pos=q.astype(np.asarray(m['pos']).dtype))

def stitch(A,tA,B,tB,kit,reach=.0012,talk=''):
    """two parts that meet at a seam (neck and head) after thinning: a point of A in the middle of an edge of B lies on it in the T-pose but leaves it in others, because its weights are not those between the two ends. It gets place and weight from the ends. Returns (pos,W) of A, how many, the farthest move in mm"""
    p,W=A['pos'].astype(float).copy(),A['W'].astype(float).copy(); ia,ib=weld(p),weld(B['pos']); T=ib[tB]; ok=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2]); E=np.concatenate([tB[ok][:,[i,(i+1)%3]] for i in range(3)]); _,iv,c=np.unique(np.sort(ib[E],1),axis=0,return_inverse=True,return_counts=True); E=E[c[iv.ravel()]==1]; q=B['pos'].astype(float); a,b=q[E[:,0]],q[E[:,1]]; ends=np.unique(np.round(q[E.ravel()]*1e4).astype(int),axis=0); ends={tuple(x) for x in ends}; edge=rims(p,tA,ia); n=0; far=0.
    for v in np.nonzero(edge)[0]:
        j=np.nonzero(ia==v)[0]; x=p[j[0]]
        if tuple(np.round(x*1e4).astype(int)) in ends: continue
        u=((x-a)*(b-a)).sum(1)/np.maximum(((b-a)**2).sum(1),1e-14); d=np.linalg.norm(a+(b-a)*u.clip(0,1)[:,None]-x,axis=1); d[(u<.02)|(u>.98)]=9; k=int(d.argmin())
        if d[k]>reach: continue
        w=B['W'][E[k,0]]*(1-u[k])+B['W'][E[k,1]]*u[k]; p[j]=a[k]+(b[k]-a[k])*u[k]; W[j]=w; n+=1; far=max(far,d[k]*1000)
    if n: print('seams:',talk,f'{n} points of the seam lay in the middle of an edge of the other part and follow it now (moved by up to {far:.2f} mm)')
    return p.astype(A['pos'].dtype),W.astype(A['W'].dtype)

def fill(A,tA,B,tB,wide=.005,talk=''):
    """triangles that close the holes at the seam of two thinned parts: where an edge of B runs straight past corner points of the rim of A. They hang on the points of A"""
    def open_(g,t):
        i=weld(g['pos']); T=i[t]; ok=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2]); E=np.concatenate([t[ok][:,[j,(j+1)%3]] for j in range(3)]); _,iv,c=np.unique(np.sort(i[E],1),axis=0,return_inverse=True,return_counts=True); return E[c[iv.ravel()]==1]
    k=lambda g,v: tuple(np.round(g['pos'][v]*1e4).astype(int)); EA,EB=open_(A,tA),open_(B,tB); nb={}; at={}
    for a,b in EA: x,y=k(A,a),k(A,b); nb.setdefault(x,set()).add(y); nb.setdefault(y,set()).add(x); at[x]=a; at[y]=b
    new=[]; big=0.
    for a,b in EB:
        x,y=k(B,a),k(B,b)
        if x not in nb or y not in nb or y in nb[x]: continue
        l=np.linalg.norm(np.subtract(x,y)); best=None; todo=[(0.,[x])]      # shortest way along the rim of A
        while todo:
            d,w=min(todo,key=lambda q:q[0]); todo.remove((d,w))
            if w[-1]==y: best=w; break
            if len(w)<9: todo+= [(d+np.linalg.norm(np.subtract(w[-1],n)),w+[n]) for n in nb[w[-1]] if n not in w and d+np.linalg.norm(np.subtract(w[-1],n))<1.8*l+30]
        if best is None: continue
        q=np.array(best,float)/1e4; e=q[-1]-q[0]; u=((q-q[0])@e/max(e@e,1e-14)).clip(0,1); h=np.linalg.norm(q-q[0]-e*u[:,None],axis=1).max()
        if not .0003<h<wide: continue
        v=[at[n] for n in best]; big=max(big,h*1000)
        for i in range(1,len(v)-1):
            f=[v[0],v[i],v[i+1]]; n=np.cross(A['pos'][f[1]]-A['pos'][f[0]],A['pos'][f[2]]-A['pos'][f[0]]); new.append(f if n@A['normal'][f].sum(0)>0 else f[::-1])
    if not new: return tA
    f=A['pos'][tA[:2000]]; same=(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])*A['normal'][tA[:2000]].sum(1)).sum()>0; new=np.array(new,tA.dtype); print('seams:',talk,f'{len(new)} triangles close holes at the seam (up to {big:.1f} mm wide)'); return np.concatenate([tA,new if same else new[:,::-1]])
