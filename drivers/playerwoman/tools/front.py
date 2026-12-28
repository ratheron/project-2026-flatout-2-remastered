"""The face as the player sees it (front and 34), on the finished head. driver.py: chin_front=dict(edge=((mm from the middle, mm above the lowest point of the chin),...) read off head_front, low=height of that point in mm),
soft_light=.7 or dict(k=.7), calm=(((x,y,z) mm,(rx,ry,rz) mm,times),...)

edge()  the lower edge of chin and jaw from the front as ONE round line: jaw.py leaves the middle 14 mm of the chin to midline.py, where the two met the line had a corner (0.7 mm off the round line is enough to see it).
        The place is moved by a field, so the part Portrait and the part Neck stay together; it fades out 24 mm up the chin and 40 mm back under the jaw.
light() the picture has the shade of the form in it already (dark below the cheekbones, under the nose, under the lip); the light of the game darkens the same places once more: measured .73 instead of .95 beside the mouth, the
        face looks gaunt. The directions of the surface are turned a little to the front there: the form stays, the second shade gets weak. Hair stays as it is.
throat()  the corner between chin and neck becomes a curve.
calm()  folds of the skin (below the ear) evened out: only the points move, in proportion to a round region around a place, both sides."""
from surface import *

def ends(p,t):
    """points on an open edge (number of the welded point)"""
    _,first,k=np.unique(p.round(3),axis=0,return_index=True,return_inverse=True); k=k.ravel(); e=np.sort(k[t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)],1); e=e[e[:,0]!=e[:,1]]; u,n=np.unique(e,axis=0,return_counts=True); return first,k,u,np.unique(u[n==1])

def low_edge(p,t,front=20.,step=.5,far=54.):
    """height and depth of the lower edge of the head from the front by distance from the middle, mean of both sides"""
    e=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0); e=e[(p[e,2].min(1)>front)&(p[e,1].min(1)<705)]; s=np.linspace(0,1,13)[:,None,None]; q=(p[e[:,0]]*(1-s)+p[e[:,1]]*s).reshape(-1,3); X=np.arange(0,far,step); Y=np.zeros((2,len(X))); Z=np.zeros((2,len(X)))
    for j,sg in enumerate((-1,1)):
        for i,x in enumerate(X): k=np.nonzero(np.abs(q[:,0]*sg-x)<step*.75)[0]; m=k[q[k,1].argmin()] if len(k) else -1; Y[j,i],Z[j,i]=(q[m,1],q[m,2]) if len(k) else (np.nan,np.nan)
    from costume import gauss,fill
    return X,fill(np.nanmean(Y,0)),gauss(fill(np.nanmean(Z,0)),3.)

def edge(model,cfg):
    from costume import gauss
    o=cfg.chin_front; d=dict(model.parts); H=d['Portrait']; n0=None
    for it in range(3):
        p=H['pos']*1000; X,Y,Z=low_edge(p,H['tris']); G=o['low']+np.interp(X,*zip(*o['edge'])); G=gauss(G,3.); dy=gauss(G-Y,1.2)*(1-smooth(X,*o.get('side',(43.,52.)))); n0=dy.copy() if n0 is None else n0
        for nm in('Portrait','Neck'):
            q=d[nm]; p=q['pos']*1000; a=np.abs(p[:,0]); y,z=np.interp(a,X,Y),np.interp(a,X,Z); w=(1-smooth(p[:,1]-y,2.,o.get('up',24.)))*(1-smooth(z-p[:,2],8.,o.get('back',40.)))*(a<X[-1]); p[:,1]+=np.interp(a,X,dy)*w; q['pos']=(p/1000).astype(q['pos'].dtype)
    p=H['pos']*1000; X,Y,Z=low_edge(p,H['tris']); print('chin from the front: line of the picture minus model, mm, every 4 mm: before',n0[::8].round(1).tolist(),'after',(np.interp(X,*zip(*o['edge']))+o['low']-Y)[::8].round(1).tolist())

def light(model,cfg):
    o=cfg.soft_light; o=o if isinstance(o,dict) else dict(k=o); d=dict(model.parts); H=d['Portrait']; p=H['pos']*1000; t=H['tris']
    for mid,half in getattr(cfg,'calm_light',()):      # one direction of the surface per place where thin triangles have a wrong one (a grey patch in front of the ear)
        ax=np.column_stack([np.abs(p[:,0]),p[:,1:]]); f=np.sqrt((((ax-mid)/half)**2).sum(1)); g=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]); c=p[t].mean(1); g*=np.where(g[:,0]*c[:,0]<0,-1,1)[:,None]; k=np.nonzero(f<1)[0]; m=np.nonzero(f[t].min(1)<1.6)[0]; w=np.exp(-((p[k][:,None]-c[m][None])**2).sum(-1)/2/4.**2); s=(1-smooth(f[k],.6,1.))[:,None]; H['normal']=H['normal'].copy(); H['normal'][k]=unit(unit(H['normal'][k])*(1-s)+unit(w@g[m])*s).astype(H['normal'].dtype); print('light evened at',mid,len(k),'points')
    to=np.array(o.get('to',(0.,.22,.97)))
    for nm,q in model.parts:
        if nm not in('Portrait','Neck','Ear'): continue
        x,y,z=(q['pos']*1000).T; a=np.degrees(np.arctan2(np.abs(x),z-o.get('axis',-20.))); n_=unit(q['normal']); bad=(np.abs(x)>45)&(n_[:,0]*np.sign(x)<-.2)&(nm=='Portrait')&(z>-12); q['normal']=np.where(bad[:,None],-n_,n_).astype(q['normal'].dtype); print('light:',nm,int(bad.sum()),'points turned outwards') if bad.any() else 0; w=(1-smooth(a,*o.get('side',(50.,95.))))*(1-smooth(y,*o.get('top',(772.,800.))))*(1-smooth(np.abs(x),50,57)*smooth(y,738,750))*smooth(y,*o.get('low',(585.,620.))); n=unit(q['normal']); q['normal']=unit(n+o['k']*w[:,None]*to).astype(q['normal'].dtype)
    print('light: second shade of the face softened')

def calm(model,cfg):
    H=dict(model.parts)['Portrait']; p=H['pos']*1000; t=H['tris']; first,k,e,fix=ends(p,t); P=p[first].astype(float); keep=np.zeros(len(P),bool); keep[fix]=True; keep[np.bincount(e.ravel(),minlength=len(P))==0]=True; deg=np.maximum(np.bincount(e.ravel(),minlength=len(P)),1)[:,None]; N0=None
    for mid,half,n in cfg.calm:
        q=np.column_stack([np.abs(P[:,0]),P[:,1:]]); f=np.sqrt((((q-mid)/half)**2).sum(1)); w=((1-smooth(f,.55,1.))*~keep)[:,None]; P0=P.copy()
        for i in range(n):      # there and back a little less: folds go, the volume stays
            for lam in(.55,-.3): s=np.zeros_like(P); np.add.at(s,e[:,0],P[e[:,1]]); np.add.at(s,e[:,1],P[e[:,0]]); P=P+lam*w*(s/deg-P)
        print('skin calmed at',mid,'moved by up to',np.linalg.norm(P-P0,axis=1).max().round(1),'mm')
    q=np.linalg.norm(P[k]-p,axis=1); H['pos']=(P[k]/1000).astype(H['pos'].dtype); nn=normals(P[k],t); f=smooth(q,.05,.5)[:,None]; o_=unit(H['normal']); nn=nn*np.sign((nn*o_).sum(1))[:,None]; H['normal']=unit(o_*(1-f)+nn*f).astype(H['normal'].dtype)

def throat(model,cfg):
    """the corner between the underside of the chin and the neck becomes a curve as in head_left: head and neck together, points only pulled towards their neighbours (a corner that points inwards fills up)"""
    mid,half,n=cfg.throat_round; d=dict(model.parts); Q=[d['Portrait'],d['Neck']]; p=np.vstack([q['pos'] for q in Q]).astype(float)*1000; t=np.vstack([Q[0]['tris'],Q[1]['tris']+len(Q[0]['pos'])]); _,first,k=np.unique(np.round(p/.05).astype(int),axis=0,return_index=True,return_inverse=True); k=k.ravel(); P=p[first]; tt=k[t]; tt=tt[(tt[:,0]!=tt[:,1])&(tt[:,1]!=tt[:,2])&(tt[:,0]!=tt[:,2])]; e=np.unique(np.sort(np.vstack([tt[:,[0,1]],tt[:,[1,2]],tt[:,[2,0]]]),1),axis=0); deg=np.maximum(np.bincount(e.ravel(),minlength=len(P)),1)[:,None]; w=(1-smooth(np.sqrt((((P-mid)/half)**2).sum(1)),.4,1.))[:,None]*(np.bincount(e.ravel(),minlength=len(P))>0)[:,None]; P0=P.copy()      # points without a triangle stay
    for _ in range(n): s=np.zeros_like(P); np.add.at(s,e[:,0],P[e[:,1]]); np.add.at(s,e[:,1],P[e[:,0]]); P=P+.5*w*(s/deg-P)
    g=np.cross(P[tt[:,1]]-P[tt[:,0]],P[tt[:,2]]-P[tt[:,0]]); nn=np.zeros_like(P); [np.add.at(nn,tt[:,i],g) for i in range(3)]; nn=unit(nn); m=np.linalg.norm(P-P0,axis=1); o=0
    for q in Q:
        j=k[o:o+len(q['pos'])]; o+=len(j); f=smooth(m[j],.05,.6)[:,None]; q['pos']=np.where(m[j][:,None]>0,P[j]/1000,q['pos']).astype(q['pos'].dtype); a=unit(q['normal']); b=nn[j]*np.where((nn[j]*a).sum(1)<0,-1,1)[:,None]; q['normal']=unit(a*(1-f)+b*f).astype(q['normal'].dtype)
    print('throat rounded, moved by up to',m.max().round(1),'mm')
