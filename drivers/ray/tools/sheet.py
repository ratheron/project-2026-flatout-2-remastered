"""Hair behind and above the ears, seen from the front (hair in one piece with the head, grown out of it). The skin of the head is laid out for a bald head: where the hair grows out sideways its front lies on a few texels only
and shows long horizontal streaks. Those triangles get their own place on the skin, laid on flat from in front, with the hair of head_front.png on it.
shell.grown.sheet=dict(at=((x,y),(x,y)) free places for his right and left side, size=(w,h), side=(px from the middle, from .. to), rows=(from .. to) of head_front)"""
from surface import *

def edges(c):
    """per row of head_front and side (right, left): px from the middle to the outer edge of skin or ear, and to the outline of the hair (0 = none)"""
    from skin import matte,classes,soft_line
    m=matte(c.name,'front'); f=classes(c.name,'front'); ax=int(round(c.skull_axis)); E=np.zeros((2,1254)); O=np.zeros((2,1254)); r0,r1=int(c.landmarks['forehead'][1]),int(c.landmarks['lobe'][1])+45
    for s,sg in enumerate((-1,1)):
        for r in range(max(r0,0),min(r1,1254)):
            i=ax+sg*np.arange(150,600); i=i[(i>0)&(i<1254)]; h=m[r,i]>.5; o=np.nonzero(h)[0]; e=np.nonzero(np.isin(f[r,i],(2,3,5))&~h)[0]
            if len(o): O[s,r]=150+o.max(); e=e[e<o.max()]; E[s,r]=150+e.max() if len(e) else 0
    return np.array([soft_line(e) for e in E]),np.array([soft_line(e) for e in O])

def beyond(E,O,s,a,row,gap=17.,rim=14.):
    """px from the middle at which the picture shows hair instead of the ear: mirrored at the edge of the ear and at the outline"""
    r=np.arange(1254); e=np.interp(row,r,E[s]); e=np.where(e>0,e+gap,0); o=np.interp(row,r,O[s]); o=np.where(o>160,np.maximum(o-rim,e+6),1e4); L=np.maximum(o-e,1.); q=np.mod(a-e,2*L); return e+np.where(q>L,2*L-q,q)

def crown(model,reg,w):
    """top of the hair: no picture looks at it straight, and on the skin of the bald head it has few texels in one direction: streaks. It gets a place of its own, unrolled from the middle line down to the sides, one for both sides,
    with the curls of head_left.png going on upwards without getting narrower, mirrored at the outline. shell.grown.crown=dict(at=(x,y), size=(w,h) free place on the skin (down the head, front to back), angle=how far down (degrees from the top), z=(from,to) mm)"""
    c=reg.c; k=c.shell['grown'].get('crown')
    if not k: return
    from skin import read,matte; from project import inpaint
    name,P=model.parts[-1]; p=P['pos']*1000; t=P['tris']; N=P['normal']; D=reg.portrait(p); A=model.atlas; (X,Y),(W,H)=k['at'],k.get('size',(236,460)); far=np.radians(k.get('angle',64.)); z0,z1=k.get('z',(-112.,92.)); yc=k.get('middle',640.); assert not A.mask[Y:Y+H,X:X+W].any(),'the place of the crown on the skin is taken'
    x,y,z=p.T; f=np.arctan2(np.abs(x),y-yc); a,b,g=p[t[:,0]],p[t[:,1]],p[t[:,2]]; e1,e2=b-a,g-a; n=unit(np.cross(e1,e2)); ex=unit(e1); ey=np.cross(n,ex); E2=np.stack([np.stack([(e1*ex).sum(1),(e2*ex).sum(1)],1),np.stack([(e1*ey).sum(1),(e2*ey).sum(1)],1)],1); uv=P['uv']*4096; U=np.stack([uv[t[:,1]]-uv[t[:,0]],uv[t[:,2]]-uv[t[:,0]]],2); dens=np.linalg.svd(U@np.linalg.pinv(E2),compute_uv=False)[:,1]
    e=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); e=np.unique(e,axis=0); M=N.copy()
    for _ in range(4): s=np.zeros_like(M); np.add.at(s,e[:,0],M[e[:,1]]); np.add.at(s,e[:,1],M[e[:,0]]); M=unit(M+s/np.maximum(np.bincount(e.ravel(),minlength=len(M)),1)[:,None])
    nz=M[t][:,:,2].mean(1); may=(w[t].min(1)>.5)&(f[t]<far-.03).all(1)&(y[t]>yc+8).all(1)&(z[t]>z0+3).all(1)&(z[t]<z1-3).all(1)&(nz<k.get('front',.5))&(nz>-k.get('back',.62)); sel=may&(dens<k.get('below',1.7))
    for _ in range(6): v=np.bincount(t.ravel(),np.repeat(sel*1.,3),len(p))/np.maximum(np.bincount(t.ravel(),minlength=len(p)),1); sel=may&(v[t].mean(1)>.42)
    m=np.nonzero(sel)[0]; print('crown: triangles with their own place',len(m),'of',int(may.sum()),'density there before',np.round(np.median(dens[sel]),2) if len(m) else 0)
    if not len(m): return
    mm=float(np.abs(np.asarray(c.scale)).mean()); R=k.get('radius',104.); gy,gx=np.mgrid[0:H,0:W]; F=(gx-3)/(W-7)*far; Z=z0+(gy-3)/(H-7)*(z1-z0); q=reg.portrait(np.column_stack([0*Z.ravel(),0*Z.ravel()+yc,Z.ravel()])); zp=q[:,2]; y_c=float(q[0,1]); S=matte(c.name,'left'); pic=inpaint(reg.head['left'].data,(S>.75).astype(np.float32)); row=lambda y_: curve(y_,c.side_y)
    top=np.array([(np.nonzero(S[:700,int(v)]>.6)[0].min() if (S[:700,int(v)]>.6).any() else 200) for v in np.clip(zp.reshape(H,W)[:,0],0,1253)],float); top=np.convolve(np.pad(top,20,mode='edge'),np.ones(41)/41,'valid')+k.get('rim',26.); yb=row(np.full(1,y_c))[0]; low=yb-(yb-top)*np.cos(far); r=low[:,None]-(far-F)*R/mm; L=np.maximum(low-top,40.)[:,None]; d=np.mod(low[:,None]-r,2*L); r=low[:,None]-np.where(d>L,2*L-d,d)
    A.pixels[Y:Y+H,X:X+W,:3]=read(pic,zp,r.ravel()).reshape(H,W,3).clip(0,255).astype('uint8'); A.pixels[Y:Y+H,X:X+W,3]=255; A.mask[Y:Y+H,X:X+W]=True
    i,j=np.unique(t[m],return_inverse=True); T=t.copy(); T[m]=len(p)+j.reshape(-1,3); new={q_:np.concatenate([P[q_],P[q_][i]]) for q_ in('pos','normal','W')}; new['uv']=np.concatenate([P['uv'],np.column_stack([X+3+f[i]/far*(W-7)+.5,Y+3+(z[i]-z0)/(z1-z0)*(H-7)+.5])/4096]); model.parts[-1]=(name,dict(P,**new,tris=T))

def flank(model,reg,w):
    """hair beside the head above the ear, seen from the side: it grows out over a few texels of the bald head there, long horizontal streaks. Its own place on the skin, one for both sides, flat from the side with the hair of head_left.png on it.
    shell.grown.flank=dict(at=(x,y), size=(w,h) free place on the skin, z=(from,to) columns and rows=(from,to) of head_left)"""
    c=reg.c; k=c.shell['grown'].get('flank')
    if not k: return
    from skin import read,matte; from project import inpaint; import ear as own; from PIL import Image,ImageFilter
    name,P=model.parts[-1]; p=P['pos']*1000; t=P['tris']; N=P['normal']; D=reg.portrait(p); A=model.atlas; (X,Y),(W,H)=k['at'],k.get('size',(420,300)); z0,z1=k.get('z',(440,860)); r0,r1=k.get('rows',(300,600)); assert not A.mask[Y-2:Y+H+2,X-2:X+W+2].any(),'the place of the flank on the skin is taken'
    x,y,z=D.T; row=curve(y,c.side_y); e=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); e=np.unique(e,axis=0); M=N.copy()
    for _ in range(4): s=np.zeros_like(M); np.add.at(s,e[:,0],M[e[:,1]]); np.add.at(s,e[:,1],M[e[:,0]]); M=unit(M+s/np.maximum(np.bincount(e.ravel(),minlength=len(M)),1)[:,None])
    a,b,g=p[t[:,0]],p[t[:,1]],p[t[:,2]]; e1,e2=b-a,g-a; n=unit(np.cross(e1,e2)); ex=unit(e1); ey=np.cross(n,ex); E2=np.stack([np.stack([(e1*ex).sum(1),(e2*ex).sum(1)],1),np.stack([(e1*ey).sum(1),(e2*ey).sum(1)],1)],1); uv=P['uv']*4096; U=np.stack([uv[t[:,1]]-uv[t[:,0]],uv[t[:,2]]-uv[t[:,0]]],2); dens=np.linalg.svd(U@np.linalg.pinv(E2),compute_uv=False)[:,1]
    mine=(P['uv'][t]*4096).max(1); old=(mine[:,0]<2260)&(mine[:,1]<1440); f=M[t].mean(1); S0=matte(c.name,'left'); er0=own.get(c); hairy=(read(S0,z,row)>.8)&((er0.ratio(z,row)>1.1) if er0 is not None else True); may=old&((w>.5)|hairy)[t].all(1)&(z[t]>z0+5).all(1)&(z[t]<z1-5).all(1)&(row[t]>r0+5).all(1)&(row[t]<r1-5).all(1)&((np.abs(f[:,0])>k.get('facing',.42))&(f[:,2]<k.get('front',.62))|(np.abs(f[:,0])>.08)&(np.abs(f[:,1])>.35)&(f[:,2]<k.get('front',.62)-.1))&(np.sign(x[t]).sum(1)%3==0); may&=(f[:,2]<k.get('front_behind',9.))|(z[t].max(1)>c.landmarks['tragus'][2]-80); sel=may&(dens<k.get('below',2.6))
    for _ in range(5): v=np.bincount(t.ravel(),np.repeat(sel*1.,3),len(p))/np.maximum(np.bincount(t.ravel(),minlength=len(p)),1); sel=may&(v[t].mean(1)>.45)
    m=np.nonzero(sel)[0]; print('flank: triangles with their own place',len(m),'of',int(may.sum()),'density there before',np.round(np.median(dens[sel]),2) if len(m) else 0)
    if not len(m): return
    S=matte(c.name,'left'); er=own.get(c); Yg,Xg=np.mgrid[0:S.shape[0],0:S.shape[1]]; pure=(np.asarray(Image.fromarray((S*255).astype('uint8')).filter(ImageFilter.MinFilter(21)))>225)&(er.ratio(Xg,Yg)>1.06 if er is not None else True); pic=inpaint(reg.head['left'].data,pure.astype(np.float32)); gy,gx=np.mgrid[0:H,0:W]; A.pixels[Y:Y+H,X:X+W,:3]=read(pic,(z0+(gx-3)/(W-7)*(z1-z0)).ravel(),(r0+(gy-3)/(H-7)*(r1-r0)).ravel()).reshape(H,W,3).clip(0,255).astype('uint8'); A.pixels[Y:Y+H,X:X+W,3]=255; A.mask[Y:Y+H,X:X+W]=True
    i,j=np.unique(t[m],return_inverse=True); T=t.copy(); T[m]=len(p)+j.reshape(-1,3); new={q_:np.concatenate([P[q_],P[q_][i]]) for q_ in('pos','normal','W')}; model.flank_=sel; new['uv']=np.concatenate([P['uv'],np.column_stack([X+3+(z[i]-z0)/(z1-z0)*(W-7)+.5,Y+3+(row[i]-r0)/(r1-r0)*(H-7)+.5])/4096]); model.parts[-1]=(name,dict(P,**new,tris=T))

def lay(model,reg,w):
    c=reg.c; k=c.shell['grown'].get('sheet')
    if not k: return
    from skin import read,matte; from project import inpaint
    name,P=model.parts[-1]; p=P['pos']*1000; t=P['tris']; N=P['normal']; D=reg.portrait(p); A=model.atlas; W,H=k.get('size',(330,430)); a0,a1=k.get('side',(150,470)); r0,r1=k.get('rows',(385,800)); x,y,z=D.T
    e=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); e=np.unique(e,axis=0); M=N.copy()
    for _ in range(3): s=np.zeros_like(M); np.add.at(s,e[:,0],M[e[:,1]]); np.add.at(s,e[:,1],M[e[:,0]]); M=unit(M+s/np.maximum(np.bincount(e.ravel(),minlength=len(M)),1)[:,None])
    # texels per mm in the worse direction
    a,b,g=p[t[:,0]],p[t[:,1]],p[t[:,2]]; e1,e2=b-a,g-a; n=unit(np.cross(e1,e2)); ex=unit(e1); ey=np.cross(n,ex); E2=np.stack([np.stack([(e1*ex).sum(1),(e2*ex).sum(1)],1),np.stack([(e1*ey).sum(1),(e2*ey).sum(1)],1)],1); uv=P['uv']*4096; U=np.stack([uv[t[:,1]]-uv[t[:,0]],uv[t[:,2]]-uv[t[:,0]]],2); dens=np.linalg.svd(U@np.linalg.pinv(E2),compute_uv=False)[:,1]
    # as seen by the front camera the flat place gives (texels per px of the picture) times the cosine
    gain=W/(a1-a0)/abs(float(np.asarray(c.scale)[0]))*np.abs(n[:,2]); inside=((np.abs(x)>a0+4)&(np.abs(x)<a1-4)&(y>r0+4)&(y<r1-4))[t].all(1)&(np.sign(x[t]).sum(1)%3==0); hair=(w[t].min(1)>k.get('hair',.35)); facing=M[t][:,:,2].mean(1)
    may=inside&hair&(facing>k.get('facing',.16)); sel=may&(gain>dens*1.05)
    import temple
    if temple.opts(c):      # between the hairline and the ear everything is hair
        r_,x_,z_=temple.lines(c); v=(y<r_.max()+16)&(y>r_.min()+30)&(z<np.interp(y,r_,z_)-10)&(np.abs(x)>np.interp(y,r_,x_)-6); own=inside&v[t].all(1)&(facing>.05); may|=own; sel|=own
    side_=getattr(model,'flank_',None)
    if side_ is not None and len(side_)==len(t): may&=~side_; sel&=~side_      # what lies flat from the side already
    for _ in range(4):      # whole areas instead of single triangles
        v=np.bincount(t.ravel(),np.repeat(sel*1.,3),len(p))/np.maximum(np.bincount(t.ravel(),minlength=len(p)),1); sel=may&(v[t].mean(1)>.5)
    E,O=edges(c); F=reg.head['front'].data; pure=inpaint(F,(matte(c.name,'front')>.7).astype(np.float32)); new={q:[P[q]] for q in('pos','uv','normal','W')}; T=t.copy(); n0=len(p); note=[]
    for s,sg in enumerate((-1,1)):
        X,Y=k['at'][s]; assert not A.mask[Y:Y+H,X:X+W].any(),'the place of the hair sheet on the skin is taken'
        gy,gx=np.mgrid[0:H,0:W]; px=a0+(gx-3)/(W-7)*(a1-a0); row=r0+(gy-3)/(H-7)*(r1-r0); wide=np.nonzero((O[s]-E[s]>75)&(E[s]>0))[0]; last=wide.max() if len(wide) else 1e4; row=np.where(row>last,2*last-row,row); print('hair sheet: mirrored below row',last);      # below the ear only a narrow strip of hair is seen in the picture
        q=beyond(E,O,s,px,row); A.pixels[Y:Y+H,X:X+W,:3]=read(pure,c.skull_axis+sg*q,row).clip(0,255).astype('uint8'); A.pixels[Y:Y+H,X:X+W,3]=255; A.mask[Y:Y+H,X:X+W]=True
        m=np.nonzero(sel&(x[t].mean(1)*sg>0))[0]
        if not len(m): continue
        i,j=np.unique(t[m],return_inverse=True); T[m]=n0+j.reshape(-1,3); n0+=len(i); note.append(len(m))
        for q_ in('pos','normal','W'): new[q_].append(P[q_][i])
        new['uv'].append(np.column_stack([X+3+(np.abs(x[i])-a0)/(a1-a0)*(W-7)+.5,Y+3+(y[i]-r0)/(r1-r0)*(H-7)+.5])/4096)
    model.parts[-1]=(name,dict(P,**{q:np.concatenate(v) for q,v in new.items()},tris=T)); print('hair seen from the front: triangles with their own place on the skin',note,'density there before',np.round(np.median(dens[sel]),2) if sel.any() else 0,'texels per mm')
