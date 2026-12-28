"""The hair in front of the ear on her right side as ONE new piece, taken whole from head_34: the lock beside the eye with its pointed end, what joins it to the hair behind, and the strands that fall over the
corner of the jaw down to the collar. An even sheet that lies on cheek and hair (whatever stands out further, `off` mm above it); every texel reads head_34 where the camera of the comparison sees it.

driver.py: front34=dict(cam=4x2 matrix mm -> px of head_34 (r/c34.py), rows=(first, last row of head_front), step=rows between two lines, over=mm the sheet begins in front of the edge of the hair,
  long=[(row, mm the sheet runs back along the hair)...], off=(mm above the skin, above the hair), box=place in the atlas)"""
from surface import *
from PIL import Image,ImageFilter
from project import fragments,inpaint

def side(reg,parts,names,ys,zs):
    """half width (mm) of her right side over row of head_front and depth (mm)"""
    A=np.full((len(ys),len(zs)),np.nan)
    for n,q in parts:
        if n not in names: continue
        p=q['pos']*1000; d=np.column_stack([-p[:,0],reg.portrait(p)[:,1],p[:,2]]); t=q['tris']; t=t[(d[t][:,:,0]>0).all(1)]; uv=np.column_stack([(d[:,2]-zs[0])/(zs[1]-zs[0]),(d[:,1]-ys[0])/(ys[1]-ys[0])]); k=((uv[t].max(1)>0)&(uv[t].min(1)<[len(zs),len(ys)])).all(1); B=np.full(A.shape,-1.)
        for x,y,tr,s,w in fragments(uv+.5,t[k]): g=(x>=0)&(y>=0)&(x<len(zs))&(y<len(ys)); i,j,l=tr[g].T; np.maximum.at(B,(y[g],x[g]),d[i,0]*(1-s[g]-w[g])+d[j,0]*s[g]+d[l,0]*w[g])
        A=np.where(B>0,np.fmax(A,B),A)
    return A

def grid_at(Q,y,x):
    y=np.clip(y,0,Q.shape[0]-1.001); x=np.clip(x,0,Q.shape[1]-1.001); i,j=y.astype(int),x.astype(int); a,b=y-i,x-j; return (Q[i,j]*(1-b)+Q[i,j+1]*b)*(1-a)+(Q[i+1,j]*(1-b)+Q[i+1,j+1]*b)*a

def key(c,h,o={}):
    """head_34: 0 skin .. 1 hair, with its single strands: hair is darker and redder than the skin beside it"""
    from skin import matte,classes,fblur,soft
    a=h['34'].data[...,:3].astype(np.float32); m=matte(c.name,'34'); cl=classes(c.name,'34'); sk=(((cl==2)|(cl==3))&(m<.04)).astype(np.float32); S=inpaint(fblur(a,2)*1.,sk); S=fblur(S,8); l=a.mean(-1)/np.maximum(S.mean(-1),1); r=(a[...,0]/np.maximum(a[...,2],4))/np.maximum(S[...,0]/np.maximum(S[...,2],4),.1)
    # below the tip of the lock the matte also holds shaded skin: skin is even, hair is striped or dark
    g=a.mean(-1); mean=fblur(a,3.5).mean(-1); var=fblur((g-mean)**2,4.)**.5/np.maximum(mean,1); y,x=np.mgrid[:g.shape[0],:g.shape[1]]; low=smooth(y,712,744)
    d=g/np.maximum(fblur(a,2.6).mean(-1),1); strand=(1-smooth(d,.84,.95))*(1-smooth(l,.62,.86))*smooth(y,560,600); stripes=np.maximum(smooth(var,.085,.15),1-smooth(mean,72,96)); stripes=smooth(fblur(stripes,2.5),.5,.75)
    top=np.where(m>.985,1.,smooth(m,.42,.62)*np.maximum(1-smooth(l,.55,.82),smooth(r,1.35,1.9))); body=top*(1-low)+stripes*smooth(m,.6,.9)*low; band=1-smooth(fblur(body,5.),.9,.99); body=body*(1-band*low*smooth(g/np.maximum(mean,1),.8,1.)*smooth(mean,84,104)); eye=1-smooth(y,585,605); body*=1-eye*(1-smooth(fblur(top,7.),.86,.97))*smooth(l,.5,.72); strand*=np.maximum(1-smooth(y,726,738),smooth(y,884,906)); k=np.maximum(body,strand*smooth(m,.03,.12)); k*=smooth(fblur((k>.5).astype(np.float32),1.6),.22,.4); ja=o.get('jacket'); k*=np.clip(ja[1]+(x-ja[0])*ja[2]-y,0,1) if ja else 1; tr=o.get('trim')
    if tr: k*=np.clip(np.interp(y[:,0],*zip(*tr))[:,None]-x+.5,0,1)
    return k,m,S

def fill_down(H):
    """rows without hair carry on the last one above"""
    H=H.copy()
    for j in range(H.shape[1]):
        k=np.nonzero(np.isfinite(H[:,j]))[0]
        if len(k): H[k.max()+1:,j]=H[k.max(),j]
    return H

def lock(model,reg,s):
    """the fringe over her right brow, moved along the depth only (the front view cannot change): relief evened out, and the part over the temple set back, so that brow and forehead show from the side"""
    from skin import matte
    c=reg.c; q=dict(model.parts)['Portrait']; p=q['pos']*1000; d=reg.portrait(p); X=-p[:,0]; y=d[:,1]; m=matte(c.name,'front'); edge=np.full(m.shape[0],np.nan); ax=int(round(c.skull_axis))
    for r in range(380,640):
        k=np.nonzero(m[r,ax-np.arange(0,300)]>.5)[0]; edge[r]=k[0]*.262 if len(k) else np.nan
    i=np.arange(len(edge)); f=np.isfinite(edge); edge=gauss1(np.interp(i,i[f],edge[f]),4.); e=np.interp(y,i,edge); vis=q['normal'][:,2]>.02
    u,inv=np.unique(np.round(p,3),axis=0,return_inverse=True); inv=inv.ravel(); t=inv[q['tris']]; E=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1),axis=0); E=E[E[:,0]!=E[:,1]]; g=lambda a: np.bincount(inv,a,len(u))/np.maximum(np.bincount(inv,minlength=len(u)),1)
    X,y,e=g(X),g(y),g(e); ro=s['rows']; w=smooth(X-e,-1.,4.)*smooth(y,ro[0],ro[1])*(1-smooth(y,ro[2],ro[3]))*(1-smooth(X,*s.get('out',(60,68))))*(u[:,2]>0); z=u[:,2].copy(); deg=np.maximum(np.bincount(E.ravel(),minlength=len(u)),1)
    for _ in range(s.get('even',30)): a=(np.bincount(E[:,0],z[E[:,1]],len(u))+np.bincount(E[:,1],z[E[:,0]],len(u)))/deg; z+=w*.6*(a-z)
    pr=s['pull_rows']; b=s.get('wall',(-2.,3.)); z-=np.interp(y,pr[0],pr[1])*smooth(X-np.maximum(e,s.get('from',30.)),*b)*(1-smooth(X,*s.get('out',(60,68))))*(u[:,2]>0); dz=z-u[:,2]; q['pos']=q['pos'].copy(); q['pos'][:,2]+=dz[inv]/1000; print('front34 lock: moved',int((abs(dz)>.3).sum()),'points, largest %.1f mm'%abs(dz).max()); renormal(q)

def gauss1(v,s):
    from costume import gauss
    return gauss(v,s)

def renormal(q):
    """normals of the moved part, without a seam between points that lie on each other"""
    p=q['pos']*1000; n=normals(p,q['tris']); u,inv=np.unique(np.round(p,3),axis=0,return_inverse=True); inv=inv.ravel(); a=np.stack([np.bincount(inv,n[:,k],len(u)) for k in range(3)],-1); q['normal']=unit(a[inv])

def build(model,reg):
    from costume import gauss
    c=reg.c; o=c.front34
    if o.get('lock'): old={n:q['normal'].copy() for n,q in model.parts if n=='Portrait'}; pz=dict(model.parts)['Portrait']['pos'].copy(); lock(model,reg,o['lock']); q=dict(model.parts)['Portrait']; k=np.abs(q['pos']-pz).max(1)<2e-4; q['normal'][k]=old['Portrait'][k]
    cam=np.array(o['cam']); sh=o.get('shift',((0,0),(1,0))); see=lambda p: np.column_stack([p,np.ones(len(p))])@cam-np.column_stack([np.interp(reg.portrait(p)[:,1],*zip(*sh)),0*p[:,0]]); K,m,S=key(c,reg.head,o); r0,r1=o['rows']; st=o.get('step',13.); ys=np.arange(r0,r1+.1,st); zs=np.arange(-26.,72.,1.); off=o.get('off',(1.6,1.6)); from skin import read
    A=side(reg,model.parts,('Portrait','Neck'),ys,zs); H=fill_down(side(reg,model.parts,('Hair',),ys,zs)); mm=reg.world(np.column_stack([0*ys,ys,0*ys]))[:,1]
    A[:,zs<-2]=np.where(ys[:,None]>850,A[:,zs<-2],np.nan); F=np.fmax(A+off[0],H+off[1])
    if o.get('narrow'):   # below the jaw the hair hangs straight down beside the neck and does not keep the width of the cheek
        r_,w_=zip(*o['narrow']); lim=np.interp(ys,r_,w_)[:,None]-.12*np.maximum(zs,0)[None]; f=(smooth(ys,r_[0]-20,r_[0])[:,None]*smooth(zs,-9,-1)[None]); F=np.where(np.isfinite(F),F-np.maximum(F-lim,0)*f,F); F[ys>r_[0]-1]=np.where((zs>-2)[None],np.fmin(np.where(np.isfinite(F[ys>r_[0]-1]),F[ys>r_[0]-1],np.inf),lim[ys>r_[0]-1]),F[ys>r_[0]-1])
    for i in range(len(ys)):
        ok=np.isfinite(F[i]); F[i]=np.interp(zs,zs[ok],F[i][ok])
    F0=F.copy(); g2=lambda Q,a,b: np.apply_along_axis(lambda v: gauss(v,b),1,np.apply_along_axis(lambda v: gauss(v,a),0,Q))
    F=g2(F,o.get('even',(1.,2.))[0],o.get('even',(1.,2.))[1]); F=np.maximum(F,F0-.9); F=g2(F,.6,1.)
    # front border: where head_34 turns from hair to skin on this surface
    ze=np.full(len(ys),np.nan)
    for i,y in enumerate(mm):
        u=see(np.column_stack([-F[i],0*zs+y,zs])); v=read(m,u[:,0],u[:,1]); n=np.nonzero(v>.5)[0]; ze[i]=zs[n.max()] if len(n) else np.nan
    e=np.array(o.get('edge',()),float); ok=np.isfinite(ze); ze=np.interp(ys,ys[ok],ze[ok]); ze=np.minimum(ze,np.interp(ys,e[:,0],e[:,1])) if len(e) else ze; ze=gauss(ze,.8); zf=ze+np.interp(ys,*zip(*o.get('over',((r0,8.),(r1,8.)))))
    nc=o.get('cols',11); long_=np.interp(ys,*zip(*o['long'])); P=np.zeros((len(ys),nc+1,3)); s=np.zeros((len(ys),nc+1)); u=np.linspace(0,1,nc+1)
    for i in range(len(ys)):
        z=np.arange(zf[i],-26,-.5); x=np.interp(z,zs,F[i]); l=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(z)))]; L=min(long_[i],l[-1]); s[i]=u*L; P[i]=np.column_stack([-np.interp(s[i],l,x),0*u+mm[i],np.interp(s[i],l,z)])
    for _ in range(o.get('calm',2)): P[1:-1]=(P[:-2]+2*P[1:-1]+P[2:])/4
    T=grid(len(ys),nc+1); n=normals(P.reshape(-1,3),T)
    if (n*[-1,0,.4]).sum(1).mean()<0: T=T[:,::-1]; n=normals(P.reshape(-1,3),T)
    # old hair that reaches further over the cheek than head_34 shows is cleared in the atlas (its points alone left single dark specks)
    px=model.atlas.pixels
    for name,q in model.parts:
        if name!='Hair': continue
        p=q['pos']*1000; d=np.column_stack([-p[:,0],reg.portrait(p)[:,1],p[:,2]]); t=q['tris']; m_=d[t]; t=t[(m_[:,:,0]>30).all(1)&(m_[:,:,1].max(1)>540)&(m_[:,:,1].min(1)<o.get('hem_clear',952.))&(m_[:,:,2].max(1)>-25)]
        for x,y,tr,s_,w_ in fragments(q['uv']*4096,t):
            i,j,l=tr.T; v=d[i]*(1-s_-w_)[:,None]+d[j]*s_[:,None]+d[l]*w_[:,None]; g=(x>=0)&(y>=0)&(x<4096)&(y<4096)&(v[:,1]>545)&(v[:,1]<o.get('hem_clear',952.))&(v[:,2]>np.interp(v[:,1],ys,ze)-np.interp(v[:,1],*zip(*o.get('clear',((545,3.),(730,4.),(765,8.),(830,8.),(850,7.),(935,7.),(952,3.)))))); px[y[g],x[g],3]=0
    # everything old under the new piece; old hair that reaches further over the cheek than head_34 shows goes under the skin
    zb=P[:,-1,2]; un=o.get('under',1.3)
    for name,q in model.parts:
        if name not in('Portrait','Hair'): continue
        p=q['pos']*1000; y=reg.portrait(p)[:,1]; z=p[:,2]; hw=-p[:,0]; k=(hw>20)&(y>ys[0]+st)&(y<o.get('hem',925.)); f=lambda Q: grid_at(Q,(y-ys[0])/st,z-zs[0]); a,b=np.interp(y,ys,ze),np.interp(y,ys,zb); lim=np.where((z<a-.5)&(z>b+4),f(F)-un,np.inf)
        if name=='Hair': lim=np.minimum(lim,np.where((z>=a-2.5)&(z<a+25),np.nan_to_num(f(np.where(np.isfinite(A),A,F))-4.,nan=np.inf),np.inf))
        k&=(hw>lim)&(hw<lim+o.get('reach',22.)); q['pos']=q['pos'].copy(); h=1-smooth(y[k],*o.get('hem_fade',(865.,915.))); q['pos'][k,0]=-(hw[k]+(lim[k]-hw[k])*h)/1000; print('front34:',name,int(k.sum()),'points put under the new piece')
    front=np.broadcast_to((zf-ze)[:,None],s.shape); back=s[:,-1:]-s; Y=np.broadcast_to(ys[:,None],s.shape); uv=rect(o['box'],griduv(len(ys),nc+1)).reshape(-1,2); att=np.column_stack([P.reshape(-1,3),n,s.ravel(),back.ravel(),Y.ravel(),front.ravel()]); pic=reg.head['34'].data[...,:3].astype(np.float32)
    from skin import fblur
    B=fblur((K>.5).astype(np.float32),5.)
    def cap(p,nn,a):
        q=see(p); col=read(pic,q[:,0],q[:,1]); k=read(K,q[:,0],q[:,1]); l=col.mean(1); sb,y=a[:,1],a[:,2]; edge=o.get('soft',(14.,12.,8.)); str_=(l-55)/70.
        al=np.clip((k-o.get('cut',.5))*2.6+.5,0,1)*(1-smooth(q[:,1],*o.get('end',(985,1000)))); back_=smooth(sb/edge[0]+.45*str_.clip(-1,1),.35,.6); up=smooth((y-r0)*.262/edge[1]+.45*str_.clip(-1,1),.35,.6); al=al*back_*up
        sk=smooth(k,.35,.75)*(1-smooth(q[:,1],715,745)*(1-smooth(read(B,q[:,0],q[:,1]),.8,.97))); dark=np.minimum(read(pic,q[:,0]-o.get('inside',15.),q[:,1])*o.get('deep',.72),col); out=mix(dark,col,sk); out=out*(1+o.get('rear',.5)*(1-smooth(out.mean(1),18,50))*(1-smooth(sb,9,24)))[:,None]; return np.column_stack([out*o.get('gain',1.),255*al])
    model.add('Hair',P,T,uv,6,unit(mix(n,np.array([[0,1.,0]])+0*n,c.shell['cut'].get('up',0.)))); model.atlas.paint(uv,T,att,cap)
    print('front34: edge of the hair on the cheek, row:depth',' '.join('%.0f:%.0f'%v for v in zip(ys[::3],ze[::3])),'|',len(T),'triangles')
