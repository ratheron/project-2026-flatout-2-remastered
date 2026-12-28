"""Hair in one piece with the head: the head mesh itself grows out to the outlines of the hair in the portraits, starting at the hairline.
Hairline, sideburns and nape are then simply the picture on the skin: no layer, no edge. Only hair that hangs free of the head stays a layer of its own (shell.py).

driver.py: shell=dict(...,grown=dict(rise=px from the hairline to the full volume, hang=row from which the hair hangs free (None = nowhere)))"""
from surface import *
from PIL import Image,ImageFilter
from skin import matte,classes,shrink,soft,fblur,finer

def depth(c,v,far=300,step=4,g=6):
    """how far every pixel of a picture lies inside of the hair, measured from the skin (not from the background)"""
    m=matte(c.name,v); cl=classes(c.name,v); s=((cl==2)|(cl==3)|(cl==4))&(m<.5); s=shrink(s.astype(np.float32),5)>.5; i=Image.fromarray(s.astype('uint8')*255); a=np.zeros(m.shape,np.float32)
    for k in range(far//step): a+=(np.asarray(i)<128)*step; i=i.filter(ImageFilter.MaxFilter(2*step+1) if k%3 else ImageFilter.MaxFilter(2*step-1))
    return fblur(a*(m>.02),g)

class Outline:
    """the closed surface of the hair, from the outlines in front, side and back picture"""
    def __init__(self,reg):
        from shell import Shell
        self.S=Shell(reg); self.S.gap=0.
    def centre(self,d):
        S=self.S; y=np.maximum(d[:,1],S.Y0); return np.column_stack([0*y,y,S.at(y)[4]])
    def reach(self,d):
        """factor by which a point has to move away from the centre to lie on the hair"""
        S=self.S; C=self.centre(d); v=d-C; lo=np.full(len(d),.2); hi=np.full(len(d),4.)
        for _ in range(18):
            k=(lo+hi)/2; p=C+v*k[:,None]; Y=np.clip(p[:,1],S.top,S.bottom); zc=S.at(Y)[4]; q=S.point(np.arctan2(p[:,0],p[:,2]-zc),Y); r=np.hypot(q[:,0],q[:,2]-zc); on=(np.hypot(p[:,0],p[:,2]-zc)<=r)&(p[:,1]>S.top); lo=np.where(on,k,lo); hi=np.where(on,hi,k)
        return (lo+hi)/2,C,v

def inside(reg,d,n):
    """depth in the hair of points of the head"""
    c=reg.c; from skin import read; D={v:depth(c,v) for v in('front','left','back')}; x,y,z=d.T; F=read(D['front'],x+c.skull_axis,y); L=read(D['left'],z,curve(y,c.side_y)); B=read(D['back'],c.back_axis-x,curve(y,c.rear_y)); w=np.stack([np.maximum(n[:,2],0)**2,n[:,0]**2,np.maximum(-n[:,2],0)**2],-1)+1e-3
    return (np.stack([F,L,B],-1)*w).sum(1)/w.sum(1)

def grow(reg,d,t,uv):
    import ear; c=reg.c; er=ear.get(c); g=c.shell['grown']; o=Outline(reg); N=lambda: (lambda n: n*np.sign((n*(d-[0,o.S.Y0,o.S.Z0])).sum(1).mean()))(normals(d,t)*1.); h=inside(reg,d,N()); use=np.zeros(len(d),bool); use[np.unique(t)]=True
    def out_(d):
        n=N(); h=inside(reg,d,n); k,C,v=o.reach(d); L=c.landmarks; k=np.maximum(k,.94); r_=g.get('rise',55.); r_=r_+(g.get('nape',150.)-r_)*smooth(-n[:,2],.0,.6)*smooth(d[:,1],L['earTop'][1]-60,L['earTop'][1]+80); r_=np.maximum(r_,g.get('slope',1.7)*np.linalg.norm(v,axis=1)*np.maximum(k-1,0)); import temple; tm=temple.opts(c); early=tm['early'] if tm else 0; w=(smooth(h,0,r_)*(1-early)+(1-(1-np.clip(h/r_,0,1))**2)*early)*(1-smooth(d[:,2],L['tragus'][2]+70,L['tragus'][2]+120)*smooth(d[:,1],L['browPeak'][1]-70,L['browPeak'][1]-25))
        if g.get('hang'): w=w*(1-smooth(d[:,1],g['hang']+10,g['hang']+90)*smooth(L['tragus'][2]-45-d[:,2],0,60))
        if er is not None: w=w*np.where(np.abs(d[:,0])>120,smooth(er.ratio(d[:,2],curve(d[:,1],c.side_y)),1.15,1.2+g.get('ear',.45)),1)
        return C+v*(1+(k-1)*w)[:,None],w
    n0=len(t); cell=g.get('cell',13.)
    for _ in range(4):      # split where the edges of the grown surface are long
        out,w=out_(d); d,t,uv=finer(d,t,uv,(w>0)&use,1,out,cell); use=np.r_[use,np.ones(len(d)-len(use),bool)]
    out,w=out_(d); moved=np.linalg.norm(out-d,axis=1)*use; h=w
    # even: the outline is only known in three directions
    E=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); E=np.unique(E,axis=0); cnt=np.bincount(E.ravel(),minlength=len(d))[:,None]; _,first,same=np.unique(d.round(2),axis=0,return_index=True,return_inverse=True); same=same.ravel(); m=out-d
    for _ in range(g.get('smooth',6)):
        s=np.zeros_like(m); np.add.at(s,E[:,0],m[E[:,1]]); np.add.at(s,E[:,1],m[E[:,0]]); a=np.zeros((len(first),3)); b=np.zeros((len(first),1)); np.add.at(a,same,s); np.add.at(b,same,cnt); q=(a/np.maximum(b,1))[same]; m=np.where((w>.02)[:,None],.5*m+.5*q,m)
    print(f'hair grown out of the head: {n0} -> {len(t)} triangles, up to {moved.max():.0f} px, median {np.median(moved[w>.9]) if (w>.9).any() else 0:.0f}'); reg.mane=(o,g,w); return d+m,t,uv

def finish(model,reg,p,t,uv,n):
    """relief of the strands (dark = deep) and then only as many triangles as it takes; the last part of the model is the head"""
    from simplify import simplify
    c=reg.c; g=c.shell['grown']; w=np.clip(reg.mane[2],0,1); W=model.parts[-1][1]['W']; mm=float(np.abs(np.asarray(c.scale)).mean()); a=model.atlas.pixels[20:1410,20:2240,:3].astype(np.float32).mean(-1); s=g.get('grain',7.); h=fblur(a,s*.35)-fblur(a,s*2.2); from skin import read; h=read(h,uv[:,0]-20,uv[:,1]-20); on=w>.3; h=np.tanh(h/(1.6*h[on].std()+1e-6))*w*g.get('relief',5.)*mm
    _,k=np.unique(p.round(3),axis=0,return_inverse=True); k=k.ravel(); h=(np.bincount(k,h)/np.bincount(k))[k]; q=p+n*h[:,None]; N=normals(q,t); N*=np.sign((N*n).sum(1).mean()); N=unit(mix(n,N,smooth(w,0,.4))); use=np.zeros(len(p),bool); use[t]=True; most=g.get('triangles',17000); face=1+11*(1-smooth(w,0,.1)); f=len(t); t=simplify(q,uv,W,t,most,np.where(w>0,.35+np.abs(h)/mm/6,face),.12) if len(t)>most else t; model.parts[-1]=('Portrait',dict(pos=q/1000,tris=t,uv=uv/4096,normal=N,W=W)); print(f'head with hair: {f} -> {len(t)} triangles, relief {np.percentile(h[on],[2,98]).round(1)} mm')

def dark(c,a):
    """shell=dict(dark=1): strands only, not the skin that shines through between them"""
    return ~((a[...,0]-a[...,2]>17)&(a.max(-1)>48)) if c.shell.get('dark') else True

def colours(reg,p,n,hair,behind=None,side=1.):
    """colour of free hair (world points, normals) from front, side, rear and back picture, by the direction it faces; hair = pictures with nothing but hair"""
    import rear; from project import inpaint; from skin import read,matte
    c=reg.c; D=reg.portrait(p); x,y,z=D.T; nx,ny,nz=(n*np.sign(np.asarray(c.scale))).T; rv=rear.get(reg); a=np.abs(x); m={v:matte(c.name,v) for v in('front','left','back')}; C=[]; W=[]; xb,yb,zb=(D if behind is None else reg.portrait(behind)).T
    V={'front':(x+c.skull_axis,y,np.maximum(nz,0)**3*2),'left':(z,curve(y,c.side_y),np.abs(nx)**3*1.4),'back':(c.back_axis-xb,curve(y,c.rear_y),3*smooth(-nz,.55,.9))}
    S=reg.mane[0].S if c.shell.get('wide') else None
    if S: V['left']=(S.squeeze(S.side_z(z,y),y) if c.shell.get('front_half') else S.side_z(z,y),*V['left'][1:]); V['front']=(S.front_u(x,y,z),np.where((np.abs(x)>190)&(z<c.landmarks['tragus'][2]),S.front_v(y),y),V['front'][2] if not c.shell.get('front_half') else (lambda fr: V['front'][2]*(1-fr)+3*fr)(S.fore(z,y)*(1-S.flank(x,z,y)*smooth(y,700,760))));
    if S and c.shell.get('front_half'):
        import ear; er=ear.get(c); f=er.ratio(*V['left'][:2]); q=np.where((f<1.15)&(y<c.landmarks['lobe'][1]+25),np.clip(2.3-f,1.15,2.)/np.maximum(f,.3),1.); V['left']=(er.mid[0]+(V['left'][0]-er.mid[0])*q,er.mid[1]+(V['left'][1]-er.mid[1])*q,(lambda fr,fl: V['left'][2]*(1-fr)+3*fl)(S.fore(z,y),S.flank(x,z,y)*smooth(y,700,760)))      # behind the ear: the strands beside it, mirrored inwards at its edge
    if S: V['back']=(S.back_u(x,y),*V['back'][1:])
    if behind is not None: V['left']=(*V['left'][:2],V['left'][2]*side); V['back']=(*V['back'][:2],np.maximum(V['back'][2],3*(1-side)))      # seen from behind only the picture from behind, however the braids are bent
    if rv:
        f=rv.face(D,np.column_stack([nx,ny,nz])); on=smooth(a,15,80)*(behind is None); V['back']=(*V['back'][:2],V['back'][2]*(1-.95*smooth(f,.8,.92)*on)); V['rear']=(*rv(np.column_stack([xb,yb,zb])),3*smooth(f,.82,.95)*on);
        if S: lf=x>0; V['rear']=(S.rear_u(rv,V['rear'][0],y),V['rear'][1],3*on*np.where(lf,smooth(f,.95,.99),smooth(f,.82,.95))); V['back']=(*V['back'][:2],3*smooth(-nz,.55,.9)*(1-.95*on*np.where(lf,smooth(f,.94,.985),smooth(f,.8,.92))))
        m['rear']=matte(c.name,'rear')*(rv.ok>.5)
        if not hasattr(rv,'hair'): rv.hair=inpaint(rv.plate.data,((m['rear']>.75)&dark(c,rv.plate.data)).astype(np.float32))
        hair=dict(hair,rear=rv.hair)
    for v,(u,r,w) in V.items(): inn=(u>0)&(u<1253)&(r>0)&(r<1253); C.append(read(hair[v],u,r) if not (S and v in('left','rear')) else dull(read(hair[v],u,r),x>0)); C[-1]=dull(C[-1],np.maximum(S.flank(x,z,y),S.fore(z,y)*(smooth(y,700,645) if not c.shell.get('corner') else smooth(y,790,750)))) if v=='front' and S and c.shell.get('front_half') else C[-1]; W.append((w+1e-4)*(.03+read(m[v],u,r))*(.02+.98*inn))
    W=np.stack(W,-1)**(4. if S else 1.6); W/=W.sum(1,keepdims=True); return (np.stack(C,1)*W[...,None]).sum(1)

def dull(a,k=1.):
    """the purple braids are only on her right: where a picture is mirrored to the left they are dark like the others"""
    a=np.asarray(a,np.float32); p=(np.minimum(a[...,0],a[...,2])-a[...,1])/(a.max(-1)+12.); l=a.mean(-1,keepdims=True)*.44; return mix(a,l*np.array([1.1,.95,.96],np.float32),smooth(p,.1,.26)*k)

def radial(face,S,n=360):
    """how far the head reaches from the axis of the hair: function of angle and row"""
    from project import fragments; from shell import Look
    d,t=face; zc=S.at(d[:,1])[4]; a=np.arctan2(d[:,0],d[:,2]-zc); r=np.hypot(d[:,0],d[:,2]-zc); q=a[t]; q=np.where((q.max(1)-q.min(1)>np.pi)[:,None]&(q<0),q+2*np.pi,q); k=n/(2*np.pi); H=420; Z=np.zeros((H,2*n)); T=np.arange(len(t)*3).reshape(-1,3); A=np.concatenate([q.ravel(),q.ravel()-2*np.pi]); R=np.tile(r[t].ravel(),2); Y=np.tile(d[t,1].ravel(),2); T=np.r_[T,T+len(t)*3]; uv=np.column_stack([(A+np.pi)*k+n/2,Y/3]); f=uv[T]; c=f[:,1]-f[:,0],f[:,2]-f[:,0]; T=T[np.abs(c[0][:,0]*c[1][:,1]-c[0][:,1]*c[1][:,0])>1e-3]
    for x,y,tri,s,w in fragments(uv,T): ok=(x>=0)&(x<2*n)&(y>=0)&(y<H); i,j,l=tri[ok].T; np.maximum.at(Z,(y[ok],x[ok]),R[i]*(1-s[ok]-w[ok])+R[j]*s[ok]+R[l]*w[ok])
    for i in range(1,H): Z[i]=np.where(Z[i]>0,Z[i],Z[i-1])
    L=Look(np.pad(Z,((0,0),(0,1)),mode='edge')); return lambda th,y: L((th+np.pi)*k+n/2,np.broadcast_to(y,np.broadcast(th,y).shape)/3)
