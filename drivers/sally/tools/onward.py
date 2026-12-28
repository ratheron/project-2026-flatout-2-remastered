"""Long free hair down to its ends: the portraits stop at the shoulders, the body pictures go on. Front, side and back portrait are continued
below their lower edge with what the body pictures show of the hair, and the shell hangs from the grown head down to the ends seen there.
It leaves the head in the direction of the strands, leans over to the chest and to the back and lies there on the same hair that is painted on the body.

driver.py: shell=dict(..., grown=dict(..., hang=row), onward=dict(rows=(1010,1200) portrait rows where one picture goes over into the other, low=last row,
           gap=(at the shoulders, at the ends) in mm))"""
from surface import *
from PIL import Image,ImageFilter

def blur(a,s):
    from skin import fblur
    return fblur(a.astype(np.float32),s)

def strands(a):
    """matte of blond hair in a sharp body picture, by hue: strands, and the region they fill"""
    from shell import regions
    b=blur(a,1.2); r=b/np.maximum(b[...,:1],20); g,bb=r[...,1],r[...,2]; sat=np.abs(b-128).max(-1); h=smooth(g-1.1*np.clip(bb-.6,0,1),.70,.76)*smooth(-bb,-.86,-.74)*smooth(sat,14,30); s=smooth(h,.6,.9); d=smooth(blur(s,7.),.22,.42)
    q=lambda m,f,k: np.asarray(Image.fromarray((m*255).clip(0,255).astype('uint8')).filter(f(k)),np.float32)/255
    m=q(q(d,ImageFilter.MaxFilter,21),ImageFilter.MinFilter,25)>.5; m=~outside(~m) | m; lab=regions(m[::3,::3]); n=np.bincount(lab[m[::3,::3]],minlength=lab.max()+1); top=np.unique(lab[:12][m[::3,::3][:12]]); keep=[i for i in top if n[i]>4000]; k=np.isin(lab,keep)&m[::3,::3]; k=np.asarray(Image.fromarray(k.astype('uint8')*255).resize((m.shape[1],m.shape[0])).filter(ImageFilter.MaxFilter(5)))>128; m=(m&k).astype(np.float32)
    core=q(m,ImageFilter.MinFilter,15); return np.maximum(smooth(blur(core,2.),.4,.7),smooth(blur(s,2.),.38,.62)*q(m,ImageFilter.MaxFilter,51)),np.maximum(core,(blur(s,2.)>.42)*q(m,ImageFilter.MaxFilter,51))

def seam(A,B):
    """row per column where two pictures of hair differ least (dynamic programming)"""
    e=blur(np.abs(A.mean(-1)-B.mean(-1)),2.); h,w=e.shape; C=e[:,0].copy(); P=np.zeros((h,w),int); pad=lambda c: np.stack([np.r_[1e9,1e9,c[:-2]],np.r_[1e9,c[:-1]],c,np.r_[c[1:],1e9],np.r_[c[2:],1e9,1e9]])
    for x in range(1,w): q=pad(C)+np.array([14,5,0,5,14.])[:,None]; j=q.argmin(0); P[:,x]=np.arange(h)+j-2; C=q.min(0)+e[:,x]
    y=np.zeros(w,int); y[-1]=C.argmin()
    for x in range(w-1,0,-1): y[x-1]=P[y[x],x]
    return y

def across(A,B):
    """like seam, but the line may run up and down along the strands as far as it likes: lock over lock instead of a cut"""
    from fall import path
    e=(blur(np.abs(A.mean(-1)-B.mean(-1)),1.2)/11.)**2; h=len(e); e=np.minimum(e,40.)+.4+12*np.maximum(np.abs(np.arange(h)-h/2)/(h/2)-.85,0)[:,None]; return path(e.T,np.ones(e.T.shape)*3.)

def pictures(reg):
    """portraits of the hair, continued: mattes and pure hair colours, in portrait pixels"""
    if hasattr(reg,'onward_'): return reg.onward_
    from skin import matte,read; from project import inpaint; import costume
    c=reg.c; G=c.shell['onward']; low=int(G.get('low',1830)); r0,r1=G.get('rows',(1010,1200)); o=costume.Outline(reg); s,_,_=np.abs(np.asarray(c.scale)); og=np.asarray(c.origin); sy=float(np.asarray(c.scale)[1])
    for k in('side_y','rear_y'): q=[tuple(v) for v in getattr(c,k)]; setattr(c,k,q+[(q[-1][0]+900.,q[-1][1]+900.)])
    H,D={},{}
    for v in('front','left','back'):
        f=Path(__file__).resolve().parent/'cache/bodyup'/f'{c.name}_{v}.png'; f=f if f.exists() else c.root/f'body_{v}.png'; im=Image.open(f).convert('RGB'); k=im.size[0]/reg.body[v].w
        a=reg.head[v].data[:1254]; m=matte(c.name,v); u=np.arange(1254.); r=np.arange(float(low)); y=r if v=='front' else np.interp(r,*np.array(getattr(c,'side_y' if v=='left' else 'rear_y')).T[::-1]); X={'front':(u-c.skull_axis)*s,'back':(c.back_axis-u)*s,'left':og[2]+u*s}[v]; Y=og[1]+sy*y; rows_=(r0,r1); r0,r1=((1190,1250) if v=='left' else (1165,1250) if v=='front' else (1070,1250)) if c.shell.get('fall') else (r0,r1); e=r0-160
        px=(o.px(v,X)+.5)*k-.5; py=(o.py(v,Y)+.5)*k-.5; x0,x1,y0,y1=int(px.min())-60,int(px.max())+61,int(py[e])-60,int(py[-1])+4; pic=np.asarray(im.crop((x0,y0,x1,y1)),np.float32); bm,known=strands(pic); gx,gy=np.meshgrid(px-x0,py[e:]-y0)
        if v=='left': yy=np.arange(pic.shape[0])[:,None]; bm=bm*1.
        # where the outline of the hair lies in both pictures
        B=read(bm,gx,gy); q=slice(e+20,1240); edge=lambda M: np.array([(np.nonzero(w>.5)[0][[0,-1]] if (w>.5).sum()>6 else (np.nan,np.nan)) for w in M]); ea,eb=edge(m[q]),edge(B[20:1240-e]); off=np.nanmedian((ea-eb)[-150:],0); L_=np.nanmedian(eb[-150:],0); off=off*[1,v!='left']; off[1]=off[0] if v=='left' else off[1]; print(f'{v}: outline of the hair in the portrait minus body picture (px)',off.round())
        fade=(1-smooth(r[e:],r1+20,r1+360))[:,None] if v!='left' else 1.; d=off[0]+(off[1]-off[0])*smooth(u,*L_)[None]; gx=gx-d*fade*(px[1]-px[0]); B=read(bm,gx,gy); C=inpaint(pic,(known>.5).astype(np.float32)); C=read(C,gx,gy); A=inpaint(a,(m>.75).astype(np.float32))
        n=1254-e; both=(m[e:]>.8)&(B[:n]>.8); pa,pb=A[e:][both],C[:n][both]; C=((C-pb.mean(0))*np.clip(pa.std(0)/pb.std(0),.8,1.25)+pa.mean(0)); print('   tone',pb.mean(0).round(),'->',pa.mean(0).round(),'contrast',(pa.std(0)/pb.std(0)).round(2))
        i,j=r0-e,min(r1,1240)-e; cut=(seam(A[r0:min(r1,1240)],C[i:j]) if not c.shell.get('fall') else across(A[r0:min(r1,1240)],C[i:j]))+r0; cut=cut[None]; R=r[:,None]; full=np.concatenate([A,np.repeat(A[-1:],low-1254,0)]); body=np.concatenate([np.repeat(C[:1],e,0),C]); w0=smooth(R,cut-45,cut+45); w1=smooth(R,cut-5,cut+5); la,lb=blur(full,9.),blur(body,9.); D[v]=(mix(la,lb,w0)+mix(full-la,body-lb,w1)).clip(0,255).astype(np.float32)
        mm=np.concatenate([m,np.repeat(m[-1:],low-1254,0)]); mb=np.concatenate([np.repeat(B[:1],e,0),B]); H[v]=(mm*(1-w1)+mb*w1).astype(np.float32)
        r0,r1=rows_
    if 'preview' in sys.argv[1:] or '--preview' in sys.argv:
        for v in H: Image.fromarray(np.concatenate([D[v],np.repeat(H[v][...,None]*255,3,2)],1).astype('uint8')).save(c.root/f'work/onward_{v}.jpg',quality=88)
    reg.onward_=(H,D); return reg.onward_

def ahead(c,D,nz):
    """1 where hair beside and above the ears is seen from the front: head and shell both take the front picture there, so no line shows between them (driver.py: front_hair=True)"""
    if not getattr(c,'front_hair',0): return np.zeros(len(D))
    a,y=np.abs(D[:,0]),D[:,1]; e=c.landmarks['earTop'][1]; o=smooth(a,330,365); return smooth(nz,.12,.35)*smooth(a,60,120)*((1-smooth(y,e-52,e-22))*(1-o)+(1-smooth(y,e+120,e+260))*o)

def plates(reg):
    """the hair of all five pictures, split into its tone (blurred) and its strands"""
    if hasattr(reg,'plates_'): return reg.plates_
    import rear; from project import inpaint; from skin import matte; from mane import depth
    c=reg.c; H,D=pictures(reg); rv=rear.get(reg); h34=matte(c.name,'34'); P={v:(D[v],H[v]) for v in D}; P['34']=(inpaint(reg.head['34'].data,(h34>.75).astype(np.float32)),h34)
    if rv: m=matte(c.name,'rear')*(rv.ok>.5); P['rear']=(inpaint(rv.plate.data,(m>.75).astype(np.float32)),m)
    s=float(getattr(c,'crisp',1.12)); out={}
    for v,(a,m) in P.items(): low=blur(a,9.); fine=a-low; f=blur(fine,1.1); out[v]=(low,(fine+(s-1)*1.6*(fine-f)+(s-1)*.5*fine).astype(np.float32),m)
    m=H['left']>.5; top=np.array([np.nonzero(q)[0][0] if q.sum()>20 else np.nan for q in m.T]); i=np.arange(len(top)); ok=np.isfinite(top); top=np.interp(i,i[ok],top[ok]); k=np.hanning(43)[1:-1]; top=np.convolve(np.pad(top,20,mode='edge'),k/k.sum(),'valid')
    reg.plates_=(out,rv,top,{v:depth(c,v) for v in('front','34','left','back')}); return reg.plates_

def beside(reg):
    """hair beside the ears in the front picture: where it begins and ends, per row, right and left of the axis"""
    if not hasattr(reg,'beside_'):
        from skin import matte
        m=blur(matte(reg.c.name,"front"),7.)>.5; ax=int(reg.c.skull_axis); R=[]
        for q in(m[:,ax:],m[:,ax::-1]):
            e=[]
            for r in q:
                i=np.nonzero(r)[0]
                if len(i)<20: e.append((np.nan,np.nan)); continue
                j=i[-1]; f=np.nonzero(~r[:j])[0]; e.append((f[-1]+1 if len(f) else np.nan,j))
            e=np.array(e,float); i=np.arange(len(e)); e=np.stack([np.interp(i,i[np.isfinite(q_)],q_[np.isfinite(q_)]) for q_ in e.T],1); o=int(reg.c.landmarks['earTop'][1]); e[:o+20,0]=np.maximum(e[:o+20,0],e[o+20:o+60,0].max()); far=np.lib.stride_tricks.sliding_window_view(np.pad(e,((25,25),(0,0)),mode='edge'),51,axis=0); R.append((blur_row(far[:,0].max(-1),41)+8,np.maximum(blur_row(far[:,1].min(-1),41)-8,blur_row(far[:,0].max(-1),41)+30)))
        reg.beside_=[np.stack([R[0][k],R[1][k]]) for k in(0,1)]; print('hair beside the ears in the front picture from',reg.beside_[0][:,560].round(),'to',reg.beside_[1][:,560].round())
    return reg.beside_

def locks(reg,D,N,zl=None,head=False):
    """colour of the hair where a point faces (N along the axes of the portrait): each of the five pictures where it sees the hair best. The tone goes over softly, every single strand comes from one picture, so nothing gets blurred"""
    from skin import read
    c=reg.c; P,rv,top,dep=plates(reg); x,y,z=D[:,:3].T; zl=z if zl is None else zl; a=np.abs(x); nx,ny,nz=N.T; zc=c.shell['centre'][1]-40; L_=c.landmarks; way=2*smooth(z,zc-110,zc+110)-1; ph=np.degrees(np.arctan2(np.abs(nx),nz+.55*way*np.maximum(-ny,0)))
    th=np.degrees(np.arctan2(a,z-500.)); lo=.9; th=th+(90-th)*smooth((-ny-lo)/.1,0,1); hang=c.shell['grown'].get('hang') or 0; dv=ph-th; th=th+np.sign(dv)*np.maximum(np.abs(dv)-16,0)*(1-smooth(-ny,.45,.7))*smooth(y,500,560); m_=smooth(y,hang-40,hang+20); up_=1-smooth(y,300,380); sd=np.abs(nx)-nz; k_=((sd+.12)/.42).clip(0,1); k_=np.where(up_*k_>0,41+16*k_,0)*np.where(up_>.5,1,up_*2); th=np.maximum(th,k_); th=np.maximum(th,th+(75-th)*((sd-.32)/.4).clip(0,1)*up_);      # flank of the crown: front, then 3/4, then side picture
    ph=th if head else mix(th[:,None],ph[:,None],m_)[:,0]      # on the head by the place, not by the direction: its small bumps would make a patchwork. Only where it faces clearly elsewhere the direction counts, or the picture would be drawn out to stripes
    band=smooth(y,250,330)*(1-smooth(y,L_['earTop'][1]+10,L_['earTop'][1]+70))*(1 if head else 1-m_); s=lambda p,q: smooth(ph+(14 if q<60 else -26 if q<80 else 0)*band,p,q)      # at the temple and above the ear the 3/4 picture sees the hair best.
    # what faces up belongs to the front picture in front and to the back picture behind
    # crown: nobody sees it from above. The side picture is unrolled a little over it, from the parting down
    tz=np.interp(zl,np.arange(len(top)),top); row=curve(1130-np.abs(y-1130),c.side_y); dy=np.maximum(row-tz,0); row=np.maximum(row,tz+3)+48*(1-np.exp(-a/80))*(1-smooth(dy,20,150))*(1-smooth(tz-top.min(),25,90))
    q=np.column_stack([-a,y,z,np.ones(len(a))])@reg.ob34.M; lowr=1-smooth(y,1090,1200); hi=1-smooth(-ny,.7,.88)
    k_=smooth(y,L_['earTop'][1]-40,L_['earTop'][1]+10)*(1-smooth(y,L_['lobe'][1]-5,L_['lobe'][1]+60))*smooth(a,150,200)*(1-smooth(z,L_['tragus'][2]-45,L_['tragus'][2]-5)); e0,e1=(np.where(x>0,np.interp(y,np.arange(len(q[0])),q[0]),np.interp(y,np.arange(len(q[0])),q[1])) for q in beside(reg)); past=k_*(e0+(e1-e0)*((a-195)/np.maximum(e1-195,20)).clip(0,1)-a)      # behind the ear the front picture is read beside its ear
    V={'front':(x+np.sign(x)*past+c.skull_axis,y,1-s(42,56),nz),'34':(q[:,0],q[:,1],s(42,56)*(1-s(62,74))*lowr*hi,np.abs(nx)*.41+nz*.91),'left':(zl,row,np.maximum(s(62,74),s(42,62)*(1-lowr*hi))*(1-s(112,124)),np.maximum(np.abs(nx),.4)),'back':(c.back_axis-x,curve(y,c.rear_y),s(150,164),-nz)}
    if rv: u,r=rv(D[:,:3]); V['rear']=(u,r,s(112,124)*(1-s(150,164))*(1-smooth(r,rv.plate.h-160,rv.plate.h-40)),np.abs(nx)*.63-nz*.78)
    import ear as own; er=own.get(c); near=(1-smooth(er.ratio(z,curve(y,c.side_y)),1.3,1.55))*smooth(nz,.35,.6)*smooth(y,370,410) if er is not None else 0*a      # beside the ear the other pictures have its shadow
    near=np.maximum(near,smooth(nz,.34,.5)*(1-smooth(z,L_['tragus'][2]-35,L_['tragus'][2]-5))*smooth(y,190,250)*(1-smooth(y,560,640))*smooth(a,110,150))      # temples and beside the ears: what the front camera sees comes from the front picture
    V={v:(u,r,np.maximum(w,near) if v=='front' else w*(1-.997*near),see*(1-near) if v!='front' else see) for v,(u,r,w,see) in V.items()}
    W=[]; L=[]; F=[]; K=[]
    for v,(u,r,w,see) in V.items(): h,b=P[v][2].shape[:2]; inn=(u>1)&(u<b-2)&(r>0)&(r<h-2); m=read(P[v][2],u,r); W.append((w+.02*smooth(see,.1,.5)+1e-4)*(.0004+smooth(m,.3,.85))*(.001+.999*inn)); K.append(m*inn); L.append(read(P[v][0],u,r)); F.append(read(P[v][1],u,r))
    W=np.stack(W,-1); w1=W/W.sum(1,keepdims=True); w8=W/W.max(1,keepdims=True); w8=w8**(9-5*up_*(1-smooth(-ny,.8,.95)))[:,None]; w8/=w8.sum(1,keepdims=True); col=(np.stack(L,1)*w1[...,None]).sum(1)+(np.stack(F,1)*w8[...,None]).sum(1)
    if getattr(c,'pick',0): col=w8@np.array([{'front':(230,60,60),'34':(60,200,60),'left':(60,90,240),'back':(230,210,60),'rear':(200,60,220)}[v] for v in V],float)
    if not head: return col
    f,l,b=(read(dep[v],V[v][0],V[v][1]) for v in('front','left','back')); m1,m2=s(45,62),s(125,150); return col,((f*(1-m1)+l*m1)*(1-m2)+b*m2)*smooth((np.stack(K,-1)*w8).sum(1),.75,.95)

def on_head(model,reg,p,n,uv,t,ob):
    """the hair that is one piece with the head gets the same colours as the free hair, up to the hairline"""
    import ear as own; from skin import read
    c=reg.c; reg.ob34=ob; er=own.get(c); hang=c.shell['grown'].get('hang') or 9e9; px=model.atlas.pixels; e=c.landmarks['earTop'][1]
    def shade(q,m,attr):
        if er is not None:      # behind the upper half of the ear the pictures show the ear: the hair above it is mirrored down
            r_=curve(q[:,1],c.side_y); zz=np.arange(er.mid[0]-140,er.mid[0]+140.); rows=np.arange(er.mid[1]-190,er.mid[1]); g=er.ratio(*np.meshgrid(zz,rows))<1.3; edge=blur_row(np.where(g.any(0),rows[g.argmax(0)],er.mid[1]).astype(float),25); r0=np.interp(q[:,2],zz,edge); in_=(r_>r0)&(r_<er.mid[1]-10); back_=lambda v: np.interp(v,*np.array(sorted((b,a) for a,b in c.side_y)).T); q=q.copy(); q[in_,1]=q[in_,1] if c.shell.get('fall') else back_(2*r0-r_)[in_]      # fall.where mirrors at the edge of the hair itself
        if c.shell.get('fall'): from fall import locks as locks_
        else: locks_=locks
        col,h=locks_(reg,q,m,head=True); w=smooth(h,6,26)*(1-smooth(q[:,1],hang+90,hang+150)); g_=1-smooth(q[:,1],e+10,e+70); w=w*smooth(er.ratio(q[:,2],curve(q[:,1],c.side_y)),1.1-.14*g_,1.25-.2*g_) if er is not None else w; w=np.where(in_,smooth(er.mid[1]-r_,10,40)*smooth(c.landmarks['tragus'][2]-25-q[:,2],0,25),w) if er is not None else w; i,j=np.rint(attr[:,1]).astype(int).clip(0,4095),np.rint(attr[:,0]).astype(int).clip(0,4095); return mix(px[i,j,:3].astype(np.float32),col,w)
    model.atlas.paint(uv,t,np.column_stack([reg.portrait(p),n*np.sign(np.asarray(c.scale)),uv-.5]),shade)

def colours(reg,D,N,H,hair,F=0.):
    """like mane.colours, from the continued pictures: D = points in portrait pixels, N = directions of the portrait axes"""
    import rear; from project import inpaint; from skin import read,matte
    c=reg.c; x,y,z,zl=D.T; nx,ny,nz=N.T; rv=rear.get(reg); a=np.abs(x); D=D[:,:3]; V={'front':(x+c.skull_axis,y,np.maximum(nz,0)**3*2),'left':(zl,curve(1130-np.abs(y-1130),c.side_y),np.abs(nx)**3*1.4),'back':(c.back_axis-x,curve(y,c.rear_y),3*smooth(-nz,.55,.9))}; m=dict(H); P=dict(hair); C=[]; W=[]
    V['front']=(*V['front'][:2],V['front'][2]*(1-F)+3*F); V['left']=(*V['left'][:2],V['left'][2]*(1-.98*F)); V['back']=(*V['back'][:2],V['back'][2]*(1-F))
    if rv:
        f=rv.face(D,np.column_stack([nx,ny,nz])); u,r=rv(D); end=rv.plate.h-1; on=smooth(a,15,80)*(1-smooth(r,end-260,end-60)); V['back']=(*V['back'][:2],np.maximum(V['back'][2],3*smooth(-nz,.3,.6)*(1-on))*(1-.95*smooth(f,.8,.92)*on)); V['rear']=(u,r,3*smooth(f,.82,.95)*on); m['rear']=matte(c.name,'rear')*(rv.ok>.5)
        if not hasattr(rv,'hair'): rv.hair=inpaint(rv.plate.data,(m['rear']>.75).astype(np.float32))
        P['rear']=rv.hair
    for v,(u,r,w) in V.items(): h,b=P[v].shape[:2]; inn=(u>0)&(u<b-1)&(r>0)&(r<h-1); C.append(read(P[v],u,r)); W.append((w+1e-4)*(.03+read(m[v],u,r))*(.02+.98*inn))
    W=np.stack(W,-1)**1.6; W/=W.sum(1,keepdims=True); return (np.stack(C,1)*W[...,None]).sum(1)

def ground(model,reg,P):
    """front and back surface of neck, shoulders, chest and back: functions of (x,y) in mm -> how far it reaches forwards / backwards"""
    import costume; from project import fragments; from shell import Look
    o,b=costume.fitted(reg.c,reg); q=[b['q']]; t=[b['tris'][np.isin(b.get('show',b['part']),(0,1,2,5,6))]]; n=len(b['q'])
    for k in('yoke','chest'):
        if k in b: g=b[k][0]; q.append(g.reshape(-1,3)); t.append(grid(*g.shape[:2])+n); n+=g.shape[0]*g.shape[1]
    for name,p in model.parts:
        if name=='Neck': a=p['pos']*1000; q.append(a); t.append(p['tris'][(a[p['tris']][...,1]<reg.world(np.array([[0,1040.,0]]))[0,1]).all(1)]+n); n+=len(a)      # only where it widens into the shoulders
    q=np.concatenate(q); t=np.concatenate(t); y1=P[...,1].min()-60; out=[]
    for sg in(1,-1):
        Z=np.full((300,261),-1e4); uv=np.column_stack([(q[:,0]+390)/3,(q[:,1]-y1)/3]); f=uv[t]; c=f[:,1]-f[:,0],f[:,2]-f[:,0]; ok=np.abs(c[0][:,0]*c[1][:,1]-c[0][:,1]*c[1][:,0])>1e-3
        for x,y,tri,s,w in fragments(uv,t[ok]): k=(x>=0)&(x<261)&(y>=0)&(y<300); i,j,l=tri[k].T; d=q[:,2]*sg; np.maximum.at(Z,(y[k],x[k]),d[i]*(1-s[k]-w[k])+d[j]*s[k]+d[l]*w[k])
        L=Look(np.where(Z<-9e3,-1e4,Z)); out.append(lambda x,y,L=L: np.stack([L((x+dx+390)/3,(y+dy-y1)/3) for dx,dy in((0,0),(7,0),(-7,0),(0,7),(0,-7))],-1).max(-1))
    return out

def drape(model,reg,D,P,deg,G):
    """how far (mm, + = forwards) every point of the shell moves so that the hair lies in front of and behind the shoulders. It starts to lean below the ears"""
    c=reg.c; F,B=ground(model,reg,P); x,y,z=P[...,0],P[...,1],P[...,2]; rows=D[:,0,1]; g0,g1=G.get('gap',(9.,5.)); land=smooth(rows,1130,rows.max())[:,None]; gap=g0+(g1-g0)*land; top=c.landmarks['lobe'][1]+G.get('lean',10.); out=[]
    for f,sg,side in((F,1,deg<=93),(B,-1,deg>=87)):
        h=f(x,y); m=np.where(h>-300,np.maximum(h+gap-z*sg,0),0)*(rows[:,None]>top)*side[None]; a=np.zeros_like(m)
        for k in np.nonzero(m.any(1))[0]: e=ramp(rows,top,max(rows[k],top+1))**G.get('bend',1.5); a=np.maximum(a,np.where((np.arange(len(rows))<=k)[:,None],m[k][None]*e[:,None],0))
        # columns that do not count take the value of their neighbours; then even
        i=np.arange(a.shape[1])
        for r in range(len(a)): a[r]=np.interp(i,i[side],a[r,side])
        for _ in range(3): a=np.maximum((np.roll(a,1,1)+np.roll(a,-1,1)+2*a)/4,m)
        for _ in range(2): a[1:-1]=np.maximum((a[:-2]+a[2:]+2*a[1:-1])/4,m[1:-1])
        out.append(a)
    t=1-2*smooth(deg,*G.get('split',(80.,108.))); return np.where(t>0,t*out[0],t*out[1]),t

def build(model,reg):
    if reg.c.shell.get('fall'): import fall; return fall.build(model,reg)
    import mane; from shell import Shell,Look,tuckback,heal,regions; from skin import earshape
    c=reg.c; o=c.shell; g=o['grown']; G=o['onward']; L=c.landmarks; H,hair=pictures(reg); S=Shell(reg); hang=g['hang']; low_=S.Y>1100.; [setattr(S,q,np.where(low_,np.interp(1100.,S.Y,getattr(S,q)),getattr(S,q))) for q in('zf','zc')]
    nt=o.get('around',104); Y=np.arange(hang-150.,S.bottom,G.get('step',20.)); ph=np.linspace(-np.pi,np.pi,4001); xl,xr,zb,zf,zc=(float(q) for q in S.at(950.)); e=2/S.p; q=np.stack([(xr-xl)/2*np.sign(ph)*np.abs(np.sin(ph))**e,np.where(np.cos(ph)>0,zf-zc,zc-zb)*np.sign(np.cos(ph))*np.abs(np.cos(ph))**e],1)
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; ph=np.interp(np.linspace(0,s[-1],nt+1),s,ph); th=np.arctan2(np.interp(ph,np.linspace(-np.pi,np.pi,4001),q[:,0]),np.interp(ph,np.linspace(-np.pi,np.pi,4001),q[:,1])); th[0]=-np.pi; th[-1]=np.pi; deg=np.degrees(np.abs(ph))      # columns at even distances
    D=S.point(th[None],Y[:,None]); lift=ramp(Y,hang-105.,hang+10.)[:,None,None]; k=np.stack([0*Y,Y,S.at(Y)[4]],-1)[:,None]; v=D-k; r=np.linalg.norm(v,axis=-1,keepdims=True); R=mane.radial(model.face,S)(th[None],Y[:,None])[...,None]
    # the outline itself, close above the grown head until that draws back; beside the ears below it
    f=np.maximum(smooth(L['tragus'][2]-35-D[...,2:],0,60),smooth(Y,L['lobe'][1]-10,L['lobe'][1]+50)[:,None,None]); D=k+v/np.maximum(r,1)*np.maximum(np.minimum(R-14,r-12)*(1-f)+(r*lift+np.minimum(r,R+3)*(1-lift))*f,20); D0=D; dx=np.abs(tuckback(D,model,S,c)[...,0])-np.abs(D[...,0])
    for _ in range(4): dx[1:-1]=(dx[:-2]+dx[2:]+2*dx[1:-1])/4; dx[:,1:-1]=(dx[:,:-2]+dx[:,2:]+2*dx[:,1:-1])/4      # an even hollow around the ear
    D=D.copy(); D[...,0]+=np.sign(D[...,0])*dx*smooth(Y,L['earTop'][1]-75,L['earTop'][1]-5)[:,None]      # above the ear the hair already swells out
    solid=lambda m: np.asarray(Image.fromarray(((m>.6)*255).astype('uint8')).filter(ImageFilter.MinFilter(31)).filter(ImageFilter.MaxFilter(31)))>0
    ext=lambda m,ax,sg: blur_row(np.array([sg*(np.nonzero(w)[0][-1 if sg>0 else 0]-ax) if w.sum()>6 else np.nan for w in solid(m)])); rr=np.arange(len(H['front']),dtype=float)
    E={('front',1):ext(H['front'],c.skull_axis,1),('front',-1):ext(H['front'],c.skull_axis,-1),('back',-1):ext(H['back'],c.back_axis,1),('back',1):ext(H['back'],c.back_axis,-1)}; look={q:Look(H[q]) for q in H}
    def inside(x,y,v,m=6.):
        """x drawn in to the hair of that picture as long as it hangs beside the head: the outline is the one of the shell; below the shoulders the real ends"""
        r=y if v=='front' else curve(y,c.rear_y); w=1-smooth(y,1215,1330); a=np.where(x>0,np.interp(r,rr,E[v,1]),np.interp(r,rr,E[v,-1]))-m; xl,xr,_,_,_=S.at(y); b=np.where(x>0,xr,-xl)+S.gap; k=np.clip(a/np.maximum(b,1),.8,1.); return x*(1-(1-k)*w*smooth(np.abs(x)/b,.45,1.))
    EL=[blur_row(np.array([(np.nonzero(q)[0][i] if q.sum()>6 else np.nan) for q in solid(H['left'])[:1130]])) for i in(0,-1)]
    def deep(y,z):
        """the same for the depth in the side picture"""
        z0=z; r=curve(np.minimum(y,1100.),c.side_y); _,_,zb,zf,zc=S.at(y); b=np.interp(r,rr[:1130],EL[0])+8; f=np.interp(r,rr[:1130],EL[1])-8; z=zc+(z-zc)*np.where(z>zc,np.clip((f-zc)/np.maximum(zf+S.gap-zc,20),.55,1.),np.clip((zc-b)/np.maximum(zc-zb+S.gap,20),.8,1.)); w=smooth(y,*G.get('deep',(-2.,-1.))); return z0+(z-z0)*w      # close to the head the picture lies on the shell as it lies on the head
    P0=reg.world(D); T=grid(len(D),nt+1); move,t=drape(model,reg,D,P0,deg,G); P=P0.copy(); P[...,2]+=move; model.hair_ends=float(P[...,1].min())
    n=normals(P.reshape(-1,3),T)
    if (n*unit(P-reg.world(np.array([0,S.Y0,S.Z0]))).reshape(-1,3)).sum(1).mean()<0: T=T[:,::-1]; n=normals(P.reshape(-1,3),T)
    even=lambda q: (lambda q: (q.__setitem__((slice(None),0),unit(q[:,0]+q[:,-1])),q.__setitem__((slice(None),-1),q[:,0]),q)[-1])(q.reshape(D.shape)).reshape(-1,3); n=even(n); n0=normals(P0.reshape(-1,3),T).reshape(D.shape)
    for _ in range(3): n0=np.pad(n0,((1,1),(0,0),(0,0)),mode='edge'); n0=(n0[:-2]+n0[2:]+2*n0[1:-1])/4; n0=np.concatenate([n0[:,-2:-1],n0,n0[:,1:2]],1); n0=(n0[:,:-2]+n0[:,2:]+2*n0[:,1:-1])/4
    n0=even(unit(n0))
    l,t_,r_,b=o.get('box',(2280,30,4070,1230)); vv=np.linspace(0,1,len(Y)); uv=rect((l,t_,r_,b),griduv(len(Y),nt+1,v=vv)).reshape(-1,2); sh_y=float(np.interp(1.,[0,1],[0,1]))
    ridge=G.get('ridge',1190.)      # portrait row below which hair on top of the shoulder is inside of it
    zc_=lambda y: S.at(y)[4]
    def shade(p,nn,a):
        D_=reg.portrait(p); x,y,z=D_.T; N=nn*np.sign(np.asarray(c.scale)); xf=inside(x,y,'front'); xb=inside(x,y,'back'); mf=look['front'](c.skull_axis+xf,y); mb=look['back'](c.back_axis-xb,curve(y,c.rear_y)); fr=smooth(N[:,2],-.15,.15); al=mb*(1-fr)+mf*fr
        T_=L['tragus']; lob=L['lobe'][1]; behind=(1-smooth(y,lob+5,lob+45))*smooth(T_[2]-20-z,0,14); behind=behind*np.maximum(smooth(look['left'](z,curve(np.minimum(y,1100.),c.side_y)),.3,.6),smooth(T_[2]-150-z,0,40)); al=np.maximum(al*smooth(y,lob-20,lob+5),behind*np.maximum(smooth(np.abs(x),150,190),z<zc_(y)))
        r_=curve(np.minimum(y,1100.),c.side_y); bare_=smooth(z-np.interp(r_,rr[:1130],EL[1]),-6,6)*(1-smooth(look['left'](z,r_),.5,.8))*smooth(y,lob-60,lob-30)*(1-smooth(y,*G.get('open',(lob+60,lob+190)))); al=al*(1-bare_)      # skin of the neck under the ear, as in the side picture
        return np.column_stack([paint(D_,N),255*np.clip((al-.5)*2.2+.5,0,1)])
    T0=G.get('top',-85)
    def cut(p,nn,a):
        """what the shell has no business with, after the holes have been closed: the ear, the top (pointed strands), hair inside of the shoulder"""
        D_=reg.portrait(p); x,y,z=D_.T; T_=L['tragus']; j,i=np.rint(a[:,2]-.5).astype(int).clip(0,4095),np.rint(a[:,1]-.5).astype(int).clip(0,4095); q=px[j,i].astype(np.float32); lum=lum_[j-t_,i-l]; fe,_,_=earshape(c,z,curve(y,c.side_y)); k=smooth(-fe,*((-1.24,-1.14) if getattr(c,'front_hair',0) else (-1.06,-.98)))*(np.abs(x)>150)*(z<T_[2]+40); lu=np.clip(lum-S.lum,-45,45); k=np.maximum(k,smooth(a[:,0]+G.get('fray',.06)*lu,76.,77.5)*(a[:,0]<107)*smooth(y-.3*lu,ridge-55,ridge-35)); k=np.maximum(k,1-smooth(y+.7*np.clip(lum-S.lum,-45,45),hang+T0,hang+T0+15)); q[:,3]*=1-k; return q
    def paint(D_,N):
        if getattr(c,'front_hair',0): return locks(reg,np.column_stack([np.where(N[:,2]>0,inside(D_[:,0],D_[:,1],'front'),inside(D_[:,0],D_[:,1],'back')),D_[:,1:3]]),N,deep(D_[:,1],D_[:,2]))
        # above and right behind the ear only the side picture, as on the head there
        k=(smooth(D_[:,2],G.get('side_from',430),G.get('side_from',430)+70)*(1-smooth(D_[:,1],L['earTop'][1]+20,L['earTop'][1]+140)))*(1-smooth(N[:,2],.12,.4)); F=ahead(c,D_,N[:,2]); k=k*(1-F); N=unit(mix(N,np.column_stack([np.sign(D_[:,0]),0*D_[:,1:]]),k)); return colours(reg,np.column_stack([np.where(N[:,2]>0,inside(D_[:,0],D_[:,1],'front'),inside(D_[:,0],D_[:,1],'back')),D_[:,1:],deep(D_[:,1],D_[:,2])]),N,H,hair,F)
    # where the shell comes out of the head both have the same picture
    d,tf=model.face; uf=model.face_uv; px=model.atlas.pixels; g_=np.concatenate([D,n0.reshape(D.shape)],-1); inn=lambda q,y0,y1: (d[tf][...,1].max(1)>y0)&(d[tf][...,1].min(1)<y1)
    def again(p,nn,a):
        i=np.clip((p[:,1]-Y[0])/(Y[1]-Y[0]),0,len(Y)-1.001); j=np.clip(np.interp(np.arctan2(p[:,0],p[:,2]-S.at(p[:,1])[4]),th,np.arange(nt+1.)),0,nt-.001); k,l=i.astype(int),j.astype(int); u,v=(i-k)[:,None],(j-l)[:,None]; q=(g_[k,l]*(1-v)+g_[k,l+1]*v)*(1-u)+(g_[k+1,l]*(1-v)+g_[k+1,l+1]*v)*u
        old=px[np.rint(a[:,1]).astype(int).clip(0,4095),np.rint(a[:,0]).astype(int).clip(0,4095),:3].astype(np.float32); w=smooth(p[:,1],hang+T0-50,hang+T0-5)*smooth(L['tragus'][2]-35+G.get('ahead',0)*(1-smooth(p[:,1],L['earTop'][1]-60,L['earTop'][1]-15))-p[:,2],0,45)*(1-smooth(p[:,1],hang+90,hang+130)); own=(1-smooth(p[:,1],hang+10,hang+60)) if getattr(c,'front_hair',0) else 0*w; nn=nn*np.sign((nn[:,[0,2]]*q[:,[3,5]]).sum()+1e-9); print('again: normals of the head',(nn[:,[0,2]]*q[:,[3,5]]).sum(1).mean().round(2),'front picture on',ahead(c,p,nn[:,2]).mean().round(2)); return mix(old,paint(mix(q[:,:3],p,own),unit(mix(q[:,3:],nn,own))),w)
    k_=inn(0,hang-150,hang+130)&(d[tf][...,2].min(1)<L['tragus'][2]-35+G.get('ahead',0)); getattr(c,'front_hair',0) or model.atlas.paint(uf,tf[k_],np.column_stack([d,normals(d,tf),uf-.5]),again)
    model.atlas.paint(uv,T,np.column_stack([P0.reshape(-1,3),n0,np.broadcast_to(t,D.shape[:2]).ravel()]),shade); was=px[t_:b,l:r_,:3].copy(); heal(model,(l,t_,r_,b),S,c,900,float(np.abs(np.arange(nt+1)/nt-.5)[deg>70].min())); px[t_:b,l:r_,:3]=was; lum_=blur(px[t_:b+1,l:r_+1,:3].astype(np.float32).mean(-1),3.)
    model.atlas.paint(uv,T,np.column_stack([P0.reshape(-1,3),n0,np.broadcast_to(deg,D.shape[:2]).ravel(),uv]),cut)
    if getattr(c,'front_hair',0): px[t_:b,l:r_,3]=((blur(px[t_:b,l:r_,3].astype(np.float32),4.)-127)*5+127).clip(0,255).astype('uint8')      # even edges instead of torn ones
    on=px[t_:b,l:r_,3]>127; lab=regions(on); size_=np.bincount(lab[on],minlength=lab.max()+1); px[t_:b,l:r_,3][on&(size_[lab]<2500)]=90      # no loose crumbs after the cut
    al=Image.fromarray(model.atlas.pixels[...,3]).filter(ImageFilter.MaxFilter(5)); al=np.asarray(al)>127; bc=np.array([[i,j,8-i-j] for i in range(9) for j in range(9-i)])/8.
    def shown(T): q=(uv[T][:,None]*bc[None,:,:,None]).sum(2); return T[al[q[...,1].astype(int).clip(0,4095),q[...,0].astype(int).clip(0,4095)].any(1)]
    w=o.get('weights',6); T1=shown(T); put=lambda name,q,t,nn: (lambda i,j: model.add(name,q.reshape(-1,3)[i],j.reshape(-1,3),uv[i],w,nn[i]))(*np.unique(t,return_inverse=True)); put('Hair',P,T1,n)
    # inner side
    D2=k+(D-k)*[.965,1,.965]; P2=reg.world(D2); P2[...,2]+=move; P2=P-3.*n.reshape(P.shape) if getattr(c,'front_hair',0) else P2; r2=np.unique(np.r_[np.arange(0,len(Y),2),len(Y)-1]); c2=np.arange(0,nt+1,2); I=(r2[:,None]*(nt+1)+c2).ravel(); T2=grid(len(r2),len(c2)); T2=T2 if (T[0]==grid(len(D),nt+1)[0]).all() else T2[:,::-1]; T2=I[T2]; T2=shown(T2); q_=D.reshape(-1,3)[T2].mean(1); T2=T2[~((q_[:,2]>L['tragus'][2]-190)&(q_[:,1]<L['lobe'][1]+15))] if getattr(c,'front_hair',0) else T2; put('HairIn',P2,T2[:,::-1],-n)      # beside the ear nobody sees the inner side, it only looked out behind the edge
    print(f'hair hangs down to {model.hair_ends:.0f} mm (row {S.bottom:.0f}), leans by up to {move.max():.0f} forwards and {-move.min():.0f} mm backwards, triangles {len(T)} -> {len(T1)}, inside {len(T2)}'); return S

def blur_row(a,n=61):
    i=np.arange(len(a)); ok=np.isfinite(a); a=np.interp(i,i[ok],a[ok]); k=np.hanning(n+2)[1:-1]; return np.convolve(np.pad(a,n//2,mode='edge'),k/k.sum(),'valid')
