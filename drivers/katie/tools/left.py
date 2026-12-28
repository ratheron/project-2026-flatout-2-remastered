"""What shows when she turns to her left: the parting at the crown, the edge of the hair at her left cheek, the skin inside the collar. Runs last, touches nothing else.
driver.py: left=dict(crown=dict(...), edge=dict(...), skin=dict(...)); without one of them that place stays as it was"""
from surface import *
import ras
from project import fragments

def shot(parts,names,A,right,up,box,px,clear=True):
    """orthographic picture of the named parts without light: right, up = axes, box=(u0,v0,u1,v1) mm, px per mm -> colour (0..255), depth, normal, part number (-1 = nothing). v runs upwards, row 0 = v1"""
    right,up=np.asarray(right,float),np.asarray(up,float); f=np.cross(right,up); W,H=int((box[2]-box[0])*px),int((box[3]-box[1])*px); Z=np.full(W*H,-1e9); C=np.zeros((W*H,3),np.float32); N=np.zeros((W*H,3),np.float32); K=np.full(W*H,-1)
    for k,(n,q) in enumerate(parts):
        if n not in names: continue
        p=q['pos']*1000.; u=np.column_stack([(p@right-box[0])*px,(box[3]-p@up)*px]); t=q['tris']; e=u[t]; ok=((e[:,1,0]-e[:,0,0])*(e[:,2,1]-e[:,0,1])-(e[:,1,1]-e[:,0,1])*(e[:,2,0]-e[:,0,0])<0)&(e.max(1)>0).all(1)&(e.min(1)<[W,H]).all(1); t=t[ok]
        if not len(t): continue
        d=p@f
        for x,y,tr,s,w in fragments(u,t):
            g=(x>=0)&(y>=0)&(x<W)&(y<H); x,y,tr,s,w=x[g],y[g],tr[g],s[g],w[g]; a,b,c=tr.T; m=lambda V: V[a]*(1-s-w)[:,None]+V[b]*s[:,None]+V[c]*w[:,None]; z=m(d[:,None])[:,0]; uv=m(q['uv']*4096.); i,j=uv[:,1].astype(int).clip(0,4095),uv[:,0].astype(int).clip(0,4095); al=A[i,j,3]>127 if clear else np.ones(len(i),bool); at=y*W+x; g=al&(z>Z[at]); o=np.nonzero(g)[0]; o=o[np.argsort(z[o])]; Z[at[o]]=np.maximum(Z[at[o]],z[o]); o=o[z[o]>=Z[at[o]]-1e-9]; C[at[o]]=ras.tex(A,uv[o])[:,:3]; N[at[o]]=m(q['normal'].astype(float))[o]; K[at[o]]=k
    C=ras.srgb(C)*255; return C.reshape(H,W,3),Z.reshape(H,W),N.reshape(H,W,3),K.reshape(H,W)
def read(I,x,y):
    """bilinear, clamped"""
    H,W=I.shape[:2]; x,y=np.clip(x,0,W-1.001),np.clip(y,0,H-1.001); i,j=y.astype(int),x.astype(int); f,g=y-i,x-j
    if I.ndim==3: f,g=f[...,None],g[...,None]
    return (I[i,j]*(1-g)+I[i,j+1]*g)*(1-f)+(I[i+1,j]*(1-g)+I[i+1,j+1]*g)*f
def soft(v,k): return np.convolve(np.pad(v,k//2,mode='edge'),np.ones(k)/k,'valid')

def crown(model,o):
    """the hair of the crown is cut open along the parting and the scalp came through in a dark tuft: the strip is closed, the strands of both sides run on to a thin dark parting, the scalp lies below it"""
    from polish import texels
    A=model.atlas.pixels; px=6; b=(-45.,-60.,50.,90.); z0,z1=o.get('from',-45.),o.get('to',16.); T,Z,_,K=shot(model.parts,('Hair',),A,(1,0,0),(0,0,-1),b,px); H,W=K.shape; X=(np.arange(W)+.5)/px+b[0]; zz=(np.arange(H)+.5)/px-b[3]      # rows run from the back (-90) to the front (50)
    xc=o.get('line',((-45,5.),(-36,6.1),(-25,7.4),(-15,9.4),(0,11.8),(15,13.6),(30,14.))); mid=np.interp(zz,*np.array(xc,float).T); L=np.full(H,np.nan); R=np.full(H,np.nan)
    for r in range(H):
        if not z0-1<zz[r]<48: continue
        h=K[r]>=0; c=int((mid[r]-b[0])*px); a=np.nonzero(h[:c+1])[0]; e=np.nonzero(h[c:])[0]
        if len(a) and len(e): L[r],R[r]=X[a.max()],X[c+e.min()]
    ok=np.isfinite(L); L,R=np.interp(zz,zz[ok],L[ok]),np.interp(zz,zz[ok],R[ok]); L,R=soft(np.minimum(L,R),9)-.35,soft(np.maximum(L,R),9)+.35; w_=R-L; at=lambda z: (z+b[3])*px-.5
    print('left crown: open strip',' '.join(f'{z:.0f}:{np.interp(z,zz,L):.1f}..{np.interp(z,zz,R):.1f}' for z in range(-45,31,10)))
    # direction of the strands beside the strip
    from skin import fblur
    g=(T@np.array([.35,.45,.2],np.float32)); g=np.where(K>=0,g,g[K>=0].mean()); g=fblur(g.astype(np.float32),2.); gy,gx=np.gradient(g); a,c,d=fblur(gx*gx,9.),fblur(gy*gy,9.),fblur(gx*gy,9.); th=.5*np.arctan2(2*d,a-c)+np.pi/2; sx,sy=np.cos(th),np.sin(th); sl=[]
    for E,sg in((L,-1),(R,1)): s=np.array([np.median((sy/np.where(np.abs(sx)<.25,.25*np.sign(sx+1e-9),sx))[r,np.clip(((E[r]+sg*np.array([2.5,4.,6.,8.])-b[0])*px).astype(int),0,W-1)]) for r in range(H)]); sl.append(soft(np.clip(s,-.9,.9),91))
    def fill(x,z):
        """colour of the closed strip"""
        r=at(z); l,rr,m=np.interp(r,np.arange(H),L),np.interp(r,np.arange(H),R),(np.interp(r,np.arange(H),L)+np.interp(r,np.arange(H),R))/2; left=x<m; e=np.where(left,l,rr); sg=np.where(left,-1.,1.); s=np.where(left,np.interp(r,np.arange(H),sl[0]),np.interp(r,np.arange(H),sl[1])); inside=np.maximum((e-x)*sg,0); tau=sg*(inside+.6+.45*inside); col=read(T,(x+tau-b[0])*px-.5,at(z+s*tau)); d=np.abs(x-m)+.35*np.sin(z*2.1)+.25*np.sin(z*5.3+1.)
        k=1-o.get('dark',.55)*np.exp(-(d/1.1)**2)-.18*np.exp(-(d/4.)**2); k=1+(k-1)*smooth(z,z0,z0+10); return col*k[:,None]
    n=0
    for name,q in model.parts:
        if name not in('Hair','Portrait'): continue
        p=q['pos']*1000.; t=q['tris']; c=p[t].mean(1); k=(c[:,1]>855)&(c[:,2]>z0-6)&(c[:,2]<50)&(np.abs(c[:,0]-8)<40)
        if name=='Hair':
            for y,x,V in texels(q,k,np.column_stack([p,q['normal']])):
                l,rr=np.interp(V[:,2],zz,L),np.interp(V[:,2],zz,R); e=(V[:,0]>l-.3)&(V[:,0]<rr+.3)&(V[:,2]>z0-3)&(V[:,2]<z1)
                if not e.any(): continue
                yy,xx=y[e],x[e]; A[yy,xx,:3]=fill(V[e,0],V[e,2]).clip(0,255).round().astype('uint8'); A[yy,xx,3]=255; n+=int(e.sum())
        else:
            for y,x,V in texels(q,k,np.column_stack([p,q['normal']])):
                l,rr=np.interp(V[:,2],zz,L),np.interp(V[:,2],zz,R); up=V[:,4]/np.maximum(np.linalg.norm(V[:,3:],axis=1),1e-6); w=np.maximum(smooth(up,*o.get('steep',(.86,.95)))*(1-smooth(V[:,2],*o.get('blend',(18.,32.)))),smooth(up,.6,.75)*(1-smooth(rr-V[:,0],*o.get('beside',(1.5,9.))))*(1-smooth(V[:,2],38.,47.)))*smooth(V[:,0],l-4,l-1)*(1-smooth(V[:,0],rr+2,rr+5)); e=w>.004
                if not e.any(): continue
                yy,xx=y[e],x[e]; A[yy,xx,:3]=(A[yy,xx,:3]*(1-w[e,None])+fill(V[e,0],V[e,2])*w[e,None]).clip(0,255).round().astype('uint8'); n+=int((w>.5).sum())
            s=o.get('sink',1.6)*(1-smooth(p[:,2],*o.get('sink_at',(8.,22.))))*(1-smooth(np.abs(p[:,0]-10),24,34))*smooth(p[:,1],850,865); q['pos']=(q['pos'].astype(float)-np.array([0,1,0])*(s/1000)[:,None]).astype(q['pos'].dtype)
    print('left crown:',n,'texels, scalp lowered by up to %.1f mm'%o.get('sink',1.6))

def behind(model,w0,w1,side=1,m=12):
    """the hair stands 10 to 15 mm in front of the temple: a strip from the inside of its front edge back to the skin, between the heights w0 and w1, so that nothing shines through between them when she turns to the other side (behind the hair in every other view). side 1: her left, -1: her right (worked out in the mirror)"""
    from polish import texels
    A=model.atlas.pixels; M=np.array([side,1.,1.]); R0=np.array([1,0,-1])/2**.5; a=np.radians(-34); rgt=np.array([np.cos(a),0,-np.sin(a)]); Fw=np.array([np.sin(a),0,np.cos(a)])
    q=next(q for n,q in model.parts if n=='Hair'); p=q['pos']*1000.; c=p[q['tris']].mean(1)*M; k=(c[:,0]>34)&(c[:,2]>-5)&(c[:,1]>w0-6)&(c[:,1]<w1+6); H=[(np.column_stack([x,y])[A[y,x,3]>0],V[A[y,x,3]>0]) for y,x,V in texels(q,k,p)]; H,V=[np.concatenate(z) for z in zip(*H)]; V=V*M; U=V@R0; E_,I_,T0,T1=[],[],[],[]
    q=next(q for n,q in model.parts if n=='Portrait'); e=np.unique(np.sort(q['tris'][:,[0,1,1,2,2,0]].reshape(-1,2),1),axis=0); s0,s1=q['pos'][e[:,0]]*1000.*M,q['pos'][e[:,1]]*1000.*M
    for y in np.linspace(w0,w1,m):
        r=np.nonzero(np.abs(V[:,1]-y)<1.)[0]; v0=V[r[np.argmax(V[r,2]-2*np.abs(V[r,1]-y))]]; r=r[U[r]>=v0@R0-.3]; near=lambda d: r[np.argmin(np.abs(np.linalg.norm(V[r]-v0,axis=1)-d)+np.abs(V[r,1]-y))]; i0,i1=near(6.5),near(14.); E_.append(V[i0]-(.4,0,.4)); T0.append(H[i0]+.5); T1.append(H[i1]+.5)      # frontmost point of the hair at this height
        z=((s0[:,1]-y)*(s1[:,1]-y)<0)&(s0[:,0]>30)&(s0[:,2]>10); z=s0[z]+(s1[z]-s0[z])*((y-s0[z,1])/(s1[z,1]-s0[z,1]))[:,None]; z=z[z[:,2]<v0[2]-3]; I_.append(z[np.argmax(z@rgt)]+(0.,0.,-6.))
    E_,I_=[np.column_stack([np.r_[z[0][j],np.convolve(np.array(z)[:,j],(.25,.5,.25),'valid'),z[-1][j]] for j in range(3)])*M for z in(E_,I_)]; Fw=Fw*M; G=np.stack([E_,I_]); T=grid(2,m); g=G.reshape(-1,3); T=T[:,::(1 if (np.cross(g[T[:,1]]-g[T[:,0]],g[T[:,2]]-g[T[:,0]])@Fw).sum()>0 else -1)]
    print('left: strip behind the edge of the hair from',E_[::4].round().tolist(),'to',I_[::4].round().tolist(),len(T),'triangles'); model.add('HairIn',G,T,np.concatenate([T0,T1]),6,np.tile(Fw,(2*m,1)))

def edge(model,reg,o):
    """the front edge of the hair at her left cheek: what stands out in steps in front of a calm line is cut off, thin pointed strands come out from under the hair and run along the line, like the lock on the other side.
    o: line=((height, mm to the right as seen from yaw), ...), yaw=, n=strands, roots=(from,to) height, long=(,) mm, wide=(,) mm, seed="""
    from polish import texels
    from strand import Source,TW,TH,PX,PY
    from skin import fblur
    A=model.atlas.pixels; rng=np.random.default_rng(o.get('seed',3)); yaw=np.radians(o.get('yaw',45.)); R0=np.array([np.cos(yaw),0,-np.sin(yaw)]); Ln=np.array(o['line'],float); Ln=Ln[np.argsort(Ln[:,0])]; ys=np.arange(Ln[0,0],Ln[-1,0],.5); us=soft(np.interp(ys,*Ln.T),25); line=lambda y: np.interp(y,ys,us); n=0; lo,hi=o.get('cut',(692.,824.))
    for name,q in model.parts:      # cut back to the line
        if name!='Hair': continue
        p=q['pos']*1000.; c=p[q['tris']].mean(1); k=(c[:,0]>34)&(c[:,2]>-5)&(c[:,1]>lo-5)&(c[:,1]<hi+5)
        for y,x,V in texels(q,k,p):
            u=V@R0; h=(u<line(V[:,1])-.2)&(u>line(V[:,1])-14)&(V[:,1]>lo)&(V[:,1]<hi)&(V[:,0]>34); A[y[h],x[h],3]=0; n+=int((h).sum())
    for w in o.get('wall',((776.,838.,1,12),(784.,852.,-1,13))): behind(model,*w)
    # the surface there, seen from half left
    y2=np.radians(o.get('from',45.)); R=np.array([np.cos(y2),0,-np.sin(y2)]); F=np.array([np.sin(y2),0,np.cos(y2)]); px=2; b=(-40.,620.,90.,860.); names={m for m,_ in model.parts}-{'Strands','Collar','Yoke','Body','Arms','Chest'}; C,Z,_,K=shot(model.parts,names,A,R,(0,1,0),b,px); hair=np.isin(K,[i for i,(m,_) in enumerate(model.parts) if m=='Hair']); ok=Z>-1e8; top=np.where(ok,Z,np.nan); fillv=np.where(ok,Z,0); w=fblur(ok.astype(np.float32),5.); S=fblur(fillv.astype(np.float32),5.)/np.maximum(w,.02); gy,gx=np.gradient(S,1/px)
    def off(u28,y):
        """from the line (seen from yaw) to the view from half left: the point of the surface with that u28 and height"""
        r=int(np.clip((b[3]-y)*px,0,Z.shape[0]-1)); cols=np.nonzero(ok[r])[0]; U=(cols+.5)/px+b[0]; P=R*U[:,None]+F*Z[r,cols][:,None]; return U[np.argmin(np.abs(P@R0-u28))]
    G=np.array([off(line(y),y) for y in ys]); G=soft(G,41); src=Source(reg,'front',rng,400,(300,1000)); keep=[i for i,l in enumerate(src.lines) if l[:,0].min()>o.get('picture',800)]; ny=(1316-1044)//PY; nx=(4070-2280)//PX; free=nx*ny-1; N=o.get('n',30); made=[]; mean=src.mean
    y0,y1=o.get('roots',(816.,728.)); order=np.linspace(0,1,N)
    for i in range(N):
        t=order[i]; ry=y0+(y1-y0)*t+rng.uniform(-3,3); long=rng.uniform(*o.get('long',(44.,72.)))*(1-.25*t); wide=rng.uniform(*o.get('wide',(1.4,2.9))); m=7; s=np.linspace(0,1,m); y=ry-long*s; e0,e1=rng.uniform(*o.get('behind',(4.5,10.)))+2.5*(1-smooth(ry,768.,785.)),rng.uniform(*o.get('ends',(1.,8.))); bend=rng.uniform(-1.8,1.8); g=np.interp(y,ys,G); u=g+e0*(1-s)**1.6+e1*s**1.3+bend*4*s*(1-s)
        k3=np.polyfit(s,u,3); u=np.polyval(k3,s); at=lambda I,uu,yy: read(I,(uu-b[0])*px-.5,(b[3]-yy)*px-.5); d=np.array([np.nanmax(top[max(int((b[3]-yy)*px)-2,0):int((b[3]-yy)*px)+3,max(int((uu-b[0])*px)-2,0):int((uu-b[0])*px)+3]) for uu,yy in zip(u,y)])
        for j in range(1,m): d[j]=max(d[j],d[j-1]-.30*long/(m-1))      # below the jaw they hang on instead of falling onto the neck
        fit=np.polyval(np.polyfit(s,d,3),s); fit+=np.maximum(d-fit,0).max()*np.minimum(1,s*3); lift=np.interp(s,(0,.16,.4,1),(-2.2,.3,.9,rng.uniform(.5,1.4)))+rng.uniform(0,.4)*s; P=R*u[:,None]+np.array([0,1.,0])*y[:,None]+F*(fit+lift)[:,None]
        T=unit(np.gradient(P,axis=0)); nx_,ny_=-at(gx,u,y),at(gy,u,y); nm=unit(R*np.clip(nx_,-1.2,1.2)[:,None]+np.array([0,1.,0])*np.clip(ny_,-.8,.8)[:,None]+F); U=unit(np.cross(T,nm)); U=U*np.sign(U@R+1e-9)[:,None]; tw=np.radians(rng.uniform(-22,22)); V=np.cross(U,T); X=(U*np.cos(tw)+V*np.sin(tw))*(np.interp(s,(0,.25,.6,1),(.25,.95,.75,.04))*wide/2)[:,None]
        # colour: a strand of the front picture, brought to the hair beside it
        c,a=int(np.clip((u[2]+2-b[0])*px,0,Z.shape[1]-1)),int(np.clip((b[3]-y[2])*px,0,Z.shape[0]-1)); box=(slice(max(a-24,0),a+24),slice(max(c-4,0),c+16)); loc=C[box][hair[box]].mean(0) if hair[box].sum()>20 else mean[keep].mean(0); want=(loc*.65+mean[keep].mean(0)*.35)*rng.uniform(*o.get('bright',(.65,1.4))); near=sorted(keep,key=lambda z: abs(mean[z].mean()-want.mean()))[:10]; tl=src.tile(int(rng.choice(near)),4.); tl=(tl*np.clip(want/np.maximum(tl.mean((0,1)),1),.6,1.6)*(1.08-.4*np.abs(np.linspace(-1,1,TH))**2.2)[:,None,None]*np.interp(np.linspace(0,1,TW),(0,.25,1),(.72,1,1.03))[None,:,None]).clip(0,255); q_=free-i; X0,Y0=2280+(q_%nx)*PX+3,1044+(q_//nx)*PY+2; E=np.pad(tl,((2,2),(3,3),(0,0)),mode='edge'); A[Y0-2:Y0+TH+2,X0-3:X0+TW+3,:3]=E.round().astype('uint8'); A[Y0-2:Y0+TH+2,X0-3:X0+TW+3,3]=255
        uv=np.stack([np.column_stack([X0+.5+s*(TW-1),0*s+Y0+z]) for z in(.5,TH-.5)]).reshape(-1,2); made.append((np.stack([P-X,P+X]),uv,np.concatenate([nm,nm]),grid(2,m)))
    tn=0
    for i in range(0,N,2):      # front front back back, see strand.py
        for d in(1,-1):
            for P,uv,nn,T in made[i:i+2]:
                a=np.cross(P[1,3]-P[0,3],P[0,4]-P[0,3])@F; T_=T[:,::(1 if (np.cross(P.reshape(-1,3)[T[0,1]]-P.reshape(-1,3)[T[0,0]],P.reshape(-1,3)[T[0,2]]-P.reshape(-1,3)[T[0,0]])@F)>0 else -1)*d]; model.add('Strands',P,T_,uv,6,nn); tn+=len(T)
    print('left edge:',n,'texels cut off,',N,'strands,',tn,'triangles')

def tuft(model,o):
    """what is left of the old flap in the hair at her left cheek (dark, painted across, with reddish ends): painted with the hair beside it, which runs the same way. The surface is smooth there, only the paint changes.
    o: yaw=, area=((mm to the right, height), ...) seen from there, by=(mm to the right, mm up) where the hair is taken from, light="""
    from polish import texels
    from skin import fblur
    from PIL import Image,ImageDraw
    A=model.atlas.pixels; a=np.radians(o.get('yaw',70.)); R=np.array([np.cos(a),0,-np.sin(a)]); F=np.array([np.sin(a),0,np.cos(a)]); px=8; b=(-40.,690.,40.,790.); names={m for m,_ in model.parts}-{'Strands','Collar','Yoke','Body','Arms','Chest'}
    C,Z,_,K=shot(model.parts,names,A,R,(0,1,0),b,px); P=Image.new('L',(Z.shape[1],Z.shape[0])); ImageDraw.Draw(P).polygon([((u-b[0])*px,(b[3]-y)*px) for u,y in o['area']],fill=255); W=fblur(np.asarray(P).astype(np.float32)/255,o.get('soft',1.)*px); q=next(q for m,q in model.parts if m=='Hair'); p=q['pos']*1000.; c=p[q['tris']].mean(1); us,ys=np.array(o['area']).T; du,dy=o.get('by',(19.,0.)); n=0
    k=(c@R>us.min()-6)&(c@R<us.max()+6)&(c[:,1]>ys.min()-6)&(c[:,1]<ys.max()+6)&(c[:,0]>20)
    for y,x,V in texels(q,k,p):
        X,Y=(V@R-b[0])*px-.5,(b[3]-V[:,1])*px-.5; h=(X>1)&(Y>1)&(X<Z.shape[1]-2)&(Y<Z.shape[0]-2); y,x,V,X,Y=y[h],x[h],V[h],X[h],Y[h]
        if not len(y): continue
        w=read(W,X,Y)*(np.abs(read(Z,X,Y)-V@F)<2.); h=w>.004; y,x,w,X,Y=y[h],x[h],w[h,None],X[h],Y[h]
        if len(y): A[y,x,:3]=(A[y,x,:3]*(1-w)+read(C,X+du*px,Y-dy*px)*o.get('light',.85)*w).round().clip(0,255).astype('uint8'); n+=len(y)
    print('left tuft:',n,'texels')

def zipline(model,o):
    """the painted zip of the chest broke off below the collar, skin and a rest of the jacket lay behind it: zip and leather run on along line=((x,y),...) mm from the front; at=y where the good part ends, wide=mm of leather"""
    from polish import texels
    A=model.atlas.pixels; px=8; b=(-95.,560.,95.,650.); C,_,_,K=shot(model.parts,('Yoke',),A,(1,0,0),(0,1,0),b,px); Pt=np.array(o['line'],float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Pt,axis=0),axis=1))]; u=np.arange(0,s[-1],.2); from surface import curve
    G=np.column_stack([np.interp(u,s,Pt[:,i]) for i in(0,1)]); G=np.column_stack([soft(G[:,i],15) for i in(0,1)]); T=unit(np.gradient(G,axis=0)); S=np.column_stack([-T[:,1],T[:,0]])*o.get('side',1); t0=u[np.argmin(np.abs(G[:,1]-o['at'])+1e3*(u<0))]; n=0; wide=o.get('wide',13.)
    for name,q in model.parts:
        if name!='Yoke': continue
        p=q['pos']*1000.; t=q['tris']; c=p[t].mean(1); lo,hi=G.min(0)-18,G.max(0)+18; k=(c[:,:2]>lo).all(1)&(c[:,:2]<hi).all(1)&(c[:,2]>-45)
        for y,x,V in texels(q,k,p):
            D=np.empty(len(V)); J=np.empty(len(V),int)
            for i in range(0,len(V),6000): e=np.linalg.norm(V[i:i+6000,None,:2]-G[None],axis=-1); J[i:i+6000]=e.argmin(1); D[i:i+6000]=e.min(1)
            sd=((V[:,:2]-G[J])*S[J]).sum(1); D=D*np.sign(sd); a=smooth(u[J],t0,t0+1.5); h=(a>0)&(D>-9)&(D<wide)&(np.abs(sd)>np.abs(D)*.6)&(J<len(G)-2)&(V[:,0]>-79.5)
            if not h.any(): continue
            y,x,V,D,J,a=y[h],x[h],V[h],D[h],J[h],a[h]; per=o.get('period',12.); back=(u[J]-t0)%(2*per); back=np.where(back>per,2*per-back,back); js=np.interp(t0-back,u,np.arange(len(u))).round().astype(int); w=G[js]+S[js]*D[:,None]; new=read(C,(w[:,0]-b[0])*px-.5,(b[3]-w[:,1])*px-.5)      # the good part, there and back again
            sk=np.array(o.get('skin',(190,134,104)),float)*(1-.16*np.exp(-(np.minimum(D+1.,0)/2.)**2))[:,None]; f=smooth(-D,.9,1.9)[:,None]; new=new*(1-f)+sk*f; old=A[y,x,:3].astype(float); bare=smooth(old[:,0],150,182)*(old[:,1]>old[:,0]*.5); a=(a*(1-smooth(D,wide-4,wide))*np.maximum(smooth(D,-3.2,-1.6),smooth(D,-9,-6)*(1-bare))*(1-smooth(-V[:,0],75,79.5)))[:,None]; A[y,x,:3]=(A[y,x,:3]*(1-a)+new*a).clip(0,255).round().astype('uint8'); n+=len(y)
    print('left zip:',n,'texels')

def neckline(model,o):
    """neck and chest are two surfaces that dip into each other: the line is jagged and their tones differ. Both get the tone of what one sees there (the detail stays), the paint of jacket and zip that lay on the skin inside
    the collar becomes skin, and the zip of the chest runs on in one line to the collar.  o: box of the skin (|x|, y, z), reach=mm on both sides of the line, sides=(-1,1)"""
    from polish import texels
    A=model.atlas.pixels; skin=('Neck','Yoke'); lum=np.array([.2126,.7152,.0722])
    for step in o.get('zip',()): zipline(model,step)
    # what one sees from the front and half from above, both sides
    S=[]; cams=((0,20),(28,20),(-28,20),(50,35),(-50,35)); hide=('Hair','HairIn','Strands','Portrait'); names={n for n,_ in model.parts}-set(hide)
    for yaw,pit in cams:
        a,b=np.radians(yaw),np.radians(pit); r=np.array([np.cos(a),0,-np.sin(a)]); f=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]); u=np.cross(f,r); c=np.array([0,610.,0]); bx=(c@r-100,c@u-70,c@r+100,c@u+70); C,Z,N,K=shot(model.parts,names,A,r,u,bx,2.); y,x=np.nonzero(np.isin(K,[i for i,(n,_) in enumerate(model.parts) if n in skin])); p=r*((x+.5)/2+bx[0])[:,None]+u*(bx[3]-(y+.5)/2)[:,None]+f*Z[y,x][:,None]; S.append(np.column_stack([p,C[y,x],K[y,x],N[y,x]]))
    S=np.concatenate(S); col=S[:,3:6]; good=(col[:,0]>95)&(col[:,0]>col[:,2]*1.25)&(np.abs(S[:,0])<92); S=S[good]
    which=np.array([model.parts[int(k)][0]=='Yoke' for k in S[:,6]]); P_=S[:,:3]; Cn=ras.lin(S[:,3:6]/255.)
    # the line where they cross: seen points with a point of the other surface close by
    from collections import defaultdict
    def near(Q,X,V,s,wt=None):
        """mean of V round the points Q (gauss, s mm) and the weight there; cells of s mm"""
        lo=np.minimum(Q.min(0),X.min(0))-3*s; n=np.ceil((np.maximum(Q.max(0),X.max(0))+3*s-lo)/s).astype(int)+1; ix=((X-lo)/s).astype(int); key=np.ravel_multi_index(ix.T,n); W=np.ones(len(X)) if wt is None else wt; B=np.column_stack([V,X])*W[:,None]; G=np.zeros((np.prod(n),B.shape[1])); Gw=np.zeros(np.prod(n)); np.add.at(G,key,B); np.add.at(Gw,key,W); iq=((Q-lo)/s).astype(int); num=np.zeros((len(Q),V.shape[1])); den=np.zeros(len(Q))
        for d in np.ndindex(5,5,5):
            k=np.ravel_multi_index((iq+np.array(d)-2).clip(0,n-1).T,n); w=Gw[k]; h=w>0; m=G[k[h]]/w[h,None]; e=np.exp(-((Q[h]-m[:,-3:])**2).sum(1)/(2*s*s))*w[h]; num[h]+=m[:,:-3]*e[:,None]; den[h]+=e
        return num/np.maximum(den,1e-9)[:,None],den
    _,dy=near(P_,P_[which],Cn[which],2.); _,dn=near(P_,P_[~which],Cn[~which],2.); line=P_[(dy>1.)&(dn>1.)]; print('left skin: line of the two surfaces',len(line),'points, x',np.round([line[:,0].min(),line[:,0].max()]),'y',np.round([line[:,1].min(),line[:,1].max()]))
    s=o.get('soft',7.); reach=o.get('reach',(5.,20.)); n=0; (y0,y1)=o.get('rows',(575.,628.))
    for name,q in model.parts:
        if name not in skin: continue
        p=q['pos']*1000.; t=q['tris']; c=p[t].mean(1); k=(np.abs(c[:,0])<84)&(c[:,1]>y0-8)&(c[:,1]<y1+8)&(c[:,2]>o.get('back',-45.)); mine=[]; own=[]
        for y,x,V in texels(q,k,p): mine.append((y,x)); own.append(V)
        y=np.concatenate([a for a,_ in mine]); x=np.concatenate([b for _,b in mine]); V=np.concatenate(own); c0=ras.LUT[A[y,x,:3]].astype(float); rgb=A[y,x,:3].astype(float); isskin=(rgb[:,0]>70)&(rgb[:,0]>rgb[:,2]*1.2)&(rgb[:,1]>rgb[:,0]*.5)&(rgb[:,2]>rgb[:,0]*.3); all_=np.maximum(isskin,(name=='Neck')*(1-smooth(V[:,1],630,636))*smooth(np.abs(V[:,0]),50,56)); pick=np.nonzero(isskin)[0][::7]
        L,w0=near(V,V[pick],c0[pick],s); T,w1=near(V,P_,Cn,s); _,wl=near(V,line,line,s) ; j=np.arange(0,len(line),max(1,len(line)//1500)); cell=np.round(V/2).astype(int); u_,inv=np.unique(cell,axis=0,return_inverse=True); inv=inv.ravel(); D=np.concatenate([np.sqrt(((u_[i:i+4000,None]*2.-line[None,j])**2).sum(-1)).min(1) for i in range(0,len(u_),4000)])[inv]
        w=(1-smooth(D,*reach))*smooth(V[:,1],y0-6,y0)*(1-smooth(V[:,1],y1,y1+6))*all_*(1-smooth(np.abs(V[:,0]),74,80))*(w0>.5)*(w1>.5); g=np.clip(T/np.maximum(L,1e-4),.55,1.8); d=c0/np.maximum(L,1e-4); d=1+(d-1)*(1-.0*w[:,None]); new=T*np.clip(d,.86,1.14); out=c0*(1-w[:,None])+new*w[:,None]; h=w>.004; A[y[h],x[h],:3]=(ras.srgb(out[h].clip(0,1))*255).round().astype('uint8'); n+=int((w>.5).sum()); print('left skin:',name,'tone changed on average by',np.round(((g[w>.5]-1)*100).mean(0),1),'%' ) if (w>.5).any() else None
        # one light on both sides of the line
        D=np.concatenate([np.sqrt(((p[i:i+4000,None]-line[None,j])**2).sum(-1)).min(1) for i in range(0,len(p),4000)]); m,dm=near(p,P_,S[:,7:10],4.); w=((1-smooth(D,2.,12.))*(dm>.3))[:,None]; m=unit(np.where(dm[:,None]>.3,m,q['normal'])); q['normal']=unit(q['normal']*(1-w)+m*w).astype(q['normal'].dtype)
    print('left skin:',n,'texels')

def run(model,reg,o):
    if 'crown' in o: crown(model,o['crown'])
    if 'edge' in o: edge(model,reg,o['edge'])
    for w in o.get('tuft',()): tuft(model,w)      # after the strands, so that they keep their colours
    if 'skin' in o: neckline(model,o['skin'])
