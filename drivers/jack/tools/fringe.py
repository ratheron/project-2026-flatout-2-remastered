"""The edge of short, spiky hair: the head grows out to the solid outlines of the pictures (fit), and the ragged fringe of the same pictures
stands on it in a few narrow strips that follow the outline (strips): from the side one sees the ones along the head, from the front and
from behind the ones across it, always with the picture's own hair. Inside of the outline nothing covers the painted hair.

driver.py: shell['grown']=dict(...,fit=dict(size=, back=, forward=),fringe=dict(along=(x in mm,...),across=(z in mm,...)))"""
from surface import *
from PIL import Image,ImageFilter
from skin import matte,classes,read,fblur

def place(reg,v,u,y):
    """portrait coordinate beside (x or z) and row -> pixel of a picture"""
    c=reg.c
    return {'front':lambda:(u+c.skull_axis,y),'back':lambda:(c.back_axis-u,curve(y,c.rear_y)),'left':lambda:(u,curve(y,c.side_y))}[v]()

def opened(m,k): i=Image.fromarray(m.astype('uint8')*255); return np.asarray(i.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k)))>0

def outline(reg,v,A,size=9):
    """radius of the solid outline in a picture around the middle of the skull, by angle in degrees (0 = up, positive = front or right)"""
    c=reg.c; y0,z0=c.shell['centre']; cl=classes(c.name,v); m=opened((matte(c.name,v)>.5)|(((cl==2)|(cl==3)) if v=='left' else False),size); r=np.arange(150.,640.); a=np.radians(np.asarray(A,float))[:,None]; X,Y=place(reg,v,(z0 if v=='left' else 0)+r*np.sin(a),y0-r*np.cos(a)); i,j=np.rint(Y).astype(int),np.rint(X).astype(int); ok=(i>=0)&(i<1254)&(j>=0)&(j<1254); h=np.zeros(X.shape,bool); h[ok]=m[i[ok],j[ok]]
    return np.where(h.any(1),(h*r).max(1),np.nan)

def even_(a,k):
    ker=np.ones(k)/k; return np.convolve(np.pad(a,k//2,mode='edge'),ker,'valid')

def fit(reg,d,t,w,g):
    """moves the grown hair so that its outlines from the side and from front and back are the ones of the pictures (the sections of the shell round off the crown)"""
    y0,z0=reg.c.shell['centre']; A=np.arange(-112.,113.,1.5); size=g.get('size',9); T={}
    L=outline(reg,'left',A,size); T['side']=(L,*g.get('side',(-58.,50.))); F,B=outline(reg,'front',A,size),outline(reg,'back',A,size); T['front']=(np.nanmean([F,B],0),-68.,68.); use=np.zeros(len(d),bool); use[np.unique(t)]=True; use&=w>.02; d=d.copy(); first={}
    for it in range(g.get('rounds',3)):
        for v,(R,lo,hi) in T.items():
            u=(d[:,2]-z0) if v=='side' else d[:,0]; h=y0-d[:,1]; a=np.degrees(np.arctan2(u,h)); r=np.hypot(u,h); b=np.rint((a+112)/1.5).astype(int); ok=use&(b>=0)&(b<len(A)); M=np.zeros(len(A)); np.maximum.at(M,b[ok],r[ok]); q=M>100; M=np.interp(A,A[q],M[q]); M=even_(np.max([np.roll(M,j) for j in range(-1,2)],0),9); on=smooth(A,lo-10,lo)*(1-smooth(A,hi-4,hi+12)); R_=np.where(np.isfinite(R)&(on>.02),R,M)-g.get('below',2.)*on; R_=even_(R_,g.get('soft',9)); k=1+even_((np.clip(R_/M,.85,1.2)-1)*on,9)
            if v not in first: first[v]=np.abs((R_-M)*on); print('  ',v,'angle: picture/model',*(f'{int(a_)}:{r_:.0f}/{m_:.0f}' for a_,r_,m_ in zip(A[::6],R_[::6],M[::6]) if lo-9<a_<hi+14))
            s=1+(np.interp(a,A,k)-1)*smooth(r/np.interp(a,A,M),*g.get('near',(.7,.97)))*w*use
            if v=='side': d[:,2]=z0+u*s
            else: d[:,0]=u*s
            d[:,1]=y0-h*s
    for v,(R,lo,hi) in T.items(): print(f'outline from {v}: was off by up to {first[v].max():.0f} px, {np.median(first[v]):.0f} in the middle')
    return d

def strips(model,reg,p,t,n,w,g):
    """p, n = the finished head (mm), w = how much it is hair"""
    from project import inpaint
    c=reg.c; y0,z0=c.shell['centre']; d=reg.portrait(p); A_=model.atlas; l,t0=g.get('at',(2280,30)); W,H=g.get('size',(1100,64)); low=g.get('low',14.); lo,hi=-84.,g.get('to',64.); box={}
    for i,v in enumerate(('left','front','back')):
        a=np.linspace(lo,hi if v=='left' else -lo,W); R=outline(reg,v,a,g.get('solid',9)); R=np.interp(a,a[np.isfinite(R)],R[np.isfinite(R)]); R=even_(np.minimum(R,even_(R,61)+g.get('peak',14.)),41); r=R[None]+(H-1-np.arange(H))[:,None]-low; s=np.radians(a)[None]; X,Y=place(reg,v,(z0 if v=='left' else 0)+r*np.sin(s),y0-r*np.cos(s)); m=matte(c.name,v); P=np.asarray(reg.head[v].data).astype(np.float32); col=read(inpaint(P,(m>g.get('pure',.7)).astype(np.float32)),X,Y); al=read(m,X,Y)>g.get('cut',.42); al[:2]=False
        con=al.copy(); con[:-5]=False      # nothing that floats free
        for _ in range(260): con=al&(np.asarray(Image.fromarray(con.astype('uint8')*255).filter(ImageFilter.MaxFilter(3)))>0)
        y_=t0+i*(H+2); A_.pixels[y_:y_+H,l:l+W,:3]=(col*g.get('light',.9)).clip(0,255).astype('uint8'); A_.pixels[y_:y_+H,l:l+W,3]=np.where(con,255,0); A_.mask[y_:y_+H,l:l+W]=True; box[v]=(y_,a,R); high=np.array([np.nonzero(con[:,j])[0].min() if con[:,j].any() else H for j in range(W)]); print(f'fringe {v}: stands {np.percentile(H-high-low,[50,90,99]).round()} px above the solid outline')
    r_=np.random.default_rng(g.get('seed',3)); mm=1/abs(c.scale[2]); tot=0; hair=w>.35; D,N,T,U=[],[],[],[]
    top_=(c.origin[1]-g.get('top',743.8))/abs(c.scale[1])      # row above which nothing may stand
    def one(v,off,shift,lean,from_,to_,exact):
        """one strip along the crest (the line where the outline is seen from this side): v = picture, off = px beside the crest"""
        nonlocal tot
        side=v=='left'; u=d[:,2]-z0 if side else d[:,0]; e=d[:,0] if side else d[:,2]; a=np.degrees(np.arctan2(u,y0-d[:,1])); r=np.hypot(u,y0-d[:,1]); y_,at,Rp=box[v]; q=np.arange(max(lo,lo-shift,from_)+1,min(at[-1],at[-1]-shift,to_)-1,g.get('step',6.)); E=[]
        for b in q: k=hair&(np.abs(a-b)<3.5); j=np.argsort(-r[k])[:14]; E.append(np.median(e[k][j]))
        E=even_(np.array(E),5)*(.6 if side else 1.)+off; R=[];Nq=[]
        for b,o in zip(q,E): k=hair&(np.abs(e-o)<30)&(np.abs(a-b)<5.); W_=np.exp(-((e[k]-o)/12)**2-((a[k]-b)/2.2)**2)+1e-9; R.append((r[k]*W_).sum()/W_.sum()); Nq.append((n[k]*W_[:,None]).sum(0)/W_.sum())
        R=np.array(R); Nq=unit(np.array(Nq)); s=np.radians(q); diff=np.interp(q,at,Rp)-R; R=R+(np.clip(diff,-4,g.get('over',4.)) if exact else -2.)-3*smooth(np.abs(q),40,60); print(f'  strip {v} {off:+.0f}: crest at {E.min():.0f}..{E.max():.0f}, outline of the picture minus surface',np.round(np.percentile(diff,[5,50,95])))
        hm=np.minimum(H-low-1,(y0-top_)/np.cos(s)-R); end=np.where((np.arange(len(q))==0)|(np.arange(len(q))==len(q)-1),.4,1.); rows=[]; V_=[]
        for h_,z in((np.full(len(q),-low),0),(hm*end,1)):
            rr=R+h_; o=E+lean*z; rows.append(np.column_stack([o,y0-rr*np.cos(s),z0+rr*np.sin(s)]) if side else np.column_stack([rr*np.sin(s),y0-rr*np.cos(s),o])); V_.append(y_+H-1.-(h_+low))
        P_=reg.world(np.concatenate(rows)); m_=len(q); i=np.arange(m_-1); f=np.r_[stack(i,i+1,i+m_),stack(i+1,i+m_+1,i+m_)]; f=np.r_[f,f[:,::-1]]; x_=l+np.interp(q+shift,at,np.arange(W)); uv=np.r_[np.column_stack([x_,V_[0]]),np.column_stack([x_,V_[1]])]; k=sum(len(z) for z in D); D.append(P_); N.append(np.r_[Nq,Nq]); T.append(f+k); U.append(uv); tot+=len(f)
    # rows: (picture, mm beside the crest, shift along it in degrees, lean in px, from, to)
    for v,o,sh,le,f0,f1 in g.get('rows',(('left',0,0,-7,-58,56),('front',2,0,8,-62,62),('back',-3,0,-10,-62,62))): one(v,o*mm,float(sh),float(le),float(f0),float(f1),sh==0)
    model.add('Ear',np.concatenate(D),np.concatenate(T),np.concatenate(U),6,n=np.concatenate(N)); model.tufts_=model.parts[-1]; print(f'fringe: {len(D)} strips, {tot} triangles')      # named like the ears because the shared model leaves those as they are

def waves(reg,q,t,w,k):
    """the ups and downs of the outline in the front, back and side picture (between 1.5 and 17 degrees wide), taken over by the crown along its own direction in every picture; k = share of them (male player)"""
    from skin import matte,read
    c=reg.c; cy,cz=c.shell['centre']; dev={}; n_=normals(q,t)*1.; n_*=np.sign((n_*(q-[0,cy,cz])).sum(1).mean()); ha=lambda v,m: np.convolve(np.pad(v,m,mode='edge'),np.hanning(2*m+3)[1:-1]/np.hanning(2*m+3).sum(),'valid')
    for v,cx in(('front',c.skull_axis),('back',c.back_axis),('left',cz)):
        mt=matte(c.name,v); a=np.radians(np.arange(-110,110.1,.5)); r=np.arange(150.,640.); e=read((mt>.45).astype(np.float32),cx+np.sin(a)[:,None]*r,cy-np.cos(a)[:,None]*r)>.5; R=np.where(e.any(1),r[len(r)-1-e[:,::-1].argmax(1)],np.nan); R=np.interp(a,a[np.isfinite(R)],R[np.isfinite(R)]); dev[v]=(a,(ha(R,3)-ha(R,34)).clip(-14,26))
    up_=cy-q[:,1]; af=np.arctan2(q[:,0],up_); al_=np.arctan2(q[:,2]-cz,up_); f_=smooth(q[:,2]-cz,-60,60); D_=(np.interp(af,*dev['front'])*f_+np.interp(-af,*dev['back'])*(1-f_))*(1-n_[:,2]**2)**2+c.shell['grown'].get('waves_side',1.)*np.interp(al_,*dev['left'])*(1-n_[:,0]**2)**2*(1-smooth(np.abs(q[:,0]),150,260)); env=smooth(w,.45,.98)*(1-smooth(q[:,1],330,450)); q=q+n_*(D_*env*k)[:,None]; r0=(743.-c.origin[1])/c.scale[1]; y=q[:,1]; q[:,1]=np.where((y<r0+12)&(w>.45),r0+12*np.exp(np.minimum((y-r0-12)/12,0)),y); print(f'waves on the crown {np.percentile((D_*env*k)[env>.5],[2,98]).round()} px'); return q

def cameras(reg):
    """picture -> (direction to the right in it as (x, z), points (x, y, z) -> pixels); the oblique ones see the half x < 0"""
    from portrait import front_x
    import depth,rear
    c=reg.c; z0=c.shell['centre'][1]; V={'left':((0.,1.),lambda D:(D[:,2],curve(D[:,1],c.side_y))),'front':((1.,0.),lambda D:(front_x(c,D[:,0],D[:,1],D[:,2]),D[:,1])),'back':((-1.,0.),lambda D:(c.back_axis-D[:,0],curve(D[:,1],c.rear_y)))}
    if hasattr(reg,'cam34'): M=depth.affine(reg); V['34']=(tuple(unit(np.array([[M[0,0],M[2,0]]]))[0]),lambda D: tuple((np.column_stack([D,np.ones(len(D))])@M).T))
    rv=rear.get(reg)
    if rv: V['rear']=(tuple(unit(np.array([[rv.M[0,0],rv.M[0,2]]]))[0]),lambda D: tuple((np.column_stack([D,np.ones(len(D))])@rv.M.T).T))
    return V

def strands(col,stand,cs,low,high,g,seed):
    """hair tips drawn as strands: every tuft of the outline in the picture (stand = how far it stands off, per column) becomes a few curved, tapering strands in the direction the hair has there in the picture.
    col = colours of the picture there (only solid hair, the rest filled in), cs = px of the picture per column. Returns colours and mask; under the empty places there is hair colour, so smaller copies of the texture do not turn grey"""
    H,W=col.shape[:2]; rng=np.random.default_rng(seed); base=fblur(col,4.); fine=col-base; lift=high-.5-np.arange(H); L_=base.mean(-1)
    # direction of the hair (px sideways per px up), from the strands in the picture, evened along the outline
    q=fblur(col,1.).mean(-1); gy,gx=np.gradient(q); gx=gx/cs; J=[fblur(a.astype(np.float32),5.) for a in(gx*gx,gy*gy,gx*gy)]; th=.5*np.arctan2(2*J[2],J[0]-J[1])+np.pi/2; co=np.sqrt((J[0]-J[1])**2+4*J[2]**2); up=np.where(np.sin(th)<0,-1,1); dx,dy=np.cos(th)*up,np.abs(np.sin(th)); lean=np.where(dy>.25,-dx/np.maximum(dy,.25),0.); w=co*(dy>.25)*np.exp(-((lift-6)/10.)**2)[:,None]; num=(lean*w).sum(0); den=w.sum(0); k=np.exp(-(np.arange(-90,91)/(40./cs/1.6))**2); lean=np.convolve(num,k,'same')/np.maximum(np.convolve(den,k,'same'),1e-6); lean=.75*np.tanh(lean/.75)
    gap=g.get('gap',9.)/cs; tips=[]; order=np.argsort(-stand); used=np.zeros(W,bool)
    for j in order:
        if stand[j]<g.get('small',4) : break
        if used[j]: continue
        tips.append((j,float(stand[j])*rng.uniform(.8,1.12),1.)); e_=gap*rng.uniform(.55,1.7,2); used[max(int(j-e_[0]),0):int(j+e_[1])+1]=True
    more=[]
    for j,L,_ in tips:      # a tuft: one long strand and one to three shorter ones beside it, all pointing to its tip
        for sg in rng.permutation([-1,1,-1.7,1.7])[:rng.integers(1,4)]:
            f=rng.uniform(.45,.92); more.append((j+sg*rng.uniform(.3,.6)*gap,L*f,.75))
    A=np.zeros((H,W),bool); out=base.copy(); X=np.arange(W)
    for j,L,thin in sorted(tips+more,key=lambda v:v[1]):
        L=max(L,3.); L=L if L<30 else 30+(L-30)*g.get('long',.45); jj=int(np.clip(j,0,W-1)); a=float(lean[jj])+rng.normal(0,.08); n=L+low; r=np.nonzero((lift<L)&(lift>-low))[0]; l=lift[r]; s_=(l+low)/n; x=j-(a*(L-l)*(1-.35*(L-l)/n))/cs; wide=np.clip(.12*n+1.8,*g.get('half',(2.6,4.6)))*thin/cs; hw=wide*np.clip(1-s_,0,1)**.8*(.65+.35*smooth(l,-low,-2.)); st=rng.normal(0,.10,9); tone=1+rng.normal(0,.06)
        top_=base[max(int(high-.5-min(L*.5,high-2)),0),jj]
        for ri,xi,hi,sv in zip(r,x,hw,s_):
            c0,c1=int(np.ceil(xi-hi)),int(np.floor(xi+hi)); c0,c1=max(c0,0),min(c1,W-1)
            if c1<c0:
                c0=c1=int(np.clip(round(xi),0,W-1))
                if sv>.97: continue
            c=np.arange(c0,c1+1); v=((c-xi)/max(hi,.6)).clip(-1,1); sh=(1.06-.24*v*v)*(1+np.interp(v,np.linspace(-1,1,9),st))*tone*(.88+.24*sv)*g.get('light',1.08); src=.5*base[ri,c]+.5*top_; out[ri,c]=src*sh[:,None]+.5*fine[ri,c]*(sv<.6); A[ri,c]=True
    edge=np.zeros((H,W),bool); edge[:,:2]=edge[:,-2:]=True; edge[:2]=True; lu=out.mean(-1); out=out*np.minimum(1,(lu.clip(None,150)+.45*(lu-150).clip(0,60))/np.maximum(lu,1))[...,None]; return out,A&~edge      # no tip lighter than the light strands of the pictures

def spikes(model,reg,p,t,n,w,g):
    """the ragged edge of the hair as every picture shows it: one narrow strip along the outline of the head as seen by that camera, the oblique ones mirrored for the other side. A strip carries exactly the piece of the
    picture that lies there, so it cannot be told from the painted hair behind it; only the points above the head show. After strips(), but every picture at its own angle and the head measured instead of the picture"""
    from project import inpaint
    c=reg.c; y0,z0=c.shell['centre']; d=reg.portrait(p); A_=model.atlas; l,t0=g.get('at',(2280,30)); W=g.get('wide',1100); low,high=g.get('low',9),g.get('high',46); H=low+high; hair=np.zeros(len(d),bool); hair[np.unique(t)]=True; hair&=w>.4; Q,Nq=d[hair],n[hair]; top_=(c.origin[1]-g.get('top',744.2))/abs(c.scale[1]); D_,N_,T_,U_=[],[],[],[]; i_=0
    for v,(eh,cam) in cameras(reg).items():
        a0,a1=g.get('range',{}).get(v,dict(left=(-64,56),front=(-54,54),back=(-56,56)).get(v,(-60,60))); eh=np.array(eh); ed=np.array([-eh[1],eh[0]]); u=Q[:,0]*eh[0]+(Q[:,2]-z0)*eh[1]; e=Q[:,0]*ed[0]+(Q[:,2]-z0)*ed[1]; h=y0-Q[:,1]; a=np.degrees(np.arctan2(u,h)); r=np.hypot(u,h); q=np.arange(a0,a1+.1,g.get('step',4.)); E=[];S=[];G=[]
        for b in q: k=np.nonzero(np.abs(a-b)<3.)[0]; k=k[np.argsort(-r[k])[:10]]; E.append(np.median(e[k])); S.append(np.mean(r[k][:4])); G.append(Nq[k].mean(0))
        E,S=even_(np.array(E),5),even_(np.array(S),3); G=unit(np.array(G)); a_=np.linspace(a0,a1,W); f=np.radians(a_); rr=np.interp(a_,q,S)[None]+(high-.5-np.arange(H))[:,None]; o=np.interp(a_,q,E)[None]; U=rr*np.sin(f); X=np.stack([U*eh[0]+o*ed[0],y0-rr*np.cos(f),z0+U*eh[1]+o*ed[1]],-1); X=X.reshape(-1,3); px,py=cam(X); px,py=px.reshape(H,W),py.reshape(H,W); m=matte(c.name,v); P=np.asarray(reg.head[v].data).astype(np.float32); own=np.clip((P-(1-m[...,None])*np.asarray(reg.head[v].original,np.float32)[4,4])/np.maximum(m,.3)[...,None],0,255); col=read(inpaint(P,(m>g.get('pure',.9)).astype(np.float32)),px,py); al=read(fblur(m,g.get('soft',1.)),px,py)*((X[:,1].reshape(H,W)>c.side_y[0][0]+1)&(py>0))      # own = colour of the strands without the grey that shines through
        # tone of the hair just below the edge, and towards its foot the strip ends in single strands: seen from another side it is no light ribbon then
        ins=np.clip(np.arange(H)+g.get('inside',22),0,None); ux=(S.mean()+high-.5-ins)[:,None]*0+(np.interp(a_,q,S)[None]+(high-.5-ins)[:,None]); Ui=ux*np.sin(f); Xi=np.stack([Ui*eh[0]+o*ed[0],y0-ux*np.cos(f),z0+Ui*eh[1]+o*ed[1]],-1).reshape(-1,3); pi,qi=cam(Xi); low_=fblur(read(inpaint(own,(m>.8).astype(np.float32)),pi.reshape(H,W),qi.reshape(H,W)),25); gain=(low_+4)/(fblur(col,25)+4); gain=np.clip(gain,.5,1.25)
        if v in('34','rear'):      # these strips are seen from the front (or the back) as well: not lighter than the hair which that picture shows there
            v2='front' if v=='34' else 'back'; m2=matte(c.name,v2); Xn=(X*[1,1,1]).copy(); p2,q2=cameras(reg)[v2][1](Xn); q2=q2+g.get('inside',22); P2=inpaint(np.asarray(reg.head[v2].data).astype(np.float32),(m2>.8).astype(np.float32)); l2=fblur(read(P2,p2.reshape(H,W),q2.reshape(H,W)),18).mean(-1); l1=fblur(low_,18).mean(-1); face=np.interp(a_,q,G[:,2]*(1 if v=='34' else -1))[None]; dim=(1+(np.clip(l2/(l1+1e-3),.62,1.)-1)*smooth(face,.1,.5))[...,None]
        col=col*(1+(gain-1)*g.get('tone',.5))*(dim if v in('34','rear') else 1.)
        lu=col.mean(-1); hp=fblur(lu,.7)-fblur(lu,4.); hp=.5+.5*np.tanh(1.2*hp/(hp.std()+1e-6)); down=(-(high-.5-np.arange(H))/g.get('foot',4.)).clip(0,1)[:,None]; al=al*(hp>down*g.get('ragged',.95)-.05)
        fade=smooth(np.abs(a_-(a0+a1)/2),(a1-a0)/2,(a1-a0)/2-(g.get('ends',10.) if v not in('34','rear') else 24.)); ahead=a_*np.sign(eh[1]); fade=fade*smooth(-ahead,-g.get('ahead',42.),-g.get('ahead',42.)+22) if v in('34','rear') else fade; fade=fade*smooth(-np.interp(a_,q,G[:,2]),-.45,-.15) if v=='rear' else fade; lift=(high-.5-np.arange(H))[:,None]; al=(al>g.get('cut',.45))&(lift<high*np.maximum(fade,.02)[None]+1); al[:2]=False; al[:,:2]=al[:,-2:]=False; con=al.copy(); con[:high-1]=False
        for _ in range(200): con=al&(np.asarray(Image.fromarray(con.astype('uint8')*255).filter(ImageFilter.MaxFilter(3)))>0)
        st_=np.where(con.any(0),high-con.argmax(0),0.); tall=st_.copy()      # only real tufts: where nothing stands off, single light strands would lie on the hair
        for _ in range(int(g.get('tuft',14))): tall=np.maximum(tall,np.maximum(np.roll(tall,1),np.roll(tall,-1)))
        con&=(tall>=(g.get('least',{}).get(v,8 if v in('34','rear') else 5)))[None]
        st_=np.where(con.any(0),high-con.argmax(0),0.)*1.; col,con=strands(col,st_,float(S.mean())*np.radians(a1-a0)/W,low,high,g,len(v)*7+i_)
        y_=t0+i_*(H+2); i_+=1; A_.pixels[y_:y_+H,l:l+W,:3]=col.clip(0,255).astype('uint8'); A_.pixels[y_:y_+H,l:l+W,3]=np.where(con,255,0); A_.pixels[y_+H:y_+H+2,l:l+W,:3]=A_.pixels[y_+H-1,l:l+W,:3]; A_.pixels[y_+H:y_+H+2,l:l+W,3]=0; A_.mask[y_:y_+H+2,l:l+W]=True; hi=np.array([np.nonzero(con[:,j])[0].min() if con[:,j].any() else H for j in range(W)]); print(f'spikes {v}: stand {(high-np.percentile(hi,[75,50,25,3])).round()} px above the head, crest at {E.min():.0f}..{E.max():.0f}')
        fq=np.radians(q); hm=np.minimum(high-1.,(y0-top_)/np.cos(fq).clip(.05)-S); rows=[]; Vv=[]
        for k_ in(np.full(len(q),1.-low),hm): r_=S+k_; U=r_*np.sin(fq); rows.append(np.column_stack([U*eh[0]+E*ed[0],y0-r_*np.cos(fq),z0+U*eh[1]+E*ed[1]])); Vv.append(y_+high-(k_ if k_ is not hm else np.full(len(q),high-1.)))      # under the limit the whole tuft is pressed together, not cut off
        m_=len(q); i=np.arange(m_-1); F=np.r_[stack(i,i+1,i+m_),stack(i+1,i+m_+1,i+m_)]; F=np.r_[F,F[:,::-1]]; x_=l+(q-a0)/(a1-a0)*(W-1); uv=np.r_[np.column_stack([x_,Vv[0]]),np.column_stack([x_,Vv[1]])]; pts=np.concatenate(rows)
        for sg in((1,-1) if v in('34','rear') else (1,)): D_.append(reg.world(pts*[sg,1,1])); N_.append(np.r_[G,G]*[sg,1,1]); T_.append(F+sum(len(z) for z in D_[:-1])); U_.append(uv)
    model.add('Ear',np.concatenate(D_),np.concatenate(T_),np.concatenate(U_),6,n=np.concatenate(N_)); model.tufts_=model.parts[-1]; print(f'spikes: {len(D_)} strips, {sum(len(z) for z in T_)} triangles')
