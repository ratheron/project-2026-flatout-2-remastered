"""Where a bare neck runs into chest and shoulders: the last rows of the neck curve into the surface of the shoulders instead of cutting through it,
and the colour goes over into the one of the body pictures on the way. driver.py: bare=dict(turn=(48,72) degrees from the front up to where it does so, size=(up, out) in mm)"""
from surface import *

def top(b,nz):
    """height, normal and weights of the shoulder piece at (angle, distance from the axis)"""
    P,_,W=b['yoke']; h,m,_=P.shape; r=np.hypot(P[...,0],P[...,2]-nz)[:,1:]; H=P[:,1:,1]; W=W[:,1:]; T=grid(h,m-1); n=normals(P[:,1:].reshape(-1,3),T).reshape(h,m-1,3); n=n*np.sign(n[...,1].mean()); n[0]=n[-1]=unit(n[0]+n[-1])
    def at(a,R):
        i=(np.mod(a+np.pi,2*np.pi)/(2*np.pi)*(h-1)).clip(0,h-1-1e-6); k=i.astype(int); g=(i-k)[...,None]; r0=r[k,0]*(1-g[...,0])+r[k+1,0]*g[...,0]; r1=r[k,-1]*(1-g[...,0])+r[k+1,-1]*g[...,0]; j=((R-r0)/(r1-r0)*(m-2)).clip(0,m-2-1e-6); l=j.astype(int); q=(j-l)[...,None]
        f=lambda V: (V[k,l]*(1-g)+V[k+1,l]*g)*(1-q)+(V[k,l+1]*(1-g)+V[k+1,l+1]*g)*q
        return f(H[...,None])[...,0],unit(f(n)),f(W),r0,r1
    return at

def flare(reg,p,f,rows=11):
    """p (rows, columns, 3) in mm, f the rows' place 0 jaw .. 1 collar -> points, places, how far into the shoulders (0..1), end normals, end weights"""
    import costume
    c=reg.c; o,b=costume.fitted(c,reg)
    if 'yoke' not in b: return None
    nz=c.world.get('neckz',0.); at=top(b,nz); t0,t1=c.bare.get('turn',(48,72)); up,out=c.bare.get('size',(24.,26.)); h,m,_=p.shape; fine=np.linspace(0,h-1,400); k=np.minimum(fine.astype(int),h-2); g=(fine-k)[:,None,None]; Q=p[k]*(1-g)+p[k+1]*g; F=np.interp(fine,np.arange(h),f.ravel()); a=np.arctan2(Q[...,0],Q[...,2]-nz); R=np.hypot(Q[...,0],Q[...,2]-nz); H,_,_,_,_=at(a,R); under=(Q[...,1]<H)&(F[:,None]>.3); cut=np.where(under.any(0),under.argmax(0),len(F)-40)
    s=1-smooth(np.degrees(np.abs(a[cut,np.arange(m)])),t0,t1) if t1<180 else np.ones(m); L=np.concatenate([np.zeros((1,m)),np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=-1),0)]); P=np.zeros((h+rows-4,m,3)); FF=np.zeros((h+rows-4,m)); G=np.zeros_like(FF); n1=np.zeros((m,3)); w1=np.zeros((m,11)); up_=h-4
    for j in range(m):
        x=Q[cut[j],j]; aj=a[cut[j],j]; rj=R[cut[j],j]; u,v=up*s[j]+1.,out*s[j]+1.; la=max(L[cut[j],j]-u,L[cut[j],j]*.45); A=np.array([np.interp(la,L[:,j],Q[:,j,i]) for i in range(3)]); fa=np.interp(la,L[:,j],F); hB,nB,wB,_,r1=at(np.array(aj),np.array(min(rj+v,rj+60))); d=np.array([np.sin(aj),0,np.cos(aj)]); B=np.array([0,0,nz])+d*(rj+v); B[1]=hB-.5
        # upper rows: the old neck down to A
        old=np.interp(np.linspace(0,1,up_)**1.0,np.linspace(0,1,up_),np.minimum(f.ravel()[:up_]/max(f.ravel()[up_-1],1e-6),1))*la; P[:up_,j]=np.stack([np.interp(old,L[:,j],Q[:,j,i]) for i in range(3)],1); FF[:up_,j]=np.interp(old,L[:,j],F)
        # curve: leaves A in the direction of the neck, meets B in the direction of the shoulders
        dn=unit(np.array([np.interp(la+3,L[:,j],Q[:,j,i])-np.interp(la-3,L[:,j],Q[:,j,i]) for i in range(3)])); hB2=at(np.array(aj),np.array(rj+v-4))[0]; ds=unit(np.array([d[0]*4,hB-hB2,d[2]*4])); e=np.linalg.norm(B-A)*.42; t=np.linspace(0,1,rows+1)[1:,None]; C=A*(1-t)**3+3*(A+dn*e)*t*(1-t)**2+3*(B-ds*e)*t*t*(1-t)+B*t**3
        P[up_:,j]=C[:len(P)-up_]; FF[up_:,j]=fa+t[:len(P)-up_,0]*.35; G[up_:,j]=t[:len(P)-up_,0]*s[j]; n1[j]=nB; w1[j]=wB
        # where it does not flare (under the collar) it goes on down as before
        if s[j]<.999:
            low=np.interp(np.linspace(la,min(L[cut[j],j]+28,L[-1,j]),rows+1)[1:],L[:,j],np.arange(400)); D=np.stack([np.interp(low,np.arange(400),Q[:,j,i]) for i in range(3)],1); P[up_:,j]=P[up_:,j]*s[j]+D*(1-s[j])
    # on the way it never dips under the shoulders
    q=P[up_:-1]; ah=np.arctan2(q[...,0],q[...,2]-nz); rh=np.hypot(q[...,0],q[...,2]-nz); hh=at(ah,rh)[0]; q[...,1]=np.where(s[None]>.6,np.maximum(q[...,1],hh+.6*(1-G[up_:-1]**3)-.3),q[...,1]); P[up_:-1]=q
    print('neck flares into the shoulders: starts',np.round(P[up_-1,:,1].min()),'..',np.round(P[up_-1,:,1].max()),'mm high, ends',np.round(P[-1,m//2]),'columns flared',int((s>.5).sum()),'of',m); return P,FF,G,n1,w1,s

def join(model,reg,shade):
    """paint: the end of the neck takes the colour of the body pictures"""
    if not hasattr(model,'flare_'): return
    p,n,uv,t,g=model.flare_; A=model.atlas; px=A.pixels
    def sh(q,m,a):
        w=smooth(a[:,0],*getattr(reg,'c',reg).bare.get('join',(.12,.92))); u,v=a[:,1],a[:,2]; i,j=np.rint(u).astype(int).clip(0,4095),np.rint(v).astype(int).clip(0,4095); old=px[j,i,:3].astype(np.float32); new=shade(q,m,np.column_stack([0*w,0*w,np.abs(m[:,0])])); return mix(old,new,w)
    k=(g[t]>0).any((1,2)); A.paint(uv,t[k],np.column_stack([p,n,g,uv]),sh)

def shoulders(cfg,reg,o):
    """bare shoulders: in the front picture hair lies over them; under the hair of the model there has to be skin. Hair further down on the chest stays"""
    from project import inpaint; from skin import soft,fblur
    if 'skin' in cfg.bare: return skins(cfg,reg,o)
    if 'shoulders' not in cfg.bare: return None
    out=dict(reg.body)
    for v in('front','back'): out[v]=under(cfg,reg,o,v)
    if cfg.bare['shoulders'].get('look'): from PIL import Image; [Image.fromarray(out[v].data[250:700,300:1236].clip(0,255).astype('uint8')).save(cfg.root/f'work/under_{v}.png') for v in('front','back')]
    return out

def under(cfg,reg,o,v):
    from project import inpaint; from skin import soft,fblur
    P=reg.body[v]; D=P.data; k=P.w/1254; x0=o.x0[v]; y0,y1=(q_*k for q_ in cfg.bare['shoulders'].get('rows',(238,262))); a,b=(q_*k for q_ in(cfg.bare['shoulders'].get('x',(36,124)) if v=='front' else (0,124))); H,W=D.shape[:2]; yy,xx=np.mgrid[0:H,0:W]; ax=np.abs(xx-x0); fu=cfg.bare['shoulders'].get('outer') if v=='front' else None
    if fu: y1=np.interp(ax/k,*np.array(fu,float).T)*k; y0=y1-cfg.bare['shoulders'].get('edge',6)*k      # (distance from the middle, row) ...: down to where the skin goes, along the edge of the arm hole
    y2=np.max(y1); m=((ax>a)&(ax<b)&(yy<y1)).astype(np.float32); w=soft(m,5*k)*(1-smooth(yy,y0,y1)); w=np.where((yy<y0)&(ax>a+6*k)&(ax<b-6*k),1,w)
    # known skin: throat and the outer shoulders, by hue
    c=int(x0); r=int(230*k); n=int(9*k); F=reg.body['front'].data; c0=int(o.x0['front']); ref=np.median(F[r-n:r+n,c0-n:c0+n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30); s=(np.abs(hue(D)-hue(ref)).sum(-1)<.075)&P.mask&((ax<a)*(v=='front')|(ax>b))&(yy>195*k)&(yy<(y2+30*k)); t=int(300*k+max(y2-262*k,0)); box=(slice(0,t),slice(int(x0-190*k),int(x0+190*k))); f=D.copy(); f[box]=inpaint(D[box],s[box].astype(np.float32)); po=cfg.bare['shoulders'].get('pores',(230,26,5)); r,g=(int(q_*k) for q_ in po[:2]); src=c-g+np.abs(np.mod(xx,4*g)-2*g); ry=np.clip(r-g//2+np.abs(np.mod(yy,2*g)-g),0,H-1); f=f+(F-fblur(F,po[2]*k))[ry,(src-c+c0).clip(0,W-1)]*.8
    q=P.__class__.__new__(P.__class__); q.__dict__.update(P.__dict__); q.data=mix(D,f,w); print('shoulders: skin under the hair,',v,int(s[box].sum()),'px, tone',ref.round()); return q

def skins(cfg,reg,o):
    """bare=dict(skin=dict(...)): front and back picture with skin wherever hair or background would be read on the bare shoulders. Only what is hidden is made up:
    its tone comes from the skin around it, its pores from the upper arm at their true size"""
    from PIL import Image; from project import Plate,inpaint; from skin import soft,fblur,shrink,grow,read; from onward import strands
    G=cfg.bare['skin']; out=dict(reg.body); F=reg.body['front']; k=F.w/1254; c0=int(o.x0['front']); r=int(230*k); n=int(9*k); ref=np.median(F.data[r-n:r+n,c0-n:c0+n].reshape(-1,3),0); hue=lambda q: q/np.maximum(q.sum(-1,keepdims=True),30)
    root=Path(__file__).resolve().parent/'cache/bodyup'; big=lambda v: Image.open(root/f'{cfg.name}_{v}.png').convert('RGB')
    # pores: front of the upper arm, (distance from the middle, half width), (row, half height) in the 1254 px picture
    (px,pw),(py,ph)=G.get('pores',((172,30),(308,13))); im=big('front'); q=im.size[0]/1254; X=(o.x0['front']/k-px)*q; A=np.asarray(im.crop((int(X-pw*q)-40,int((py-ph)*q)-40,int(X+pw*q)+40,int((py+ph)*q)+40)),np.float32); H=(A-fblur(A,G.get('fine',9.)))[40:-40,40:-40]; H-=H.mean((0,1)); z=q/k
    fold=lambda u,m: np.abs(np.mod(u,2*(m-1.01))-(m-1.01))
    def pore(x,y): x,y=np.broadcast_arrays(np.asarray(x,np.float32),np.asarray(y,np.float32)); return read(H,fold(x*z,H.shape[1]),fold(y*z,H.shape[0]))
    class Skin(Plate):
        def __call__(self,x,y): return Plate.__call__(self,x,y)+pore(x,y)*read(self.made[...,None],x,y)
    for v in('front','back'):
        P=reg.body[v]; D=P.data; h_,w_=D.shape[:2]; yy,xx=np.mgrid[0:h_,0:w_]; ax=np.abs(xx-o.x0[v])/k; row=yy/k
        im=big(v); f=im.size[0]/w_; t0,t1=int(150*k),int(440*k); l0,l1=int(o.x0[v]-200*k),int(o.x0[v]+200*k); m,known=strands(np.asarray(im.crop((int(l0*f),int(t0*f),int(l1*f),int(t1*f))),np.float32)); hair=np.zeros((h_,w_),np.float32); hair[t0:t1,l0:l1]=np.asarray(Image.fromarray((np.maximum(m,known)*255).clip(0,255).astype('uint8')).resize((l1-l0,t1-t0),Image.BOX),np.float32)/255
        s=(np.abs(hue(D)-hue(ref)).sum(-1)<G.get('hue',.11))&(D.sum(-1)>.35*ref.sum())&P.mask&(row>195)&(row<440)&(grow((hair>.25).astype(np.float32),int(5*k)*2+1)<.5); s=grow(shrink(s.astype(np.float32),5),5)>.5; s=shrink(s.astype(np.float32),3)>.5
        low=D.copy(); b=(slice(int(180*k),int(450*k)),slice(int(o.x0[v]-330*k),int(o.x0[v]+330*k))); low[b]=fblur(inpaint(D[b],s[b].astype(np.float32)),3*k)
        line=np.interp(ax,*np.array(G[v],float).T); line=np.where(xx>o.x0[v],np.interp(ax,*np.array(G[v+'_right'],float).T),line) if v+'_right' in G else line; reg_=(row<line)&(ax>G.get('from',36)*(v=='front'))&(ax<200)      # (distance from the middle, row): down to there it is skin, not cloth
        made=soft((reg_&~s).astype(np.float32),1.6*k); made=np.where(row<line,made,0)*smooth(line-row,0,G.get('edge',4)); q_=Skin.__new__(Skin); q_.__dict__.update(P.__dict__); q_.made=made.astype(np.float32); q_.data=mix(D,low,made).astype(np.float32); q_.keep_=(q_.data,P.keep()*(1-made)); q_.low=low; q_.pore=pore; q_.valid=np.maximum(shrink(P.mask.astype(np.float32),5),made)[...,None].astype(np.float32); out[v]=q_
        print('bare shoulders,',v,int((reg_&~s).sum()),'px made up, tone',ref.round())
        if G.get('look'): Image.fromarray(np.concatenate([q_.data,np.repeat(q_.valid*200,3,2),np.repeat(made[...,None]*255,3,2),np.repeat(s[...,None]*255.,3,2),low],0)[:,int(200*k):int(1054*k)].clip(0,255).astype('uint8')).save(cfg.root/f'work/skin_{v}.jpg',quality=90)
    return out

def web(B,x,y,z,ny,nz,f,b,s,d,cfg):
    """armpit, side below it and top of the shoulder, where no picture shows the skin: the tone from front and back, pores at their size. d = mm outside of the arm hole in the side view"""
    from skin import read
    F,K,o=B['front'],B['back'],cfg.fitted_[0]; uf,vf,ub,vb=o.px('front',x),o.py('front',y),o.px('back',x),o.py('back',y); t=mix(read(K.low,ub,vb),read(F.low,uf,vf),smooth(nz,-.6,.6))+F.pore((z*smooth(np.abs(nz),1.,.6)+np.abs(x))*o.s['front'],(y+z*smooth(ny,.3,.8))*o.s['front'])
    near=smooth(np.abs(x),95,115)*(1-smooth(d,-6,0)); up=near*smooth(ny,.5,.85)*smooth(y,560,590); f,b=mix(f,t,up),mix(b,t,up); f=mix(t,f,1-near*(1-read(F.valid,uf,vf)[:,0])); b=mix(t,b,1-near*(1-read(K.valid,ub,vb)[:,0])); s=mix(s,t,smooth(-d,6,14)); return f,b,s
