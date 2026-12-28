"""Both cheeks in one tone. The side of the face that head_34 does not show is painted from the mirrored side picture and comes out darker and yellower. Its broad tones are moved to those of the other side, times the difference that both sides really have in head_front. Fine detail stays.

driver.py: even=dict(side=1, limit=(.88,1.25)): side = sign of x of the side to be moved."""
from surface import *
from scipy import ndimage as nd

def cheeks(model,reg,p,n,uv,t,box):
    from project import fragments
    from skin import read,matte,classes
    c=reg.c; o=dict(dict(side=1,limit=(.88,1.25),cell=16.,wide=1.6),**(c.even if isinstance(c.even,dict) else {})); l_,t_,r_,b_=box; W,H=r_-l_,b_-t_; data=np.column_stack([reg.portrait(p),n]); A=np.zeros((H,W,6),np.float32); M=np.zeros((H,W),bool)
    for x,y,tri,s,w in fragments(uv-[l_,t_],t): k=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,q=tri[k].T; s=s[k][:,None]; w=w[k][:,None]; A[y[k],x[k]]=data[a]*(1-s-w)+data[b]*s+data[q]*w; M[y[k],x[k]]=True
    X=A[M]; x,y,z=X[:,:3].T; nz=X[:,5]; px=model.atlas.pixels[t_:b_,l_:r_,:3]; C=px[M].astype(np.float32); u=x+c.skull_axis; row=curve(y,c.side_y)
    front=(read((classes(c.name,'front')==3).astype(np.float32),u,y)>.98)&(read(matte(c.name,'front').astype(np.float32),u,y)<.03); side=read(matte(c.name,'left').astype(np.float32),z,row)<.03; ok=np.where(nz>.35,front,side)&(z>c.landmarks['lobe'][2]+25 if len(c.landmarks['lobe'])>2 else True)&(np.abs(x)>50)
    P=read(reg.head['front'].data,u,y); seen=ok&front&(nz>.25); g=o['cell']; ix=np.column_stack([np.abs(x)/g,(y-300)/g,(z-z.min())/g]).astype(int); sh=(40,70,int((z.max()-z.min())/g)+2); ix=np.clip(ix,0,np.array(sh)-1); at=np.ravel_multi_index(ix.T,sh); on=(x*o['side']>0)
    def tone(V,k):
        w=nd.gaussian_filter(np.bincount(at[k],minlength=np.prod(sh)).reshape(sh).astype(float),o['wide']); return w,[nd.gaussian_filter(np.bincount(at[k],V[k,i],np.prod(sh)).reshape(sh),o['wide'])/(w+1e-9) for i in range(3)]
    wa,a=tone(C,ok&on); wb,b=tone(C,ok&~on); wp,pa=tone(P,seen&on); wq,pb=tone(P,seen&~on); both=smooth(np.minimum(wa,wb),1.,8.); pic=smooth(np.minimum(wp,wq),1.,8.); G=[]
    for i in range(3): r=b[i]/np.maximum(a[i],1); f=pa[i]/np.maximum(pb[i],1); r=np.where(pic>0,r*(1+(f-1)*pic),r); G.append(np.where(both>0,1+(np.clip(np.nan_to_num(r,nan=1.),*o['limit'])-1)*both,1.))
    f_=[nd.gaussian_filter(q,1.) for q in G]; pos=np.column_stack([np.abs(x)/g-.5,(y-300)/g-.5,(z-z.min())/g-.5]).T; w=smooth(x*o['side'],50,120)[:,None]; gain=1+(np.column_stack([nd.map_coordinates(q,pos,order=1,mode='nearest') for q in f_])-1)*w
    k=ok&on&(np.abs(x)>120); print('cheeks: the darker side moved by',np.median(gain[k],0).round(3),'at most',np.percentile(gain[k],98,axis=0).round(2)); px[M]=(C*gain).clip(0,255).astype('uint8'); model.atlas.pixels[t_:b_,l_:r_,:3]=px

def under_lobe(model,middle,half,blur):
    """the shadow of the lobe comes out as thin dark lines where the skin runs into the depth behind the jaw (head_left sees it at a flat angle): softened there. middle, half = mm, blur in px"""
    from project import fragments
    q=[q for n,q in model.parts if n=='Portrait'][-1]; P=np.asarray(q['pos'])*1000; P=np.column_stack([np.abs(P[:,0]),P[:,1:]]); uv=np.asarray(q['uv'])*4096; t=q['tris']; f=np.sqrt((((P-middle)/half)**2).sum(1)); t=t[f[t].min(1)<1.6]; px=model.atlas.pixels; n=0
    for sg in(-1,1):
        T=t[(np.asarray(q['pos'])[t[:,0],0]*sg>0)]; lo=uv[T].reshape(-1,2).min(0).astype(int)-2; hi=uv[T].reshape(-1,2).max(0).astype(int)+3; W,H=hi-lo; F=np.full((H,W),9.,np.float32); M=np.zeros((H,W),bool)
        for x,y,tri,s,w in fragments(uv-lo,T): k=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,c=tri[k].T; F[y[k],x[k]]=f[a]*(1-s[k]-w[k])+f[b]*s[k]+f[c]*w[k]; M[y[k],x[k]]=True
        C=px[lo[1]:hi[1],lo[0]:hi[0],:3].astype(np.float32); skin=M&(nd.gaussian_filter(C.mean(-1),2.)>95); g=lambda A: nd.gaussian_filter(A,blur); w=g(skin.astype(np.float32)); B=np.stack([g(C[...,e]*skin) for e in range(3)],-1)/np.maximum(w,1e-3)[...,None]; k=((1-smooth(F,.6,1.))*M*smooth(w,.2,.5))[...,None]; px[lo[1]:hi[1],lo[0]:hi[0],:3]=(C*(1-k)+B*k).clip(0,255).astype('uint8'); n+=int((k>.3).sum())
    print('under the lobe: softened at',n,'texels')

def lobe_shade(model,lift,shade):
    """head_rear has the dark behind the lobe, under the bulge of the ear; on the skin it lay below the lobe on the cheek, so the light strip behind the ear looked like a second lobe. lift = (middle, half in mm, share): as light as the skin around; shade = the same, darkened. middle with |x|"""
    from project import fragments
    q=[q for n,q in model.parts if n=='Portrait'][-1]; W_=np.asarray(q['pos'])*1000; P=np.column_stack([np.abs(W_[:,0]),W_[:,1:]]); uv=np.asarray(q['uv'])*4096; t=q['tris']; far=lambda p,s: np.sqrt((((p-np.array(s[0]))/np.array(s[1]))**2).sum(-1)); t=t[np.minimum(far(P,lift),far(P,shade))[t].min(1)<2.6]; px=model.atlas.pixels
    for sg in(-1,1):
        T=t[W_[t[:,0],0]*sg>0]; lo=uv[T].reshape(-1,2).min(0).astype(int)-2; hi=uv[T].reshape(-1,2).max(0).astype(int)+3; W,H=hi-lo; X=np.zeros((H,W,3),np.float32); M=np.zeros((H,W),bool)
        for x,y,tri,s,w in fragments(uv-lo,T): k=(x>=0)&(x<W)&(y>=0)&(y<H); a,b,c=tri[k].T; X[y[k],x[k]]=P[a]*(1-s[k]-w[k])[:,None]+P[b]*s[k][:,None]+P[c]*w[k][:,None]; M[y[k],x[k]]=True
        C=px[lo[1]:hi[1],lo[0]:hi[0],:3].astype(np.float32); g=lambda A,r: nd.gaussian_filter(A,r); up=(1-smooth(far(X,lift),.45,1.15))*M; ok=(M&(up<.05)&(g(C.mean(-1),3.)>120)).astype(np.float32); three=lambda A,k_,r: np.stack([g(A[...,e]*k_,r) for e in range(3)],-1)/np.maximum(g(k_,r),1e-3)[...,None]; B=three(C,ok,34.); L=three(C,M.astype(np.float32),5.); f=1+up[...,None]*lift[2]*(np.clip(B/np.maximum(L,12),.92,2.4)-1)      # every colour on its own, only lighter it turned orange
        dn=(1-smooth(far(X,shade),.2,1.1))*M*shade[2]; C2=C*f*(1-dn[...,None]*np.array([.82,1.,1.12])); px[lo[1]:hi[1],lo[0]:hi[0],:3]=np.where(M[...,None],C2,C).clip(0,255).astype('uint8'); print('behind the lobe, side',sg,': lifted by up to',round(float(f.max()),2),'on',int((up>.3).sum()),'texels, shade on',int((dn>.1).sum()))

def crown_shade(model,near=3.,far=12.,share=.5,above=836.):
    """between the roots of the standing tufts the pictures are nearly black (one looks down between the hairs); the closed surface there has the brown of the lighter hair around it. Darker around every root, fading out over far mm"""
    from project import fragments
    from scipy.spatial import cKDTree
    if getattr(model,'roots_',None) is None: return
    tree=cKDTree(model.roots_); q=[q for n,q in model.parts if n=='Portrait'][-1]; P=np.asarray(q['pos'])*1000; uv=np.asarray(q['uv'])*4096; t=q['tris']; t=t[(tree.query(P)[0][t].min(1)<far+6)&(P[t][...,1].max(1)>above)]; px=model.atlas.pixels; c=P[t].mean(1); n=np.cross(P[t[:,1]]-P[t[:,0]],P[t[:,2]]-P[t[:,0]]); n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]; F=np.ones((4096,4096),np.float32)
    for x,y,tri,s,w in fragments(uv,t):
        k=(x>=0)&(x<4096)&(y>=0)&(y<4096); a,b,e=tri[k].T; X=P[a]*(1-s[k]-w[k])[:,None]+P[b]*s[k][:,None]+P[e]*w[k][:,None]; F[y[k],x[k]]=1-share*(1-smooth(tree.query(X)[0],near,far))*smooth(X[:,1],above,above+14.)
    m=F<1; C=px[...,:3][m].astype(np.float32); px[...,:3][m]=(C*F[m][:,None]**np.array([.92,1.,1.1])).clip(0,255).astype('uint8'); print('crown between the tufts: darker on',int(m.sum()),'texels, on average',round(float(F[m].mean()),2))
