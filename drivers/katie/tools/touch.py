"""Small corrections of the finished face where the seven pictures contradict each other (they split the difference). driver.py:
touch=dict(nose=dict(up=mm the tip goes up, tip=mm more at the very tip, rows=(begin, full, full, end) in rows of head_front, wide=(|x| full, none)),
  tone=((side, row, depth mm, half height in rows, half depth mm, (r,g,b) factor), ...) soft lighter or darker places on the cheek,
  nostril=dict(row=, depth=, high=half height in rows, long=half length in mm, tilt=rows per mm, dark=, face=(|nx| none, full)) painted only where the wing faces the side)"""
from surface import *

def nose(q,reg,o):
    """tip and wings up, shape and paint together; the cheek beside the nose stays"""
    p=q['pos']*1000; d=reg.portrait(p); y=d[:,1]; r=o['rows']; w=smooth(y,r[0],r[1])*(1-smooth(y,r[2],r[3]))*(1-smooth(np.abs(p[:,0]),*o['wide']))*smooth(p[:,2],60,70); up=w*(o['up']+o.get('tip',0.)*smooth(p[:,2],88,101)); q['pos']=q['pos'].copy(); q['pos'][:,1]+=up/1000; print('touch: nose up, largest %.1f mm, %d points'%(up.max(),(up>.1).sum()))

def paint(q,reg,atlas,o,done):
    from project import fragments
    p=q['pos']*1000; G=normals(p,q['tris']); u,inv=np.unique(np.round(p,3),axis=0,return_inverse=True); inv=inv.ravel(); G=unit(np.stack([np.bincount(inv,G[:,k],len(u)) for k in range(3)],-1)[inv]); d=np.column_stack([p[:,0],reg.portrait(p)[:,1],p[:,2],G]); t=q['tris']; uv=q['uv']*4096; T=o.get('tone',()); N=o.get('nostril'); c=d[t].mean(1); near=np.zeros(len(t),bool)
    for sg,r0,z0,rr,rz,_ in T: near|=(c[:,0]*sg>0)&(np.abs(c[:,1]-r0)<1.5*rr+8)&(np.abs(c[:,2]-z0)<1.5*rz+4)
    if N: near|=(np.abs(c[:,1]-N['row'])<20)&(np.abs(c[:,2]-N['depth'])<16)&(np.abs(c[:,0])<24)
    for x,y,tri,s,w in fragments(uv,t[near]):
        ok=(x>=0)&(y>=0)&(x<4096)&(y<4096); x,y,tri,s,w=x[ok],y[ok],tri[ok],s[ok,None],w[ok,None]; f=~done[y,x]; x,y,tri,s,w=x[f],y[f],tri[f],s[f],w[f]; done[y,x]=True; a,b,e=tri.T; Q=d[a]*(1-s-w)+d[b]*s+d[e]*w; g=np.ones((len(Q),3))
        for sg,r0,z0,rr,rz,k in T: h=np.exp(-1.4*(((Q[:,1]-r0)/rr)**2+((Q[:,2]-z0)/rz)**2))*(Q[:,0]*sg>0); g*=1+h[:,None]*(np.array(k)-1)
        if N: dz=Q[:,2]-N['depth']; v=Q[:,1]-N['row']-dz*N.get('tilt',0.); h=1-smooth(np.sqrt((dz/N['long'])**2+(v/N['high'])**2),.45,1.15); n=np.abs(Q[:,3])/np.maximum(np.linalg.norm(Q[:,3:6],axis=1),1e-6); h*=smooth(n,*N.get('face',(.45,.75)))*smooth(np.abs(Q[:,0]),3.5,7.5); g*=1-(h*N['dark'])[:,None]*np.array([.8,1.,1.05])
        atlas.pixels[y,x,:3]=(atlas.pixels[y,x,:3]*g).clip(0,255).round().astype('uint8')

def texels(q,part_filter):
    from project import fragments
    p=q['pos']*1000; t=q['tris']; t=t[part_filter(p[t])]
    if not len(t): return
    for x,y,tri,s,w in fragments(q['uv']*4096,t): ok=(x>=0)&(y>=0)&(x<4096)&(y<4096); a,b,e=tri[ok].T; s=s[ok,None]; w=w[ok,None]; yield x[ok],y[ok],p[a]*(1-s-w)+p[b]*s+p[e]*w

def close(model,reg,L):
    """holes in the edge of the hair through which one looks past the head when back sides are not drawn: (side, first row, last row, depth from, to, smallest alpha that is closed)"""
    A=model.atlas.pixels; H=lambda r: reg.world(np.array([[0,r,0.]]))[0,1]
    for sg,r0,r1,z0,z1,a0 in L:
        n=0; hi,lo=H(r0),H(r1)
        for name,q in model.parts:
            if name not in('Hair','HairIn'): continue
            for x,y,v in texels(q,lambda T: (T[:,:,0].mean(1)*sg>20)&(T[:,:,1].max(1)>lo)&(T[:,:,1].min(1)<hi)&(T[:,:,2].max(1)>z0)&(T[:,:,2].min(1)<z1)):
                k=(v[:,1]<hi)&(v[:,1]>lo)&(v[:,2]>z0)&(v[:,2]<z1)&(A[y,x,3]<200)&(A[y,x,3]>=a0); n+=k.sum(); A[y[k],x[k],3]=255
        print('touch: closed',sg,r0,r1,int(n),'texels')

def clear(model,reg,L):
    """a corner of the hair that stands over the skin takes the colour of the skin right behind it as seen from the front (transparent it opened a hole in the 34 view): (side, first row, last row, depth from, to, |x| up to)"""
    A=model.atlas.pixels; H=lambda r: reg.world(np.array([[0,r,0.]]))[0,1]
    for sg,r0,r1,z0,z1,x1 in L:
        hi,lo=H(r0),H(r1); n=0; S=[]; C=[]
        near=lambda T: (T[:,:,0].mean(1)*sg>20)&(T[:,:,1].max(1)>lo-2)&(T[:,:,1].min(1)<hi+2)&(T[:,:,2].max(1)>z0-15)&(T[:,:,2].min(1)<z1+5)
        for name,q in model.parts:
            if name=='Portrait':
                for x,y,v in texels(q,near): k=(v[:,1]<hi+2)&(v[:,1]>lo-2)&(np.abs(v[:,0])<x1+3)&(np.abs(v[:,0])>x1-14); S.append(v[k][:,:2]); C.append(A[y[k],x[k],:3].astype(float))
        S,C=np.concatenate(S),np.concatenate(C)
        for name,q in model.parts:
            if name not in('Hair','HairIn'): continue
            for x,y,v in texels(q,near):
                k=(v[:,1]<hi)&(v[:,1]>lo)&(v[:,2]>z0)&(v[:,2]<z1)&(np.abs(v[:,0])<x1); x,y,v=x[k],y[k],v[k]; n+=len(x)
                for i in range(0,len(x),500):
                    j=slice(i,i+500); d=((v[j,None,:2]-S[None])**2).sum(2); c=C[d.argmin(1)]; f=(1-smooth(np.abs(v[j,0]),x1-1.5,x1))[:,None]; o=A[y[j],x[j],:3].astype(float); A[y[j],x[j],:3]=(o*(1-f)+c*f).clip(0,255).round().astype('uint8')
        print('touch: skin colour on the hair corner',sg,r0,r1,n,'texels',len(S))

def back(model,reg,L):
    """the inside of the hair at a few places where one looks past the head at it (back sides are not drawn): the same triangles once more, turned round. (side, first row, last row, depth from, to)"""
    add=[]
    for name,q in model.parts:
        if name!='Hair': continue
        p=q['pos']*1000; c=p[q['tris']].mean(1); r=reg.portrait(c)[:,1]; k=np.zeros(len(c),bool)
        for sg,r0,r1,z0,z1 in L: k|=(c[:,0]*sg>20)&(r>r0)&(r<r1)&(c[:,2]>z0)&(c[:,2]<z1)
        if k.any(): i,j=np.unique(q['tris'][k][:,::-1],return_inverse=True); add.append((name,dict(pos=q['pos'][i],tris=j.reshape(-1,3),uv=q['uv'][i],normal=-q['normal'][i],W=q['W'][i])))
    model.parts+=add; print('touch: inside of the hair',sum(len(q['tris']) for _,q in add),'triangles')

def strands(model,o):
    """the fins at the outline took their colour from the edge of the hair against the grey ground and looked like torn paper: the red brown of the hair, darker, grain kept"""
    A=model.atlas.pixels; H=[]; F=[]
    for name,q in model.parts:
        if name in('Hair','Strands'): (H if name=='Hair' else F).extend((x,y) for x,y,_ in texels(q,lambda T: np.ones(len(T),bool)))
    h=np.concatenate([A[y,x] for x,y in H]).astype(float); h=h[h[:,3]>200][:,:3]; tone=np.median(h[(h.mean(1)>30)&(h.mean(1)<110)],0); tone/=tone.mean(); done=np.zeros((4096,4096),bool)
    for x,y in F:
        f=~done[y,x]; done[y,x]=True; x,y=x[f],y[f]; c=A[y,x,:3].astype(float); l=c.mean(1); n=np.minimum(l*o.get('dark',.7),o.get('most',74.))[:,None]*tone; A[y,x,:3]=(c*(1-o.get('mix',.85))+n*o.get('mix',.85)).clip(0,255).round().astype('uint8')
    print('touch: strands',tone.round(2),int(done.sum()),'texels')

def neck(model,reg,o):
    """the shadow of the hair that head_front paints on the side of the neck stood as a black gap between hair and neck in 34: a soft brown one instead"""
    A=model.atlas.pixels; H=lambda r: reg.world(np.array([[0,r,0.]]))[0,1]; hi,lo=H(o['rows'][0]),H(o['rows'][1])
    for name,q in model.parts:
        if name not in('Neck','Portrait'): continue
        hi=H(o['rows'][0] if name=='Neck' else o.get('jaw',826))
        B=[(x,y,v,A[y,x,:3].astype(float)) for x,y,v in texels(q,lambda T: (T[:,:,0].mean(1)*o.get('side',-1)>0)&(T[:,:,1].max(1)>lo)&(T[:,:,1].min(1)<hi)&(T[:,:,2].max(1)>-30))]; C=np.concatenate([b[3] for b in B]); V=np.concatenate([b[2] for b in B]); l=C.mean(1); k=(V[:,2]>o['depth'][1])&(l>105); ref=np.median(C[k],0) if name=='Neck' else np.array(o.get('skin',(187.,132.,94.))); n=0; done=np.zeros((4096,4096),bool)
        for x,y,v,c in B:
            f=~done[y,x]; done[y,x]=True; w=f*(np.abs(v[:,0])>28)*(1-(name=='Portrait')*smooth(v[:,2],10,20))*smooth(v[:,1],lo,lo+8)*(1-smooth(v[:,1],hi-8,hi))*smooth(v[:,2],o['depth'][0]-6,o['depth'][0]); r=c.mean(1)/ref.mean(); lv=o['level']; new=ref*(lv+(1-lv)*np.clip(r,0,1)**1.6)[:,None]; m=w[:,None]*(r<1)[:,None]; A[y,x,:3]=np.where(f[:,None],c*(1-m)+new*m,A[y,x,:3]).clip(0,255).round().astype('uint8'); n+=int((m[:,0]>.1).sum())
        print('touch: neck',ref.round(),n,'texels')

def run(model,reg):
    o=reg.c.touch; done=np.zeros((4096,4096),bool)
    for n,q in model.parts:
        if n!='Portrait': continue
        if o.get('nose'): nose(q,reg,o['nose'])
        if o.get('tone') or o.get('nostril'): paint(q,reg,model.atlas,o,done)
    if o.get('close'): close(model,reg,o['close'])
    if o.get('clear'): clear(model,reg,o['clear'])
    if o.get('strands'): strands(model,o['strands'])
    if o.get('back'): back(model,reg,o['back'])
    if o.get('neck'): neck(model,reg,o['neck'])
