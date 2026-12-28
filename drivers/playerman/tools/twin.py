"""A place of one half of the head painted like the same place of the other half, mirrored (after everything else is painted).
His left temple: between brow and sideburn two pictures met there, a greyer patch with a straight lower edge. On his right the side picture shows it directly.

driver.py: twin=dict(side=1, y=(a0,a1,b1,b0), z=(a0,a1,b1,b0)): mm, the share grows from a0 to a1 and falls from b1 to b0; side = 1: his left is repainted. tone: at the rim the brightness and hue of the skin that is there, carried inwards."""
from surface import *

def build(model,reg):
    from scipy.spatial import cKDTree; from project import fragments; from skin import fblur
    o=reg.c.twin; sg=o['side']; q=next(q for n,q in model.parts if n=='Portrait'); p=q['pos']*1000; t=q['tris']; uv=q['uv']*4096; px=model.atlas.pixels; b=lambda v,r: smooth(v,r[0],r[1])*(1-smooth(v,r[2],r[3]))
    c=p[t]; near=(c[...,1].max(1)>o['y'][0]-3)&(c[...,1].min(1)<o['y'][3]+3)&(c[...,2].max(1)>o['z'][0]-3)&(c[...,2].min(1)<o['z'][3]+3)
    def texels(s):
        out=[]
        for x,y,i,u,v in fragments(uv,t[near&(c[...,0]*s>20).all(1)]): out.append(np.column_stack([x,y,p[i[:,0]]*(1-u-v)[:,None]+p[i[:,1]]*u[:,None]+p[i[:,2]]*v[:,None]]))
        return np.concatenate(out)
    A,B=texels(sg),texels(-sg); w=b(A[:,3],o['y'])*b(A[:,4],o['z']); A,w=A[w>.002],w[w>.002]; X,Y=A[:,0].astype(int),A[:,1].astype(int); here=px[Y,X,:3].astype(np.float32); C=px[B[:,1].astype(int),B[:,0].astype(int),:3].astype(np.float32)
    D,I=cKDTree(B[:,2:]).query(A[:,2:]*[-1,1,1],k=4); g=1/np.maximum(D,.02)**2; there=(C[I]*(g/g.sum(1,keepdims=True))[...,None]).sum(1); print('twin: %d texels from the other side, distance %.2f mm (95 %%: %.2f)'%(len(A),np.median(D[:,0]),np.percentile(D[:,0],95)))
    # tone at the rim, only skin against skin
    lit=lambda v: v.mean(1)>o.get('skin',95); r=(w<.35)&lit(here)&lit(there); R=A[r,3:5]; J=np.random.default_rng(1).permutation(len(R))[:4000]; v=np.log(here[r][J]/there[r][J]); K=A[:,3:5]; F=np.zeros((len(A),3)); 
    for a in range(0,len(A),4000): d2=((K[a:a+4000,None]-R[J][None])**2).sum(-1); h=np.exp(-(d2-d2.min(1,keepdims=True))/2/o.get('soft',5.)**2); F[a:a+4000]=h@v/h.sum(1,keepdims=True)
    F=np.exp(F.clip(-.16,.16)*o.get('tone',1.)); print('twin: tone taken over from the skin around, median',np.median(F,0).round(3)); new=here+(there*F-here)*w[:,None]; px[Y,X,:3]=new.clip(0,255).astype('uint8')
    # the texels beside the edge of the chart, they are mixed in when the skin is made smaller
    M=np.zeros(px.shape[:2],bool); al=np.zeros_like(M)
    for x,y,*_ in fragments(uv,t[near]): al[y,x]=True
    M[Y,X]=True; yy,xx=np.nonzero(np.asarray(fblur(M.astype(np.float32),2)>.02)&~al); k=cKDTree(np.column_stack([X,Y])).query(np.column_stack([xx,yy]),k=1) if len(xx) else None
    if k is not None: j=k[0]<4; px[yy[j],xx[j],:3]=px[Y[k[1][j]],X[k[1][j]],:3]
