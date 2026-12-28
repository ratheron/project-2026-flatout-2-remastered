"""Ground pictures: is structure lost, or only the grain of single texels? Bands of light and dark by their size in texels of the original: strength today / original, how much of it is the same pattern, and what is left of the original without single texels (3x3 median).
 ground.py out prefix  track file ... (sheet per picture: original | today | original without grain: cut-out x3, below the whole picture in the original's size)"""
import sys; from sheet import *; from scipy.ndimage import gaussian_filter as gf, median_filter as mf
def bands(y): L=[y]+[gf(y,s,mode='wrap') for s in (.6,1.2,2.4,4.8,9.6,19.2)]; return [a-b for a,b in zip(L,L[1:])]
def row(a):
    t,f=a; r=Path(f'data/tracks/{t}/textures/{f}.dds'); O=tex('orig',r); T=tex('today',r); o=O[0]; h,w=o.shape[:2]; k=next(i for i,l in enumerate(T) if l.shape[:2]==(h,w)); d=T[k]; g=o.copy(); g[...,:3]=np.stack([mf(o[...,c],3,mode='wrap') for c in range(3)],-1); y,z,x=o[...,:3]@Yv,d[...,:3]@Yv,g[...,:3]@Yv
    A,B,C=bands(y),bands(z),bands(x); s=' '.join(f'{b.std()/a.std():.2f}/{np.corrcoef(a.ravel(),b.ravel())[0,1]:.2f}/{c.std()/a.std():.2f}' for a,b,c in zip(A,B,C))
    c=min(150,h,w); q=[(np.abs(A[2][j:j+c,i:i+c]).mean(),j,i) for j in range(0,h-c+1,max(1,c//2)) for i in range(0,w-c+1,max(1,c//2))]; q.sort(); _,j,i=q[int(len(q)*.8)]; F_=T[0]; f_=F_.shape[0]//h
    P=[Image.fromarray(o[j:j+c,i:i+c,:3].astype(np.uint8)).resize((600,600),Image.BICUBIC),Image.fromarray(F_[j*f_:(j+c)*f_,i*f_:(i+c)*f_,:3].astype(np.uint8)).resize((600,600),Image.LANCZOS),Image.fromarray(g[j:j+c,i:i+c,:3].clip(0,255).astype(np.uint8)).resize((600,600),Image.BICUBIC)]
    Q=[Image.fromarray(v[:512,:512,:3].clip(0,255).astype(np.uint8)) for v in (o,d,g)]; S=Image.new('RGB',(3*610+3*522,640),(28,28,28)); D=ImageDraw.Draw(S)
    for n,(p,nm) in enumerate(zip(P,('original','today','original without grain'))): S.paste(p,(n*610,36)); D.text((n*610+4,6),f'{t} {f.replace("sdm_","")}: {nm}, enlarged',fill=(240,240,240),font=F)
    for n,(p,nm) in enumerate(zip(Q,('original','today','without grain'))): S.paste(p,(3*610+n*522,36)); D.text((3*610+n*522+4,6),f'{nm}, one pixel per texel',fill=(240,240,240),font=F)
    return f'{t+" "+f:34s} {h}x{w} mean {y.mean():.0f}->{z.mean():.0f} | '+s,S
if __name__=='__main__':
    a=sys.argv[2:]; L=list(zip(a[::2],a[1::2])); print('today/original strength, same pattern, original without single texels; sizes about 1, 2, 4, 8, 16, 32 texels')
    with ProcessPoolExecutor(6) as X: R=list(X.map(row,L))
    for s,_ in R: print(s)
    for n in range(0,len(R),3): G=[g for _,g in R[n:n+3]]; I=Image.new('RGB',(G[0].width,646*len(G)),(255,255,255)); [I.paste(g,(0,646*i)) for i,g in enumerate(G)]; I.save(f'{sys.argv[1]}-{n//3+1}.png')
