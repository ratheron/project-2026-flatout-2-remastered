"""Rows original | today | proposal for the plant pictures. sheet.py outprefix rows-per-sheet  (reads chosen.txt: "<track> <file> <variant>" per line)
 Per version: left a cut-out at full size (one pixel per texel of the enlarged picture), middle the picture as at some metres, right as from normal driving distance and at half of that size"""
import sys; from plants import *; F=next((ImageFont.truetype(p,22) for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/TTF/DejaVuSans.ttf','/usr/share/fonts/dejavu/DejaVuSans.ttf') if Path(p).exists()),ImageFont.load_default(22))
def at(L,rho,n0,cx,cy,N,bg=(60,62,40)):
    X,Y=np.meshgrid(np.arange(N)-N/2+.5,np.arange(N)-N/2+.5); x,y=X*rho/n0+cx,Y*rho/n0+cy; lod=np.clip(np.log2(rho*L[0].shape[0]/n0),0,len(L)-1.001); k=int(lod); f=lod-k; q=bil(L[k],x,y)*(1-f)+(bil(L[k+1],x,y)*f if f else 0); a=q[...,3:]/255; h=np.where(a>.75,1,np.where(a>.03,a,0)); return Image.fromarray((q[...,:3]*h+np.array(bg)*(1-h)).clip(0,255).astype(np.uint8))
def busy(O,win):        # place for the cut-out: the window with the most leaf and the most light and dark in it
    a=(O[...,3]>110).astype(float); y=O[...,:3]@Yv; n=O.shape[0]; best=(-1,.5,.5)
    for cy in np.linspace(.18,.82,9):
        for cx in np.linspace(.18,.82,9):
            j,i=int(cy*n),int(cx*n); w=max(4,win//2); A=a[max(0,j-w):j+w,max(0,i-w):i+w]; Y=y[max(0,j-w):j+w,max(0,i-w):i+w]; s=A.mean()**2*(Y[A>0].std() if (A>0).sum()>20 else 0)
            if s>best[0]: best=(s,cx,cy)
    return best[1:]
def row(line):
    t,f,v=line.split(); r=Path(f'data/tracks/{t}/textures/{f}.dds'); V=[tex('orig',r),tex('today',r),tex(v,r)]; n=V[0][0].shape[0]; m=V[1][0].shape[0]; N=460; cx,cy=busy(V[0][0],int(N*n/m)); W=N*2+230+24; I=Image.new('RGB',(3*W+20,N+44),(28,28,28)); D=ImageDraw.Draw(I)
    for k,(nm,L) in enumerate(zip(('original','today',f'proposal'),V)):
        x=k*(W+10); I.paste(at(L,n/m,n,cx,cy,N),(x,40)); w1=max(1.,n/N); I.paste(at(L,w1,n,.5,.5,N),(x+N+8,40)); r2=max(2.,n/230); I.paste(at(L,r2,n,.5,.5,230),(x+2*N+16,40)); I.paste(at(L,2*r2,n,.5,.5,115),(x+2*N+16,40+230+8)); D.text((x+4,8),f'{t} {f.replace("alpha_","")}: {nm}'+(f' ({n} px)' if k==0 else ''),fill=(240,240,240),font=F)
    return I
if __name__=='__main__':
    L=[l for l in Path('chosen.txt').read_text().splitlines() if l.strip()]; per=int(sys.argv[2])
    with ProcessPoolExecutor(6) as X: R=list(X.map(row,L))
    for i in range(0,len(R),per):
        G=R[i:i+per]; S=Image.new('RGB',(G[0].width,sum(g.height+8 for g in G)),(28,28,28)); y=0
        for g in G: S.paste(g,(0,y)); y+=g.height+8
        S.save(f'{sys.argv[1]}-{i//per+1}.png'); print(S.size)
