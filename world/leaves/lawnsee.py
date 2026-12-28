"""lawnsee.py out variants... : per ground: original | today | variants, enlarged (one pixel per texel of the large picture) and at one original texel per pixel; numbers: detail and flicker against the original, brightness, seams"""
import sys; from plants import *; from PIL import Image; T=H/'fdet/ground'
def L_(v,r): L=levels({'orig':O,'today':T}.get(v,P/v)/r)[1]; return [np.dstack([l[...,:3],np.full(l.shape[:2],255.,np.float32)]) for l in L]
def flat(L,rho,n0,cx,cy,N): X,Y_=np.meshgrid(np.arange(N)-N/2+.5,np.arange(N)-N/2+.5); x,y=X*rho/n0+cx,Y_*rho/n0+cy; lod=np.clip(np.log2(rho*L[0].shape[0]/n0),0,len(L)-1.001); k=int(lod); f=lod-k; return (bil(L[k],x,y)*(1-f)+(bil(L[k+1],x,y)*f if f else 0))[...,:3]
if __name__=='__main__':
    out,vs=sys.argv[1],sys.argv[2:]
    for t,f,cx in (('stunt','sdm_terrain_grass',.5),('arena','sdm_terrain_grass',.3),('nascar','sdm_side_grass',.69)):
        r=Path(f'data/tracks/{t}/textures/{f}.dds'); V={v:L_(v,r) for v in ['orig','today']+vs if v in('orig','today') or (P/v/r).exists()}; o=V['orig']; n=512; N=512; I=Image.new('RGB',((N+6)*len(V),(N+6)*2),(255,255,255))
        for i,(v,L) in enumerate(V.items()):
            for j,rho in enumerate((.25,1.)): I.paste(Image.fromarray(flat(L,rho,n,cx,.5,N).clip(0,255).astype(np.uint8)),(i*(N+6),j*(N+6)))
        I.save(f'{out}-{t}.png'); s=[]
        for rho in (.25,.5,1.,2.,4.):
            d0,f0,y0,m=meas(o,rho,n); s.append(f'{rho:g}: orig fl {f0:.1f} '+' '.join('{} {:.2f}/{:.2f}/{:+.0f}'.format(v,*(lambda q:(q[0]/d0,q[1]/f0,q[2]-y0))(meas(L,rho,n,m))) for v,L in V.items() if v!='orig'))
        y={v:L[0][...,:3]@Yv for v,L in V.items()}; print(t,'|',' | '.join(s),'| seams',{v:(round(float(np.abs(a[0]-a[-1]).mean()/np.abs(a[1:]-a[:-1]).mean()),2),round(float(np.abs(a[:,0]-a[:,-1]).mean()/np.abs(a[:,1:]-a[:,:-1]).mean()),2)) for v,a in y.items()})
