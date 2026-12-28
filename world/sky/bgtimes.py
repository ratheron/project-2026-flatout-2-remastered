"""Evening and night of a panorama from its new day picture (backdrop4/): the shapes stay, light and colour come from the original of that time.
bgtimes.py run <area/day> <area/name> [strength/cn/end] [seed] ...  the light is carried over as the ratio of the two originals (lamps taken out first), then a short painting pass makes it one light; lamps and lit windows go back to their places
bgtimes.py keep <area/day> <area/name>   the light only, without painting (enough where the day picture is sharp)
bgtimes.py test <area/day> <area/name> <x>:<w>,... <strength>/<cn>/<end>,..."""
import sys, numpy as np, torch, torch.nn.functional as F, os, time
from PIL import Image
from scipy import ndimage as nd
import bgfree as B, skygen as K
from sheet1 import dds, W
G=K.G; S=4; DEV=B.DEV; T=B.T; u8=B.u8
def orig0(n):
    a,t=n.split("/"); im=np.asarray(dds(W/f"orig/data/tracks/{a}/textures/{t}.dds").convert("RGBA")).astype(np.float32); r=B.ringed(im); rgb,al=r[...,:3],r[...,3]; solid=al>=250; i=nd.distance_transform_edt(~solid,return_distances=False,return_indices=True); return np.where(solid[...,None],rgb,rgb[i[0],i[1]])/255.
def orig(n):
    """ring of the original at 4096 x 256 (racing and nascar have twice that)"""
    q=orig0(n); k=q.shape[0]//256; return q if k==1 else q.reshape(256,k,-1,k,q.shape[2]).mean((1,3))
def lamps(x):
    """lit windows and lamps (small, clearly brighter than their surroundings), the picture without them, and the burnt-out blots as list of (y, x, width, height, colour)"""
    L=x.max(2); pad=lambda v,f: f(np.pad(v,((0,0),(40,40)),mode="wrap"))[:,40:-40]; wide=pad(L,lambda v: nd.percentile_filter(v,35,size=(33,49),mode="nearest")); core,k=nd.label(np.pad(x.min(2)>.8,((0,0),(0,0)))); spots=[]; gone=np.zeros(L.shape,bool); near,_=nd.label((L>wide+.1)&(L>.3))
    for c in range(1,k+1):
        yy,xx=np.nonzero(core==c); h,w=np.ptp(yy)+1,np.ptp(xx)+1
        if len(yy)<45 or h<6: continue
        z=np.zeros(L.shape,bool); y0,y1,x0,x1=yy.min(),yy.max(),xx.min(),xx.max(); p=max(6,int(.55*h)); z[max(0,y0-p):y1+p+1,max(0,x0-p):x1+p+1]=1; g=(nd.binary_dilation(core==c,iterations=p)&z&((near>0)|(core==c))); gone|=nd.binary_dilation(g,iterations=2); ring=nd.binary_dilation(core==c,iterations=4)&~(core==c); col=x[ring].mean(0); spots.append((float(yy.mean()),float(xx.mean()),int(w),int(h),col))
    if gone.any(): i=nd.distance_transform_edt(gone,return_distances=False,return_indices=True); f=x[i[0],i[1]]; f=np.stack([nd.gaussian_filter(f[...,c],4,mode=("nearest","wrap")) for c in range(3)],2); f=np.minimum(f,np.repeat((wide*1.2+.02)[...,None],3,2)); s=nd.gaussian_filter(gone.astype(float),1)[...,None]; x=np.where(gone[...,None],f,x*(1-s)+f*s); L=x.max(2)
    med=pad(L,lambda v: nd.percentile_filter(v,40,size=(9,13),mode="nearest")); m=np.clip((L-med-.13)/.12,0,1)*(L>.28); w_=nd.maximum_filter(m,3); ok=w_<.05; i=nd.distance_transform_edt(~ok,return_distances=False,return_indices=True); base=np.where(ok[...,None],x,x[i[0],i[1]]); base=np.stack([nd.gaussian_filter(base[...,c],.6,mode=("nearest","wrap")) for c in range(3)],2)
    l=np.clip(x-base,0,1)*m[...,None]; y=l.mean(2,keepdims=True); l=np.clip(y+(l-y)*.62,0,1)*np.array([1.03,1.,.9]); return l,base,spots
def glow(shape,spots):
    """small bright lamps with a natural glow in place of the burnt-out blots, 4x ring"""
    H,Wd=shape; out=torch.zeros(1,3,H,Wd,device=DEV); yy=torch.arange(H,device=DEV).float()[:,None]; xx=torch.arange(Wd,device=DEV).float()[None]
    for y,x,w,h,col in spots:
        n=max(1,round(w/8)) if w>1.5*h else 1; c=torch.tensor(np.clip(.55+.45*np.array(col)/max(col.max(),.01),0,1)*np.array([1.,.95,.86]),device=DEV).float()[None,:,None,None]
        for i in range(n):
            X=(x+(i-(n-1)/2)*w/max(n,1))*S; Y=(y+(i%2)*.6)*S; dx=(xx-X+Wd/2)%Wd-Wd/2; r=torch.sqrt(dx**2+(yy-Y)**2); a=min(1.,(h/14)**.5)/n**.5; out=out+(1.5*torch.exp(-(r/(4.5*a+1.5))**2)+a*(.22*torch.exp(-r/20)+.05*torch.exp(-r/70)))[None,None]*c
    return out
def guided(p,g,r,eps):
    """p (coarse light) follows the edges of g"""
    b=lambda v: F.avg_pool2d(F.pad(F.pad(v,(r,r,0,0),mode="circular"),(0,0,r,r),mode="replicate"),2*r+1,1); mg=b(g); mp=b(p); a=(b(g*p)-mg*mp)/(b(g*g)-mg*mg+eps); q=mp-a*mg; return b(a)*g+b(q)
def contrast(Y,U,al,a=None):
    """low sun: a tower has a bright and a dark side. Difference in brightness to the original, only what covers a large face (median over 15 px, which keeps the edges between the faces and drops the small houses), is put on the new picture"""
    a=float(os.environ.get("SIDES",.85)) if a is None else a; e=.03; m=(al>.9).float(); den=F.avg_pool2d(m,S); lo=lambda v: torch.log(G.blur(F.avg_pool2d(v.mean(1,keepdim=True)*m,S),1.5)/G.blur(den,1.5).clamp(min=.05)+e); d=(lo(U)-lo(Y))[0,0].cpu().numpy(); d=np.where(den[0,0].cpu().numpy()>.3,d,0)
    big=nd.median_filter(np.pad(d,((8,8),(8,8)),mode="wrap"),size=(17,11))[8:-8,8:-8]; big=torch.from_numpy(nd.gaussian_filter(big,1.)).float()[None,None].to(DEV); big=F.interpolate(big,scale_factor=S,mode="bicubic",align_corners=False).clamp(-1.2,.8); return ((Y+e)*torch.exp(a*big)-e).clamp(0,1)
def relit(day,n,sig=2.5):
    """day 1x3x1024x16384 -> the same in the light of n, lamps (4x) apart"""
    new=torch.from_numpy(np.asarray(Image.open(W/f"backdrop4/{day.replace('/','-')}.png")).copy()).numpy(); new=B.ringed(new); al=T(new[...,3])[None,None]; X=T(new[...,:3]).permute(2,0,1)[None]; d=orig(day); q=orig(n); night="night" in n; lamp,q0,spots=lamps(q) if night else (None,q,[]); print(n,len(spots),"burnt-out lamps",[tuple(int(v) for v in s[:4]) for s in spots])
    f=lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(DEV).float().permute(2,0,1)[None]; D,Q=f(d),f(q0); bl=lambda v: torch.cat([G.blur(v[:,i:i+1],sig) for i in range(3)],1); e=.025; r=torch.log((bl(Q)+e)/(bl(D)+e)); r=B.grow((r+4)/8)*8-4; g=X.mean(1,keepdim=True); r=torch.cat([guided(r[:,i:i+1],g,20,.004) for i in range(3)],1); Y=((X+e)*torch.exp(r)-e).clamp(0,1)
    if night:      # lit windows take the shape of the new windows (dark in the day picture)
        l=B.grow(f(lamp)); l=torch.cat([G.blur(l[:,i:i+1],1.8) for i in range(3)],1)*1.7; dark=(G.blur(g,9)-g)/(G.blur((g-G.blur(g,9))**2,9).sqrt()+.02); l=((l-.10)*1.7).clamp(0,1)*(.45+.55*(dark*.9+.35).clamp(0,1.3)); l=torch.cat([G.blur(l[:,i:i+1],.8) for i in range(3)],1)+.25*torch.cat([G.blur(l[:,i:i+1],7) for i in range(3)],1); l=1-(1-l.clamp(0,1))*(1-glow(l.shape[2:],spots).clamp(0,1))
    v=(torch.minimum(Y[:,:1],Y[:,2:])-Y[:,1:2]).clamp(min=0)*(.8 if night else .4); Y=torch.cat([Y[:,:1]-v*.7,Y[:,1:2]+v*.3,Y[:,2:]-v*.7],1).clamp(0,1)
    if not night:      # colours per part and distance as in the original of that time, no blue spots in the evening light
        U=B.grow(f(q)); Y=B.lockcolour(B.tone(Y,U,al,al),U,(al>.9).float(),float(os.environ.get("LOCK",20)),1.); Y=contrast(Y,U,al) if n in ("city/city_background_sunset","derby/derby_background_sunset") and float(os.environ.get("SIDES",.85)) else Y; k=torch.maximum(Y[:,:1],Y[:,1:2])*(1.04 if n in ("city/city_background_sunset","derby/derby_background_sunset") else 9.); Y=torch.cat([Y[:,:2],Y[:,2:]-.8*(Y[:,2:]-k).clamp(min=0)],1).clamp(0,1)
    return Y,al,(l if night else None),B.grow(f(q))
def carry(day,n):
    """evening or night of an area that bgfix.py repaired: the repaired places come from the day picture in this light, the rest stays as the first pass painted it"""
    import bgfix as X_
    Y,al,l,_=relit(day,n)
    if "night" in n:      # nearly black: colours of the night original itself, only the fine structure from the day picture (the ratio of the two goes wild where the day has no blue)
        f_=torch.from_numpy(np.ascontiguousarray(lamps(orig(n))[1])).to(DEV).float().permute(2,0,1)[None]; base=B.grow(torch.cat([G.blur(f_[:,i:i+1],2.5) for i in range(3)],1)); X=T(B.ringed(np.asarray(Image.open(W/f"backdrop4/{day.replace('/','-')}.png")).copy())[...,:3]).permute(2,0,1)[None].mean(1,keepdim=True); d=torch.log(X+.05)-torch.log(G.blur(X,8)+.05); Y=(base*torch.exp(.8*d.clamp(-1,.8))).clamp(0,1)
    Y=Y if l is None else 1-(1-Y)*(1-l); f=B.ringed(np.asarray(Image.open(W/f"backdrop2/{n.replace('/','-')}.png").convert("RGBA")).copy()); from fo2.upscale import bleed
    rgb=T(bleed(f[...,:3],np.where(f[...,3]>=247,255,0).astype(np.uint8))).permute(2,0,1)[None]; _,A0,_,_,M=X_.load(day,False); M=torch.maximum(M,X_.load(day,True)[4]) if X_.C[day].get('edge') else M
    for x0,y0,x1,y1,*_c in X_.C[day].get('plain',[]): M=M.clone(); M[...,y0-6:y1+6,x0-6:x1+6]=1      # signs without letters: as in the day picture
    m=torch.maximum(M,((al-T(f[...,3])[None,None]).abs()>.08).float()); m=G.blur(F.max_pool2d(m,9,1,4),4).clamp(0,1); o=rgb*(1-m)+Y*m; a8=u8(al[0,0]); r=bleed(u8(o[0].permute(1,2,0)),np.where(a8>=247,255,0).astype(np.uint8))
    p=W/"backdrop4"/f"{n.replace('/','-')}.png"; Image.fromarray(B.back(np.dstack([r,a8]))).save(p.with_suffix(".tmp"),format="PNG",compress_level=1); os.replace(p.with_suffix(".tmp"),p); print(n,"carried,",round(100*float((m*al).mean()/al.mean())),"% from the day picture")
if __name__=="__main__":
    if sys.argv[1]=="carry": carry(*sys.argv[2:4]); sys.exit()
    mode,day,n=sys.argv[1:4]; c=B.C[n]; T0=[c["prompt"]]+[r["text"]+", "+c["mood"] for r in c["areas"]]; K.NEG=B.K.NEG+(", daylight, blue sky" if "night" in n else ", noon, blue haze"); p,cn,D=K.load(sorted(set(T0))) if mode not in ('lit','keep') else (0,0,{q:0 for q in T0}); E=[D[q] for q in T0]; B.SKY=np.array(c["sky"]); g0=DEV; DEV=B.DEV="cpu"; _,_,R=B.canvas(day); Y,al,l,Q=relit(day,n); DEV=B.DEV=g0; R=[v.to(DEV) for v in R]; Y,al,Q=(v.to(DEV) for v in (Y,al,Q)); l=l if l is None else l.to(DEV); sk=torch.tensor(B.SKY/255.,device=DEV).float()[None,:,None,None]; src=(Y if l is None else 1-(1-Y)*(1-l)); src=src*al+sk*(1-al); t=n.split("/")[1]; O=W/"free"
    if mode=="lit":
        sk0=torch.tensor([.43,.65,.84],device=DEV)[None,:,None,None]; sv=lambda v,s: Image.fromarray(B.back(u8((v*al+sk0*(1-al))[0].permute(1,2,0)))).save(O/f"{t}_{s}.png",compress_level=1); sv(src,'lit'); sv(Q,'origbig')
    elif mode=="test":
        for x,w in [tuple(map(int,q.split(":"))) for q in sys.argv[4].split(",")]:
            k=lambda v: v[...,x*S:(x+w)*S]; sv=lambda v,s: Image.fromarray(u8(v[0].permute(1,2,0))).save(O/f"{t}_{x}_{s}.png"); sv(k(Q),"orig"); sv(k(src),"lit")
            for q in sys.argv[5].split(","): st,cs,e=map(float,q.split("/")); t0=time.time(); o=B.paint(p,cn,k(src),k(al),E,[k(v) for v in R],st,cs,e,tail=.25); sv(o,q.replace("/","_")); print(n,x,q,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
    else:
        st,cs,e=map(float,(sys.argv[4] if len(sys.argv)>4 and mode=="run" else "0.45/0.6/0.8").split("/")); sd=int(sys.argv[5]) if len(sys.argv)>5 else 1; o=src if mode=="keep" else B.lockcolour(B.paint(p,cn,src,al,E,R,st,cs,e,seed=sd,tail=.25),Y if l is None else src,(al>.9).float(),c.get("lock",20)); a8=(al[0,0].cpu().numpy()*255+.5).astype(np.uint8)
        from fo2.upscale import bleed
        r=u8(o[0].permute(1,2,0)); r=bleed(r,np.where(a8>=247,255,0).astype(np.uint8)); r=B.back(np.dstack([r,a8])); f=W/"backdrop4"/f"{n.replace('/','-')}.png"; Image.fromarray(r).save(f.with_suffix(".tmp"),format="PNG",compress_level=1); os.replace(f.with_suffix(".tmp"),f); print(n,"done")
