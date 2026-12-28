"""Panoramas from old photo montages (city, derby ...): much more freedom than backdrop.py. Shapes are painted ONCE from the day picture; the tile control only holds the layout in the first part of the steps,
large-area colour stays the original's with a wide radius (so see-through buildings are not carried over). The city stands before a plain light sky while it is painted; the new outline (alpha) is then keyed from the painting.
bgfree.py test <area/name> <x>:<w>,... <strength>/<cn>/<cn end>/<lock>,... [seed]"""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw
from scipy import ndimage as nd
import skygen as K
sys.path.insert(0,str(Path.home()/'repos/project-2026-flatout-2-remastered/python'))
from sheet1 import dds, W
G=K.G; DEV=os.environ.get('DEV','cuda'); S=4; CUT=.001953125; SKY=np.array([232.,236.,242.])
K.NEG="transparent, see-through, double exposure, ghosting, overlay, blurry, smooth, out of focus, fog patches, painting, cartoon, text, letters, sign, logo, billboard, watermark, frame, border, cgi render, low quality, jpeg artifacts, pixelated, people"
C=json.loads((W/"bgfree.json").read_text())
ringed=lambda a: (lambda h: np.concatenate([a[i*h:(i+1)*h] for i in range(4)],1))(a.shape[0]//4)
back=lambda a: (lambda w: np.concatenate([a[:,i*w:(i+1)*w] for i in range(4)],0))(a.shape[1]//4)
T=lambda a: torch.from_numpy(a.copy()).to(DEV).float()/255
u8=lambda v: (v.clamp(0,1)*255+.5).byte().cpu().numpy()
class Soft:      # tile control with an end
    def __init__(s,cn,end,tail=0.): s.cn,s.end,s.tail=cn,end,tail
    def __call__(s,z,t,**k): 
        if float(t)<1000*(1-s.end): k["conditioning_scale"]=s.tail
        return s.cn(z,t,**k)
def source(n):
    """ring of the original 256 x 4096 before the plain sky, letters painted over; -> rgb, alpha (0..255 floats)"""
    a,t=n.split("/"); im=np.asarray(dds(W/f"orig/data/tracks/{a}/textures/{t}.dds").convert("RGBA")).astype(np.float32); c=C.get(n,{})
    for x0,y0,x1,y1,*col in c.get("plain",[]):
        if col: im[y0:y1,x0:x1,:3]=np.array(col,np.float32)*(1+.03*np.linspace(1,-1,y1-y0)[:,None,None]); continue
        l=im[y0:y1,x0-2:x0-1,:3]; r=im[y0:y1,min(x1+1,1023):min(x1+2,1024),:3]; q=np.linspace(0,1,x1-x0)[None,:,None]; g=np.random.default_rng(1).normal(0,1.5,(y1-y0,x1-x0,1)); im[y0:y1,x0:x1,:3]=np.median(l,0)[None]*(1-q)+np.median(r,0)[None]*q+g
    r=ringed(im); return r[...,:3],r[...,3]
def grow(v):
    """original ring (1xCx256xW) -> 4x; every strip shows its whole 90 degrees between CUT and 1-CUT, the part the game shows"""
    W0=v.shape[3]; w=W0//4*S; x=((torch.arange(w,device=DEV).float()+.5)/w-CUT)/(1-2*CUT); x=torch.cat([(x+i)/4 for i in range(4)]); q=16; p=F.pad(v,(q,q,0,0),mode="circular"); gx=(x*W0+q)/(W0+2*q)*2-1; h=v.shape[2]*S; gy=(torch.arange(h,device=DEV).float()+.5)/h*2-1
    return F.grid_sample(p,torch.stack(torch.meshgrid(gx,gy,indexing="xy"),-1)[None],mode="bicubic",padding_mode="border",align_corners=False).clamp(0,1)
def canvas(n,soft=.7):
    """-> the picture before the plain sky, the outline, the areas with their own text (each 1x1xHxW), all at 4x"""
    rgb,al=source(n); lab,k=nd.label(np.pad(al>100,((0,0),(8,8)),mode="wrap"),np.ones((3,3))); size=nd.sum(np.ones_like(lab),lab,range(k+1)); size[0]=0; keep=(lab==size.argmax())[:,8:-8]; a=np.where(keep,al,0)/255.      # loose specks above the roofs go
    solid=al>=250; idx=nd.distance_transform_edt(~solid,return_distances=False,return_indices=True); f=np.where(solid[...,None],rgb,rgb[idx[0],idx[1]]); t=lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(DEV).float()
    f=grow(t(f/255.).permute(2,0,1)[None]); a=G.blur(grow(t(a)[None,None]),1.2*S/2); a=((a-.5)*3+.5).clamp(0,1); f=torch.cat([G.blur(f[:,i:i+1],soft*S) for i in range(3)],1) if soft else f; sk=torch.tensor(SKY/255.,device=DEV).float()[None,:,None,None]; R=[]
    for r in C[n].get("areas",[]):
        m=Image.new("L",(rgb.shape[1],rgb.shape[0]),0); d=ImageDraw.Draw(m)
        for g in r["where"]: d.polygon([tuple(q) for q in g],fill=255)
        R.append(grow(t(np.asarray(m)/255.)[None,None]).cpu())
    return f*a+sk*(1-a),a,R
@torch.inference_mode()
def paint(p,cn,up,a,texts,R,strength,cs,end,cfg=6.5,steps=30,seed=1,ctrl=None,pin=12,tail=0.,hold=None):
    """texts[0] everywhere, texts[i] in area R[i-1]; the plain sky further than pin pixels above the outline stays as it is"""
    g=torch.Generator("cuda").manual_seed(seed); enc=lambda x: p.vae.encode(x.half()*2-1).latent_dist.mode()*p.vae.config.scaling_factor; dec=lambda z: p.vae.decode(z.half()/p.vae.config.scaling_factor).sample/2+.5; ctrl=up if ctrl is None else ctrl; cn=Soft(cn,end,tail)
    z0=G.vae_tiled(enc,up,1,8); H,Wd=z0.shape[-2:]; T_=128; ids=torch.tensor([[1024,1024,0,0,1024,1024]]*2,device=DEV,dtype=texts[0][0].dtype); near=F.max_pool2d(F.pad((a>.02).float(),(pin,)*4),2*pin+1,1); sky=(F.max_pool2d(near,8)<.5) if hold is None else (F.max_pool2d(near,8)<.5)|(F.avg_pool2d(hold,8)>.93)      # latents with nothing but sky
    M=[G.blur(F.avg_pool2d(r.to(DEV),8),2.).clamp(0,1) for r in R]; M=[torch.clamp(1-sum(M),min=0)]+M if M else [torch.ones(1,1,H,Wd,device=DEV)]; s_=sum(M); M=[m/s_ for m in M]
    s=p.scheduler; s.set_timesteps(steps,device=DEV); k0=int(round(steps*(1-strength))); ts=s.timesteps[k0:]; s.set_begin_index(k0); nz=torch.randn(z0.shape,generator=g,device=DEV); z=s.add_noise(z0,nz,ts[:1]); rng=np.random.default_rng(seed); nx=-(-Wd//T_)
    for n,t in enumerate(ts):
        rx=int(rng.integers(Wd)); eps=torch.zeros_like(z); cnt=torch.zeros(1,1,H,Wd,device=DEV); yy=torch.arange(H,device=DEV)
        for ix in range(nx):
            xx=(torch.arange(T_,device=DEV)+ix*T_+rx)%Wd; zi=s.scale_model_input(z[:,:,:,xx],t).half(); px=(torch.arange(T_*8,device=DEV)+(ix*T_+rx)*8)%(Wd*8); ci=ctrl[:,:,:,px].half()
            def ask(E):
                e_=torch.cat([q[0] for q in E]); ad={"text_embeds":torch.cat([q[1] for q in E]),"time_ids":ids[:len(E)]}; k=len(E); d,m=cn(zi.repeat(k,1,1,1),t,encoder_hidden_states=e_,controlnet_cond=ci.repeat(k,1,1,1),conditioning_scale=cs,added_cond_kwargs=ad,return_dict=False)
                return p.unet(zi.repeat(k,1,1,1),t,encoder_hidden_states=e_,down_block_additional_residuals=d,mid_block_additional_residual=m,added_cond_kwargs=ad,return_dict=False)[0].float()
            w=[m[:,:,:,xx] for m in M]; I=[i for i in range(len(M)) if float(w[i].max())>.02]; pe,ne,pp,npp=texts[I[0]]; e=ask([(ne,npp),(pe,pp)]); u,c=e[:1],e[1:]*w[I[0]]; tot=w[I[0]].clone()
            for j in range(1,len(I),2): q=I[j:j+2]; e=ask([(texts[i][0],texts[i][2]) for i in q]); c=c+sum(e[l:l+1]*w[i] for l,i in enumerate(q)); tot=tot+sum(w[i] for i in q)
            e=u+cfg*(c/tot.clamp(min=1e-3)-u); G.wrap_add(eps,e,yy,xx); G.wrap_add(cnt,torch.ones_like(e[:,:1]),yy,xx)
        z=s.step(eps/cnt,t,z,return_dict=False)[0]; z=torch.where(sky,s.add_noise(z0,nz,ts[n+1:n+2]) if n+1<len(ts) else z0,z)
    return G.vae_tiled(dec,z,8,1).clamp(0,1)
def lockcolour(o,up,a,r,on=None):
    """large-area colour of the original, measured on the city only (sky left out)"""
    if not r: return o
    m=(a>.9).float(); den=G.blur(m,r*S).clamp(min=.02); out=o.clone()
    for i in range(3): d=(G.blur(up[:,i:i+1]*m,r*S)-G.blur(o[:,i:i+1]*m,r*S))/den; out[:,i:i+1]+=d*(G.blur((a>.5).float(),2).clamp(0,1) if on is None else on)
    return out.clamp(0,1)
def clones(n,X):
    """places that are to be covered with their surroundings (ring px at 4x): x,y,w,h,dx,dy"""
    for x,y,w,h,dx,dy in C[n].get("clone",[]):
        m=torch.zeros_like(X[:,:1]); m[...,y:y+h,x:x+w]=1; m=G.blur(m,6); X=X*(1-m)+torch.roll(X,(-dy,-dx),(2,3))*m
    return X
def texts(n): c=C[n]; return [c["prompt"]]+[r["text"]+", "+c.get("mood","") for r in c.get("areas",[])]
if __name__=="__main__" and sys.argv[1]=="test":
    n=sys.argv[2]; J=[tuple(map(int,q.split(":"))) for q in sys.argv[3].split(",")]; Q=[tuple(map(float,q.split("/"))) for q in sys.argv[4].split(",")]; seed=int(sys.argv[5]) if len(sys.argv)>5 else 1; T0=texts(n); p,cn,D=K.load(sorted(set(T0))); O=W/"free"; O.mkdir(exist_ok=True); t=n.split("/")[1]; U,A,R=canvas(n); E=[D[q] for q in T0]
    for x,w in J:
        c=lambda v: v[...,x*S:(x+w)*S]; up,a,r=c(U),c(A),[c(q) for q in R]; Image.fromarray(u8(up[0].permute(1,2,0))).save(O/f"{t}_{x}_src.png")
        for st,c_,e,l in Q: t0=time.time(); o=lockcolour(paint(p,cn,up,a,E,r,st,c_,e,seed=seed),up,a,l); Image.fromarray(u8(o[0].permute(1,2,0))).save(O/f"{t}_{x}_{st}_{c_}_{e}.png"); print(n,x,st,c_,e,l,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)

def wide(v,r): r=int(r); v=F.max_pool2d(F.pad(v,(r,r,0,0),mode="replicate"),(1,2*r+1),1); return F.max_pool2d(F.pad(v,(0,0,r,r),mode="replicate"),(2*r+1,1),1)
def matte(o,a,sky=SKY,deep=180,faint=.13,haze=.74):
    """outline from the painting itself: difference to the plain sky it was painted before. Sky is what hangs together with the open sky, at most `deep` pixels below the old outline; towers so pale that they are hardly there (`faint`) go"""
    sk=torch.tensor(np.asarray(sky)/255.,device=DEV).float()[None,:,None,None]; far=(a<.01).float(); w=G.blur(far,60).clamp(min=1e-3); base=torch.cat([G.blur(o[:,i:i+1]*far,60)/w for i in range(3)],1); base=torch.where(w>.02,base,sk)      # the sky as it was really painted
    grown=wide; d=(o-base).abs().amax(1,keepdim=True); top=grown(d,5); k=((d-.05)/(.85*top-.05).clamp(min=.05)).clamp(0,1)*((top-faint+.03)/.03).clamp(0,1)
    r=deep
    near=a<.5
    for _ in range(3): near=grown(near.float(),r//3)>.5
    lo=-grown(-G.blur(o,1.).amin(1,keepdim=True),2) if haze else torch.zeros_like(d); pale=((((G.blur(top,1.5)<faint)|(lo>haze))&near)|(a<.01)&(d<.2))[0,0].cpu().numpy(); q=np.pad(pale,((0,0),(64,64)),mode="wrap"); lab,_=nd.label(q); ids=np.unique(lab[40]); open_=np.isin(lab,ids[ids>0])[:,64:-64]; op=grown(torch.from_numpy(open_).to(DEV).float()[None,None],15)
    out=grown((a>.5).float(),24); core=grown(torch.from_numpy(open_).to(DEV).float()[None,None],2); m=(torch.where(op>.5,k,torch.ones_like(k))*out).minimum(1-G.blur(core,1.)*(lo>haze-.06)); inner=1-F.max_pool2d(F.pad((m<.5).float(),(3,)*4),7,1); m=m.maximum(inner); opened=grown(-grown(-m,6),6); return torch.where((opened<.5)&(grown(d,1)<.32)&(op>.5),torch.zeros_like(m),m)      # thin rests of haze beside the roofs go, masts (dark) stay
def tidy(al):
    """no loose specks in the sky, no holes below the outline"""
    m=al[0,0].cpu().numpy(); lab,k=nd.label(m>.3,np.ones((3,3))); size=nd.sum(np.ones_like(lab),lab,range(k+1)); size[0]=0; keep=lab==size.argmax(); m=np.where(nd.binary_dilation(keep,iterations=2),m,0); hole,k=nd.label(m<.7); s=nd.sum(np.ones_like(hole),hole,range(k+1)); big=np.isin(hole,[i for i in range(1,k+1) if s[i]>150000]); return np.where(big,m,np.where(m<.7,1,m))
def tone(o,up,a,A,sx=90,sy=14,top=1.1):
    """colours like the original's at the same height and in the same part of the ring: mean and spread (2x2) of the colour differences are brought to the original's values; brightness only through lockcolour"""
    Yw=torch.tensor([.299,.587,.114],device=DEV)[None,:,None,None]; lo=lambda v: F.avg_pool2d(v,S); m=lo(((a>.9)&(A>.9)).float()); m=(m>.99).float()
    def b(v):
        for s_,d in ((sx,3),(sy,2)):
            r=int(3*s_); k=torch.exp(-.5*(torch.arange(-r,r+1,device=DEV).float()/s_)**2); k=(k/k.sum()).view(1,1,1,-1) if d==3 else (k/k.sum()).view(1,1,-1,1); v=F.conv2d(F.pad(v,(r,r,0,0),mode="circular") if d==3 else F.pad(v,(0,0,r,r)),k)
        return v
    den=b(m).clamp(min=1e-4); c=lambda v: (lambda y: torch.cat([v[:,:1]-y,v[:,2:]-y],1))((v*Yw).sum(1,keepdim=True)); L,N=c(lo(up)),c(lo(o)); mean=lambda v: torch.cat([b(v[:,i:i+1]*m)/den for i in range(v.shape[1])],1); ml,mn=mean(L),mean(N)
    def cov(v,mv): xx=mean(torch.stack([v[:,0]**2,v[:,0]*v[:,1],v[:,1]**2],1)); return xx[:,0]-mv[:,0]**2+4e-6,xx[:,1]-mv[:,0]*mv[:,1],xx[:,2]-mv[:,1]**2+4e-6
    root=lambda p,q,r: (lambda d: (lambda t: ((p+d)/t,q/t,(r+d)/t))((p+r+2*d).clamp(min=1e-9).sqrt()))((p*r-q*q).clamp(min=0).sqrt()); mul=lambda P,Q: (P[0]*Q[0]+P[1]*Q[1],P[0]*Q[1]+P[1]*Q[2],P[1]*Q[0]+P[2]*Q[1],P[1]*Q[1]+P[2]*Q[2])
    So,Sn=cov(L,ml),cov(N,mn); h=root(*Sn); d=(h[0]*h[2]-h[1]**2).clamp(min=1e-8); hi=(h[2]/d,-h[1]/d,h[0]/d); t=mul(h,So); t=(t[0]*h[0]+t[1]*h[1],t[0]*h[1]+t[1]*h[2],t[2]*h[1]+t[3]*h[2]); t=root(*t); t=mul(hi,t); M=(t[0]*hi[0]+t[1]*hi[1],t[0]*hi[1]+t[1]*hi[2],t[2]*hi[1]+t[3]*hi[2])
    big=(M[0]+M[2])/2+(((M[0]-M[2])/2)**2+M[1]**2).sqrt(); g=(top/big.clamp(min=1e-6)).clamp(max=1); M=torch.stack([q*g for q in M],1); u=lambda v: F.interpolate(v,scale_factor=S,mode="bilinear",align_corners=False); M,ml,mn=u(M),u(ml),u(mn)
    y=(o*Yw).sum(1,keepdim=True); x=c(o)-mn; x=torch.cat([M[:,:1]*x[:,:1]+M[:,1:2]*x[:,1:],M[:,1:2]*x[:,:1]+M[:,2:]*x[:,1:]],1)+ml; R,B_=x[:,:1]+y,x[:,1:]+y; Gr=(y-.299*R-.114*B_)/.587; return torch.cat([R,Gr,B_],1).clamp(0,1)
def finish(o,up,a,lock,chroma=True):
    al=tidy(matte(o,a)); A=torch.from_numpy(al.astype(np.float32)).to(DEV)[None,None]; rgb=u8(o[0].permute(1,2,0)); from fo2.upscale import bleed; rgb=bleed(rgb,np.where(nd.binary_erosion(np.pad(al>.6,4,mode='edge'),np.ones((3,3)),iterations=3)[4:-4,4:-4],255,0).astype(np.uint8)); o=T(rgb).permute(2,0,1)[None]; o=lockcolour(o,up,((a>.9)&(A>.9)).float(),lock,1.)
    if chroma: o=lockcolour(tone(o,up,a,A),up,((a>.9)&(A>.9)).float(),lock,1.); o=tone(o,up,a,A); v=(torch.minimum(o[:,:1],o[:,2:])-o[:,1:2]).clamp(min=0)*.7; o=torch.cat([o[:,:1]-v*.7,o[:,1:2]+v*.3,o[:,2:]-v*.7],1); o=torch.cat([o[:,:2],o[:,2:]-.6*(o[:,2:]-1.12*torch.maximum(o[:,:1],o[:,1:2])).clamp(min=0)],1).clamp(0,1)
    return o,al
if __name__=="__main__" and sys.argv[1]=="run":      # run <area/name> <seed> ...   -> free/ring_<name>_<seed>.png (as painted) ; post <area/name> <seed> -> backdrop4/<area>-<name>.png
    n=sys.argv[2]; T0=texts(n); p,cn,D=K.load(sorted(set(T0))); O=W/"free"; O.mkdir(exist_ok=True); t=n.split("/")[1]; U,A,R=canvas(n); E=[D[q] for q in T0]; st,c_,e=C[n]["set"]
    for sd in sys.argv[3:]: t0=time.time(); o=paint(p,cn,U,A,E,R,st,c_,e,seed=int(sd)); Image.fromarray(u8(o[0].permute(1,2,0))).save(O/f"ring_{t}_{sd}.png",compress_level=1); print(n,sd,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
if __name__=="__main__" and sys.argv[1]=="post":
    n,sd=sys.argv[2:4]; t=n.split("/")[1]; U,A,R=canvas(n); o,al=finish(clones(n,T(np.asarray(Image.open(W/"free"/f"ring_{t}_{sd}.png"))).permute(2,0,1)[None]),U,A,C[n]["lock"]); r=back(np.dstack([u8(o[0].permute(1,2,0)),(al*255+.5).astype(np.uint8)])); d=W/"backdrop4"; d.mkdir(exist_ok=True); f=d/f"{n.replace('/','-')}.png"; Image.fromarray(r).save(f.with_suffix(".tmp"),format="PNG",compress_level=1); os.replace(f.with_suffix(".tmp"),f); print(n,sd,"covered",round(100*float(A.mean()),2),"->",round(100*float(al.mean()),2),"%")
if __name__=="__main__" and sys.argv[1] in ("again","againtest"):      # again <area/name> <seed> <st/cn/e> -> second pass over the painted ring, led by a sharpened copy of itself (parts came out like out of focus): ring_<name>_<seed>b.png ; againtest ... <x>:<w>,...
    n,sd=sys.argv[2:4]; T0=[q+", everything in focus from near to far, crisp edges" for q in texts(n)]; p,cn,D=K.load(sorted(set(T0))); t=n.split("/")[1]; O=W/"free"; U,A,R=canvas(n); E=[D[q] for q in T0]; X=T(np.asarray(Image.open(O/f"ring_{t}_{sd}.png"))).permute(2,0,1)[None]; X=clones(n,X); bl=lambda v,s: torch.cat([G.blur(v[:,i:i+1],s) for i in range(3)],1); X=(X+(X-bl(X,2.5))*1.4).clamp(0,1)
    for q in sys.argv[4].split(","):
        st,c_,e=map(float,q.split("/")); J=[tuple(map(int,v.split(":"))) for v in sys.argv[5].split(",")] if sys.argv[1]=="againtest" else [(0,4096)]
        for x,w in J:
            c=lambda v: v[...,x*S:(x+w)*S]; t0=time.time(); k=C[n].get("sharp") if w==4096 else None; H_=torch.zeros_like(A)
            if k: H_[...,k[0]*S:k[1]*S]=1      # this part is sharp already and stays
            o=paint(p,cn,c(X),c(A),E,[c(r) for r in R],st,c_,e,seed=int(sd)+10,hold=c(H_) if k else None); o=o.cpu(); h_=G.blur(H_,6).cpu() if k else 0; o=o*(1-h_)+T(np.asarray(Image.open(O/f"ring_{t}_{sd}.png"))).permute(2,0,1)[None].cpu()*h_ if k else o; Image.fromarray(u8(o[0].permute(1,2,0))).save(O/(f"ring_{t}_{sd}b.png" if w==4096 else f"{t}_{x}_b{st}_{c_}.png"),compress_level=1); print("again",n,x,q,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)

if __name__=="__main__" and sys.argv[1]=="local":      # local <area/name> <ring, e.g. 2b> <new ring> <x0>:<x1>:<y0> <st/cn/e> [words]  -> only this part of the ring (original px) is painted again, sharper
    n,a_,b_=sys.argv[2:5]; x0,x1,y0=map(int,sys.argv[5].split(":")); st,c_,e=map(float,sys.argv[6].split("/")); more=sys.argv[7] if len(sys.argv)>7 else "sharp concrete office building, crisp rows of windows, everything in focus"; T0=[texts(n)[0]+", "+more]; p,cn,D=K.load(T0); t=n.split("/")[1]; O=W/"free"; _,A,_=canvas(n); X=T(np.asarray(Image.open(O/f"ring_{t}_{a_}.png"))).permute(2,0,1)[None]; w=512; l=max(0,min(4096-w,(x0+x1)//2-w//2)); c=lambda v: v[...,l*S:(l+w)*S]
    M=torch.zeros_like(A); M[...,y0*S:,x0*S:x1*S]=1; bl=lambda v,q: torch.cat([G.blur(v[:,i:i+1],q) for i in range(3)],1); Y=c(X); g=(Y+(Y-bl(Y,3))*2.2).clamp(0,1); o=paint(p,cn,g,c(A),[D[T0[0]]],[],st,c_,e,seed=5,hold=1-c(M)); m=G.blur(c(M),5); Y=Y*(1-m)+o*m; X=X.clone(); X[...,l*S:(l+w)*S]=Y; Image.fromarray(u8(X[0].permute(1,2,0))).save(O/f"ring_{t}_{b_}.png",compress_level=1); Image.fromarray(u8(Y[0].permute(1,2,0))).save(O/f"local_{t}_{b_}.png"); print("local",n,sys.argv[5:7],f"{torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
