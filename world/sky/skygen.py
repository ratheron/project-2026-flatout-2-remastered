"""Skies for the cube sky boxes, 4x, with the SDXL + tile ControlNet method of the ground textures.
The four side faces (l f r b) are painted as ONE closed ring, so there is no edge between them; above it the top face is
projected into the ring's planes as context. The top face is painted afterwards, on a larger canvas whose margin is the
finished ring (held fixed while it paints), so the clouds run on across the edge. Last the edge texels of both sides are
made equal and the small difference fades out.
usage: skygen.py test|run name ...      (memory: about 9.5 GB, text encoders leave the GPU after the prompt)"""
import sys, time, json, gc, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path.home()/"fo2work/gen"))
import gen_sdxl as G
import os
if os.environ.get("GPUCAP"): torch.cuda.set_per_process_memory_fraction(int(os.environ["GPUCAP"])*2**20/torch.cuda.get_device_properties(0).total_memory)      # never more than this, other jobs share the card
from sheet1 import dds, W
NEG="blurry, out of focus, painting, cartoon, text, watermark, frame, border, cgi render, low quality, jpeg artifacts, film grain, noise, birds, airplane, trees, buildings, mountains, ground, people"
P=json.loads((Path(__file__).parent/"skies.json").read_text()) if (Path(__file__).parent/"skies.json").exists() else {}
SIDES="lfrb"; S=4
def source(t,k): f=W/f"src2/{t}_{k}.png"; return Image.open(f) if f.exists() else dds(W/f"orig/data/global/skybox/{t}_{k}.dds")      # src2: a sky with a small original goes through twice
def face(t,k): return torch.from_numpy(np.asarray(source(t,k).convert("RGB")).copy()).cuda().float().permute(2,0,1)[None]/255
def samp(img,x,y):   # x,y in -1..1 (edges of the picture)
    return F.grid_sample(img,torch.stack([x,y],-1)[None],mode="bicubic",padding_mode="border",align_corners=False).clamp(0,1)
def lin(n,a,b): return a+(b-a)*(torch.arange(n,device="cuda").float()+.5)/n
def u_from_dir(s,x,e):
    """top face coordinates of the point where the plane of side s is left at height e>1 (x across the side, both in face units)"""
    p,q=x/e,1/e
    return {"f":(p,q),"b":(-p,-q),"l":(-q,p),"r":(q,-p)}[s]
def ring(F_): return torch.cat([F_[k] for k in SIDES],3)
def ring_canvas(F_,U,pt,pb):
    """ring with pt rows from the top face above it and pb mirrored rows below"""
    n=F_["l"].shape[3]; h=n//2; top=[]
    e=1+(pt-torch.arange(pt,device="cuda").float()-.5)*2/n
    for s in SIDES: x=lin(n,-1,1); X,E=x[None].expand(pt,n),e[:,None].expand(pt,n); top.append(samp(U,*u_from_dir(s,X,E)))
    R=ring(F_); return torch.cat([torch.cat(top,3),R,R[:,:,-pb:].flip(2)],2)
def top_canvas(U,R,m):
    """top face with a margin of m texels taken from the ring R (same scale), projected into the plane of the top face"""
    n=U.shape[3]; N=n+2*m; h=R.shape[2]; c=lin(N,-N/n,N/n); X,Y=c[None].expand(N,N),c[:,None].expand(N,N); d=torch.maximum(X.abs(),Y.abs()).clamp(min=1.)
    # which side: f at the bottom (y=+1), b at the top, l left, r right
    f=(Y>=X.abs())&(Y>1); b=(-Y>=X.abs())&(Y<-1); r=(X>Y.abs())&(X>1); l=(-X>Y.abs())&(X<-1)
    ax=torch.where(f,X/d,torch.where(b,-X/d,torch.where(l,Y/d,-Y/d))); i=f*1.+r*2.+b*3.     # place across the side, number of the side
    rx=(i+(ax+1)/2)/4*2-1; ry=(1-1/d)*2-1                                                    # height 1/d of the side = row (1-1/d) of the ring
    M=(d>1)[None,None]; side=samp(torch.cat([R[...,-8:],R,R[...,:8]],3),rx*R.shape[3]/(R.shape[3]+16),ry)
    cen=torch.zeros_like(side); cen[:,:,m:m+n,m:m+n]=U; return torch.where(M,side,cen),M.float()
def smooth_src(x,k=1.0):
    """takes the DXT1 block and colour steps out of flat sky, keeps edges of clouds (guided by itself)"""
    b=lambda v,r: F.avg_pool2d(F.pad(v,(r,)*4,mode="reflect"),2*r+1,1); r=3; eps=(k*3./255)**2; m=b(x,r); v=b(x*x,r)-m*m; a=v/(v+eps); return (b(a,r)*x+b(m*(1-a),r)).clamp(0,1)
@torch.inference_mode()
def paint(p,cn,src,prompt,strength,cn_scale,cfg=5.,steps=30,seed=1,wrapx=True,known=None,mask=None,lock=3.,first=None):
    """src: 1x3xHxW at the original size, x closed if wrapx (else the caller gives a margin). known/mask: picture at 4x that must stay where mask=1"""
    g=torch.Generator("cuda").manual_seed(seed); H0,W0=src.shape[-2:]; q=16
    sp=F.pad(F.pad(src,(q,q,0,0),mode="circular" if wrapx else "reflect"),(0,0,q,q),mode="reflect")
    up=F.interpolate(sp,scale_factor=S,mode="bicubic",align_corners=False)[...,q*S:-q*S,q*S:-q*S].clamp(0,1)
    if known is not None: known,mask=known.cuda(),mask.cuda(); up=torch.where(mask>0,known,up); known=1      # they wait in main memory
    enc=lambda x: p.vae.encode(x.half()*2-1).latent_dist.mode()*p.vae.config.scaling_factor; dec=lambda z: p.vae.decode(z.half()/p.vae.config.scaling_factor).sample/2+.5
    z0=G.vae_tiled(enc,up if first is None else first,1,8); H,Wd=z0.shape[-2:]; kz=G.vae_tiled(enc,up,1,8) if known is not None else None; km=F.interpolate(mask,scale_factor=1/8,mode="area")>.999 if known is not None else None; mask=None
    pe,ne,pp,npp=prompt; emb=torch.cat([ne,pe]); pool=torch.cat([npp,pp]); T=128; ids=torch.tensor([[1024,1024,0,0,1024,1024]]*2,device="cuda",dtype=emb.dtype)
    s=p.scheduler; s.set_timesteps(steps,device="cuda"); k0=int(steps*(1-strength)); ts=s.timesteps[k0:]; s.set_begin_index(k0)
    nz=torch.randn(z0.shape,generator=g,device="cuda"); z=s.add_noise(z0,nz,ts[:1]); rng=np.random.default_rng(seed); ny,nx=-(-H//T),-(-Wd//T)
    for n,t in enumerate(ts):
        ry,rx=int(rng.integers(H)),int(rng.integers(Wd)); eps=torch.zeros_like(z); cnt=torch.zeros(1,1,H,Wd,device="cuda")
        for iy in range(ny):
            for ix in range(nx):
                yy=(torch.arange(T,device="cuda")+iy*T+ry)%H; xx=(torch.arange(T,device="cuda")+ix*T+rx)%Wd; zi=s.scale_model_input(z[:,:,yy][:,:,:,xx],t).repeat(2,1,1,1).half()
                py=(torch.arange(T*8,device="cuda")+(iy*T+ry)*8)%(H*8); px=(torch.arange(T*8,device="cuda")+(ix*T+rx)*8)%(Wd*8); ci=up[:,:,py][:,:,:,px].repeat(2,1,1,1).half(); ad={"text_embeds":pool,"time_ids":ids}
                d,m=cn(zi,t,encoder_hidden_states=emb,controlnet_cond=ci,conditioning_scale=cn_scale,added_cond_kwargs=ad,return_dict=False)
                e=p.unet(zi,t,encoder_hidden_states=emb,down_block_additional_residuals=d,mid_block_additional_residual=m,added_cond_kwargs=ad,return_dict=False)[0].float(); e=e[:1]+cfg*(e[1:]-e[:1]); G.wrap_add(eps,e,yy,xx); G.wrap_add(cnt,torch.ones_like(e[:,:1]),yy,xx)
        z=s.step(eps/cnt,t,z,return_dict=False)[0]
        if kz is not None: z=torch.where(km,s.add_noise(kz,nz,ts[n+1:n+2]) if n+1<len(ts) else kz,z)
    o=G.vae_tiled(dec,z,8,1).clamp(0,1)
    for m in OFF: m.to("cpu")
    torch.cuda.empty_cache()
    if lock:      # colour and brightness of large areas are the original's
        for c in range(3): d=G.blur(up[:,c:c+1],lock*S); d-=G.blur(o[:,c:c+1],lock*S); o[:,c:c+1]+=d
        d=None
    o=o.clamp(0,1); torch.cuda.empty_cache()
    for m in OFF: m.to("cuda")
    return o
def edge_fix(A,B,depth=96):
    """A, B: 1x3xDxN strips, row 0 = the shared edge. Both get the mean there; the difference fades out and gets softer with the distance"""
    D=(B[:,:,0]-A[:,:,0])/2; out=[]
    for X,s in((A,1.),(B,-1.)):
        X=X.clone(); 
        for d in range(depth):
            w=(1-d/depth)**2; c=D
            if d>0: r=min(d,40); c=F.avg_pool1d(F.pad(D,(r,r),mode="replicate"),2*r+1,1)*.5+F.avg_pool1d(F.pad(D,(r//2,r//2),mode="replicate"),2*(r//2)+1,1)*.5 if r>1 else D
            X[:,:,d]+=s*w*c
        out.append(X.clamp(0,1))
    return out
def views(U):   # the strips of the top face, turned so that row 0 is the edge and columns run like the side's
    return {"f":(lambda u:u.flip(2),lambda x:x.flip(2)),"b":(lambda u:u.flip(3),lambda x:x.flip(3)),"l":(lambda u:u.transpose(2,3),lambda x:x.transpose(2,3)),"r":(lambda u:u.transpose(2,3).flip(3).flip(2),lambda x:x.flip(2).flip(3).transpose(2,3))}
def seams(F_,U):
    """mean step across every edge against the mean step between neighbouring rows beside it (1 = no seam)"""
    R={}; g=lambda a,b: float((a-b).abs().mean()*255)
    for a,b in zip(SIDES,SIDES[1:]+SIDES[0]): R[a+b]=(g(F_[a][...,-1],F_[b][...,0]),(g(F_[a][...,-1],F_[a][...,-2])+g(F_[b][...,1],F_[b][...,0]))/2)
    V=views(U)
    for k in SIDES: u=V[k][0](U); R[k+"u"]=(g(F_[k][:,:,0],u[:,:,0]),(g(F_[k][:,:,0],F_[k][:,:,1])+g(u[:,:,0],u[:,:,1]))/2)
    return R
OFF=[]; _vt=G.vae_tiled
def away():
    for m in OFF: m.to("cpu")
    gc.collect(); torch.cuda.empty_cache()
def vae_alone(*a,**k):      # UNet and ControlNet leave the card while the VAE works: lower peak, same result
    for m in OFF: m.to("cpu")
    torch.cuda.empty_cache(); r=_vt(*a,**k); torch.cuda.empty_cache()
    for m in OFF: m.to("cuda")
    return r
G.vae_tiled=vae_alone
def load(texts):
    """prompts first, then the text encoders go and only UNet, ControlNet and VAE come to the GPU"""
    from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    vae=AutoencoderKL.from_pretrained(G.M/"vae-fix",torch_dtype=torch.float16,use_safetensors=True); p=StableDiffusionXLPipeline.from_pretrained(G.M/"realvis",vae=vae,torch_dtype=torch.float16,variant="fp16",use_safetensors=True)
    p.text_encoder.to("cuda"); p.text_encoder_2.to("cuda"); D=prompts(p,texts); p.unet.to("cuda"); p.vae.to("cuda"); cn=ControlNetModel.from_pretrained(G.M/"cn-tile",torch_dtype=torch.float16,use_safetensors=True).to("cuda")
    p.scheduler=DPMSolverMultistepScheduler.from_config(p.scheduler.config,use_karras_sigmas=True,algorithm_type="dpmsolver++"); OFF[:]=[p.unet,cn]; return p,cn,D
@torch.inference_mode()      # without it the prompts keep the text encoders on the card (autograd graph)
def prompts(p,L):
    D={t:p.encode_prompt(t,negative_prompt=NEG,device="cuda",do_classifier_free_guidance=True) for t in L}; p.text_encoder=None; p.text_encoder_2=None; gc.collect(); torch.cuda.empty_cache(); return D
def sky(p,cn,t,pr,strength,cs,out,seed=1):
    away(); F_={k:smooth_src(face(t,k)) for k in SIDES}; U=smooth_src(face(t,"u")); n=U.shape[3]; pt,pb=96,32; t0=time.time(); keep=out/f"{t}.ring.npy"; out.mkdir(parents=True,exist_ok=True)
    if keep.exists(): R=torch.from_numpy(np.load(keep)).cuda().float()
    else: R=paint(p,cn,ring_canvas(F_,U,pt,pb),pr,strength,cs,steps=24,seed=seed,wrapx=True)[:,:,pt*S:-pb*S]; np.save(keep,R.half().cpu().numpy())
    away()
    m=128 if n>=1024 else 64; src,_=top_canvas(U,ring(F_),m); known,M=top_canvas(torch.zeros(1,3,n*S,n*S,device="cuda"),R,m*S); known,M,R=known.cpu(),M.cpu(),R.cpu(); torch.cuda.empty_cache(); O=paint(p,cn,src,pr,strength,cs,steps=24,seed=seed+1,wrapx=False,known=known,mask=M)[:,:,m*S:-m*S,m*S:-m*S].clone(); known=M=None; away(); R=R.cuda()
    N=n*S; f={k:R[...,i*N:(i+1)*N].clone() for i,k in enumerate(SIDES)}; V=views(O); raw=seams(f,O)
    for k in SIDES:
        a,b=edge_fix(f[k][:,:,:96],V[k][0](O)[:,:,:96]); f[k][:,:,:96]=a; u=V[k][0](O).clone(); u[:,:,:96]=b; O=V[k][1](u)
    f["u"]=O; out.mkdir(parents=True,exist_ok=True)
    for k,v in f.items(): Image.fromarray((v[0].clamp(0,1).permute(1,2,0)*255+.5).byte().cpu().numpy()).save(out/f"{t}_{k}.png",compress_level=1)
    keep.unlink()
    fin=seams({k:f[k] for k in SIDES},O); org=seams({k:face(t,k) for k in SIDES},face(t,"u"))
    print(t,f"{time.time()-t0:.0f} s, {torch.cuda.max_memory_allocated()/2**30:.1f} GB; step across the edge / beside it: "+", ".join(f"{k} {fin[k][0]:.2f}/{fin[k][1]:.2f} (before the edge fix {raw[k][0]:.2f}, original {org[k][0]:.2f}/{org[k][1]:.2f})" for k in fin),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="test":      # a piece of the ring with several settings
        J=[("arena_day",(1400,0,512,512)),("sunset8",(1100,0,512,512)),("city_sunset",(2100,0,512,512))]; p,cn,D=load([P[t]["prompt"] for t,_ in J]); o=W/"test"; o.mkdir(exist_ok=True)
        for t,(x,y,w,h) in J:
            r=ring({k:smooth_src(face(t,k)) for k in SIDES})[:,:,y:y+h,x:x+w]; c0=ring({k:face(t,k) for k in SIDES})[:,:,y:y+h,x:x+w]; sv=lambda v,n: Image.fromarray((v[0].clamp(0,1).permute(1,2,0)*255+.5).byte().cpu().numpy()).save(o/f"{t}_{n}.png")
            sv(F.interpolate(c0,scale_factor=4,mode="bicubic"),"orig")
            for a,b in((.45,.6),(.6,.6),(.75,.5)): t1=time.time(); sv(paint(p,cn,r,D[P[t]["prompt"]],a,b,wrapx=False),f"{a}_{b}"); print(t,a,b,f"{time.time()-t1:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
    else:
        N=[t for t in (sys.argv[2:] or list(P)) if not (W/f"sky/{t}_u.png").exists()]; p,cn,D=load(sorted({P[t]["prompt"] for t in N}))
        for t in N: sky(p,cn,t,D[P[t]["prompt"]],P[t].get("strength",.75),P[t].get("cn",.5),W/"sky",P[t].get("seed",1))
