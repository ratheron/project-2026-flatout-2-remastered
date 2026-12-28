"""Menu pictures as photographs: SDXL (RealVisXL) img2img with the union ControlNet (depth, blurred tile). Library, used by the job scripts.
Picture tensors are 1x3xHxW, 0..1. The painted source gives layout, shapes and large-area colour; its brush strokes are taken out before it is shown to the model."""
import os, sys, gc, json, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path.home()/"fo2work/gen"))
import gen_sdxl as G
if os.environ.get("GPUCAP"): torch.cuda.set_per_process_memory_fraction(int(os.environ["GPUCAP"])*2**20/torch.cuda.get_device_properties(0).total_memory)
W=Path.home()/"fo2work/menu26"; Image.MAX_IMAGE_PIXELS=None
NEG="painting, illustration, drawing, concept art, digital art, airbrush, hdr, oversaturated, halo, glow, bloom, cgi, 3d render, video game screenshot, plastic, waxy, smeared, brush strokes, text, letters, watermark, logo, lens flare, low quality, jpeg artifacts"
DEPTH,SOFT,LINE,TILE=1,2,3,6
def rd(f): return torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).copy()).cuda().float().permute(2,0,1)[None]/255
def wr(x,f,**k): Image.fromarray((x[0].clamp(0,1).permute(1,2,0)*255+.5).byte().cpu().numpy()).save(f,**k)
def gauss(x,s):      # mirrored edges
    if s<=0: return x
    r=min(int(3*s+.5),min(x.shape[-2:])-1); t=torch.arange(-r,r+1,device=x.device,dtype=x.dtype); k=torch.exp(-t*t/(2*s*s)); k/=k.sum(); c=x.shape[1]
    x=F.conv2d(F.pad(x,(r,r,0,0),mode="reflect"),k.view(1,1,1,-1).repeat(c,1,1,1),groups=c); return F.conv2d(F.pad(x,(0,0,r,r),mode="reflect"),k.view(1,1,-1,1).repeat(c,1,1,1),groups=c)
def size(x,h,w): return F.interpolate(x,size=(h,w),mode="bicubic",antialias=True,align_corners=False).clamp(0,1)
Y=lambda x: (x*torch.tensor([.299,.587,.114],device=x.device)[None,:,None,None]).sum(1,keepdim=True)
def guided(I,p,r,eps):
    b=lambda v: F.avg_pool2d(F.pad(v,(r,)*4,mode="reflect"),2*r+1,1); mI,mp=b(I),b(p); a=(b(I*p)-mI*mp)/(b(I*I)-mI*mI+eps); return b(a)*I+b(mp-a*mI)
def dehdr(x,local=.6,sat=.8,curve=.35,r=48):
    """takes the HDR look out: less contrast in the middle sizes (the halos), a little more over the whole picture, calmer colours"""
    y=Y(x); base=y
    for _ in range(2): base=guided(base,base,r,.01)
    d=y-base; m=base.mean(); s=lambda t: t+curve*t*(1-t)*(2*t-1)*2; n=(s(base)+d*local).clamp(0.002,1); c=x-y; k=(n/y.clamp(min=.02)).clamp(.4,1.6); return (n+c*k*sat).clamp(0,1)
def polys(L,h,w,soft=6.,ref=2000):
    m=Image.new("L",(w,h),0); d=ImageDraw.Draw(m); k=w/ref
    for g in L: d.polygon([(a*k,b*k) for a,b in g],fill=255)
    return gauss(torch.from_numpy(np.asarray(m).copy()).cuda().float()[None,None]/255,soft*k).clamp(0,1)
class Gen:
    def __init__(s,texts,neg=NEG):
        from diffusers import AutoencoderKL, ControlNetUnionModel, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
        vae=AutoencoderKL.from_pretrained(G.M/"vae-fix",torch_dtype=torch.float16,use_safetensors=True); p=StableDiffusionXLPipeline.from_pretrained(G.M/"realvis",vae=vae,torch_dtype=torch.float16,variant="fp16",use_safetensors=True)
        p.text_encoder.to("cuda"); p.text_encoder_2.to("cuda")
        with torch.inference_mode(): s.D={t:p.encode_prompt(t,negative_prompt=neg,device="cuda",do_classifier_free_guidance=True) for t in sorted(set(texts))}
        p.text_encoder=None; p.text_encoder_2=None; gc.collect(); torch.cuda.empty_cache(); p.unet.to("cuda"); p.vae.to("cuda")
        s.cn=ControlNetUnionModel.from_single_file(str(W/"models/cn-union/diffusion_pytorch_model_promax.safetensors"),config=str(W/"models/cn-union"),torch_dtype=torch.float16) if False else s.union(ControlNetUnionModel)
        p.scheduler=DPMSolverMultistepScheduler.from_config(p.scheduler.config,use_karras_sigmas=True,algorithm_type="dpmsolver++"); s.p=p
    @staticmethod
    def union(C):
        from safetensors.torch import load_file
        c=json.loads((W/"models/cn-union/config_promax.json").read_text()); c={k:v for k,v in c.items() if not k.startswith("_")}; m=C.from_config(c); sd=load_file(str(W/"models/cn-union/diffusion_pytorch_model_promax.safetensors")); r=m.load_state_dict(sd,strict=False); print("union:",len(r.missing_keys),"missing",len(r.unexpected_keys),"unexpected",flush=True); return m.half().eval().to("cuda")
    @torch.inference_mode()
    def paint(s,img,conds,texts,masks,strength,cfg=5.,steps=30,seed=1,tile=None,smap=None,tail=0.,sizes=(2048,2048),cmap=None):
        """img: start picture; conds: {type:(picture,scale,end)}; texts[0] everywhere else, texts[i] where masks[i-1]; smap: 1x1xHxW factor on the strength (0..1), pixels join in later; cmap: 1x1xHxW factor on the control (0 = painted freely)
        tile: None = one piece, else latents per tile, the grid moves every step"""
        p,cn=s.p,s.cn; enc=lambda x: p.vae.encode(x.half()*2-1).latent_dist.mode()*p.vae.config.scaling_factor; dec=lambda z: p.vae.decode(z.half()/p.vae.config.scaling_factor).sample/2+.5
        g=torch.Generator("cuda").manual_seed(seed); H0,W0=img.shape[-2:]; H,Wd=H0//8,W0//8; one=H*Wd<=128*256 and tile is None; z0=enc(img).float() if H0*W0<=1.8e6 else G.vae_tiled(enc,img,1,8)
        E=[s.D[t] for t in texts]; M=[gauss(F.interpolate(m,size=(H,Wd),mode="area"),1.5).clamp(0,1) for m in masks]; 
        for i in range(len(M)):
            for j in range(i+1,len(M)): M[i]=M[i]*(1-M[j])      # a later area lies on top of the earlier ones
        M=[torch.clamp(1-sum(M),min=0)]+M if M else [torch.ones(1,1,H,Wd,device="cuda")]; q=sum(M); M=[m/q for m in M]
        sc=p.scheduler; sc.set_timesteps(steps,device="cuda"); k0=int(round(steps*(1-strength))); ts=sc.timesteps[k0:]; sc.set_begin_index(k0); nz=torch.randn(z0.shape,generator=g,device="cuda"); z=sc.add_noise(z0,nz,ts[:1])
        sm=F.interpolate(smap,size=(H,Wd),mode="area") if smap is not None else None; cm=F.interpolate(cmap,size=(H,Wd),mode="area") if cmap is not None else None; rng=np.random.default_rng(seed); th=H if one else tile; tw=Wd if one else tile; ny,nx=-(-H//th),-(-Wd//tw)
        ids=torch.tensor([[sizes[0],sizes[1],0,0,th*8,tw*8]]*2,device="cuda",dtype=E[0][0].dtype); typ=sorted(conds); ct=torch.zeros(1,8,device="cuda",dtype=torch.float16); ct[0,typ]=1
        for n,t in enumerate(ts):
            fr=1-float(t)/1000; w8=[conds[k][1]*(1. if fr<conds[k][2] else tail) for k in typ]; use=bool(w8) and max(w8)>0
            if sm is not None:      # areas with less strength stay the (noised) source until their time comes
                late=sm<(len(ts)-n)/len(ts)-1e-4; z=torch.where(late,sc.add_noise(z0,nz,ts[n:n+1]),z)
            ry,rx=(0,0) if one else (int(rng.integers(th)),int(rng.integers(tw))); eps=torch.zeros_like(z); cnt=torch.zeros(1,1,H,Wd,device="cuda")
            Ys=[0] if one else sorted({min(max(i*th-ry,0),H-th) for i in range(ny+1)}); Xs=[0] if one else sorted({min(max(i*tw-rx,0),Wd-tw) for i in range(nx+1)})
            for y in Ys:
                for x in Xs:
                    zi=sc.scale_model_input(z[:,:,y:y+th,x:x+tw],t).half(); ci=[conds[k][0][:,:,y*8:(y+th)*8,x*8:(x+tw)*8].half() for k in typ]
                    def ask(Q):
                        k=len(Q); e_=torch.cat([a[0] for a in Q]); ad={"text_embeds":torch.cat([a[1] for a in Q]),"time_ids":ids[:1].repeat(k,1)}; zz=zi.repeat(k,1,1,1); d=m=None
                        if use: d,m=cn(zz,t,encoder_hidden_states=e_,controlnet_cond=[c.repeat(k,1,1,1) for c in ci],control_type=ct.repeat(k,1),control_type_idx=typ,conditioning_scale=w8,added_cond_kwargs=ad,return_dict=False)
                        if use and cm is not None: q_=cm[:,:,y:y+th,x:x+tw]; f_=lambda v: v*F.interpolate(q_,size=v.shape[-2:],mode="area").half(); d=[f_(v) for v in d]; m=f_(m)
                        return p.unet(zz,t,encoder_hidden_states=e_,down_block_additional_residuals=d,mid_block_additional_residual=m,added_cond_kwargs=ad,return_dict=False)[0].float()
                    w=[m[:,:,y:y+th,x:x+tw] for m in M]; I=[i for i in range(len(M)) if float(w[i].max())>.02]; e=ask([(E[I[0]][1],E[I[0]][3]),(E[I[0]][0],E[I[0]][2])]); u,c=e[:1],e[1:]*w[I[0]]; tot=w[I[0]].clone()
                    for j in range(1,len(I),2): v=I[j:j+2]; e=ask([(E[i][0],E[i][2]) for i in v]); c=c+sum(e[l:l+1]*w[i] for l,i in enumerate(v)); tot=tot+sum(w[i] for i in v)
                    e=u+cfg*(c/tot.clamp(min=1e-3)-u); a=torch.hann_window(th+2,device="cuda")[1:-1][:,None]*torch.hann_window(tw+2,device="cuda")[1:-1][None]+.02 if not one else torch.ones(th,tw,device="cuda"); eps[:,:,y:y+th,x:x+tw]+=e*a; cnt[:,:,y:y+th,x:x+tw]+=a
            z=sc.step(eps/cnt,t,z,return_dict=False)[0]
        return (dec(z).float() if H0*W0<=1.8e6 else G.vae_tiled(dec,z,8,1)).clamp(0,1)
@torch.inference_mode()
def depth(x):
    """relative depth (white = near), 1x3xHxW at the size of x"""
    from transformers import AutoModelForDepthEstimation
    d=next((Path.home()/".cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Base-hf/snapshots").iterdir()); m=AutoModelForDepthEstimation.from_pretrained(d,use_safetensors=True).cuda().eval(); h,w=x.shape[-2:]; k=770/h; a=size(x,770,int(round(w*k/14))*14)
    n=(a-torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None])/torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]; o=m(pixel_values=n).predicted_depth[None]; o=F.interpolate(o,size=(h,w),mode="bicubic",align_corners=False); o=(o-o.min())/(o.max()-o.min()); del m; gc.collect(); torch.cuda.empty_cache(); return o.clamp(0,1).repeat(1,3,1,1)
def lock(o,ref,r):      # large-area colour and light of ref
    return (o-gauss(o,r)+gauss(ref,r)).clamp(0,1)

def dusty(x,blue=.45,haze=.10):
    """light of the 2006 picture: pale grey blue sky, warm dust in the air"""
    y=Y(x); b=((x[:,2:3]-x[:,0:1])/.25).clamp(0,1); c=(x-y)*(1-(1-blue)*b); o=y*(1-.06*b)+c; w=torch.tensor([1.03,1.,.94],device=x.device)[None,:,None,None]; o=o*(b+(1-b)*w); d=torch.tensor([.80,.72,.60],device=x.device)[None,:,None,None]; return (o*(1-haze)+d*haze).clamp(0,1)
