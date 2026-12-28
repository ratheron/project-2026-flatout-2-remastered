"""gen_sdxl.generate for a picture that is already big (img2img, no wrap), with tiles in batches and calm tiles left out (they keep the input exactly)."""
import sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0,str(Path.home()/"fo2work/gen")); import gen_sdxl as G
@torch.inference_mode()
def generate(p,cn,rgb,prompt,strength=.65,cn_scale=.55,cfg=6.,steps=30,seed=1,lock=8.,neg=None,active=None,bs=4):
    """active: HxW bool in pixels of rgb, True where SDXL is wanted"""
    g=torch.Generator("cuda").manual_seed(seed); pad=32; src=torch.from_numpy(rgb.copy()).cuda().float().permute(2,0,1)[None]/255; up=F.pad(src,(pad,)*4,mode="reflect")
    enc=lambda x: p.vae.encode(x.half()*2-1).latent_dist.mode()*p.vae.config.scaling_factor
    dec=lambda z: p.vae.decode(z.half()/p.vae.config.scaling_factor).sample/2+.5
    z0=G.vae_tiled(enc,up,1,8); H,W=z0.shape[-2:]; T=128
    pe,ne,pp,npp=p.encode_prompt(prompt,negative_prompt=neg or G.NEG,device="cuda",do_classifier_free_guidance=True); ids1=torch.tensor([[1024,1024,0,0,1024,1024]],device="cuda",dtype=pe.dtype)
    s=p.scheduler; s.set_timesteps(steps,device="cuda"); k0=int(steps*(1-strength)); ts=s.timesteps[k0:]; s.set_begin_index(k0); s._step_index=None
    z=s.add_noise(z0,torch.randn(z0.shape,generator=g,device="cuda"),ts[:1])
    act=torch.ones(H,W,device="cuda",dtype=torch.bool) if active is None else F.pad(F.adaptive_max_pool2d(torch.from_numpy(active.astype(np.float32)).cuda()[None,None],(H-pad//4,W-pad//4)),(pad//8,)*4,mode="replicate")[0,0]>.5
    rng=np.random.default_rng(seed); ny,nx=-(-H//T),-(-W//T); n0=n1=0
    for i,t in enumerate(ts):
        ry,rx=(int(rng.integers(H)),int(rng.integers(W))) if min(H,W)>=T else (0,0); eps=torch.zeros_like(z); cnt=torch.zeros(1,1,H,W,device="cuda"); J=[]
        for iy in range(ny):
            for ix in range(nx):
                yy=(torch.arange(T,device="cuda")+iy*T+ry)%H; xx=(torch.arange(T,device="cuda")+ix*T+rx)%W; n0+=1
                if act[yy][:,xx].any(): J.append((yy,xx)); n1+=1
        zs=s.scale_model_input(z,t)
        for a in range(0,len(J),bs):
            q=J[a:a+bs]; b=len(q); zi=torch.cat([zs[:,:,y][:,:,:,x] for y,x in q]).half(); px=lambda v,n:((v[:,None]*8+torch.arange(8,device="cuda"))%(n*8)).flatten()
            ci=torch.cat([up[:,:,px(y,H)][:,:,:,px(x,W)] for y,x in q]).half(); emb=torch.cat([ne.repeat(b,1,1),pe.repeat(b,1,1)]); ad={"text_embeds":torch.cat([npp.repeat(b,1),pp.repeat(b,1)]),"time_ids":ids1.repeat(2*b,1)}; zz,cc=zi.repeat(2,1,1,1),ci.repeat(2,1,1,1)
            d,m=cn(zz,t,encoder_hidden_states=emb,controlnet_cond=cc,conditioning_scale=cn_scale,added_cond_kwargs=ad,return_dict=False)
            e=p.unet(zz,t,encoder_hidden_states=emb,down_block_additional_residuals=d,mid_block_additional_residual=m,added_cond_kwargs=ad,return_dict=False)[0].float(); e=e[:b]+cfg*(e[b:]-e[:b])
            for k,(y,x) in enumerate(q): G.wrap_add(eps,e[k:k+1],y,x); G.wrap_add(cnt,torch.ones_like(e[k:k+1,:1]),y,x)
        sg=s.sigmas[k0+i]; al,si=s._sigma_to_alpha_sigma_t(sg); still=(z-al*z0)/si                                # noise that leads straight back to the input
        z=s.step(torch.where(cnt>0,eps/cnt.clamp(min=1),still),t,z,return_dict=False)[0]
    out=G.vae_tiled(dec,z,8,1).clamp(0,1)
    if lock: out=out-G.blur(out,lock)+G.blur(up,lock)
    out=out[...,pad:-pad,pad:-pad]; return (out[0].clamp(0,1).permute(1,2,0)*255+.5).byte().cpu().numpy(),n1/max(n0,1)
