"""The moving cloud layer (global/atmosphere/*_clouds_top|bottom, white with the clouds in the alpha, closed in both directions).
The clouds of the top layer are painted at 4x as white clouds on black, their brightness is the new alpha. The bottom layer is
the same cloud field with less cover, so it is taken from the new top layer (curve measured on the originals) and both still fit."""
import sys, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
import skygen as K
from sheet1 import dds, W
G=K.G; S=4; O=W/"clouds"; O.mkdir(exist_ok=True); K.NEG="blurry, painting, cartoon, text, watermark, frame, border, low quality, jpeg artifacts, grain, noise, stars, moon, ground, trees, blue sky"
PR="photo of single white cumulus clouds against a pure black background, fine wispy cloud edges, soft volume, extremely detailed, sharp focus"
T=lambda a: torch.from_numpy(a.copy()).cuda().float()/255
def up(x,k=S): q=8; return F.interpolate(F.pad(x,(q,)*4,mode="circular"),scale_factor=k,mode="bicubic",align_corners=False)[...,q*k:-q*k,q*k:-q*k].clamp(0,1)
u8=lambda v: (v.clamp(0,1)*255+.5).byte().cpu().numpy()
sets=[(.6,.6),(.75,.5)] if sys.argv[1]=="test" else [(float(sys.argv[2]),float(sys.argv[3]))]
p,cn,D=K.load([PR]); pr=D[PR]; p.encode_prompt=lambda *x,**k: pr
for n in(["default"] if sys.argv[1]=="test" else ["clear","default","grey"]):
    a=np.asarray(dds(W/f"orig/data/global/atmosphere/{n}_clouds_top.dds")); b=np.asarray(dds(W/f"orig/data/global/atmosphere/{n}_clouds_bottom.dds")); ta,ba=a[...,3],b[...,3]; g=230/max(int(ta.max()),1)      # full range while painting
    src=np.repeat((ta*g).clip(0,255).round().astype(np.uint8)[...,None],3,2)
    for st,c in sets:
        t0=time.time(); o=T(G.generate(p,cn,src,PR,st,c,6.,wrap=True,scale=S,lock=2.)).mean(2)[None,None]
        base=up(T(ta)[None,None])*g; near=F.max_pool2d(F.pad(base,(12,)*4,mode="circular"),25,1); o=o*((near-.004)/.03).clamp(0,1); o=(o-.012).clamp(0)*1.012      # nothing where the original has no cloud nearby
        o=o-G.blur(o,12.)+G.blur(base,12.); o=(o.clamp(0,1)*((near-.004)/.03).clamp(0,1))/g
        # bottom = curve(top) + slow rest
        x,y=ta.ravel(),ba.ravel(); cur=np.array([y[x==i].mean() if (x==i).any() else np.nan for i in range(256)]); ok=~np.isnan(cur); cur=np.interp(np.arange(256),np.where(ok)[0],cur[ok]); f=lambda v: torch.from_numpy(np.interp(v.cpu().numpy()*255,np.arange(256),cur)/255).cuda().float()
        rest=T(ba)[None,None]-f(T(ta)[None,None]); bo=(f(o)+up((rest+1)/2)*2-1); bo=(bo.clamp(0,1)*(o>.001)) if ba.max() else torch.zeros_like(o)
        for q,al,rgb in(("top",o,a),("bottom",bo,b)):
            col=up(T(rgb[...,:3]).permute(2,0,1)[None]); r=np.dstack([u8(col[0].permute(1,2,0)),u8(al[0,0])]); k=f"_{st}_{c}" if len(sets)>1 else ""; Image.fromarray(r).save(O/f"{n}_clouds_{q}{k}.png",compress_level=1)
            z=(b if q=="bottom" else a)[...,3]; print(n,q,st,c,f"alpha mean {z.mean():.2f} -> {r[...,3].mean():.2f}, max {z.max()} -> {r[...,3].max()}, empty {100*(z==0).mean():.0f} % -> {100*(r[...,3]==0).mean():.0f} %, wrap {np.abs(r[:,0].astype(int)-r[:,-1]).mean():.2f}, {time.time()-t0:.0f} s",flush=True)
