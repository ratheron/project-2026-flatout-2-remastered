"""Surface normals (Marigold normals v1-1, safetensors) of tiling textures: one coarse pass over the whole tile (blocks, layers) and overlapping crops (cracks, grains), both wrapped, so the result tiles.
Runs on a PC with an NVIDIA card (about 7 GB): in/<area>_<name>.png -> out/<area>_<name>.npz: coarse, fine (h,w,2 half floats: slope of the height to the right and down the picture). usage: normals.py area_name ..."""
import sys,torch,numpy as np,diffusers,os
from pathlib import Path; from PIL import Image
dev='cuda'
p=diffusers.MarigoldNormalsPipeline.from_pretrained('prs-eth/marigold-normals-v1-1',variant='fp16',torch_dtype=torch.float16,use_safetensors=True).to(dev); p.set_progress_bar_config(disable=True)
def run(im,res): o=p(im,num_inference_steps=4,ensemble_size=3,processing_resolution=res,match_input_resolution=True,generator=torch.Generator(dev).manual_seed(1)); n=np.asarray(o.prediction[0]).astype(np.float32); z=np.maximum(n[...,2:],.15); return np.concatenate([-n[...,:1]/z,n[...,1:2]/z],-1)      # x right, y up, z to the viewer -> dh/dx, dh/dy(down)
for f in sys.argv[1:]:
    if Path(f'out/{f}.npz').exists(): continue
    a=np.asarray(Image.open(f'in/{f}.png').convert('RGB')); h,w=a.shape[:2]; m=w//4; mh=h//4; big=np.pad(a,((mh,mh),(m,m),(0,0)),'wrap'); c=run(Image.fromarray(big),1024)[mh:mh+h,m:m+w]
    s=w//2; S=np.zeros((h,w,2),np.float32); W=np.zeros((h,w,1),np.float32); win=np.hanning(s+2)[1:-1]; win=(win[:,None]*win[None])[...,None].astype(np.float32)+1e-3; b2=np.concatenate([a,a[:, :s]],1); b2=np.concatenate([b2]*(2 if h>=s else 3),0)
    for y in range(0,h,s//2):
        for x in range(0,w,s//2):
            r=run(Image.fromarray(b2[y:y+s,x:x+s]),1024); iy=(np.arange(s)+y)%h; ix=(np.arange(s)+x)%w; S[np.ix_(iy,ix)]+=r*win; W[np.ix_(iy,ix)]+=win
    np.savez_compressed(f'out/{f}.npz',coarse=c.astype(np.float16),fine=(S/W).astype(np.float16)); print(f,w,h,'slope rms coarse %.2f fine %.2f'%(np.sqrt((c**2).sum(-1).mean()),np.sqrt(((S/W)**2).sum(-1).mean())),flush=True)
print('END',flush=True)
