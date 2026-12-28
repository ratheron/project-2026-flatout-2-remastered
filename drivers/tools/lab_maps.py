"""On the lab (GPU): fine hair mattes (ViTMatte, starts from the coarse masks of seg.py) and surface normals (Marigold) of the pictures.
in/<name>_<view>.png -> out/<name>_<view>_matte.png (8 bit), out/<name>_<view>_normal.npy (H,W,3 half floats: x right, y up, z to the camera)"""
import sys,torch,numpy as np
from pathlib import Path
from PIL import Image,ImageFilter
what,*F=sys.argv[1:]; I=Path('in'); O=Path('out'); dev='cuda'
if what=='matte':
    from transformers import VitMatteForImageMatting,VitMatteImageProcessor
    r='hustvl/vitmatte-base-distinctions-646'; P=VitMatteImageProcessor.from_pretrained(r); M=VitMatteForImageMatting.from_pretrained(r,use_safetensors=True).to(dev).eval()
    for f in F:
        im=Image.open(I/f'{f}.png').convert('RGB'); m=Image.open(O/f'{f}_hair.png').convert('L').resize(im.size); b=m.point(lambda v:255*(v>127)); k=im.width/1254
        z=lambda i,n: i.filter(ImageFilter.MinFilter(n)); g=lambda i,n: i.filter(ImageFilter.MaxFilter(n)); sure=np.array(z(z(b,9),9))>0; maybe=np.array(g(g(b,21),21))>0
        a=np.asarray(im).astype(int); bg=np.abs(a-a[0,0]).max(-1)<7; t=np.full(sure.shape,128,np.uint8); t[sure]=255; t[~maybe]=0; t[bg]=0
        x=P(images=im,trimaps=Image.fromarray(t),return_tensors='pt').to(dev)
        with torch.no_grad(): al=M(**x).alphas[0,0,:im.height,:im.width].float().cpu().numpy()
        al=np.where(t==255,1,np.where(t==0,0,al)); Image.fromarray((al.clip(0,1)*255).round().astype(np.uint8)).save(O/f'{f}_matte.png'); print(f,im.size,round(float(al.mean()),3),flush=True)
else:
    import diffusers
    r='prs-eth/marigold-normals-v1-1'; p=diffusers.MarigoldNormalsPipeline.from_pretrained(r,variant='fp16',torch_dtype=torch.float16,use_safetensors=True).to(dev); p.set_progress_bar_config(disable=True)
    for f in F:
        im=Image.open(I/f'{f}.png').convert('RGB'); o=p(im,num_inference_steps=4,ensemble_size=5,processing_resolution=1024,match_input_resolution=True,generator=torch.Generator(dev).manual_seed(1)); n=np.asarray(o.prediction[0]).astype(np.float16); np.save(O/f'{f}_normal.npy',n); print(f,im.size,n.shape,flush=True)
