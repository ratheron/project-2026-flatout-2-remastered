"""the 4x shine masks of the first upscale (batch/cars/out) as grey pictures; Nevada and the common texture are upscaled now with the same model"""
import csv, sys, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
H=Path.home(); R=H/"fo2work/cars26"; O=R/"alpha"; O.mkdir(exist_ok=True); K={}
for r in csv.DictReader(open(R/"map.csv",encoding="utf-8-sig")):
    p=r["Path"].split("/"); K[p[2]+"-"+p[3][:-4]]=H/"fo2work/batch/cars/out"/(r["Key"]+".png")
from fo2.upscale import Upscaler, upscale_rgb
u=Upscaler(H/"fo2work/models",H/"fo2work/realesrgan",512)
for n in sys.argv[1:]:
    f=O/(n+".png")
    if f.exists() and Image.open(f).width==4*Image.open(R/"src"/(n+".png")).width: continue
    big=n in K and Image.open(K[n]).width==4*Image.open(R/"src"/(n+".png")).width
    if big: a=np.asarray(Image.open(K[n]).convert("RGBA"))[...,3]
    else: s=np.asarray(Image.open(R/"src"/(n+".png")).convert("RGBA"))[...,3]; a=upscale_rgb(u,"ncnn:realesrgan-x4plus",np.repeat(s[...,None],3,2).copy(),"reflect").mean(2).round().astype(np.uint8)
    Image.fromarray(a).save(f,compress_level=1); print(n,a.shape,flush=True)
