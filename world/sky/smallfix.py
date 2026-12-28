"""small props: transparency of the original (props.py paints only the colours), and the list of those painted again more gently"""
import json, sys, os, numpy as np
from PIL import Image
from sheet1 import dds, W
from fo2.upscale import bleed
if sys.argv[1]=="alpha":
    for f in sorted((W/"small").glob("*.png")):
        a,n=f.stem.split("-",1); o=dds(W/f"orig/data/tracks/{a}/textures/{n}.dds").convert("RGBA"); al=np.asarray(o)[...,3]
        if al.min()>=250: continue
        m=Image.open(f); hard=float(((al<20)|(al>235)).mean()); k=np.asarray(o.getchannel("A").resize(m.size,Image.BICUBIC)).astype(np.float32); k=np.clip((k-128)*(2.6 if hard>.6 else 1.)+128,0,255).round().astype(np.uint8); rgb=bleed(np.asarray(m.convert("RGB")).copy(),(k>150).astype(np.uint8)*255); Image.fromarray(np.dstack([rgb,k])).save(f); print(f.stem,"clear edges",round(hard,2),"mean",round(float(al.mean())),"->",round(float(k.mean())))
if sys.argv[1]=="again":
    J=json.load(open("smallprops.json")); R=["desert/desertgasstation_roof","desert/minecart_temp","fields/metal_grey","forest/metal_dark_rough","city/plastered wall_grey_128x128","city/bugburger_roof","city/cableroll_full","fields/rac_basic_warehouse_roof","forest/rac_basic_warehouse_roof"]; os.makedirs("keep/small",exist_ok=True)
    for n in R:
        J[n]["sets"]=[[.35,.8]]; f=W/"small"/f"{n.replace('/','-')}.png"
        if f.exists(): os.replace(f,W/"keep/small"/f.name)
    json.dump(J,open("smallprops.json","w"),indent=1); print(len(R),"again")
