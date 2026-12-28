"""Small props that were never upscaled: SDXL + tile ControlNet as for the ground textures. props.py <props.json> <outdir> [name ...]
props.json: {"area/texture": {"prompt","s"(scale 4|8),"sets":[[strength,cn],...]}}; result <outdir>/<area>-<texture>[_strength_cn].png"""
import json, sys, time, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path.home()/"fo2work/gen"))
import gen_sdxl as G, skygen as K
from sheet1 import dds, W
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
J=json.loads(Path(sys.argv[1]).read_text()); O=W/sys.argv[2]; O.mkdir(exist_ok=True); N=sys.argv[3:] or list(J)
K.NEG=G.NEG
N=[n for n in N if not (O/f"{n.replace('/','-')}.png").exists() or len(J[n].get("sets",[]))>1]
if N:
    p,cn,D=K.load(sorted({J[n]["prompt"]+", extremely detailed, sharp focus" for n in N})); real=p.encode_prompt
    for n in N:
        j=J[n]; a,t=n.split("/"); a4=np.asarray(dds(W/f"orig/data/tracks/{a}/textures/{t}.dds")); rgb,al=a4[...,:3].copy(),a4[...,3]
        if al.min()<250 and j.get("cut"): rgb=bleed(rgb,al).copy()
        pr=D[j["prompt"]+", extremely detailed, sharp focus"]; p.encode_prompt=lambda *x,**k: (pr[0],pr[1],pr[2],pr[3])
        for st,c in j.get("sets",[[.65,.6]]):
            t0=time.time(); o=G.generate(p,cn,rgb,j["prompt"],st,c,6.,wrap=j.get("wrap",False),scale=j.get("s",4),lock=j.get("lock",2.)); k=f"_{st}_{c}" if len(j.get("sets",[]))>1 else ""
            Image.fromarray(o).save(O/f"{n.replace('/','-')}{k}.png"); print(n,st,c,o.shape,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
