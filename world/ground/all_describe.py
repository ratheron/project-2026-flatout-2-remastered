# Qwen3-VL looks at every texture: one sentence for SDXL, kind of surface, readable writing yes/no
import json, re, numpy as np, torch
from pathlib import Path
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
A=Path.home()/"fo2work/gen/all"; M=str(Path.home()/"fo2work/gen/models/qwen3vl"); L=json.loads((A/"items.json").read_text()); out=A/"prompts.json"; D=json.loads(out.read_text()) if out.exists() else {}
pr=AutoProcessor.from_pretrained(M); m=AutoModelForImageTextToText.from_pretrained(M,dtype=torch.bfloat16,use_safetensors=True).to("cuda").eval()
Q=("This is a texture sheet from a 2006 racing game (area: {a}, file name: {n}). It may show one flat material or several parts side by side. Answer only with JSON: "
 '{{"prompt": "...", "kind": "...", "text": true/false}}. prompt: one sentence of at most 35 words starting with "photo of" that names the real materials and objects you can see, their condition and fine surface structure; '
 'for ground say "seen straight from above"; mention nothing that is not visible. kind: one of asphalt, concrete_road, dirt_ground, grass_ground, rock, wall, building, metal, wood, foliage, sign, people, vehicle, glass, light, other. '
 "text: true if letters, numbers or logos are visible.")
for k,e in enumerate(L):
    if e["hash"] in D: continue
    a=np.asarray(Image.open(e["src"]).convert("RGBA")).astype(float); rgb=a[...,:3]
    if e["cut"]: t=a[...,3:]/255; rgb=rgb*t+128*(1-t)
    im=Image.fromarray(rgb.astype(np.uint8)); s=512/max(im.size); im=im.resize((max(32,int(im.width*s)),max(32,int(im.height*s))),Image.LANCZOS) if s>1 or s<.99 else im
    x=pr.apply_chat_template([{"role":"user","content":[{"type":"image","image":im},{"type":"text","text":Q.format(a=e["area"],n=e["name"])}]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt").to("cuda")
    with torch.inference_mode(): y=m.generate(**x,max_new_tokens=140,do_sample=False)
    t=pr.batch_decode(y[:,x["input_ids"].shape[1]:],skip_special_tokens=True)[0]
    try: d=json.loads(re.search(r"\{.*\}",t,re.S).group(0)); d={"prompt":str(d["prompt"]).rstrip(". "),"kind":str(d["kind"]),"text":bool(d["text"])}
    except Exception: d={"prompt":"photo of "+e["name"].replace("_"," "),"kind":"other","text":False,"raw":t}
    gray=np.ptp(a[...,:3],axis=2).mean()<3; d["gray"]=bool(gray); D[e["hash"]]=d
    if k%25==0: out.write_text(json.dumps(D,indent=0)); print(k,e["name"],d,flush=True)
out.write_text(json.dumps(D,indent=0)); print("described",len(D))
