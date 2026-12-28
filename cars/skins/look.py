"""Qwen3-VL looks at every livery: condition, one sentence for SDXL, boxes around all writing (fractions of the picture). usage: look.py name...   -> cars26/look.json"""
import json, re, sys, numpy as np, torch
from pathlib import Path
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList
R=Path.home()/"fo2work/cars26"; M=str(Path.home()/"fo2work/gen/models/qwen3vl"); F=R/"look.json"; D=json.loads(F.read_text()) if F.exists() else {}
pr=AutoProcessor.from_pretrained(M); m=AutoModelForImageTextToText.from_pretrained(M,dtype=torch.bfloat16,use_safetensors=True).to("cuda").eval()
class Loop(StoppingCriteria):   # the model likes to repeat its last boxes for ever
    def __init__(s,a): s.a=a
    def __call__(s,ids,scores,**k):
        if (ids.shape[1]-s.a)%40: return False
        b=re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)",pr.batch_decode(ids[:,s.a:])[0]); u=[]
        for q in b: q=[int(v) for v in q]; u+=[] if any(max(abs(i-j) for i,j in zip(q,p))<12 for p in u) else [q]
        return len(b)-len(u)>=3
def ask(im,q,n):
    x=pr.apply_chat_template([{"role":"user","content":[{"type":"image","image":im},{"type":"text","text":q}]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt").to("cuda")
    with torch.inference_mode(): y=m.generate(**x,max_new_tokens=n,do_sample=False,stopping_criteria=StoppingCriteriaList([Loop(x["input_ids"].shape[1])]))
    return pr.batch_decode(y[:,x["input_ids"].shape[1]:],skip_special_tokens=True)[0]
Q1='This is the unfolded paint texture of a race car in a 2006 game: body panels laid out flat, partly upside down. Answer only with JSON: {"condition": "clean" or "worn" or "rusty", "prompt": "..."}. prompt: at most 30 words, starts with "photo of", names only the materials and their condition (paint, bare metal, chrome, plastic, rubber, rust) and the paint colours. Do not mention writing, numbers, logos or drawings.'
Q2='Find every word, number and logo in this picture, also small ones, rotated ones and upside-down ones. Answer only with a JSON list: [{"bbox_2d": [x1, y1, x2, y2], "text": "..."}].'
for n in sys.argv[1:]:
    if n in D: continue
    a=np.asarray(Image.open(R/"src"/(n+".png")).convert("RGBA"))[...,:3]; im=Image.fromarray(a); W,H=im.size; r={"text":[]}
    t=ask(im,Q1,120)
    try: r|=json.loads(re.search(r"\{.*\}",t,re.S).group(0))
    except Exception: r|={"condition":"worn","prompt":"photo of car body panels, painted sheet metal"}
    # writing: the whole picture, then its four quarters with overlap at double size, both ways up
    for rot in (0,180):
        for (x,y,w,h) in ([(0,0,1,1)] if rot else [])+[(i*.4375,j*.4375,.5625,.5625) for j in (0,1) for i in (0,1)]:
            c=im.crop((int(x*W),int(y*H),int((x+w)*W),int((y+h)*H))).rotate(rot); c=c.resize((1024,int(1024*c.height/c.width)),Image.BICUBIC); t=ask(c,Q2,1800)
            for b in re.finditer(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]\s*,\s*"[a-z_]*"\s*:\s*"([^"]*)"',t):
                p=[float(b.group(i))/1000 for i in range(1,5)]
                if rot: p=[1-p[2],1-p[3],1-p[0],1-p[1]]
                if p[2]>p[0] and p[3]>p[1] and (p[2]-p[0])*(p[3]-p[1])<.25: r["text"].append([round(x+p[0]*w,4),round(y+p[1]*h,4),round(x+p[2]*w,4),round(y+p[3]*h,4),b.group(5)])
    u=[]   # one box per place
    for b in r["text"]:
        if not any(max(abs(i-j) for i,j in zip(b[:4],p[:4]))<.008 for p in u): u.append(b)
    r["text"]=u; D[n]=r; F.write_text(json.dumps(D,indent=0)); print(n,r["condition"],r["prompt"],len(r["text"]),"boxes",flush=True)
