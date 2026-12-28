"""one finished picture per texture: all/final/<hash>.png (RGBA), from the picks of the three rounds"""
import json, numpy as np, sys
from pathlib import Path
from PIL import Image
from collections import Counter, defaultdict
Image.MAX_IMAGE_PIXELS=None
B=Path.home()/"fo2work/gen"; A=B/"all"; F=A/"final"; F.mkdir(exist_ok=True); L={e["hash"]:e for e in json.loads((A/"items.json").read_text())}
rd=lambda f: json.loads((B/f).read_text(encoding="utf-8")); p1,p2,p3=rd("picks-2.json"),rd("picks-rework.json"),rd("picks-rework2.json"); C=Counter(); info=[]; big=[]; bad=[]
for h,e in L.items():
    v=(p3.get(h) or p2.get(h) or p1[h])["pick"]
    if h=="CA09834A9C7C": v="a"      # redone after the last remark
    if h in p2 or h in p3: f={"a":A/"rework"/f"{h}_a.png","b":A/"rework"/f"{h}_b.png","sdxl":A/"sdxl"/f"{h}.png","seedvr2":A/"seedvr2"/f"{h}.png"}.get(v)
    else: f=A/"fixed"/f"{h}.png" if (A/"fixed"/f"{h}.png").exists() else A/v/f"{h}.png"
    if f is None or not f.exists(): bad.append((h,e["name"],v)); continue
    fx=A/"fixed"/f"{h}.png"
    if h in p2 and v in("sdxl","seedvr2") and fx.exists(): f=fx
    im=Image.open(f); C[(v if f.parent.name!="fixed" else "fixed")]+=1; s=Image.open(e["src"]).convert("RGBA"); W,H=(e["w"],e["h"]) if f.parent.name!="rework" else im.size
    if "check" not in sys.argv:
        a=np.asarray(im if im.mode=="RGBA" else im.convert("RGB")); c=Image.fromarray(a[...,:3]); al=Image.fromarray(a[...,3]) if a.shape[2]==4 else s.getchannel("A")
        c=c if c.size==(W,H) else c.resize((W,H),Image.LANCZOS); al=al if al.size==(W,H) else al.resize((W,H),Image.BICUBIC); o=Image.merge("RGBA",(*c.split(),al)); o.save(F/f"{h}.png",compress_level=1)
    if (W,H)!=(e["w"],e["h"]): big.append((e["name"],e["area"],(e["w"],e["h"]),(W,H)))
    info.append(dict(hash=h,w=W,h=H,w0=e["w"],h0=e["h"],paths=e["paths"],from_=str(f.relative_to(A))))
print(C,"missing",bad); print("larger/smaller than installed:"); [print("  ",*b) for b in big]
(A/"final.json").write_text(json.dumps(info)); print(len(info),"files",sum(len(i["paths"]) for i in info),"paths")
