"""which liveries of a car are the same artwork in another colour -> cars26/groups.json"""
import json, re, hashlib, numpy as np, cv2
from pathlib import Path
from PIL import Image
R=Path.home()/"fo2work/cars26"; S=R/"src"
def edges(n):
    a=np.asarray(Image.open(S/(n+".png")).convert("RGBA"))[...,:3].astype(np.float32); g=np.zeros(a.shape[:2],np.float32)
    for c in range(3): gx,gy=cv2.Sobel(a[...,c],cv2.CV_32F,1,0),cv2.Sobel(a[...,c],cv2.CV_32F,0,1); g=np.maximum(g,np.hypot(gx,gy))
    g=cv2.GaussianBlur(g,(0,0),1.5); return np.log1p(g),hashlib.md5(a.tobytes()).hexdigest()
names=sorted((p.stem for p in S.glob("car_*-skin*.png") if "damaged" not in p.name and not p.name.startswith("T")),key=lambda s:[int(x) if x.isdigit() else x for x in re.split(r"(\d+)",s)])
E={n:edges(n) for n in names}; groups=[]; mins=[]
for n in names:
    car=n.split("-")[0]
    for g in groups:
        if ("ai" in g[0])==("ai" in n) and (g[0].split("-")[0]==car or E[g[0]][1]==E[n][1]):
            c=np.corrcoef(E[g[0]][0].ravel(),E[n][0].ravel())[0,1]
            if c>.72: g.append(n); mins.append((round(float(c),2),g[0],n)); break
    else: groups.append([n])
json.dump(groups,open(R/"groups.json","w"),indent=0); print(len(names),"clean liveries,",len({e[1] for e in E.values()}),"different,",len(groups),"artworks"); print("least alike in a group",sorted(mins)[:12]); print([g for g in groups if len(g)==1])
for c in ("car_7","car_30","car_25","car_43","car_16"): print(c,[g for g in groups if g[0].startswith(c+"-")])
