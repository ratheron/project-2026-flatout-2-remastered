"""the picking page for the cars, same look and same file names as fo2work/gen/picker.py: one row per artwork (colour variants and damaged versions follow the pick).
Writes the list in the form of the track textures too: cars26/all/items.json, prompts.json, seedvr2/<hash>.png, sdxl/<hash>.png (links to done/), so picker.py works on it as well.
usage: carpicker.py OUTDIR"""
import json, re, sys, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent)); import carview as C
H=Path.home(); R=H/"fo2work/cars26"; A=R/"all"; A.mkdir(exist_ok=True); O=Path(sys.argv[1]).expanduser(); I=O/"img"; I.mkdir(parents=True,exist_ok=True); N=640
INV={r[0].replace("/","-")[:-4]:(r[1].upper()[:12],"data/cars/"+r[0]) for r in json.loads((R/"orig/inv.json").read_text())}; LOOK=json.loads((R/"look.json").read_text()); G=json.loads((R/"groups.json").read_text())
FOLLOW={"shared-lights":["shared-lights_damaged","shared-lights_glow","shared-lights_glowlit"],"shared-windows":["shared-windows_damaged"]}
G+=[[n]+FOLLOW.get(n,[]) for n in sorted(INV) if n.startswith("shared-") and not re.search("damaged|glow|flares|shadow",n)]
old=lambda f,n: not f.exists() or f.stat().st_mtime<(R/"done/sdxl"/(n+".png")).stat().st_mtime      # made before the picture was finished again
ok=lambda n: all((R/"done"/m/(n+".png")).exists() for m in ("seedvr2","sdxl"))
V=None; items=[]; prom={}; rows=[]
for g in G:
    mem=[m for n in g for m in ([n,n+"_damaged"] if n+"_damaged" in INV and not n.startswith("shared-") else [n])]; have=[n for n in mem if ok(n)]
    for n in have:
        h,p=INV[n]; f=R/"done/sdxl"/(n+".png"); z=Image.open(f).size; d=next((LOOK[x] for x in (g[0],n.replace("_damaged","")) if x in LOOK),{})
        if any(e["hash"]==h for e in items): continue
        items.append(dict(hash=h,name=n,area="cars",w=z[0],h=z[1],paths=[p],cov=0.,src=str(R/"src"/(n+".png")),cut=False)); prom[h]=dict(prompt=d.get("prompt","car texture"),kind="vehicle",text=bool(d.get("text")),gray=False)
        for m in ("seedvr2","sdxl"):
            l=A/m/(h+".png"); l.parent.mkdir(exist_ok=True)
            if not l.exists(): l.symlink_to(R/"done"/m/(n+".png"))
    show=next((n for n in have if "damaged" not in n),None)
    if not show: continue
    h=INV[show][0]; P={"orig":R/"src"/(show+".png"),"seedvr2":R/"done/seedvr2"/(show+".png"),"sdxl":R/"done/sdxl"/(show+".png")}; car=int(show.split("-")[0][4:]) if show.startswith("car_") else 0
    if old(I/f"{h}_sdxl_c.jpg",show):
        ims={k:Image.merge("RGB",Image.open(p).convert("RGBA").split()[:3]) for k,p in P.items()}; ims["orig"]=ims["orig"].resize(ims["sdxl"].size,Image.BICUBIC); a=np.asarray(ims["orig"].convert("L")).astype(float); n=min(N,*ims["orig"].size); b=max((a[y:y+n,x:x+n].std(),y,x) for y in np.linspace(0,a.shape[0]-n,7).astype(int) for x in np.linspace(0,a.shape[1]-n,7).astype(int))
        for k,im in ims.items(): im.crop((b[2],b[1],b[2]+n,b[1]+n)).resize((N,N),Image.LANCZOS).save(I/f"{h}_{k}_c.jpg",quality=88); t=im.copy(); t.thumbnail((1024,1024),Image.LANCZOS); t.save(I/f"{h}_{k}_f.jpg",quality=86)
    if old(I/f"{h}_sdxl_d.jpg",show):
        if V is None: V=C.View()
        own=car or 10; base={"skin":str(R/"src"/"car_10-skin1.png"),"skin_damaged":str(R/"src"/"car_10-skin1_damaged.png")}
        for k,p in P.items():
            d=p.parent; T=dict(base)
            if car: T["skin"]=str(p); T["skin_damaged"]=str(d/(show+"_damaged.png"))
            for s in (R/"src").glob("shared-*.png"):
                if (d/s.name).exists(): T[s.stem[7:]]=str(d/s.name)
            tire={"01":3,"02":14,"03":18,"04":4,"05":4,"06":9,"07":2,"08":13,"09":7,"010":12,"011":5,"016":16}.get(show[12:],13) if "tire" in show else 13
            for v,cam,dm in (("m","rear34",0),("n","door" if car else "wheel" if "tire" in show else "lamp",0),("d","front34",1)): V.draw(dict(car=own,tire=tire,tex=T,damage=dm,cams=[cam],size=[N,N]))[0].save(I/f"{h}_{k}_{v}.jpg",quality=88)
    rows.append(dict(h=h,n=show.replace("-"," "),a=f"{len(g)} colours" if car and len(g)>1 else "follow: "+", ".join(x[7:] for x in g[1:]) if len(g)>1 else "1 picture",k="AI opponent" if "ai" in show.split("-")[1] and car else "player car" if car else "all cars",t=prom[h]["text"],x=False,q=False,s="%dx%d"%Image.open(P["sdxl"]).size,d="sdxl",g=[INV[m][0] for m in mem],gn=mem))
(A/"items.json").write_text(json.dumps(items,indent=0)); (A/"prompts.json").write_text(json.dumps(prom,indent=0))
html=re.search(r"html='''(.*?)'''",(H/"fo2work/gen/picker.py").read_text(),re.S).group(1)
for a,b in {'<option value="c">Close-up</option><option value="f">Whole texture</option>':'<option value="n">On the car, close</option><option value="m">On the car</option><option value="d">On the car, damaged</option><option value="c">Texture 1:1</option><option value="f">Whole texture</option>',"minmax(0,448px)":f"minmax(0,{N}px)","fo2picks":"fo2carpicks","Texture picks":"Car picks","Click the better one":"One pick counts for all colours and the damaged version. Click the better one",'"picks.json"':'"picks-cars.json"',
"R.forEach(r=>o[r.h]={name:r.n,pick:P[r.h]||r.d,checked:!!P[r.h]})":"R.forEach(r=>r.g.forEach((h,i)=>o[h]={name:r.gn[i],pick:P[r.h]||r.d,checked:!!P[r.h]}))"}.items():
    assert a in html,a; html=html.replace(a,b)
(O/"index.html").write_text(html.replace("__ROWS__",json.dumps(rows).replace("<","\\u003c")),encoding="utf-8"); print(len(rows),"rows on the page,",len(items),"textures finished;",len(G),"rows when everything is done")
