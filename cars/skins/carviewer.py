"""The picking page with the textures and the cars in 3D (page itself: carviewer.html). Runs on the lab, CPU only, on finished pictures; what is built already is skipped.
usage: carviewer.py [OUTDIR]
OUTDIR/list.js                    one row per artwork, same names, hashes and groups as carpicker.py (one pick counts for all colours and the damaged version)
OUTDIR/img/<texture>_<orig|seedvr2|sdxl>.webp     whole texture in full size, without the shine mask
OUTDIR/data/<texture>.js          the same three for the 3D view (at most 2048): colour and shine mask (alpha) as data addresses, as a page opened from disk may not use picture files in WebGL
OUTDIR/data/mesh_<car>_<tyre>.js  the car from body.bgm with its wheels"""
import base64, io, json, os, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent)); import carview as C
R=Path.home()/"fo2work/cars26"; O=Path(sys.argv[1] if len(sys.argv)>1 else R/"viewer").expanduser(); I,D=O/"img",O/"data"; MODELS=("seedvr2","sdxl"); BASE="car_10-skin1"; BUS="car_43-skin1"      # liveries of the cars that show the shared parts (tyre 16 belongs to the bus)
TYRE={10:13,9:19,2:14,17:14,24:4,19:6,42:2,43:16,7:5}; TYRES={"01":3,"02":14,"03":18,"04":4,"05":4,"06":9,"07":2,"08":13,"09":7,"010":12,"011":5,"016":16}      # car -> wheel model (chosen by eye in sheets.json; the others by the size of the wheel arch), tyre texture -> wheel model
key=lambda s:[int(x) if x.isdigit() else x for x in re.split(r"(\d+)",s)]
def src(n):
    s=R/"src"/(n+".png"); return {"orig":s}|{m:f if (f:=R/"done"/m/(n+".png")).exists() else s for m in MODELS}
ok=lambda n: all((R/"done"/m/(n+".png")).exists() for m in MODELS)
def put(f,b): t=f.with_suffix(".tmp"); t.write_bytes(b); t.replace(f)
def webp(im,**k): b=io.BytesIO(); im.save(b,"webp",method=4,**k); return b.getvalue()
def texture(n):
    f=D/(n+".js"); S=src(n)
    if f.exists() and f.stat().st_mtime>max(p.stat().st_mtime for p in S.values()): return 0
    out={}
    for v,p in S.items():
        im=Image.open(p).convert("RGBA"); a=im.getchannel("A"); im=Image.merge("RGB",im.split()[:3]); small=max(im.size)<=2048; put(I/f"{n}_{v}.webp",webp(im,lossless=True) if v=="orig" else webp(im,quality=90))
        if not small: im,a=(x.resize((x.width//2,x.height//2),Image.LANCZOS) for x in (im,a))
        out[v]=["data:image/webp;base64,"+base64.b64encode(webp(x,quality=q)).decode() for x,q in ((im,95 if small else 90),(a,90))]
    put(f,f'D("{n}",{json.dumps(out)})'.encode()); return 1
def tyre(car):
    if car in TYRE: return TYRE[car]
    _,_,J=C.load(car); v=np.concatenate([d[2] for d in C.parts(car) if d[0]==0])[:,:3]; r=[]      # distance from the hub to the nearest body points above it
    for w in ("fl","rl"):
        j=J["placeholder_tire_"+w][3,:3]; s=v[(np.abs(v[:,0]-j[0])<.35)&(v[:,1]>j[1]+.1)&(np.abs(v[:,2]-j[2])<.25)&(np.abs(v[:,0])>abs(j[0])-.02)]
        if len(s): r.append(np.sort(np.hypot(*(s[:,1:]-j[1:]).T))[:6].mean())
    a=np.mean(r); return 16 if a>.6 else 18 if a>.5 else 6 if a>.44 else 13
def mesh(car,t):
    n=f"mesh_{car}_{t}"; f=D/(n+".js"); P={}
    if not f.exists():
        for k,tx,g,_ in C.parts(car,t): P.setdefault((k,"tire" if k==4 else re.sub(r"^skin.*","skin",tx)),[]).append(g)
        b=np.concatenate(P[0,"skin"])[:,:3]; put(f,f'D("{n}",{json.dumps(dict(lo=b.min(0).tolist(),hi=b.max(0).tolist(),parts=[dict(k=k,t=tx,v=base64.b64encode(np.concatenate(g).astype("<f4").tobytes()).decode()) for (k,tx),g in P.items()]))})'.encode())
    return n
def title(n):
    c,s=n.split("-",1)
    if c!="shared": return f"Car {c[4:]}, "+("AI skin " if "ai" in s else "skin ")+re.sub(r"\D","",s)
    return "All cars: "+(f"tyre {int(s[5:])}" if "tire" in s else {"common":"engine and chassis","lights":"lamps","shock":"springs","windows":"windows","interior":"interior"}.get(s,s))
if __name__=="__main__":
    I.mkdir(parents=True,exist_ok=True); D.mkdir(exist_ok=True); os.nice(5)
    INV={r[0].replace("/","-")[:-4]:r[1].upper()[:12] for r in json.loads((R/"orig/inv.json").read_text())}; LOOK=json.loads((R/"look.json").read_text()); G=json.loads((R/"groups.json").read_text())
    FOLLOW={"shared-lights":["shared-lights_damaged","shared-lights_glow","shared-lights_glowlit"],"shared-windows":["shared-windows_damaged"]}; G+=[[n]+FOLLOW.get(n,[]) for n in INV if n.startswith("shared-") and not re.search("damaged|glow|flares|shadow",n)]
    rows=[]; T={BASE,BASE+"_damaged",BUS,BUS+"_damaged"}|{n for n in INV if re.match("shared-(common|interior|lights|windows|shock|tire)",n)}
    for g in sorted(G,key=lambda g:(g[0].startswith("shared"),key(g[0]))):
        car=0 if g[0].startswith("shared") else 1; mem=[m for n in g for m in ([n,n+"_damaged"] if car and n+"_damaged" in INV else [n])]
        full=[n for n in g if all(ok(m) for m in ([n,n+"_damaged"] if car and n+"_damaged" in INV else g))]; show=next((n for n in full if (D/(n+".js")).exists()),full[0] if full else None)      # the colour that is on the page already stays
        if not show or not car and show!=g[0]: continue
        if car: c=int(show.split("-")[0][4:]); t=tyre(c); ver=[["Clean",show]]+([["Damaged",show+"_damaged"]] if show+"_damaged" in INV else [])
        else: c=43 if "tire_016" in show else 10; t=TYRES.get(show[12:],13) if "tire" in show else 13; ver=[["Clean" if n==show else {"damaged":"Damaged","glow":"Glow only","glowlit":"Switched on"}[n.rsplit("_",1)[1]],n] for n in g]
        T|={n for _,n in ver}; d=next((LOOK[x] for x in (g[0],show) if x in LOOK),{})
        tt=show if "tire" in show else "shared-"+next(p[1] for p in C.parts(c,t) if p[0]==4); z=int(max(p.stat().st_mtime for _,n in ver for p in src(n).values()))
        rows.append(dict(h=INV[g[0]],n=title(show),a=(f"{len(g)} colours" if len(g)>1 else "1 colour") if car else "",k="AI opponent" if car and "ai" in show.split("-")[1] else "player car" if car else "all cars",t=bool(d.get("text")),d="sdxl",g=[INV[m] for m in mem],gn=mem,v=ver,car=car,m=mesh(c,t),tt=tt,cam="wheel" if "tire" in show else "",w=C.load(c)[2]["placeholder_tire_fl"][3,:3].tolist(),b=BUS if c==43 else BASE,z=z))
    with Pool(6) as p: new=sum(p.imap_unordered(texture,sorted(T)))
    rows.sort(key=lambda r:(not r["car"],key(r["n"]))); put(O/"list.js",f"TOTAL={len(G)};LIST={json.dumps(rows)}".encode())
    print(len(rows),"of",len(G),"rows on the page,",new,"textures new,",round(sum(f.stat().st_size for f in O.rglob("*") if f.is_file())/2**20),"MB")
