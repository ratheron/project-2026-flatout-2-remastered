"""SDXL over the SeedVR2 pictures of whole liveries. usage: sxall.py <outdir> [strength cn] -- name...   skips what exists"""
import json, os, re, sys, time, numpy as np, torch, cv2
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent)); import fast
R=Path.home()/"fo2work/cars26"; L=json.loads((R/"look.json").read_text()); i=sys.argv.index("--"); od=R/sys.argv[1]; st,cn=(float(sys.argv[2]),float(sys.argv[3])) if i>2 else (.65,.55); od.mkdir(exist_ok=True); SV=os.environ.get("SV","sv")
NEG="blurry, smooth, out of focus, painting, cartoon, low quality, jpeg artifacts, letters, writing, text, watermark, frame, deformed"
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s,borderType=cv2.BORDER_REFLECT)
SH={"common":"photo of car engine parts, chrome pipes, radiator, brake disc, painted steel, rusty underbody metal","interior":"photo of car dashboards, dark matte plastic, gauges, seat fabric, rusty steel floor pan","lights_damaged":"photo of broken car lamps, shattered ribbed glass, cracked red plastic lenses, chrome reflectors",
"lights":"photo of car headlamps and tail lamps, ribbed glass lenses, prismatic red plastic lenses, chrome reflectors","lights_glow":"photo of glowing car lamps in the dark, ribbed glass lenses, red prismatic lenses, soft light","lights_glowlit":"photo of glowing car lamps in the dark, ribbed glass lenses, red prismatic lenses, bright light",
"shock":"photo of a coil spring, glossy metallic paint, polished steel","windows_damaged":"photo of shattered tempered safety glass, small glass cubes, cracks","windows":"photo of plain glass","tire":"photo of car tires and wheel rims, black rubber, tread blocks, brushed and painted metal"}
def prompt(n):
    if n.startswith("shared-"): return SH[n[7:]] if n[7:] in SH else SH["tire"]
    n0=n.replace("_damaged",""); d=L.get(LEAD.get(n0,n0)) or L.get(n0) or {}; c=d.get("condition","worn"); p=str(d.get("prompt","photo of painted sheet metal")).split(";")[0].split(". ")[0].rstrip(". "); p=re.sub(r",? ?(with |and )?\b(light |dark |bright )?(blue|red|white|gr[ae]y|green|yellow|orange|brown|black|silver|purple|gold|beige|cream|navy|maroon|teal|tan)\b( paint colou?rs| accents)?"," ",p); p=re.sub(r"\s+"," ",p).replace(" ,",",")
    if n.endswith("_damaged"): return p.replace("photo of ","photo of crumpled torn sheet metal, bare scratched steel, ",1).replace("clean ","")
    return p+{"clean":", smooth glossy surface","worn":", scratches, dirt, fine wear","rusty":", corroded steel, scratches, flaking paint"}.get(c,"")
GR=json.loads((R/"groups.json").read_text()) if (R/"groups.json").exists() else []; LEAD={n:g[0] for g in GR for n in g}   # the colours of one artwork share its description
P=None
for n in sys.argv[i+1:]:
    f=od/(n+".png")
    if f.exists(): continue
    if P is None: P=fast.G.load(); t0=time.time()
    a=np.asarray(Image.open(R/SV/(n+".png")).convert("RGB")); s=np.asarray(Image.open(R/"src"/(n+".png")).convert("RGBA"))[...,:3].astype(np.float32); hp=s-G(s,1.2); act=(cv2.dilate(G(np.abs(hp).max(-1),5.),np.ones((9,9)))>.7)
    k=max(1,-(-1024//min(a.shape[:2]))); w0=a.shape[1::-1]
    if k>1: a=cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)
    t=time.time(); o,q=fast.generate(*P,a,prompt(n)+", extremely detailed, sharp focus",st,cn,neg=NEG,active=cv2.resize(act.astype(np.uint8),a.shape[1::-1],interpolation=cv2.INTER_NEAREST)>0)
    if k>1: o=cv2.resize(o,w0,interpolation=cv2.INTER_AREA)
    im=Image.fromarray(o); im.save(od/(n+".tmp"),format="PNG",compress_level=1); (od/(n+".tmp")).replace(f); print(n,o.shape,f"{time.time()-t:.0f} s, {q*100:.0f}% of the tiles, {torch.cuda.max_memory_allocated()/2**30:.1f} GB |",prompt(n),flush=True)
