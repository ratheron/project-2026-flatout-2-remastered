# usage: qa.py from to sheet.png   numbers against the original for every finished texture, and a sheet original | SDXL
import json, sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
A=Path.home()/"fo2work/gen/all"; L=json.loads((A/"items.json").read_text())[int(sys.argv[1]):int(sys.argv[2])]; D=json.loads((A/"prompts.json").read_text()); d=sys.argv[4] if len(sys.argv)>4 else "sdxl"; C=230; cells=[]
def seam(a): a=a.astype(float).mean(2); f=lambda e,i:e/max(i,1e-3); return max(f(abs(a[:,0]-a[:,-1]).mean(),abs(np.diff(a,axis=1)).mean()),f(abs(a[0]-a[-1]).mean(),abs(np.diff(a,axis=0)).mean()))
for e in L:
    f=A/d/(e["hash"]+".png")
    if not f.exists(): continue
    s=np.asarray(Image.open(e["src"]).convert("RGBA")); al=s[...,3]; s=s[...,:3]; o=np.asarray(Image.open(f).convert("RGB")); small=np.asarray(Image.fromarray(o).resize((s.shape[1],s.shape[0]),Image.BOX)).astype(float); v=al>127 if e["cut"] and (al>127).any() else np.ones(al.shape,bool)
    dm=np.abs(small[v].mean(0)-s[v].mean(0)).max(); cor=np.corrcoef(small[v].ravel(),s[v].astype(float).ravel())[0,1] if s[v].std()>1 else 1; so,sg=seam(s),seam(o)
    flag=[x for x,b in (("COLOUR",dm>6),("DIFFERENT",cor<.75),("SEAM",sg>2.2 and sg>1.4*so),("FLAT",o.std()<.4*s.std())) if b]
    p=D[e["hash"]]; print(f"{e['name'][:30]:30s} {e['area'][:7]:7s} {o.shape[1]}x{o.shape[0]} colour off {dm:4.1f} likeness {cor:.2f} seam {so:.1f}->{sg:.1f} {p['kind']}{' TEXT' if p['text'] else ''} {' '.join(flag)} | {p['prompt'][:110]}")
    n=min(C*2,*o.shape[:2]); y=(o.shape[0]-n)//2; x=(o.shape[1]-n)//2; k=o.shape[1]//s.shape[1]; big=Image.fromarray(s).resize((o.shape[1],o.shape[0]),Image.BICUBIC); cells.append((e["name"],[im.crop((x,y,x+n,y+n)).resize((C,C),Image.LANCZOS) for im in (big,Image.fromarray(o))]))
cells=cells[:32]; W=4; S=Image.new("RGB",(W*(2*C+14),-(-len(cells)//W)*(C+20)),(30,30,30)); g=ImageDraw.Draw(S)
for i,(n,ims) in enumerate(cells):
    X,Y=i%W*(2*C+14),i//W*(C+20); g.text((X+2,Y+3),n[:44],fill=(255,230,90)); [S.paste(im,(X+j*(C+2),Y+18)) for j,im in enumerate(ims)]
S.save(sys.argv[3])
