"""Local page to pick the better version of every texture.
usage: picker.py OUTDIR   -> OUTDIR/index.html + OUTDIR/img (everything finished so far; run again for more)"""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
A=Path.home()/"fo2work/gen/all"; O=Path(sys.argv[1]).expanduser(); I=O/"img"; I.mkdir(parents=True,exist_ok=True)
L=json.loads((A/"items.json").read_text()); D=json.loads((A/"prompts.json").read_text()); C=448
SEED=("sdm_road_concrete","new_rock","sdm_road_tarmac")
def best_crop(a,n):  # the window with the most structure, so nobody has to judge an empty corner
    g=a.astype(float).mean(2); H,W=g.shape; b=(-1,0,0)
    for y in np.linspace(0,max(H-n,0),4).astype(int):
        for x in np.linspace(0,max(W-n,0),4).astype(int):
            s=g[y:y+n,x:x+n].std(); b=max(b,(s,y,x))
    return b[1:]
def show(e,im,own):  # cut-outs as the game shows them: over a checkerboard, so the paint under the transparent parts does not count
    a=own if own is not None else np.asarray(Image.open(e["src"]).convert("RGBA"))[...,3]
    if not e["cut"] or (a<16).mean()<.02: return im
    m=np.asarray(Image.fromarray(a).resize(im.size,Image.BICUBIC)).astype(float)[...,None]/a.max(); y,x=np.mgrid[:im.height,:im.width]; q=max(im.width//32,8); b=np.where(((x//q+y//q)%2)[...,None],120.,85.)
    return Image.fromarray((np.asarray(im).astype(float)*m.clip(0,1)+b*(1-m.clip(0,1))).clip(0,255).astype("uint8"))
def odd(e,f):  # the model lost the picture: wrong colours, or something invented on a tiny one
    s=np.asarray(Image.open(e["src"]).convert("RGBA")); al=s[...,3]; s=s[...,:3].astype(float); v=al>127 if e["cut"] and (al>127).any() else np.ones(al.shape,bool)
    o=np.asarray(Image.open(f).convert("RGB").resize((s.shape[1],s.shape[0]),Image.BOX)).astype(float); cor=np.corrcoef(o[v].ravel(),s[v].ravel())[0,1] if s[v].std()>1 and o[v].std()>0 else 1
    return bool(np.abs(o[v].mean(0)-s[v].mean(0)).max()>6 or cor<.75 and min(s.shape[:2])<=64)
Q=O/"checks.json"; K=json.loads(Q.read_text()) if Q.exists() else {}; rows=[]
for e in L:
    h=e["hash"]; f={"seedvr2":A/"seedvr2"/f"{h}.png","sdxl":A/"sdxl"/f"{h}.png"}; fx=A/"fixed"/f"{h}.png"; f["sdxl"]=fx if fx.exists() else f["sdxl"]
    if not all(x.exists() for x in f.values()): continue
    d=D[h]
    if not (I/f"{h}_sdxl_f.jpg").exists():
        W,H=e["w"],e["h"]; ims={"orig":Image.fromarray(np.asarray(Image.open(e["src"]).convert("RGBA"))[...,:3]).resize((W,H),Image.BICUBIC)}|{k:Image.open(p).convert("RGB") for k,p in f.items()}
        ims={k:show(e,im,np.asarray(Image.open(fx))[...,3] if fx.exists() and k=="sdxl" else None) for k,im in ims.items()}; n=min(C,W,H); y,x=best_crop(np.asarray(ims["orig"]),n)
        for k,im in ims.items():
            im.crop((x,y,x+n,y+n)).resize((C,C),Image.LANCZOS).save(I/f"{h}_{k}_c.jpg",quality=88); t=im.copy(); t.thumbnail((C,C),Image.LANCZOS); t.save(I/f"{h}_{k}_f.jpg",quality=88)
    if h not in K: K[h]=[odd(e,f["seedvr2"]),odd(e,f["sdxl"])]
    bs,bx=K[h]; w="seedvr2" if d["text"] or e["name"].startswith(SEED) else "sdxl"; w="seedvr2" if w=="sdxl" and bx else w; w="orig" if w=="seedvr2" and bs else w
    rows.append(dict(h=h,n=e["name"],a=e["area"],k=d["kind"],t=d["text"],x=fx.exists(),s="%dx%d"%(e["w"],e["h"]),q=bs or bx,d=w))
Q.write_text(json.dumps(K))
html='''<!doctype html><meta charset="utf-8"><title>Texture picks</title><style>
:root{color-scheme:dark}body{margin:0;background:#181818;color:#ddd;font:15px/1.4 "Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:2;background:#222;padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #444}
button,select{font:inherit;background:#333;color:#eee;border:1px solid #555;border-radius:4px;padding:5px 11px;cursor:pointer}button:focus-visible,.p:focus-visible{outline:2px solid #ffd34d}
.r{padding:12px 16px;border-bottom:1px solid #333}.r.cur{background:#20242b}.r h2{font-size:15px;margin:0 0 7px;font-weight:600}.r h2 span{color:#999;font-weight:400}
.g{display:grid;grid-template-columns:repeat(3,minmax(0,448px));gap:8px}.p{padding:0;border:3px solid transparent;background:#111;border-radius:4px;text-align:left;color:inherit}
.p img{width:100%;aspect-ratio:1;object-fit:contain;display:block}.p b{display:block;padding:4px 7px;font-weight:400}.p.on{border-color:#ffd34d}.p.on b{color:#ffd34d}.seen h2::after{content:" - checked";color:#7fca7f;font-weight:400}
</style><header><b id="c"></b><select id="v"><option value="c">Close-up</option><option value="f">Whole texture</option></select>
<select id="w"><option value="">All</option><option value="n">Not checked yet</option><option value="q">Look closely</option></select><select id="k"></select><button id="x">Save picks</button><span>Click the better one, or keys 1 (original) 2 (SeedVR2) 3 (SDXL). Yellow = chosen.</span></header><main></main><script>
const R=__ROWS__,P=JSON.parse(localStorage.fo2picks||"{}"),N={orig:"1 Original",seedvr2:"2 SeedVR2",sdxl:"3 SDXL"},$=q=>document.querySelector(q);let cur=null;
$("#k").innerHTML="<option value=''>All kinds</option>"+[...new Set(R.map(r=>r.k))].sort().map(k=>`<option>${k}</option>`).join("");
const count=()=>$("#c").textContent=`${R.filter(r=>P[r.h]).length} of ${R.length} checked`;
function paint(el,r){const c=P[r.h]||r.d;el.classList.toggle("seen",!!P[r.h]);el.querySelectorAll(".p").forEach(b=>{b.classList.toggle("on",b.dataset.v==c);b.setAttribute("aria-pressed",b.dataset.v==c)})}
function pick(el,v){const r=el.row;P[r.h]=v;localStorage.fo2picks=JSON.stringify(P);paint(el,r);count()}
function go(el){if(cur)cur.classList.remove("cur");cur=el;if(el){el.classList.add("cur");el.scrollIntoView({block:"center"})}}
function draw(){const m=$("main"),v=$("#v").value;m.textContent="";cur=null;for(const r of R){if($("#w").value=="n"&&P[r.h]||$("#w").value=="q"&&!r.q||$("#k").value&&r.k!=$("#k").value)continue;const el=document.createElement("section");el.className="r";el.row=r;
el.innerHTML=`<h2>${r.n} <span>${r.a}, ${r.k}${r.t?", has writing":""}${r.q?", look closely":""}${r.x?", SDXL redone line by line":""}, ${r.s}</span></h2><div class=g>`+Object.keys(N).map(k=>`<button class=p data-v=${k}><img loading=lazy alt="${r.n} ${k}" src="img/${r.h}_${k}_${v}.jpg"><b>${N[k]}</b></button>`).join("")+"</div>";
el.onclick=e=>{const b=e.target.closest(".p");if(b){pick(el,b.dataset.v);if(cur)cur.classList.remove("cur");cur=el;el.classList.add("cur")}};paint(el,r);m.append(el)}count()}
for(const i of["#v","#w","#k"])$(i).onchange=draw;
onkeydown=e=>{if(e.target.tagName=="SELECT")return;const v={1:"orig",2:"seedvr2",3:"sdxl"}[e.key];if(v||e.key=="ArrowDown"){if(!cur)return go($(".r"));if(v)pick(cur,v);go(cur.nextElementSibling||cur);e.preventDefault()}else if(e.key=="ArrowUp"&&cur){go(cur.previousElementSibling||cur);e.preventDefault()}};
$("#x").onclick=()=>{const o={};R.forEach(r=>o[r.h]={name:r.n,pick:P[r.h]||r.d,checked:!!P[r.h]});const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)]));a.download="picks.json";a.click()};draw()
</script>'''
(O/"index.html").write_text(html.replace("__ROWS__",json.dumps(rows).replace("<","\\u003c")),encoding="utf-8"); print(len(rows),"textures on the page")
