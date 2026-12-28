"""Second picking page: only the textures that were redone. usage: picker2.py OUTDIR  -> OUTDIR/rework.html + OUTDIR/rework/*.jpg"""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
A=Path.home()/"fo2work/gen/all"; W=A/"rework"; O=Path(sys.argv[1]).expanduser(); I=O/"rework"; I.mkdir(parents=True,exist_ok=True)
L={e["hash"]:e for e in json.loads((A/"items.json").read_text())}; N=json.loads((Path.home()/"fo2work/gen/rework.json").read_text()); rows=[]
def chk(im,a,k):
    y,x=np.mgrid[:im.shape[0],:im.shape[1]]; s=max(im.shape[1]//40,4); b=np.where(((x//s+y//s)%2)[...,None],125.,90.); m=a[...,None].astype(float)/max(k,1); return (im*m.clip(0,1)+b*(1-m.clip(0,1))).clip(0,255).astype(np.uint8)
for h,d in N.items():
    e=L[h]; s=np.asarray(Image.open(e["src"]).convert("RGBA")); fx=A/"fixed"/f"{h}.png"; F={"orig":None,"seedvr2":A/"seedvr2"/f"{h}.png","sdxl":fx if fx.exists() else A/"sdxl"/f"{h}.png","a":W/f"{h}_a.png","b":W/f"{h}_b.png"}; have=[]; nw=F["a"] if F["a"].exists() else F["sdxl"]; z=Image.open(nw).size
    for k,f in F.items():
        if f is not None and not f.exists() or k=="b" and not d.get("b",True): continue
        have.append(k); q=I/f"{h}_{k}.jpg"
        if q.exists() and f is not None and q.stat().st_mtime>f.stat().st_mtime or q.exists() and f is None and Image.open(q).size==z: continue
        im=s if f is None else np.asarray(Image.open(f)); al=im[...,3] if im.shape[2]==4 else s[...,3]; c=Image.fromarray(im[...,:3]); w=z if f is None else c.size; c=np.asarray(c.resize(w,Image.NEAREST if s.shape[0]<=128 and f is None else Image.BICUBIC) if f is None else c)
        if e["cut"]: c=chk(c,np.asarray(Image.fromarray(al).resize(w,Image.NEAREST if s.shape[0]<=128 and f is None else Image.BICUBIC)),255 if s[...,3].max()>200 else s[...,3].max())
        Image.fromarray(c).save(q,quality=91 if max(w)<=2048 else 86)
    rows.append(dict(h=h,n=e["name"],a=e["area"],s="%dx%d"%z,t=d["note"],v=have,d=d.get("pick","a" if "a" in have else "sdxl"),r=round(z[1]/z[0],4)))
html='''<!doctype html><meta charset="utf-8"><title>Reworked textures</title><style>
:root{color-scheme:dark}body{margin:0;background:#181818;color:#ddd;font:15px/1.45 "Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:2;background:#222;padding:10px 16px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #444}
button,select,input{font:inherit;background:#333;color:#eee;border:1px solid #555;border-radius:4px;padding:5px 11px}button{cursor:pointer}button:focus-visible,input:focus-visible{outline:2px solid #ffd34d}
.r{padding:14px 16px 18px;border-bottom:1px solid #333}.r.cur{background:#20242b}h2{font-size:16px;margin:0;font-weight:600}h2 span{color:#999;font-weight:400}.r p{margin:2px 0 9px;color:#bbb;max-width:95ch}
.g{display:grid;gap:8px}.p{border:3px solid transparent;border-radius:4px;background:#111}.v{overflow:hidden;position:relative;cursor:pointer;touch-action:none}.v img{width:100%;height:100%;display:block;transform-origin:0 0;object-fit:fill;user-select:none;-webkit-user-drag:none}
.p button{width:100%;border:0;border-radius:0;text-align:left;background:#262626}.p.on{border-color:#ffd34d}.p.on button{color:#ffd34d}.seen h2::after{content:" - checked";color:#7fca7f;font-weight:400}.m{margin-top:9px;display:flex;gap:8px}.m input{flex:1;max-width:90ch}.m .on{background:#7a2f2f}
</style><header><b id="c"></b><button id="n">Next open one</button><button id="x">Save picks</button><span>Click a picture to choose it, or keys 1 to 5. Mouse wheel zooms all versions together, drag moves, double click zooms back out.</span></header><main></main><script>
const R=__ROWS__,K="fo2rework1",P=JSON.parse(localStorage[K]||"{}"),N={orig:"1 Original",seedvr2:"2 SeedVR2",sdxl:"3 SDXL",a:"4 New",b:"5 New, other version"},$=q=>document.querySelector(q);let cur=null;R.sort((a,b)=>a.n.localeCompare(b.n)||a.a.localeCompare(b.a));
const save=()=>{localStorage[K]=JSON.stringify(P);$("#c").textContent=`${R.filter(r=>P[r.h]&&P[r.h].p).length} of ${R.length} checked`};
function paint(el){const r=el.row,s=P[r.h]||{},c=s.p||r.d;el.classList.toggle("seen",!!s.p);el.querySelectorAll(".p").forEach(b=>b.classList.toggle("on",b.dataset.v==c));el.querySelector(".redo").classList.toggle("on",c=="redo")}
function pick(el,v){const r=el.row;P[r.h]={...P[r.h],p:v};save();paint(el)}
function go(el){if(cur)cur.classList.remove("cur");cur=el;if(el){el.classList.add("cur");el.scrollIntoView({block:"start",behavior:"instant"});scrollBy(0,-$("header").offsetHeight)}}
for(const r of R){const el=document.createElement("section");el.className="r";el.row=r;const n=r.v.length;
el.innerHTML=`<h2>${r.n} <span>${r.a}, ${r.s}</span></h2><p>${r.t}</p><div class=g style="grid-template-columns:repeat(${n},minmax(0,${r.r<.6?900:620}px))">`+r.v.map(k=>`<div class=p data-v=${k}><div class=v style="aspect-ratio:1/${r.r}"><img loading=lazy alt="${N[k]}" src="rework/${r.h}_${k}.jpg"></div><button>${N[k]}</button></div>`).join("")+`</div><div class=m><button class=redo>None of these, redo</button><input placeholder="Remark" aria-label="Remark"></div>`;
let z=1,x=0,y=0;const V=[...el.querySelectorAll(".v")],set=()=>{const w=V[0].clientWidth,h=V[0].clientHeight;x=Math.min(0,Math.max(w*(1-z),x));y=Math.min(0,Math.max(h*(1-z),y));V.forEach(v=>{v.firstChild.style.transform=`translate(${x}px,${y}px) scale(${z})`})};
V.forEach(v=>{v.addEventListener("wheel",e=>{if(e.deltaY>0&&z<=1)return;e.preventDefault();const b=v.getBoundingClientRect(),px=e.clientX-b.left,py=e.clientY-b.top,o=z;z=Math.min(16,Math.max(1,z*(e.deltaY<0?1.3:1/1.3)));if(z<1.02)z=1;x=px-(px-x)*z/o;y=py-(py-y)*z/o;set()},{passive:false});
v.onpointerdown=e=>{if(e.button)return;v.s=[e.clientX,e.clientY];v.mv=0;if(z>1){v.setPointerCapture(e.pointerId);v.d=[e.clientX-x,e.clientY-y]}};v.onpointermove=e=>{if(v.s&&Math.hypot(e.clientX-v.s[0],e.clientY-v.s[1])>5)v.mv=1;if(v.d&&v.mv){v.style.cursor="grabbing";x=e.clientX-v.d[0];y=e.clientY-v.d[1];set()}};v.onpointerup=()=>{if(v.s&&!v.mv)pick(el,v.parentNode.dataset.v);v.s=v.d=null;v.style.cursor=""};v.onpointercancel=()=>{v.s=v.d=null;v.style.cursor=""};v.ondblclick=()=>{z=1;x=y=0;set()}});
el.querySelectorAll(".p button").forEach(b=>b.onclick=()=>pick(el,b.parentNode.dataset.v));el.querySelector(".redo").onclick=()=>pick(el,"redo");const t=el.querySelector("input");t.value=(P[r.h]||{}).t||"";t.oninput=()=>{P[r.h]={...P[r.h],t:t.value};save()};
el.onpointerenter=()=>{if(cur!=el){if(cur)cur.classList.remove("cur");cur=el;el.classList.add("cur")}};$("main").append(el);paint(el)}
const open=()=>{const S=[...document.querySelectorAll(".r")];return S.find(s=>!s.classList.contains("seen"))};$("#n").onclick=()=>go(open());
onkeydown=e=>{if(e.target.tagName=="INPUT")return;const v=["orig","seedvr2","sdxl","a","b"][e.key-1];if(v&&cur&&cur.row.v.includes(v)){pick(cur,v)}};
$("#x").onclick=()=>{const o={};R.forEach(r=>{const s=P[r.h]||{};o[r.h]={name:r.n,area:r.a,pick:s.p||r.d,checked:!!s.p,remark:s.t||""}});const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)]));a.download="picks-rework.json";a.click()};save()
</script>'''
(O/"rework.html").write_text(html.replace("__ROWS__",json.dumps(rows).replace("<","\\u003c")),encoding="utf-8"); print(len(rows),"rows")
