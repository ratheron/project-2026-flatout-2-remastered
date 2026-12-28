"""Road-line textures stripe by stripe: every painted line is upscaled on its own, so nothing grows into the gaps between
them; the transparency is upscaled as its own picture and cuts the lines out.   usage: lines.py prep|sdxl|join"""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
G=Path.home()/"fo2work/gen"; A=G/"all"; O=G/"lines"; O.mkdir(exist_ok=True); step=sys.argv[1]
L=[e for e in json.loads((A/"items.json").read_text()) if e["name"].startswith("alpha_traffic_line")]
def bands(al):  # [(first row, end row)] of each line; the empty rows between two lines go half to each
    h=al.shape[0]; on=(al>al.max()*.3).mean(1)>.25; r=[]; y=0
    while y<h:
        if on[y]:
            z=y
            while z<h and on[z]: z+=1
            if z-y>=3: r.append([y,z])
            y=z
        else: y+=1
    m=[0]+[(a[1]+b[0]+1)//2 for a,b in zip(r,r[1:])]+[h]; return list(zip(m,m[1:]))
def paint(rgb,al):  # one line with its own paint continued into everything transparent
    w=(al/max(al.max(),1.)).clip(0,1)**2; w[w<.08]=0; f=rgb.astype(float); out=np.zeros_like(f); got=np.zeros(al.shape)
    for s in (1,2,4,8,16,40):
        k=lambda x: gaussian_filter(x,s,mode=("nearest","wrap")); d=k(w); c=np.stack([k(f[...,i]*w) for i in range(3)],-1)/np.maximum(d,1e-6)[...,None]; t=np.clip(d*6,0,1)*(1-got); out+=c*t[...,None]; got+=t
    out+= (1-got)[...,None]*(f*w[...,None]).sum((0,1))/w.sum(); q=np.clip((al/max(al.max(),1.)-.35)/.3,0,1)[...,None]; return (f*q+out*(1-q)).clip(0,255)
def src(e): a=np.asarray(Image.open(e["src"]).convert("RGBA")); return a[...,:3],a[...,3].astype(float)
if step=="prep":
    (O/"alpha").mkdir(exist_ok=True)
    for e in L:
        rgb,al=src(e); print(e["area"],al.shape,bands(al)); g=np.pad(al,((32,32),(32,32)),mode="wrap"); Image.fromarray((g*255/al.max()).clip(0,255).astype("uint8")).convert("RGB").resize((g.shape[1],g.shape[0])).save(O/"alpha"/f"{e['hash']}.png")
    hs={Image.open(f).size for f in (O/"alpha").glob("*.png")}; print(hs)
    for s in hs:
        d=O/f"alpha_{min(s)*4}"; d.mkdir(exist_ok=True); [f.rename(d/f.name) for f in (O/"alpha").glob("*.png") if Image.open(f).size==s]
if step=="sdxl":
    sys.path.insert(0,str(G)); from gen_sdxl import load, generate; p,cn=load()
    for e in L:
        rgb,al=src(e); h,w=al.shape; k=e["w"]//w; out=np.zeros((h*k,w*k,3),"uint8")
        for i,(a,b) in enumerate(bands(al)):
            t=paint(rgb[a:b],al[a:b]); m=t.reshape(-1,3).mean(0); col="yellow" if m[2]<m[0]*.8 else "white"; one=np.concatenate([t,t[::-1]]); n=-(-128//len(one)); tile=np.concatenate([one]*n).astype("uint8")
            o=generate(p,cn,tile,f"close-up photo of worn {col} road marking paint, one flat painted surface, fine grain, small chips and scratches, extremely detailed, sharp focus",.6,.6,5.,wrap=True,scale=8)
            o=np.asarray(Image.fromarray(o).resize((w*k,len(tile)*k),Image.LANCZOS)); out[a*k:b*k]=o[:(b-a)*k]; print(e["area"],i,a,b,col,flush=True)
        Image.fromarray(out).save(O/f"{e['hash']}_rgb.png")
if step=="join":
    def chk(w,h): y,x=np.mgrid[:h,:w]; return np.where(((x//32+y//32)%2)[...,None],np.array([120,120,125]),np.array([85,85,90])).astype(float)
    rows=[]
    for e in L:
        rgb,al=src(e); h,w=al.shape; k=e["w"]//w; W,H=w*k,h*k; f=next(O.glob(f"alpha_*_out/{e['hash']}.png")); im=Image.open(f).convert("L"); im=im if im.size==((w+64)*k,(h+64)*k) else im.resize(((w+64)*k,(h+64)*k),Image.LANCZOS)
        x=np.asarray(im)[32*k:-32*k,32*k:-32*k].astype(float)/255; b=np.asarray(Image.fromarray((al/al.max()*255).astype("uint8")).resize((W,H),Image.BICUBIC)).astype(float)/255
        x=np.clip(x-gaussian_filter(x,1.5*k,mode="wrap")+gaussian_filter(b,1.5*k,mode="wrap"),0,1); near=maximum_filter(al,3,mode="wrap")>0; x*=np.asarray(Image.fromarray((near*255).astype("uint8")).resize((W,H),Image.BICUBIC))>127
        pl=np.median(al[al>al.max()*.5])/al.max(); hard=(np.abs(al-pl*al.max())<20).mean()/max((al>0).mean(),1e-6)>.8
        if hard: x=np.clip((x/pl-.5)*1.8+.5,0,1)*pl     # lines that are simply on or off: keep the edge crisp
        a=(x*al.max()).round().astype("uint8"); c=np.asarray(Image.open(O/f"{e['hash']}_rgb.png")); Image.fromarray(np.dstack([c,a])).save(O/f"{e['hash']}.png"); (A/"fixed").mkdir(exist_ok=True); Image.fromarray(np.dstack([c,a])).save(A/"fixed"/f"{e['hash']}.png"); print(e["area"],"hard" if hard else "soft","mean alpha",round(al.mean()),round(a.mean()))
        m=al.max(); T=lambda c,x: c*np.clip(x/m,0,1)[...,None]+chk(W,H)*(1-np.clip(x/m,0,1)[...,None]); o=np.asarray(Image.fromarray(rgb).resize((W,H),Image.BICUBIC)).astype(float); r=[T(o,b*m)]
        old=A/"sdxl"/f"{e['hash']}.png"; r.append(T(np.asarray(Image.open(old).convert("RGB")).astype(float),b*m) if old.exists() else np.full((H,W,3),40.)); r.append(T(c.astype(float),a.astype(float))); rows.append(np.concatenate([z for q in r for z in (q,np.full((H,12,3),20.))],1))
    Image.fromarray(np.concatenate([z for q in rows for z in (q,np.full((12,q.shape[1],3),20.))],0).clip(0,255).astype("uint8")).save(O/"sheet.png")
