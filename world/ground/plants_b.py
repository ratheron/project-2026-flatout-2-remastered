"""Cut-out plants: painted by SDXL as whole plants on a plain background, then keyed again, so the outline gets the new leaves too.
usage: plants_b.py gen | key      results: all/plants/<hash>.png (RGBA, target size); <hash>_w.png = before keying"""
import json, sys, time, numpy as np, torch, cv2
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path.home()/"repos/project-2026-flatout-2-remastered/python"))
from fo2.upscale import bleed
import gen_sdxl as G
A=Path.home()/"fo2work/gen/all"; O=A/"plants"; O.mkdir(exist_ok=True); L={e["hash"]:e for e in json.loads((A/"items.json").read_text())}
W=(255,255,255); BLUE=(70,120,205); far="seen from far away, isolated on a plain white background"
J={"4620BE2C9905":("photo of spruce and pine tree branches seen from above, green and brown short fine needles, thin twigs, isolated on a plain white background",W),
   "3D56B3CF5078":("photo of whole green maple trees, dense crowns of thousands of tiny green leaves, thin branches, dark trunks, "+far,W),
   "BAA729CDC906":("photo of whole green maple trees, dense crowns of thousands of tiny green leaves, thin branches, dark trunks, "+far,W),
   "E26EEC7649C4":("photo of palm trees, green palm fronds with long straight narrow pointed leaflets, rough brown trunks, bare trees with thin twigs, "+far,W,(.7,.6,5.,4,0)),
   "A8EBBF301C1A":("photo of palm trees, green palm fronds with long straight narrow pointed leaflets, rough brown trunks, bare trees with thin twigs, "+far,W,(.7,.6,5.,4,0)),
   "26A82DED4760":("photo of wild bushes with small green leaves, bare thin branches and dry twigs, "+far,W),
   "9B1AE7C09B68":("photo of wild bushes with small green leaves, bare brown thin branches and twigs, "+far,W),
   "54FF10D59579":("photo of wild bushes with small dark green leaves, bare thin branches and twigs, "+far,W),
   "E087E9B78B9C":("photo of dry desert bushes, olive green and brown thin branches, tiny pale green leaves, creosote bush, "+far,W),
   "4104DA2167C8":("photo of big dark green oak and juniper trees and bushes, dense crowns of thousands of tiny leaves, "+far,W),
   "AC93548D498C":("photo of wild bushes with small natural leaves, green shrubs, one burgundy shrub, bare brown thin branches, dry brown grass, "+far,W,(.8,.5,5.,8,.5)),
   "15296FE0AEFA":("photo of green spruce branches seen from above, short fine needles, woody stems, isolated on a plain white background",W)}
G.NEG+=", close-up, macro, big leaves, long grass, curls, swirls, tangled strings, fur, snow, white outlines, shadow on the ground"
def src(h): a=np.asarray(Image.open(L[h]["src"]).convert("RGBA")).astype(np.float32); return a[...,:3],a[...,3:]/255
def gb(x,s): t=torch.from_numpy(np.ascontiguousarray(x)).cuda().float().permute(2,0,1)[None]; return G.blur(t,s)[0].permute(1,2,0).cpu().numpy()
def key(h,im,bg):  # im: HxWx3 on bg -> RGBA. The old outline only says what is surely in and surely out; colours come out without the background
    B=np.array(bg,np.float32); c,a=src(h); H,Wd=im.shape[:2]; k=Wd/c.shape[1]
    up=lambda x: np.stack([np.asarray(Image.fromarray(x[...,i].astype(np.float32),"F").resize((Wd,H),Image.BICUBIC)) for i in range(x.shape[-1])],-1)
    ua=up(a).clip(0,1); wide=gb(ua,1.0*k); wt=a**3; old=(gb(c*wt,2.)+c*wt*.5)/np.maximum(gb(wt,2.)+wt*.5,1e-3); far=gb(c*wt,8.)/np.maximum(gb(wt,8.),1e-3); m=(gb(wt,2.)/.05).clip(0,1)
    fg=up((old*m+far*(1-m)).clip(0,190 if bg==W else 255)); d=B-fg   # colour the leaves had around here
    raw=(((B-im)*d).sum(-1,keepdims=True)/np.maximum((d*d).sum(-1,keepdims=True),1)).clip(0,1)
    notbg=((np.abs(B-im).max(-1,keepdims=True)-50)/50).clip(0,1); sure=((wide-.9)/.08).clip(0,1)*notbg
    col=((im-B*(1-np.maximum(raw,.2)))/np.maximum(raw,.2)).clip(0,255); y=lambda x:(x*np.array([.299,.587,.114])).sum(-1,keepdims=True)
    lim=np.maximum(y(fg)*2.2+25,1); col=col*np.minimum(1,lim/np.maximum(y(col),1)); al=((raw-.5)*2+.5).clip(0,1); al=np.maximum(al,sure)*((wide-.06)/.12).clip(0,1)*((gb(ua,3.*k)-.04)/.05).clip(0,1)
    p=al[...,0]*255; n,l,s,_=cv2.connectedComponentsWithStats((p>20).astype(np.uint8),connectivity=8); area=s[:,4].astype(float); strong=np.bincount(l.ravel(),(p.ravel()>170),n)
    bad=(strong<area*.3)|(area<40); bad[0]=False; p[bad[l]]=0; p[(cv2.dilate((p>150).astype(np.uint8),np.ones((13,13),np.uint8))==0)]=0   # smudges: loose pieces that are faint or tiny
    A8=(p+.5).astype(np.uint8); col=bleed((col+.5).clip(0,255).astype(np.uint8),np.where(A8>110,255,0).astype(np.uint8)); e=L[h]
    print(e["name"],e["area"],"coverage old %.3f new %.3f"%(a.mean(),A8.mean()/255),"colour old",((c*a).sum((0,1))/a.sum()).round(),"new",((col*(p[...,None]/255)).sum((0,1))/(p.sum()/255)).round(),flush=True)
    o=Image.fromarray(np.dstack([col,A8]),"RGBA")
    if o.width!=e["w"]: r,g,b,q=o.split(); z=(e["w"],e["h"]); o=Image.merge("RGBA",[x.resize(z,Image.BOX) for x in (r,g,b,q)])
    return o
if sys.argv[1]=="gen":
    p,cn=G.load()
    for h,(q,bg,*x) in J.items():
        f=O/f"{h}_w.png"
        if f.exists(): continue
        t=time.time(); v=x[0] if x else (.9,.4,5.,8,.7); c,a=src(h); r=(c*a+np.array(bg)*(1-a)+.5).clip(0,255).astype(np.uint8); o=Image.fromarray(G.generate(p,cn,r,q+", extremely detailed, sharp focus",v[0],v[1],v[2],scale=min(v[3],v[3]*512//r.shape[1]),cond_blur=v[4]*r.shape[1]/512))
        o=o if o.width==2048 else o.resize((2048,2048),Image.LANCZOS); o.save(f); print(L[h]["name"],L[h]["area"],f"{time.time()-t:.0f}s",flush=True)
if sys.argv[1]=="key":
    for h,(q,bg,*x) in J.items():
        if (O/f"{h}_w.png").exists(): key(h,np.asarray(Image.open(O/f"{h}_w.png").convert("RGB")).astype(np.float32),bg).save(O/f"{h}.png",compress_level=1)
