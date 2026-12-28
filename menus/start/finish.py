"""Last step on the CPU: colour and light, fine grain, then the game's own graphics over it exactly as python/fo2/menu_backgrounds.py does. usage: finish.py <in 5120x2160> <picture> <variant> [key=value ...]
writes final/<picture>_<variant>_clean_5120x2160.png and, per screen that uses the picture, final/<screen>_<variant>_{219,169}.png"""
import sys, numpy as np; from pathlib import Path; from PIL import Image; from scipy.ndimage import gaussian_filter as gf, zoom
Image.MAX_IMAGE_PIXELS=None; W=Path.home()/"fo2work/menu26"; O=W/"final"; O.mkdir(exist_ok=True); f,n,v=sys.argv[1:4]; A=dict(sat=1.,warm=0.,gain=1.,gamma=1.,lock=0.,ref="",grain=1.6,sharp=.35,seed=1,contrast=0.,soft="",softness=1.,defocus=2.); A.update({k:(type(A[k])(x)) for k,x in (a.split("=") for a in sys.argv[4:])})
a=np.asarray(Image.open(f).convert("RGB")).astype(np.float32)/255; H,Wd=a.shape[:2]; L=np.array([.299,.587,.114],np.float32); assert (Wd,H)==(5120,2160)
if A["soft"]:      # depth of field: stands and sky from the picture before the last sharpening
    from PIL import ImageDraw; from scenes import S as SC; b=np.asarray(Image.open(A["soft"]).convert("RGB")).astype(np.float32)/255; b=np.dstack([gf(b[...,i],A["defocus"]) for i in range(3)]); K=SC[n]
    def area(L,s): m=Image.new("L",(1280,540),0); d=ImageDraw.Draw(m); [d.polygon([(p*.64,q*.64) for p,q in g],fill=255) for g in L]; return np.asarray(Image.fromarray(gf(np.asarray(m).astype(np.float32)/255,s)).resize((Wd,H),Image.BICUBIC))
    m=np.clip(area(K["soft"],2.)*(1-area(K.get("keep",[]),1.5)),0,1)[...,None]*A["softness"]; a=a*(1-m)+b*m
if A["lock"]:      # large-area colour and light taken over from a reference (radius about 1/25 of the width), lock = how much
    r=np.asarray(Image.open(A["ref"]).convert("RGB").resize((320,135),Image.BOX)).astype(np.float32)/255; s=np.asarray(Image.fromarray((a*255).astype(np.uint8)).resize((320,135),Image.BOX)).astype(np.float32)/255; d=np.dstack([gf(r[...,i]-s[...,i],9,mode="nearest") for i in range(3)]); d=np.dstack([np.asarray(Image.fromarray(d[...,i]).resize((Wd,H),Image.BICUBIC)) for i in range(3)]); a=a+A["lock"]*d
y=(a@L)[...,None]; a=y+(a-y)*A["sat"]; a=a*np.array([1+A["warm"],1,1-A["warm"]],np.float32)*A["gain"]; a=np.clip(a,0,1)**A["gamma"]; a=a+A["contrast"]*a*(1-a)*(2*a-1)*2
y=(a@L); hi=y-gf(y,1.1); a=a+(A["sharp"]*np.clip(hi,-.06,.06))[...,None]      # a little edge sharpness, capped so that no bright rims appear
g=np.random.default_rng(int(A["seed"])); k=gf(g.normal(0,1,(H,Wd)).astype(np.float32),.6); k/=k.std(); c=gf(g.normal(0,1,(H,Wd,3)).astype(np.float32),(.8,.8,0)); c/=c.std(); y=np.clip(a@L,0,1); w=(.35+.65*4*y*(1-y))[...,None]; a=a+(k[...,None]+.35*c)*w*A["grain"]/255
o=Image.fromarray((np.clip(a,0,1)*255+.5).astype(np.uint8)); o.save(O/f"{n}_{v}_clean_5120x2160.png",compress_level=4)
S={"generic6_bg":["sky_chevrons","title","hazard_panel"],"loading_default":["sky_chevrons","title","loading_shade","loading_bar"],"next_race_bg":["next_race_rows","next_race_banner"],"menu_background":[]}
for s in (["generic6_bg","loading_default"] if n.startswith("generic6") else ["menu_background","next_race_bg"]):
    for suf,cw in (("219",5120),("169",3840)):
        x0=(5120-cw)//2; i=o.crop((x0,0,x0+cw,2160)).convert("RGBA")
        for l in S[s]:
            p=Image.open(W/f"layers/{l}.png").convert("RGBA")
            if l=="loading_bar": b=p.getchannel("A").getbbox(); l0,l1=round(70*cw/640),round(571*cw/640); q=p.crop(b).resize((l1-l0,b[3]-b[1]),Image.BICUBIC); t=Image.new("RGBA",i.size); t.paste(q,(l0,b[1])); i=Image.alpha_composite(i,t)
            else: i=Image.alpha_composite(i,p.crop((x0,0,x0+cw,2160)))
        i.convert("RGB").save(O/f"{s}_{v}_{suf}.png",compress_level=4)
print("finished",n,v,flush=True)
