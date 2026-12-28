"""tiles for SeedVR2 and back. sv.py cut <png> <dir> <width of the input canvas> | join <dir_out> <png in> <png out> <width of the input canvas>"""
import sys, numpy as np; from pathlib import Path; from PIL import Image
Image.MAX_IMAGE_PIXELS=None; T=640; OV=96; P=32
def grid(n): k=max(1,-(-(n-OV)//(T-OV))); return [round(i*(n-T)/max(k-1,1)) for i in range(k)]
if sys.argv[1]=="cut":
    im=Image.open(sys.argv[2]).convert("RGB"); w=int(sys.argv[4]); h=round(w*im.size[1]/im.size[0]); a=np.asarray(im.resize((w,h),Image.LANCZOS)); a=np.pad(a,((P,P),(P,P),(0,0)),mode="reflect"); d=Path(sys.argv[3]); d.mkdir(parents=True,exist_ok=True); [f.unlink() for f in d.glob("*.png")]
    for y in grid(a.shape[0]):
        for x in grid(a.shape[1]): Image.fromarray(a[y:y+T,x:x+T]).save(d/f"t_{y:05d}_{x:05d}.png")
else:
    d=Path(sys.argv[2]); im=Image.open(sys.argv[3]); w=int(sys.argv[5]); h=round(w*im.size[1]/im.size[0]); k=im.size[0]/w; H,W=round((h+2*P)*k),round((w+2*P)*k); o=np.zeros((H,W,3),np.float32); c=np.zeros((H,W,1),np.float32); n=round(T*k); r=np.minimum(np.arange(n)+.5,n-np.arange(n)-.5); r=np.clip(r/(OV*k*.9),0,1); r=r*r*(3-2*r)+1e-4; m=(r[:,None]*r[None])[...,None]
    for f in sorted(d.glob("*.png")): y,x=[round(int(v)*k) for v in f.stem.split("_")[1:3]]; b=Image.open(f).convert("RGB"); b=np.asarray(b if b.size==(n,n) else b.resize((n,n),Image.LANCZOS)).astype(np.float32); o[y:y+n,x:x+n]+=b*m; c[y:y+n,x:x+n]+=m
    q=round(P*k); o=(o/c)[q:q+im.size[1],q:q+im.size[0]]; Image.fromarray(o.round().clip(0,255).astype(np.uint8)).save(sys.argv[4],compress_level=1); print("joined",sys.argv[4])
