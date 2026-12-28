"""lays painted boxes over a picture. usage: compose.py <base 5120x2160> <out> <feather> <painted.png:region[:x0,y0,x1,y1,... polygon][:feather]> ...   (later ones lie on top; the outer edge of the picture is never feathered)"""
import sys, json, numpy as np; from pathlib import Path; from PIL import Image, ImageDraw; from scipy.ndimage import gaussian_filter as gf
S=Path(__file__).parent; R=json.load(open(S/"reg.json")); o=np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(np.float32); H,W=o.shape[:2]; f0=float(sys.argv[3])
for a in sys.argv[4:]:
    p=(a.split(":")+["",""])[:4]; b=R[p[1]]["box"]; f=float(p[3] or f0); w,h=b[2]-b[0],b[3]-b[1]; im=np.asarray(Image.open(p[0]).convert("RGB").resize((w,h),Image.LANCZOS)).astype(np.float32)
    if p[2]: q=list(map(float,p[2].split(","))); m=Image.new("L",(w,h)); ImageDraw.Draw(m).polygon([(q[i]-b[0],q[i+1]-b[1]) for i in range(0,len(q),2)],fill=255); m=gf(np.asarray(m).astype(np.float32)/255,f)
    else: m=np.ones((h,w),np.float32)
    x,y=np.arange(w),np.arange(h); e=lambda t: t*t*(3-2*t); g=min(f*2,200); ex=np.minimum(np.where(b[0]>0,np.clip(x/g,0,1),1),np.where(b[2]<W,np.clip((w-1-x)/g,0,1),1)); ey=np.minimum(np.where(b[1]>0,np.clip(y/g,0,1),1),np.where(b[3]<H,np.clip((h-1-y)/g,0,1),1)); m=(m*e(ex)[None]*e(ey)[:,None])[...,None]
    o[b[1]:b[3],b[0]:b[2]]=o[b[1]:b[3],b[0]:b[2]]*(1-m)+im*m
Image.fromarray((o+.5).clip(0,255).astype(np.uint8)).save(sys.argv[2],compress_level=1)
