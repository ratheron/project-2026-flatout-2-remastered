"""What the game's camera sees of a sky: skyview.py corner|look <out.jpg> <sky> ...   original, installed now, new; corner = straight into the corner of two sides and the top"""
import sys, numpy as np, torch, torch.nn.functional as F, os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from PIL import Image, ImageDraw
from sheet1 import dds, W
torch.set_num_threads(8)
def T(im): return torch.from_numpy(np.asarray(im.convert("RGB")).copy()).float().permute(2,0,1)[None]/255
def load(t,src):
    if src=="new": return {k:T(Image.open(W/f"sky/{t}_{k}.png")) for k in "lfrbu"}
    if src=="stage" and not (W/f"stage/data/global/skybox/{t}_u.dds").exists(): src="new"
    if src=="new": return load(t,"new")
    if src=="new2k": return {k:F.interpolate(v,scale_factor=.5,mode="area") for k,v in load(t,"new").items()}
    return {k:T(dds(W/f"{src}/data/global/skybox/{t}_{k}.dds")) for k in "lfrbu"}
def view(C,yaw,pitch,w=2560,h=1440,vf=82.4,crop=None):
    x0,y0,x1,y1=crop or (0,0,w,h); t=np.tan(np.radians(vf)/2); xs=(torch.arange(x0,x1)+.5-w/2)/(h/2)*t; ys=(h/2-torch.arange(y0,y1)-.5)/(h/2)*t; X,Y=torch.meshgrid(xs.float(),ys.float(),indexing="xy"); Z=torch.ones_like(X)
    p=np.radians(pitch); q=np.radians(yaw); Y,Z=Y*np.cos(p)+Z*np.sin(p),Z*np.cos(p)-Y*np.sin(p); X,Z=X*np.cos(q)+Z*np.sin(q),Z*np.cos(q)-X*np.sin(q)      # f = +Z, r = +X, up = +Y
    out=torch.zeros(1,3,*X.shape); a=torch.maximum(X.abs(),Z.abs())
    def put(k,m,u,v):
        g=torch.stack([u,v],-1)[None]; s=F.grid_sample(C[k],g,mode="bilinear",padding_mode="border",align_corners=False); out[:,:,m]=s[:,:,m]
    side=(Y<=a)
    for k,m,ax,d in(("f",(Z>=X.abs()),X,Z),("b",(-Z>=X.abs()),-X,-Z),("r",(X>Z.abs()),-Z,X),("l",(-X>Z.abs()),Z,-X)): d=d.clamp(min=1e-6); put(k,m&side,ax/d,(1-Y/d)*2-1)      # rows: 0 = height 1, last = horizon
    put("u",~side,X/Y.clamp(min=1e-6),Z/Y.clamp(min=1e-6))                                  # front edge = bottom row, right edge = right column
    return Image.fromarray((out[0].clamp(0,1).permute(1,2,0).numpy()*255+.5).astype(np.uint8))
if __name__=="__main__":
    mode=sys.argv[1]; N=sys.argv[3:]; V=[("original","orig"),("installed now","cur"),("new, encoded","stage")] if mode=="look" else [("original","orig"),("new","new")]; c,h=(720,520) if mode=="look" else (960,540); S=Image.new("RGB",(len(V)*(c+6),len(N)*(h+16)),(60,0,60)); d=ImageDraw.Draw(S)
    for i,t in enumerate(N):
        for j,(n,s) in enumerate(V):
            C=load(t,s); im=view(C,30,22,crop=(1000,250,1000+c,250+h)) if mode=="look" else view(C,45,38,w=c,h=h,vf=60)
            S.paste(im,(j*(c+6),i*(h+16)+14)); d.text((j*(c+6)+3,i*(h+16)+1),f"{t}: {n}",fill="white")
    S.save(W/sys.argv[2],quality=90)
