"""The 2006 crash picture (4:3, cars 19 and 89) in the middle of a 21:9 canvas; the sides that never existed are roughly filled for SDXL to paint over: facade mirrored, tail of the right car and dust from the redrawn picture (same car position and size there)."""
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter as gf
import pathlib; B=pathlib.Path.home()/"fo2work/menu26"; D=str(B/"src")+"/"; X0,X1,H,W=560,2000,1080,2560
def lp(a,s): return np.dstack([gf(a[...,i],s) for i in range(3)])
o=np.asarray(Image.open(D+"canvas_bg.tga").convert("RGB").resize((1440,1080),Image.LANCZOS)).astype(np.float32)
z=Image.open(D+"menu_background_219.tga").convert("RGB"); y0=round(128*2.25); h=round(1440*z.size[1]/z.size[0]); z=np.asarray(z.resize((1440,h),Image.LANCZOS)).astype(np.float32)
from scipy.ndimage import shift
b=(0,0,0); best=None       # the sharper Zoom copy, moved by up to a few pixels onto the original
g=lambda a:a@np.array([.299,.587,.114],np.float32); O=g(o)
for dy in range(-6,7):
    for dx in range(-2,3):
        q=g(z)[20:-20,20:-20]; r=O[y0+20+dy:y0+h-20+dy,20+dx:1440-20+dx]; e=1-np.corrcoef(q.ravel(),r.ravel())[0,1]
        if best is None or e<best[0]: best=(e,dy,dx)
print("zoom copy fits at",best); y0+=best[1]
f=o.copy(); f[y0:y0+h]=z; f=np.clip(f-lp(f,14)+lp(o,14),0,255); w=np.zeros((1080,1440,1),np.float32); w[y0+30:y0+h-30]=1; w=gf(w[...,0],10)[...,None]; o=o*(1-w)+f*w
cur=np.asarray(Image.open(B/"src/next_race_bg.png").convert("RGB").resize((2560,1080),Image.LANCZOS)).astype(np.float32); yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
sh=np.zeros((H,W,3),np.float32); sh[79:,6:]=cur[:H-79,:W-6]; sh[:79]=sh[79:80]; sh[:,:6]=sh[:,6:7]
c=np.zeros((H,W,3),np.float32); c[:,X0:X1]=o; c[:,X1:]=o[:,::-1][:,:W-X1]; c[:,:X0]=o[:,::-1][:,-X0:]
sm=lambda a,lo,hi: np.clip((a-lo)/(hi-lo),0,1)
tone=np.array([1.0,.965,.85],np.float32); s2=np.clip((sh*1.3+8)*tone,0,255)
# right: tail of the car, streaks and dust; the ground further down is the mirrored original
m=sm(xx,1925,2000)*sm(yy,330,400)*(1-sm(yy,850,930)); c=c*(1-m[...,None])+s2*m[...,None]
# left: the facade goes on with the mirrored right wing (same lean of the pillars), under it a piece of wall without cars, dust in front, ground with the shadow running on
wing=c[:,:][:,np.clip(2520-np.arange(0,640),0,W-1)]; m=(sm(xx[:,:640],640,575)*(yy[:,:640]<296))[...,None]; c[:,:640]=c[:,:640]*(1-m)+wing*m
wall=np.array(o[:,560:725]); q=wall[436:470]; wall[470:]=np.concatenate([q[::-1],q]*20,0)[:H-470]; wall=np.concatenate([wall[:,::-1],wall]*2,1)[:,-X0:]; L=c[:,:X0].copy(); m=sm(yy[:,:X0],285,300)[...,None]
k=o[300:460,0:14].mean((0,1))/wall[300:460,-14:].mean((0,1)); wall=wall*(1+(k-1)*np.clip(1-(X0-xx[:,:X0])/260,0,1)[...,None]); L=L*(1-m)+wall*m
g0=np.array(o[:,::-1][:,-X0:]); g0[640:830]=g0[830:1020][::-1]; tex=np.clip(g0/np.maximum(lp(g0,9),1),.6,1.5); tex=1+(tex-1)*(.25+.75*sm(yy[:,:X0],850,940))[...,None]; lit=o[745:850,0:70].mean((0,1)); dark=o[940:1060,0:60].mean((0,1)); ln=885+.35*(X0-xx[:,:X0]); m=sm(yy[:,:X0],ln-14,ln+22)[...,None]; ground=np.clip(tex*(lit*(1-m)+dark*m),0,255)
low=sm(yy[:,:X0],660,720)[...,None]; L=L*(1-low)+ground*low
d=np.asarray(Image.fromarray(s2[:,:430].astype(np.uint8)).resize((X0,H),Image.LANCZOS)).astype(np.float32); m=(sm(yy[:,:X0],470,640)*(1-sm(yy[:,:X0],790,900))*(1-.97*sm(xx[:,:X0]+(yy[:,:X0]-650)*.4,120,500))*.9)[...,None]; L=L*(1-m)+d*m
a=np.clip(1-(X0-1-xx[:,:X0])/14,0,1)[...,None]*(yy[:,:X0]>296)[...,None]; L=L*(1-a)+np.repeat(o[:,1:2],X0,1)*a; c[:,:X0]=L
Image.fromarray(np.clip(c,0,255).astype(np.uint8)).save(B/"src/orig2006_bg.png")
