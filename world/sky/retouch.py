"""Small repairs on finished pictures in backdrop4/ (run after post, before bgtimes carry; running it twice changes nothing more).
retouch.py city_night   red mark that looked like a digit on the tower in strip 4 -> plain wall, the two warning lamps below it stay, both red
retouch.py holes <area/name> [x0:x1:y0:y1,...]   small gaps of sky inside the land and thin sky-coloured cracks just under the outline get the rock or wood beside them; in the named places (strip coordinates of the 4096 file) the ragged line is closed too"""
import sys, os, numpy as np
from PIL import Image
from scipy import ndimage as nd
from sheet1 import W
def save(a,f): Image.fromarray(np.clip(a+.5,0,255).astype(np.uint8)).save(f.with_suffix(".tmp"),format="PNG",compress_level=1); os.replace(f.with_suffix(".tmp"),f)
def fill(rgb,known,todo,sig=5,seed=1):
    """colour from the known surroundings plus their own fine structure (taken from a shifted place)"""
    k=known.astype(np.float32); w=nd.gaussian_filter(k,sig)+1e-4; base=np.stack([nd.gaussian_filter(rgb[...,i]*k,sig)/w for i in range(3)],2); i=nd.distance_transform_edt(~known,return_distances=False,return_indices=True); base=np.where((w>.02)[...,None],base,rgb[i[0],i[1]])
    low=np.stack([nd.gaussian_filter(rgb[...,q],3) for q in range(3)],2); det=np.roll(rgb-low,-34,0)*np.roll(nd.binary_erosion(known,iterations=6),-34,0)[...,None]; m=nd.gaussian_filter(nd.binary_dilation(todo,iterations=1).astype(np.float32),.8)[...,None]; return rgb*(1-m)+(base+det)*m
if sys.argv[1]=="city_night":
    f=W/"backdrop4/city-city_background_night.png"; a=np.asarray(Image.open(f)).astype(np.float32); x0,x1,y0,y1=546,563,3380,3402
    r=a[y0:y1,x0:x1,0]-a[y0:y1,x0:x1,1]
    if r.max()>60: q=a[y0:y1,x0-20:x1-20,:3].copy(); m=nd.gaussian_filter(np.pad(np.ones((y1-y0-2,x1-x0-2)),1),.7)[...,None]; a[y0:y1,x0:x1,:3]=a[y0:y1,x0:x1,:3]*(1-m)+q*m
    b=a[3400:3420,574:592,:3]; h=(b[...,0]>b[...,2]*1.8)&(b[...,0]>60); b[...,1]=np.where(h,np.minimum(b[...,1],b[...,0]*.38),b[...,1]); b[...,2]=np.where(h,np.minimum(b[...,2],b[...,0]*.36),b[...,2]); save(a,f); print("lamps done")
if sys.argv[1]=="holes":
    n=sys.argv[2]; f=W/f"backdrop4/{n.replace('/','-')}.png"; a=np.asarray(Image.open(f)).astype(np.float32); P=[tuple(map(int,q.split(":"))) for q in sys.argv[3].split(",")] if len(sys.argv)>3 else []; tot=0
    for s in range(4):
        b=a[s*1024:(s+1)*1024]; al=b[...,3]/255; so=al>.5; l,_=nd.label(np.pad(~so,((2,0),(0,0)),constant_values=True)); sky=(l==l[0,0])[2:]; hole=~so&~sky; k=nd.sum(hole,l[2:],range(l.max()+1)); hole&=np.isin(l[2:],np.nonzero(k<3000)[0])      # the see-through strip along the lower edge stays
        l,_=nd.label(so); k=nd.sum(so,l,range(l.max()+1)); loose=so&np.isin(l,np.nonzero(k<400)[0]); new=al.copy(); new[nd.binary_dilation(loose,iterations=2)&~nd.binary_dilation(so&~loose,iterations=2)]=0; todo=nd.binary_dilation(hole,iterations=2)&~nd.binary_dilation(sky,iterations=2)|hole; new[todo]=1
        for x0,x1,y0,y1 in P:
            if y0//1024!=s: continue
            y0-=s*1024; y1-=s*1024; q=16; c=np.zeros_like(so); v=np.pad(new[y0:y1,x0:x1]>.4,q,mode="edge"); v=nd.binary_closing(v,structure=np.hypot(*np.mgrid[-9:10,-9:10])<9.5); v=nd.binary_opening(v,structure=np.hypot(*np.mgrid[-3:4,-3:4])<3.3)[q:-q,q:-q]; e=np.clip(nd.gaussian_filter(v.astype(np.float32),1.)*2.2-.6,0,1); old=new[y0:y1,x0:x1].copy(); new[y0:y1,x0:x1]=e; c[y0:y1,x0:x1]=v&(old<.9); todo|=c
            sub=b[y0:y1,x0:x1,:3]; d=np.abs(sub-np.array((232,236,242))).max(2); todo[y0:y1,x0:x1]|=nd.binary_dilation((d<52)|(sub.min(2)>172),iterations=2)&v      # pale cracks = the painted sky behind the rock
        solid=(new>.9)&~todo&(al>.97)&~nd.binary_dilation(sky,iterations=3); b[...,:3]=fill(b[...,:3],solid,todo); b[...,3]=new*255; tot+=int(todo.sum())
    save(a,f); print(n,"filled",tot,"pixels")
