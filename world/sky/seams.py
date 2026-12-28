"""Do the four strips of a panorama continue into each other? seams.py <file.png> ...: step of colour and outline across every joint as the game cuts the strips (0.00195 at each end), against the usual step between neighbouring columns there"""
import sys, numpy as np
from PIL import Image
for f in sys.argv[1:]:
    a=np.asarray(Image.open(f).convert("RGBA")).astype(float); h=a.shape[0]//4; w=a.shape[1]; c=.00195*w
    def col(i,x):      # strip i at place x (px, between columns)
        s=a[(i%4)*h:(i%4+1)*h]; k=int(np.floor(x-.5)); t=x-.5-k; return s[:,max(k,0)]*(1-t)+s[:,min(k+1,w-1)]*t
    out=[]
    for i in range(4):
        l=[col(i,w-c-q) for q in (16,12,8,4,0)]; r=[col(i+1,c+q) for q in (0,4,8,12,16)]; d=lambda p,q: np.abs(p[:,:3]-q[:,:3]).mean(1)[np.minimum(p[:,3],q[:,3])>200].mean()
        usual=np.mean([d(l[k],l[k+1]) for k in range(4)]+[d(r[k],r[k+1]) for k in range(4)]); top=lambda p: np.argmax(p[:,3]>128); out.append(f"{d(l[-1],r[0]):.1f}/{usual:.1f} top {top(l[-1])}|{top(r[0])}")
    print(f.split("/")[-1],"  ".join(out))
