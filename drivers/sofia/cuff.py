"""cuff.py <Sofia's menu picture> <cuff_sofia.npz>: the embroidery on her left cuff from the menu picture, as a straight strip: columns tip -> cuff, rows upper -> lower border"""
import sys, numpy as np; from PIL import Image
a=np.asarray(Image.open(sys.argv[1]).convert('RGB'),np.float32); x0,y0=2130,2520
up=np.array([(1112,262),(1040,322),(950,385),(800,470),(600,560),(400,617),(205,640)],float); lo=np.array([(1180,305),(1105,435),(990,560),(890,665),(750,785),(600,898),(440,1000)],float)
def even(L,n):
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(L,axis=0).T))]; s=np.linspace(0,1,n)*d[-1]; f=np.polyfit(d/d[-1],L,4); t=s/d[-1]; return np.stack([np.polyval(f[:,k],t) for k in(0,1)],1)
W,H=300,90; U,L=even(up,W),even(lo,W); v=np.linspace(0,1,H)[:,None,None]; Q=(U*(1-v)+L*v)/4+[x0,y0]
def take(Q):
    x,y=Q[...,0]-.5,Q[...,1]-.5; i,j=x.astype(int),y.astype(int); u,w=(x-i)[...,None],(y-j)[...,None]; return (a[j,i]*(1-u)+a[j,i+1]*u)*(1-w)+(a[j+1,i]*(1-u)+a[j+1,i+1]*u)*w
S=take(Q); S=S*[1.06,1.04,1.]+np.array([23,39,51])*((S[...,2]-S[...,0])/50).clip(0,1)[...,None];      # navy and yellow as bright as on the other sleeve in body_front
np.savez_compressed(sys.argv[2],strip=S.clip(0,255).astype('uint8'))
