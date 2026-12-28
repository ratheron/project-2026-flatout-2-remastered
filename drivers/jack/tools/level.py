"""Ears at the height where head_front shows them (all characters).

head_front looks 3 to 8 degrees down at the head, head_left straight ahead. The rows of the side picture are put on the head with
eyes, nose, lips and chin (`side_y`), which all lie at the front; ears and the side of the head lie 300-400 px further back and come out up to
40 px too low that way, and too long. Here head_left (and its masks) is straightened once, while it is loaded: every column moves its
rows, by nothing at the face, by the full amount from the ear backwards. Everything that reads the side picture then agrees with head_front.

Hooks: auto.py `import level` (first line of the imports) and `ear=level.ear(name,ear)` at the start of make();
       ear.py  `import level; level.tables(POINTS,STONES,EDGE)` after the tables (only those that exist)
"""
import json,re
import numpy as np
from pathlib import Path
from PIL import Image
HERE=Path(__file__).resolve().parent
# top and lowest point of the ear: rows in head_left, rows in head_front (mean of both ears)
EARS=dict(playerman=((532,775.5),(533,777)),jack=((512.5,730.75),(511,721)),jason=((430,655.5),(437,645)),ray=((545,730),(548,719)),frank=((472.5,670),(474,668)),
          playerwoman=((533,730.5),(541,733)),sofia=((488,722),(500,722)),sally=((474,700),(466,661)))
# side_y of auto.py (jack: of his driver.py): (row in head_front, row in head_left) of crown, eyes, nose tip, lips, chin
FACE=dict(playerman=[(20,21),(597,585),(751,720),(870,843),(1049,1016)],jack=[(20,19),(325,318),(535,519),(587,576),(661,636),(750,711),(783,748),(864,830),(902,872),(1017,993)],jason=[(28,13),(475,473),(606,595),(730,720),(896,899)],
          ray=[(9,19),(578,573),(700,681),(815,794),(955,943)],frank=[(21,12),(515,505),(667,633),(768,740),(921,904)],playerwoman=[(28,25),(579,564),(718,686),(835,803),(982,948)],
          sofia=[(14,13),(578,536),(747,672),(872,803),(1027,965)],sally=[(10,3),(530,529),(675,651),(784,773),(933,933)])
COLUMN=dict(playerman=(530,775),jack=(503,731),jason=(525,656),ray=(600,730),frank=(596,670),playerwoman=(541,730),sofia=(526,722),sally=(588,700))      # middle of the ear in head_left
_open=Image.open; _map={}

def field(n):
    """per new row: how much further down it lies in head_left, at the ear; per column: share of it"""
    if n not in _map:
        (s0,s1),(f0,f1)=EARS[n]; a=np.array(FACE[n],float); r=np.arange(1254.); front=np.interp(r,a[:,1],a[:,0],right=np.nan); k=np.array([a[0],(f0,s0),(f1,s1),a[-1]]); d=np.interp(front,k[:,0],k[:,1])-r; d[~np.isfinite(d)|(r<a[0,1])]=0
        d=np.convolve(np.pad(d,12,mode='edge'),np.hanning(27)[1:-1]/np.hanning(27).sum(),'valid'); eye=np.array(json.load(open(HERE/'cache/lm.json'))[n+'_left'])[33,0]; w=1-np.clip((np.arange(1254.)-COLUMN[n][0]-70)/(eye-COLUMN[n][0]-70),0,1); w=np.convolve(np.pad(w,20,mode='edge'),np.ones(41)/41,'valid'); _map[n]=(d,w)
    return _map[n]

def warp(n,a,near=False):
    d,w=field(n); H,W=a.shape[:2]; k=W/1254; r=np.arange(H)[:,None]; x=np.arange(W)/k; y=r+np.interp(np.arange(H)/k,np.arange(1254),d)[:,None]*k*np.interp(x,np.arange(1254),w)[None]; j=np.arange(W)[None]; g=lambda i: a[i.clip(0,H-1),j].astype(np.float32)
    if near: return a[np.rint(y).astype(int).clip(0,H-1),j]
    i=np.floor(y).astype(int); f=(y-i).astype(np.float32); f=f[...,None] if a.ndim==3 else f; p,q,s,t=g(i-1),g(i),g(i+1),g(i+2); o=q+.5*f*(s-p+f*(2*p-5*q+4*s-t+f*(3*(q-s)+t-p))); return o.clip(0,255).round().astype(a.dtype)

def name(path):
    p=str(path).replace('\\','/'); m=re.search(r'(?:/([a-z]+)/head_left|fig-([a-z]+)-head_left|/([a-z]+)_left_(?:hair|class|matte))\.png$',p); n=next((g for g in m.groups() if g),None) if m else None; return n if n in EARS else None

def open_(fp,*a,**k):
    im=_open(fp,*a,**k); n=name(fp) if isinstance(fp,(str,Path)) else None
    if n is None: return im
    im.load(); return Image.fromarray(warp(n,np.asarray(im.convert('RGB') if im.mode in('RGBA','P') and 'head_left' in str(fp) else im),'_class' in str(fp)))
Image.open=open_

def rows(n,p):
    """points (column, row, ...) of head_left -> of the straightened picture"""
    if n not in EARS: return p
    d,w=field(n); out=[]
    for q in p: r=np.arange(1254.); v=np.interp(q[1],r+d*np.interp(q[0],r,w),r); out.append((q[0],round(float(v),2),*q[2:]))
    return out

def ear(n,e): return e if e is None or n not in EARS else {**e,**{k:rows(n,[e[k]])[0] for k in('top','lobe')}}

def tables(*T):
    for t in T:
        for n in t: t[n]=rows(n,t[n])
