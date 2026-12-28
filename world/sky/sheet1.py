# contact sheets of all backdrops and skies (orig)
import sys, struct, io, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
W=Path.home()/"fo2work/world26"
def dds(p):
    b=bytearray(Path(p).read_bytes()); b[76:80]=struct.pack("<I",32); return Image.open(io.BytesIO(bytes(b))).convert("RGBA")
if __name__=="__main__":
    fs=sorted(W.glob("orig/data/tracks/*/textures/*_background*.dds")); fs=[f for f in fs if "darts" not in f.name]
    n=6; s=400; S=Image.new("RGB",(n*(s+6),-(-len(fs)//n)*(s+20)),(60,0,60)); d=ImageDraw.Draw(S)
    for i,f in enumerate(fs):
        im=dds(f); a=np.asarray(im.getchannel("A")); x,y=i%n*(s+6),i//n*(s+20); S.paste(im.convert("RGB").resize((s,s)),(x,y+16)); d.text((x+2,y+2),f"{f.parts[-3]}/{f.stem} {im.size} a{a.min()}-{a.max()} {a.mean():.0f}",fill="white")
    S.save(W/"bg.jpg",quality=85)
    sets=sorted({f.stem[:-2] for f in W.glob("orig/data/global/skybox/*.dds")}); s=220; S=Image.new("RGB",(5*(s+4),len(sets)*(s+14)),(60,0,60)); d=ImageDraw.Draw(S)
    for i,t in enumerate(sets):
        for j,k in enumerate("lfrbu"):
            im=dds(W/f"orig/data/global/skybox/{t}_{k}.dds").convert("RGB"); S.paste(im.resize((s,int(s*im.height/im.width))),(j*(s+4),i*(s+14)+12))
        d.text((2,i*(s+14)),f"{t} l f r b u {im.size}",fill="white")
    S.save(W/"sky.jpg",quality=85)
