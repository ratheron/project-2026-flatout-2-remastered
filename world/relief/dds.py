import io,numpy as np; from pathlib import Path; from PIL import Image; from paths import WORLD,GAME
Image.MAX_IMAGE_PIXELS=None
def find(area,name):
    for r in (WORLD,GAME):
        p=r/area/'textures'/(name.lower()+'.dds')
        if p.exists(): return p
    raise SystemExit('no '+name)
def load(p):
    b=bytearray(Path(p).read_bytes()); b[76]=32; return Image.open(io.BytesIO(bytes(b))).convert('RGBA')
