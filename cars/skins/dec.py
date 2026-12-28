import io,struct,json
from pathlib import Path
from PIL import Image
R=Path.home()/"fo2work/cars26"; O=R/"orig"; S=R/"src"; S.mkdir(exist_ok=True)
import csv
def dec(p):
    b=bytearray(Path(p).read_bytes()); b[76:80]=struct.pack("<I",32); im=Image.open(io.BytesIO(bytes(b))); return im.convert("RGBA")
for r in csv.DictReader(open(R/"map.csv",encoding="utf-8-sig")):
    p=r["Path"].split("/")
    if p[1]!="cars": continue
    d=S/(p[2]+"-"+p[3][:-4]+".png")
    if not d.exists(): d.symlink_to(Path.home()/"fo2work/batch/cars/in"/(r["Key"]+".png"))
for f in [*O.glob("car_19/*.dds"),*O.glob("shared/*.dds")]:
    d=S/(f.parent.name+"-"+f.stem+".png")
    if not d.exists(): dec(f).save(d)
print(len(list(S.iterdir())))
import numpy as np
a=np.asarray(dec(O/"shared/lights.dds")).astype(int); b=np.asarray(Image.open(S/"shared-lights.png").convert("RGBA")).astype(int); print("decoder diff",abs(a-b).max())
