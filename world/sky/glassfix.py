"""Plain panes. The upscaler made a maze out of the 32 px noise of alpha_windowshader*; the car glass got a green cast.
One colour (the original's average), alpha exactly the original's."""
import numpy as np, json
from sheet1 import dds, W
from PIL import Image
O=W/"flat"; O.mkdir(exist_ok=True); R={}
for f in sorted(W.glob("orig/data/tracks/*/textures/alpha_windowshader*.dds")):
    a=np.asarray(dds(f)); c=a[...,:3].reshape(-1,3).mean(0).round().astype(int); al=a[...,3]; o=np.empty_like(a); o[...,:3]=c; o[...,3]=al; n=f"{f.parts[-3]}-{f.stem}"; Image.fromarray(o).save(O/f"{n}.png"); R[n]=[a.shape[0],c.tolist(),int(al.min()),int(al.max())]
a=np.asarray(dds(W/"orig/data/cars/shared/windows.dds")); print("car glass",a[0,0],(a==a[0,0]).all()); Image.fromarray(a).save(O/"cars-windows.png"); b=a.copy(); b[...,:3]=(140,160,172); Image.fromarray(b).save(O/"cars-windows-lightblue.png")
print(json.dumps(R))
