"""traffic_light: the painted shades follow the model's own edges (lens edge and outer edge of the real 3D shade, from uvedge.py)"""
import j7, shutil
from j7 import *
s=Path(j7.__file__).read_text().split('def light3(h="CA09834A9C7C"):')[1].split("\nJOBS7=")[0]; a=s.index("    # sun visors"); b=s.index("    o=groove(o,16,12.6"); s=s[:a]+'''    # inside of the sun shades: dark line where the shade meets the lens, darker towards the lens and the top
    from matplotlib.path import Path as MP
    from scipy.ndimage import distance_transform_edt as edt
    ln=lambda P: np.min([seg(*P[i],*P[i+1],0.) for i in range(len(P)-1)],0)
    LE=([(8.88,12.60),(13.05,9.42),(18.28,9.62),(23.44,10.48),(28.45,12.01)],[(56.48,11.74),(51.93,9.14),(46.70,9.23),(41.57,10.29),(36.62,12.00)])
    OU=([(7.28,11.54),(12.16,7.26),(19.23,.22),(25.60,1.29),(31.78,3.18)],[(57.91,10.47),(52.50,6.87),(45.39,-.12),(39.06,1.19),(32.96,3.31)])
    for E_,U_ in zip(LE,OU):
        x0_,x1_=E_[0][0],E_[-1][0]; ext=lambda P,k=.9: [tuple(np.array(P[0])+(np.array(P[0])-np.array(P[1]))*k/np.hypot(*(np.array(P[0])-np.array(P[1]))))]+P+[tuple(np.array(P[-1])+(np.array(P[-1])-np.array(P[-2]))*k/np.hypot(*(np.array(P[-1])-np.array(P[-2]))))]
        dl,du=ln(ext(E_)),ln(ext(U_)); poly=MP(np.array(U_+E_[::-1])); ins_=poly.contains_points(np.stack([xx.ravel(),yy.ravel()],1)).reshape(xx.shape); out=edt(~ins_)/Z; m=gaussian_filter(np.clip(1.25-out,0,1).astype(np.float32),4)
        v=dl/(dl+du+1e-3); tt=((xx-x0_)/(x1_-x0_)).clip(0,1); sh=.60+.44*v**.75-.13*tt**1.5*(1-v*.6); o=o*(1-m[...,None])+o*sh[...,None]*np.array([.98,.95,.88])*m[...,None]
        o=o*(1-.30*np.exp(-(dl.clip(0)/1.0)**2)*m)[...,None]; o=put(o,dl-.52,(46,42,42),.96); o=o+16*np.exp(-((dl-.72)/.13)**2)[...,None]*ins_[...,None]; o=o+26*np.exp(-(du/.22)**2)[...,None]*m[...,None]
'''+s[b:]
h="CA09834A9C7C"; (T/"turned.png").exists() or shutil.copy(O/f"{h}_a.png",T/"turned.png")
ns=dict(vars(j7)); exec('def L3(h="CA09834A9C7C"):'+s,ns); ns["L3"](); (O/f"{h}_b.png").replace(O/f"{h}_a.png"); print("J12 DONE")
