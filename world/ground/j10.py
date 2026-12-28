import j7
from j7 import *
s=Path(j7.__file__).read_text().split('def light3(h="CA09834A9C7C"):')[1].split("\nJOBS7=")[0]; a=s.index("    # sun visors"); b=s.index("    o=groove(o,16,12.6"); s=s[:a]+'''    # sun visors: two equal hoods, level and symmetrical
    for cx in (19.4,46.2):
        c_,sg,yp=10.3,3.1,8.2; Rr=(c_*c_+sg*sg)/(2*sg); yc=yp+Rr; an=np.arctan2(xx-cx,yc-yy); lim=np.arcsin(c_/Rr); d=np.where(np.abs(an)<lim,np.abs(np.hypot(xx-cx,yy-yc)-Rr),np.hypot(np.abs(xx-cx)-c_,yy-(yp+sg)))-.40
        fr=yc-np.sqrt((Rr*Rr-(xx-cx)**2).clip(0)); u=(xx-cx)/c_; e=np.hypot(u,(yy-(yp+sg))/(yp+sg-.9)); m=gaussian_filter(((e<1)&(yy<fr)&(np.abs(u)<1)).astype(np.float32),2.2); v=((yy-.9)/(fr-.9)).clip(0,1); sh=1.05-.34*v**1.5-.26*u*u*(.35+.65*v); o=o*(1-m[...,None])+o*sh[...,None]*np.array([.98,.95,.88])*m[...,None]; rim=np.exp(-((e-1)/.035)**2)*(yy<fr)*(np.abs(u)<1); o=o*(1-.20*rim)[...,None]
        und=np.exp(-((yy-fr)/1.0)**2)*(yy>fr)*gaussian_filter((np.abs(u)<.97).astype(np.float32),5); o=o*(1-.36*und)[...,None]; o=put(o,d,(54,49,48),.96); o=o+26*np.exp(-((np.hypot(xx-cx,yy-yc)-Rr-.30)/.10)**2)[...,None]*(np.abs(an)<lim*.98)[...,None]
'''+s[b:]
ns=dict(vars(j7)); exec('def L3(h="CA09834A9C7C"):'+s,ns); ns["L3"](); h="CA09834A9C7C"; (O/f"{h}_b.png").replace(O/f"{h}_a.png"); print("J10 DONE")
