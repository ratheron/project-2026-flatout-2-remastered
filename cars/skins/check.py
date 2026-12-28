"""numbers for the finished pictures: size, colour, shine mask, clean = damaged outside the damage. usage: check.py clean-name..."""
import sys, cv2, numpy as np, make as M
for n in sys.argv[1:]:
    for m in ("seedvr2","sdxl"):
        A={}
        for x in (n,n+"_damaged"):
            f=M.R/"done"/m/(x+".png")
            if not f.exists(): continue
            a=M.rd(f,4); s=M.rd(M.S/(x+".png"),4); d=cv2.resize(a,s.shape[1::-1],interpolation=cv2.INTER_AREA); A[x]=(a,s); g=lambda v: cv2.GaussianBlur(v,(0,0),4); e=np.abs(g(d)-g(s)); hf=lambda v: np.abs(v[...,:3]-cv2.GaussianBlur(v[...,:3],(0,0),1.5)).mean()
            print(m,x,a.shape[:2],"broad colour off mean %.2f, 99.9 %% %.1f"%(e[...,:3].mean(),np.percentile(e[...,:3],99.9)),"| shine off mean %.2f of 255"%np.abs(d[...,3]-s[...,3]).mean(),"| fine detail %.2f (plain enlargement %.2f)"%(hf(a),hf(cv2.resize(s,a.shape[1::-1],interpolation=cv2.INTER_CUBIC))))
        if len(A)==2:
            (a,s),(b,t)=A.values(); same=cv2.erode((np.abs(s-t).max(-1)<=2).astype(np.uint8),np.ones((13,13))); q=cv2.resize(same,a.shape[1::-1],interpolation=cv2.INTER_NEAREST)>0
            if q.any(): print("   clean = damaged outside the damage: %.0f %% of the picture, biggest difference %.0f"%(100*q.mean(),np.abs(a-b).max(-1)[q].max()))
