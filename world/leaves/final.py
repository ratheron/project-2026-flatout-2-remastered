"""Collects the chosen variants (chosen.txt) into final/ with every copy of the same picture"""
from plants import *; import shutil; F_=H/'fdet/final'; shutil.rmtree(F_,ignore_errors=True)
c={(l.split()[0],l.split()[1]):l.split()[2] for l in open('chosen.txt') if l.strip()}
for g in files():
    k=next(((r.parts[2],r.stem) for r in g if (r.parts[2],r.stem) in c),None)
    if not k: print('left out',g); continue
    for r in g: d=F_/r; d.parent.mkdir(parents=True,exist_ok=True); shutil.copy(P/c[k]/r,d)
