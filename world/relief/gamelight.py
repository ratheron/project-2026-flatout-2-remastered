"""Sun (c20) and colour of the shine (c22) of every layout as the game sets them, from its draw logs (plants/fo2_look.cpp, look_draws.txt; one folder per layout). usage: gamelight.py folder ...   -> gamelight.json {layout: [sun, shine]}, which rend.py then uses"""
import sys,re,json,collections; from pathlib import Path; import paths,numpy as np
f=Path('gamelight.json'); G=json.loads(f.read_text()) if f.exists() else {}; F=Path('tmp/suns.json'); old=json.loads(F.read_text()) if F.exists() else {}
for l in sys.argv[1:]:
    for d in sorted(Path(l).glob('*/draws.txt')):
        C=collections.Counter()
        for x in open(d,errors='replace'):
            if ' fog' in x and 'c22(' in x and re.search(r'pscrc (2d25500a|4a92a3d9|b51717d2|b9d4cd70|e070d350|f5e47abb)',x): C[(re.search(r'c20\(([^)]*)\)',x)[1],re.search(r'c22\(([^)]*)\)',x)[1])]+=1
        if not C: print(d,'nothing'); continue
        (s,p),n=C.most_common(1)[0]; s=[float(v) for v in s.split()[:3]]; p=[float(v) for v in p.split()[:3]]; L=d.parent.name; G[L]=[s,p]; o=np.array(old.get(L,[0,0,0]),float); o/=max(np.linalg.norm(o),1e-9); print(f'{L:9s} sun {np.round(s,3)} estimated {np.round(o,3)} angle {np.degrees(np.arccos(min(1,o@np.array(s)))):.1f} deg | shine {p} | {len(C)} kinds, {n} draws')
f.write_text(json.dumps(G))
