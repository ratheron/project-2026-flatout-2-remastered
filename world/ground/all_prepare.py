# list of every different track texture: hash, name, area, target size, cut-out flag, screen coverage; most visible first
import csv, json, glob, os, collections
from pathlib import Path
H=Path.home(); A=H/"fo2work/gen/all"; A.mkdir(exist_ok=True); B=H/"fo2work/batch/tracks/in"
cov=collections.Counter()
for f in glob.glob(str(H/"fo2work/cov/*/coverage.csv")):
    lay=Path(f).parent.name; area=lay.rstrip("abc").rstrip("0123456789")
    if "syn" in f: continue
    for r in csv.DictReader(open(f)): cov[(area,r["texture"])]+=float(r["pixels"])
it={}
for r in csv.DictReader(open(A/"installed-tracks.csv",encoding="utf-8-sig")):
    p=r["Path"].split("/"); area,name=p[2],p[-1][:-4]; e=it.setdefault(r["Hash"],dict(hash=r["Hash"],name=name,area=area,w=0,h=0,paths=[],cov=0.)); e["paths"].append(r["Path"]); e["cov"]+=cov[(area,name)]
    if int(r["W"])>e["w"]: e["w"],e["h"]=int(r["W"]),int(r["H"])
for e in it.values():
    f=sorted(B.glob(e["hash"]+"*.png")); e["src"]=str(f[0]); e["cut"]=any("_c.png" in x.name for x in f) or e["name"].startswith("alpha_")
L=sorted(it.values(),key=lambda e:-e["cov"]); (A/"items.json").write_text(json.dumps(L,indent=0)); print(len(L),"items",sum(e["cut"] for e in L),"cut-outs"); print([e["name"] for e in L[:12]])
