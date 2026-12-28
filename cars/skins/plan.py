"""what is left for cars-all.sh. usage: plan.py plan | blocks | names BLOCK (all pictures of the block still missing) | clean BLOCK (without the damaged ones) | lead BLOCK (the first of every artwork, for the description)"""
import json, os, re, sys
from pathlib import Path
R=Path.home()/"fo2work/cars26"; S=R/"src"; key=lambda s:[int(x) if x.isdigit() else x for x in re.split(r"(\d+)",s)]
A=sorted((p.stem for p in S.glob("*.png") if re.match(r"(car_\d+|shared)-",p.name) and not re.search(r"flares|shadow",p.name)),key=key); G=json.loads((R/"groups.json").read_text()) if (R/"groups.json").exists() else []
block=lambda n: "shared" if n.startswith("shared") else "%02d"%((int(n.split("-")[0][4:])-1)//5)
done=lambda n: all((R/"done"/m/(n+".png")).exists() for m in os.environ.get("MODELS","seedvr2 sdxl").split()); left=[n for n in A if not done(n) and (not os.environ.get('ONLY') or n.replace('_damaged','') in os.environ['ONLY'].split())]
c=sys.argv[1]; b=sys.argv[2] if len(sys.argv)>2 else ""; N=[n for n in left if block(n)==b]; clean=lambda n: n.replace("_damaged","")
if c=="blocks": print(*sorted({block(n) for n in left}))
if c=="names": print(*sorted({m for n in N for m in (clean(n),clean(n)+"_damaged") if m in A},key=key))
if c=="clean": print(*sorted({clean(n) for n in N},key=key))
if c=="lead": print(*sorted({g[0] for g in G for n in g if n in {clean(x) for x in N}}|{n for n in N if "tire" in n or "common" in n},key=key))
if c=="plan":
    big=[n for n in left if n.startswith("car")]; sv=sum(not (R/"sv"/(n+".png")).exists() for n in big); sx=sum(not (R/"sx"/(n+".png")).exists() for n in big); D=json.loads((R/"look.json").read_text()) if (R/"look.json").exists() else {}; lk=len({g[0] for g in G}-set(D)); T=json.loads((R/"times.json").read_text()) if (R/"times.json").exists() else dict(sv=44,sx=65,look=50,rest=5)
    print(len(A),"pictures,",len(left),"left; hours: SeedVR2 %.1f, SDXL %.1f, looking %.1f, finishing %.1f, together %.1f"%(*[x/3600 for x in (sv*T["sv"],sx*T["sx"],lk*T["look"],len(big)*T["rest"])],(sv*T["sv"]+sx*T["sx"]+lk*T["look"]+len(big)*T["rest"])/3600))
