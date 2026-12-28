"""Packs the height map of a car into the damaged pictures of its paint jobs.
usage: car_relief.py folder-with-the-pictures height.png out-folder [skin,skin...]      -> out/*_damaged.dds"""
import os, re, subprocess, sys; from concurrent.futures import ThreadPoolExecutor; from pathlib import Path
src, height, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); only = sys.argv[4].split(",") if len(sys.argv) > 4 else None; jobs = []; out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*_damaged.dds")):
    n = f.name.replace("_damaged", "")
    if only and n[:-4] not in only: continue
    jobs.append([sys.executable, "-B", str(Path(__file__).parent / "car_pack.py"), height, str(f.with_name(n)), str(f), str(out / f.name)])
def run(c): r = subprocess.run(c, capture_output=True, text=True); assert r.returncode == 0, (c, r.stderr[-800:]); return r.stdout.strip()
with ThreadPoolExecutor(int(os.environ.get("JOBS", 2))) as p: R = list(p.map(run, jobs))
off = [float(re.search(r"gloss off by ([\d.]+)", r)[1]) for r in R]; print(f"{src.name}: {len(R)} pictures packed, gloss of the damaged state off by {min(off)} to {max(off)}")
