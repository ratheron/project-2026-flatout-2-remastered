"""Relief of the car bodies: height maps and packed pictures for some or all cars. CPU only, two cars at a time.
usage: build.py [car ...]      no car = all; "19ai" = the opponents' picture of car 19, which has a map of its own
env    SKINS_DIR   pictures of the cars, car_N/skin*.dds       (work/remote/gen-cars/data/cars, made by scripts/car-textures.ps1)
       MESH_DIR    mesh_<N>_*.js of ../skins/carviewer.py      (work/cars-gen/viewer/data)
       OUT         where the packed pictures go                (work/cars-relief/data/cars)
masks.txt says for each car which places stay flat (boxes, "~" lines, "=" boxes, "@" a drawn shape), tones.txt how its gloss is read."""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
path = lambda name, default: Path(os.environ.get(name) or REPO / "work" / default)
SRC, MESH, OUT = path("SKINS_DIR", "remote/gen-cars/data/cars"), path("MESH_DIR", "cars-gen/viewer/data"), path("OUT", "cars-relief/data/cars")
H = REPO / "work/cars-relief/height"; H.mkdir(parents=True, exist_ok=True)
FIVE = "skin1,skin2,skin3,skin4,skin5"


def lines(name, key):
    return [l[len(key) + 1:].split("#")[0].split() for l in (HERE / name).read_text().splitlines() if l.startswith(key + " ")]


def python(script, *args, env={}):
    r = subprocess.run([sys.executable, "-B", str(HERE / script), *map(str, args)], capture_output=True, text=True, env={**os.environ, **env})
    if r.returncode: raise SystemExit(f"{script} {args}: {r.stderr[-1500:]}")
    return (r.stdout.strip().splitlines() or [""])[-1]


def car(key):
    n = key.removesuffix("ai"); height = H / f"car_{key}.png"
    env = {"SKINS": FIVE + ",skinai1", "MESH": str(next(MESH.glob(f"mesh_{n}_*.js")))}
    env.update(w.split("=", 1) for l in lines("tones.txt", n) for w in l)
    masks = [f"@{H / w[1:]}" if w.startswith("@") else w for l in lines("masks.txt", key) for w in l]
    print(f"car_{key}: {python('car_height.py', SRC / f'car_{n}', '', height, *masks, env=env)[:200]}", flush=True)
    # which paint jobs get this map: the opponents' picture of 41 to 43 was drawn for another body and stays flat
    only = "skinai1" if key.endswith("ai") else FIVE if n in ("41", "42", "43") or lines("masks.txt", n + "ai") else ""
    print(python("car_relief.py", SRC / f"car_{n}", height, OUT / f"car_{n}", *([only] if only else [])), flush=True)


keys = sys.argv[1:] or sorted((p.name[4:] for p in SRC.glob("car_*")), key=int) + [k for k in ("19ai", "24ai")]
if any(k.startswith(("19", "24")) for k in keys): python("shapes.py", H)
with ThreadPoolExecutor(int(os.environ.get("JOBS", 2))) as p: list(p.map(car, keys))
