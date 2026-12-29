"""Folders of the relief tools. Everything lies under FO2_RELIEF (default work/relief of the repo), and the scripts run there:
src/data = unpacked data.bfs of the game, src/world = unpacked archive of the World package the relief goes onto (both with their data/ folder), out/ = what is new, tmp/ = in between."""
import os,sys; from pathlib import Path
HERE=Path(__file__).resolve().parent; REPO=HERE.parents[1]; WORK=Path(os.environ.get('FO2_RELIEF',REPO/'work/relief')).resolve(); SHADERS=REPO/'shaders'
for p in (REPO/'plants',REPO/'python',HERE): sys.path.insert(0,str(p))      # track.py and scene.py stand with the plants
os.environ['PYTHONPATH']=os.pathsep.join([str(REPO/'python'),os.environ.get('PYTHONPATH','')])
for d in ('tmp/tx','tmp/nm','view'): (WORK/d).mkdir(parents=True,exist_ok=True)
os.chdir(WORK); WORLD=Path(os.environ.get('WORLD','src/world'))/'data/tracks'; GAME=Path('src/data/data/tracks'); NEW=Path('out/data/tracks')
