"""Colour of the pictures as PNG for normals.py (tmp/tx). usage: export.py area/name ..."""
import sys; from pathlib import Path; import paths; from dds import find,load
for x in sys.argv[1:]:
    a,t=x.split('/'); o=Path(f'tmp/tx/{a}_{t}.png')
    if not o.exists(): load(find(a,t)).convert('RGB').save(o,compress_level=3); print(o.name)
