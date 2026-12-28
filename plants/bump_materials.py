"""Switches the materials of a track geometry to the bump shaders: lightmapped ground with normals (2 -> 28), without (1 -> 29), rocks (0 -> 31);
and its trees to ours: trunks (19 -> 27), branches (20 -> 30), leaf sprites and distance pictures (21 -> 37). None of the new numbers is used by another track, a model or
the program itself, so only this one layout changes. The number is the fourth integer of a material (read by the track loader at 0x4a4ee9). Patched in place, same length.
usage: bump_materials.py in.w32 out.w32 name[,name...]      texture names (without ending) that carry a height map"""
import struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from track import materials
NEW = {2: 28, 1: 29, 0: 31}; TREES = {19: 27, 20: 30, 21: 37}
def patch(data: bytes, have: set[str]):
    out = bytearray(data); done = []
    for m in materials(data):
        k = m.ints[3]; base = m.textures[1 if k in (1, 2) else 0].lower().rsplit(".", 1)[0]
        new = TREES.get(k) or (NEW.get(k) if base in have else None)
        if new is None: continue
        p = m.offset + 4 + len(m.name.encode("latin1")) + 1 + 12; assert struct.unpack_from("<i", data, p)[0] == k; struct.pack_into("<i", out, p, new); done.append((m.name, k, new))
    return bytes(out), done
if __name__ == "__main__":
    d, done = patch(Path(sys.argv[1]).read_bytes(), set(sys.argv[3].split(","))); Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[2]).write_bytes(d); print("bump materials:", done)
