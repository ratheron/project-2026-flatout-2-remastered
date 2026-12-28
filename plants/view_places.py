"""Camera and moving vertices (leaf sprites, grass, sky) of a logged frame (fo2_look, look_draws.txt) for view.cpp. usage: view_places.py log-prefix out.dyn [crc=name ...]"""
import re, struct, sys; import numpy as np
pre, out = sys.argv[1:3]; names = dict(a.split("=") for a in sys.argv[3:]); L = open(pre + ".txt").read().splitlines(); B = open(pre + ".bin", "rb").read(); items, cam = [], None
for l in L:
    t = re.search(r"tex0 (\w+)", l); t = t and t.group(1); by = re.search(r"bytes (\d+) \+(\d+)", l); st = int(re.search(r"stride (\d+)", l).group(1))
    if t not in names and t != "3fbc2ea5": continue
    c = {int(a): [float(x) for x in b.split()] for a, b in re.findall(r" c(\d+)\(([^)]*)\)", l.split("| vc")[1].split("| pc")[0])}
    if cam is None and " c4(1 0 0 0) c5(0 1 0 0)" in l and 8 in c and "stride 24" in l and t == "3fbc2ea5": cam = c[0] + c[1] + c[2] + c[3] + c[8] + c[20]
    if by and t in names and st == 24 and not (names[t].startswith("alpha_") and "aref=8 " in l) and not ("aref=80" in l and names[t].startswith("alpha_")): o, n = map(int, by.groups()); prim = int(re.search(r"prim (\d)", l).group(1)); items.append((names[t], prim, B[o:o + n], n // 24, c))
f = open(out, "wb"); f.write(struct.pack("<24f", *cam)); f.write(struct.pack("<I", len(items)))
for n, prim, d, k, c in items: f.write(struct.pack("<64sii16f", n.encode(), prim, k, *(c.get(0, [0] * 4) + c.get(1, [0] * 4) + c.get(2, [0] * 4) + c.get(3, [0] * 4)))); f.write(d)
print(out, [(n, k) for n, _, _, k, _ in items])
