"""Puts our shaders into shaderlib_pro.ini without changing what any other track draws. The table in the game has exactly 48 places; six of them are asked for neither
by the program nor by a track or model file, and only the materials of our layout point there (bump_materials.py):
  27 trunk (settings of 19), 30 branches (settings of 20), 37 leaf sprites (settings of 21), 28 / 29 ground with bumps (with / without normals), 31 rocks.
Number 18, the plants of all tracks, gets a vertex shader that does what the old one did unless the layout carries our mark (shaders/grass2.hlsl).
usage: shaderlib.py in out"""
import re, sys
s = open(sys.argv[1], "rb").read().decode("latin1")
def span(n): a = s.index(f"[{n + 1}] ="); return a, s.index("}", a)
def like(n, model, effect):                                        # place n becomes a copy of place model with our effect file
    global s
    a, b = span(model); e, c = re.subn(r'(EffectFile\s*=\s*)"[^"]+"', lambda m: f'{m.group(1)}"{effect}"', s[a:b]); assert c == 1
    a, b = span(n); s = s[:a] + e.replace(f"[{model + 1}] =", f"[{n + 1}] =") + s[b:]
like(27, 19, "pro_trunk_bump.sha"); like(30, 20, "pro_leaf_branch.sha"); like(37, 21, "pro_leaf_sprite.sha")
like(28, 2, "pro_ground_bump_spec.sha"); like(29, 1, "pro_ground_bump.sha"); like(31, 0, "pro_static_bump.sha"); like(18, 18, "pro_grass.sha")
open(sys.argv[2], "wb").write(s.encode("latin1"))
