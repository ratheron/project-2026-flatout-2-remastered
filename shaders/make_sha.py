"""Builds the game's .sha files (shader assembler inside a D3DX effect) from the HLSL here and checks them with the game's own d3dx9_30.dll.
usage: make_sha.py out-folder cars                 body (pro_car_body), interior and engine (pro_default_dynamic, pro_dynamic_specular)
       make_sha.py out-folder relief               ground with and without highlight, things with baked light: World 1.2, over the first two and pro_static_bump of "plants"
       make_sha.py out-folder plants game-data      ground, trunks, leaves and grass; game-data = unpacked data.bfs (the pixel shader of the grass stays the game's own)
env    D3DX = path of the game's d3dx9_30.dll, SHA_TOOL = sha_tool.exe (sha_tool.cpp), RELIEF = how far the leaves have relief (metres / 1.6), GRASS / CAR = extra defines"""
import os, subprocess, sys, tempfile
from pathlib import Path
here = Path(__file__).resolve().parent; tool = os.environ.get("SHA_TOOL") or str(here / "sha_tool.exe")
def asm(src, entry, profile, defs=()):
    text = src.read_text()
    for i in ("bump.hlsli", "relief.hlsli"): text = text.replace(f'#include "{i}"', (here / i).read_text())
    t = Path(tempfile.mkdtemp()) / "x.hlsl"; t.write_text("".join(f"#define {d}\n" for d in defs) + text)
    r = subprocess.run([tool, "asm", str(t), entry, profile], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f"{src.name} {entry}: {r.stderr or r.stdout}")
    if r.stderr.strip(): print(r.stderr.strip())
    keep = [l.split("//")[0].strip() for l in r.stdout.replace("\0", "").splitlines()]; keep = [l for l in keep if l]; print(src.name, entry, profile, len(keep), "lines"); return "\n".join("\t\t" + l for l in keep)
DECL = {"PosNormTex1": "\t\tfloat    v0[3];\n\t\tfloat    v1[3];\n\t\tfloat    v3[2];", "PosNormTex2": "\t\tfloat    v0[3];\n\t\tfloat    v1[3];\n\t\tfloat    v3[2];\n\t\tfloat    v4[2];", "PosTex2": "\t\tfloat    v0[3];\n\t\tfloat    v3[2];\n\t\tfloat    v4[2];", "PosNormColorTex1": "\t\tfloat    v0[3];\n\t\tfloat    v1[3];\n\t\tD3DCOLOR v2;\n\t\tfloat    v3[2];", "PosColorTex1": "\t\tfloat    v0[3];\n\t\tD3DCOLOR v2;\n\t\tfloat    v3[2];"}
def game_ps(name):                                                                       # the pixel shader of one of the game's files, word for word
    s = (Path(sys.argv[3]) / "data/shader" / name).read_text("latin1").replace("\r", ""); a = s.index("{", s.index("asm", s.index("pixelshader"))); return s[a + 1:s.index("}", a)].strip("\n").rstrip()
def sha(name, fmt, src, ntex, defs=(), keep_ps=False, extra=""):
    vs, ps = asm(src, "vs_main", "vs_2_0" if keep_ps else "vs_3_0", defs), game_ps("pro_static2x.sha") if keep_ps else asm(src, "ps_main", "ps_3_0", defs)
    s = f"// {name}: built from shaders/{src.name}\n" + "".join(f"Texture\tTex{i};\n" for i in range(ntex)) + f'\nconst string inputStreamFormat = "{fmt}";\n\nvertexshader vSdr =\n\tdecl\n\t{{\n\t\tstream 0;\n{DECL[fmt]}\n\t}}\n\tasm\n\t{{\n{vs}\n\t}};\n\npixelshader pSdr =\n\tasm\n\t{{\n{ps}\n\t}};\n\nTechnique T0\n{{\n    Pass P0\n    {{\n'
    s += "".join(f"\t\tTexture[{i}] = <Tex{i}>;\n" for i in range(ntex)) + extra + "\t\tVertexShader = <vSdr>;\n\t\tPixelShader = <pSdr>;\n\t}\n}\n"
    p = out / name; p.write_bytes(s.replace("\n", "\r\n").encode("ascii")); r = subprocess.run([tool, "check", str(p)], capture_output=True, text=True); print(r.stdout.strip()); return r.returncode
if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); bad = 0
    if sys.argv[2:3] == ["cars"]:                              # without a marked picture all three draw the same as before
        bad |= sha("pro_car_body.sha", "PosNormColorTex1", here / "car.hlsl", 4, ("STEEP 0.9", "FORCE 1.4", "DENT 0.012") + tuple(filter(None, os.environ.get("CAR", "CLEAN 1.5").split(","))), extra="\t\tVertexShaderConstantF[32] = float4(0.15f, 1.00f, 1.0f, 0.0f);\n")
        bad |= sha("pro_default_dynamic.sha", "PosNormTex1", here / "dynamic.hlsl", 2, ("STEEP 0.9", "FORCE 2.1"))
        bad |= sha("pro_dynamic_specular.sha", "PosNormTex1", here / "dynamic.hlsl", 2, ("STEEP 0.9", "FORCE 2.1", "SPEC"), extra="\t\tVertexShaderConstantF[32] = float4(5.0f, 0.0f, 0.0f, 0.0f);\n")
        sys.exit(bad)
    if sys.argv[2:3] == ["relief"]:                            # trunks keep static.hlsl
        bad |= sha("pro_ground_bump_spec.sha", "PosNormTex2", here / "relief_ground.hlsl", 2, ("HAS_NORMAL 1", "RANGE 0.045"))
        bad |= sha("pro_ground_bump.sha", "PosTex2", here / "relief_ground.hlsl", 2, ("HAS_NORMAL 0", "RANGE 0.045"))
        bad |= sha("pro_static_bump.sha", "PosColorTex1", here / "relief_static.hlsl", 1, ("RANGE 0.95", "DETAIL 7.0"))
        sys.exit(bad)
    bad |= sha("pro_ground_bump_spec.sha", "PosNormTex2", here / "ground.hlsl", 2, ("HAS_NORMAL 1", "RANGE 0.045"))
    bad |= sha("pro_ground_bump.sha", "PosTex2", here / "ground.hlsl", 2, ("HAS_NORMAL 0", "RANGE 0.045"))
    bad |= sha("pro_static_bump.sha", "PosColorTex1", here / "static.hlsl", 1, ("RANGE 0.95", "DETAIL 7.0"))
    bad |= sha("pro_trunk_bump.sha", "PosColorTex1", here / "static.hlsl", 1, ("RANGE 0.06",))
    bad |= sha("pro_leaf_branch.sha", "PosColorTex1", here / "leaf.hlsl", 1, ("REACH 0.10", "SIDE 0.8", "INNER 0.42", "GLOW 0.08", "SAT 1.0", "LEVEL 0.97", "KNEE 0.42", "SOFT 1.1", "DEEP 0.75", "MARKED 1", "RANGE " + os.environ.get("RELIEF", "32")))      # branch cards
    bad |= sha("pro_leaf_sprite.sha", "PosColorTex1", here / "leaf.hlsl", 1, ("REACH 0.10", "SIDE 0.45", "INNER 0.36", "GLOW 0.12", "SAT 1.0", "LEVEL 0.98", "KNEE 0.42", "SOFT 1.1", "DEEP 0.68", "EDGE 0, .04", "TINT .98, .98, 1.10", "RANGE " + os.environ.get("RELIEF", "32")))     # leaf sprites and distance pictures
    bad |= sha("pro_grass.sha", "PosColorTex1", here / "grass2.hlsl", 1, tuple(filter(None, os.environ.get("GRASS", "").split(","))), keep_ps=True)       # plants; without the mark of our layout the same as pro_static2x.sha
    sys.exit(bad)
