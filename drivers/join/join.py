"""join.py <folder with the trees of the nine> <out>: takes the finished models <name>/<name>/model/ (npz, parts, low, skin), closes their seams (seams.py), and writes what the game loads:
<skin>.bgm = the own model of each driver (for the plugin), male.bgm and female.bgm = one model per gender with all of them inside (shared.py). Runs in the tree driver-models.ps1 lays out (tools/, kit/)."""
import sys, shutil, numpy as np
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "kit")]

def main():
    import fo2kit as kit, seams, shared
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for n, skin in kit.SKIN.items():
        d, o = src / n / n / "model", H.parent / n / "model"; g = skin.split("_")[0]; o.mkdir(parents=True, exist_ok=True)
        for e in (".npz", ".parts.npz", ".png", ".low.npz"):
            if (d / (n + e)).exists(): shutil.copy2(d / (n + e), o / (n + e))
            elif e != ".low.npz": raise SystemExit(f"{n} is not built: {d / (n + e)} is missing")
        m = dict(np.load(o / f"{n}.npz")); q = np.load(o / f"{n}.parts.npz", allow_pickle=True); part = np.repeat([str(x) for x in q["names"]], q["verts"])
        skinned = np.asarray(Image.open(o / f"{n}.png").convert("RGB")) if n in seams.BARE else None
        c = seams.seal(m, part, g, kit, skinned, seams.BARE.get(n), seams.AS_IS.get(n, ()), talk=n); np.savez(o / f"{n}.npz", **c)
        bad = kit.export({k: c[k] for k in ("pos", "normal", "uv", "tris", "W")}, out / f"{skin}.bgm", g); print(skin, n, len(c["pos"]), "points", len(c["tris"]), "triangles", bad or "ok", flush=True)
    for g in ("male", "female"): shared.join(g, out, {})

if __name__ == "__main__": main()
