"""Choose upscale factors for track textures within a per-race memory budget.

For every area (city, forest, ...) and every texture in its textures folder:
  value of 1x->2x = mean over the area's layouts of need2_share (share of screen
                    pixels where the texture is magnified at 1x, from fo2.coverage)
  value of 2x->4x = mean need4_share
  cost            = extra texture memory (format, mips)
Steps are taken greedily by value per MB. A step is allowed only if every
layout that references the texture (its track_geom.w32 materials) stays within
--budget-mb of extra memory, and only if its value is at least --min-value.

Output: CSV for scripts/remote-build.ps1 (Path, Scale, Model, Pad, Grain, Cutout) plus a
per-layout memory report.

Usage: python -m fo2.allocate --cov ~/fo2work/cov --tracks ~/fo2work/tracks
           --textures ~/fo2work/textures --out scales.csv [--budget-mb 250]
"""

from __future__ import annotations

import argparse
import csv
import heapq
import struct
from collections import defaultdict
from pathlib import Path

from fo2.coverage import tex_key
from fo2.w32 import read_w32

MODEL = "ncnn:realesrgan-x4plus"
MAX_SIZE = 4096


def texture_info(path: Path) -> tuple[int, int, float, bool]:
    """(width, height, bytes per pixel, has mips) as the game holds it in memory."""
    b = path.read_bytes()[:128]
    if path.suffix.lower() == ".dds":
        h, w, mips = struct.unpack_from("<I", b, 12)[0], struct.unpack_from("<I", b, 16)[0], struct.unpack_from("<I", b, 28)[0]
        fourcc = b[84:88]
        bits = struct.unpack_from("<I", b, 88)[0]
        bpp = {b"DXT1": 0.5, b"DXT2": 1, b"DXT3": 1, b"DXT4": 1, b"DXT5": 1}.get(fourcc, max(bits, 8) / 8)
        return w, h, bpp, mips > 1
    w, h = struct.unpack_from("<HH", b, 12)
    return w, h, 4.0, True  # TGA: expanded to 32 bit, mips generated on load


def mem(info, scale: int) -> float:
    w, h, bpp, mips = info
    return w * h * scale * scale * bpp * (4 / 3 if mips else 1) / 2**20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--textures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-mb", type=float, default=250.0, help="extra texture memory allowed per layout")
    ap.add_argument("--min-value", type=float, default=1e-4, help="minimum mean screen share a step must improve")
    ap.add_argument("--areas", nargs="*", help="only these areas (default: all)")
    a = ap.parse_args()

    rows_out, report = [], []
    for area_dir in sorted(p for p in a.tracks.iterdir() if p.is_dir()):
        area = area_dir.name
        if a.areas and area not in a.areas:
            continue
        files = {tex_key(f.name): f for f in sorted((a.textures / area).glob("*")) if f.suffix.lower() in (".dds", ".tga")}
        info = {k: texture_info(f) for k, f in files.items()}
        layouts = sorted(p for p in area_dir.glob("*/*") if (p / "track_geom.w32").exists())
        refs: dict[str, set[str]] = {}
        cutout: set[str] = set()  # used by an alpha-blended/tested material: alpha is coverage
        need2: dict[str, float] = defaultdict(float)
        need4: dict[str, float] = defaultdict(float)
        n_cov = 0
        for lay in layouts:
            name = lay.parent.name + lay.name
            w = read_w32(lay / "track_geom.w32")
            refs[name] = {tex_key(t) for m in w.materials for t in m.textures if t} & files.keys()
            cutout |= {tex_key(t) for m in w.materials if m.alpha for t in m.textures if t} & files.keys()
            cov = a.cov / name / "coverage.csv"
            if not cov.exists():
                print(f"{area}: no coverage for {name}, its textures stay 1x")
                continue
            n_cov += 1
            for r in csv.DictReader(open(cov)):
                need2[r["texture"]] += float(r["need2_share"])
                need4[r["texture"]] += float(r["need4_share"])
        if not n_cov:
            continue
        users = defaultdict(list)
        for name, ks in refs.items():
            for k in ks:
                users[k].append(name)
        used = {name: 0.0 for name in refs}
        scale = {k: 1 for k in files}

        heap = []
        for k in files:
            v = need2[k] / n_cov
            if v >= a.min_value:
                heapq.heappush(heap, (-v / (mem(info[k], 2) - mem(info[k], 1)), k, 2, v))
        while heap:
            _, k, to, v = heapq.heappop(heap)
            w_, h_ = info[k][0] * to, info[k][1] * to
            if max(w_, h_) > MAX_SIZE or not users[k]:
                continue
            extra = mem(info[k], to) - mem(info[k], scale[k])
            if any(used[u] + extra > a.budget_mb for u in users[k]):
                continue
            scale[k] = to
            for u in users[k]:
                used[u] += extra
            if to == 2:
                v4 = need4[k] / n_cov
                if v4 >= a.min_value:
                    heapq.heappush(heap, (-v4 / (mem(info[k], 4) - mem(info[k], 2)), k, 4, v4))

        for k, s in sorted(scale.items()):
            if s > 1:
                rows_out.append({"Path": f"data/tracks/{area}/textures/{files[k].name}", "Scale": s, "Model": MODEL, "Pad": "wrap", "Grain": 1, "Cutout": int(k in cutout)})
        base = {name: sum(mem(info[k], 1) for k in ks) for name, ks in refs.items()}
        counts = {s: sum(1 for v in scale.values() if v == s) for s in (1, 2, 4)}
        print(f"{area}: {len(files)} textures -> 1x {counts[1]}, 2x {counts[2]}, 4x {counts[4]}")
        for name in sorted(refs):
            print(f"   {name}: {base[name]:.0f} MB -> {base[name] + used[name]:.0f} MB (+{used[name]:.0f})")
            report.append({"layout": name, "area": area, "orig_mb": round(base[name], 1), "extra_mb": round(used[name], 1)})

    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, ["Path", "Scale", "Model", "Pad", "Grain", "Cutout"])
        wr.writeheader()
        wr.writerows(rows_out)
    with open(a.out.with_name(a.out.stem + "-memory.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, ["layout", "area", "orig_mb", "extra_mb"])
        wr.writeheader()
        wr.writerows(report)
    print(f"{len(rows_out)} textures to upscale -> {a.out}")


if __name__ == "__main__":
    main()
