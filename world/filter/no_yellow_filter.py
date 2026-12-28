"""no_yellow_filter.py <original data folder> <target data folder>: makes the files of the mod "No Yellow Filter".

After the scene is drawn, the game looks up a colour by each pixel's brightness and adds it (post_luminance_to_alpha.sha,
post_colorremap_by_alpha.sha): change = 255 * (add * LuminanceFilterAddIntensity - sub * LuminanceFilterSubIntensity).
add and sub are the 256x1 pictures data/global/filters/<name>_add.tga and _sub.tga; the names and the intensities stand in
data/database/flatout2.db, one record per track and weather. This script turns every colour of these pictures into the grey of
the same brightness, so contrast and brightness stay and the tint goes.
"""
import sys
from pathlib import Path

WEIGHTS = (0.296875, 0.59375, 0.1171875)  # red, green, blue: the game's own (FlatOut2.exe, 0x5a9df9)


def grey(tga: bytes) -> bytes:
    if len(tga) != 1068 or tga[2] != 2 or tga[12:17] != bytes((0, 1, 1, 0, 32)):
        raise ValueError("not an uncompressed 256x1 picture with 32 bit")
    out = bytearray(tga)
    for o in range(18, 18 + 4 * 256, 4):  # blue, green, red, alpha
        r, g, b = tga[o + 2], tga[o + 1], tga[o]
        y = round((r * WEIGHTS[0] + g * WEIGHTS[1] + b * WEIGHTS[2]) / sum(WEIGHTS))
        out[o:o + 3] = bytes((y, y, y))
    return bytes(out)


def main() -> None:
    source, target = (Path(p) / "global" / "filters" for p in sys.argv[1:3])
    target.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob("*_add.tga")) + sorted(source.glob("*_sub.tga"))
    for f in files:
        (target / f.name).write_bytes(grey(f.read_bytes()))
    print(len(files), "tables ->", target)


if __name__ == "__main__":
    main()
