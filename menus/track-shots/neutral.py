"""Switches the game's brightness filter off, for captures only:
neutral.py <flatout2.db> <new flatout2.db> [--strength 0] [--sky dayclouds7 forest_day] [--bloom 0.6]

Each light setting (Weather in data/database/flatout2.db) names two pictures of data/global/filters. The game adds the first to
every pixel and takes the second away, by how bright the pixel is. In the desert that is desert_add at 0.37: the light blue
sky becomes white, and no later step brings it back. This writes the strength (0) into all settings.
--sky: another sky picture (data/global/skybox) wherever the first one is used; both names need the same length.
--bloom: the strength of the glow, in all settings.
The size of the file and everything else stay. Pack the result as data/database/flatout2.db into an archive of the TEST COPY
and list it last.
"""

import argparse
import pathlib
import struct

FLOAT = 0x407       # an entry: distance to its name, type, 10 (16 bit), value

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("db", type=pathlib.Path)
ap.add_argument("out", type=pathlib.Path)
ap.add_argument("--strength", type=float, default=0.0)
ap.add_argument("--sky", nargs=2, metavar=("OLD", "NEW"))
ap.add_argument("--bloom", type=float)
args = ap.parse_args()
db = bytearray(args.db.read_bytes())


def write(name: str, value: float) -> int:
    """value into every float entry with this name"""
    at, found = db.find(b"\0" + name.encode() + b"\0") + 1, 0
    if not at:
        raise SystemExit(f"no {name} in this file")
    for i in range(0, at - 16):
        distance, kind, ten = struct.unpack_from("<IIH", db, i)
        if i + distance == at and kind == FLOAT and ten == 10:
            struct.pack_into("<f", db, i + 12, value)
            found += 1
    return found


found = write("LuminanceFilterAddIntensity", args.strength) + write("LuminanceFilterSubIntensity", args.strength)
print(f"{found} strengths set to {args.strength:g}")
if args.bloom is not None:
    print(f"{write('BloomIntensity', args.bloom)} times glow {args.bloom:g}")
if args.sky:
    old, new = (s.encode() + b"\0" for s in args.sky)
    if len(old) != len(new) or old not in db:
        raise SystemExit("the two names need the same length, and the first has to be in the file")
    print(f"{db.count(old)} times sky {args.sky[1]}")
    db = db.replace(old, new)
args.out.write_bytes(db)
