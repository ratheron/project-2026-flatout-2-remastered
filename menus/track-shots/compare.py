"""Does each capture show what its original shows, at the same place?  compare.py <captures> <refs> [ids ...]
Pieces of the original are searched in the capture (normalised correlation, up to 2.5 % of the width around their place).
found: pieces with a good match within 1 % of the width; off: middle distance of those, in % of the width. Missing scenery,
a wrong place or a message over the picture show up as few pieces found. The worst come first; the eye has the last word."""
import json, pathlib, sys
import numpy as np
repo = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "python"))
from PIL import Image
from fo2.track_pictures import load
cap, refs = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); only = sys.argv[3:]
W, P, R = 640, 40, 16; LUMA = np.array([.299, .587, .114])


def gray(im, w, h, box=None):
    a = np.asarray(im.convert("RGB").resize((w, h), Image.LANCZOS, box)) @ LUMA
    b = np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((max(w // 32, 2), max(h // 32, 2)), Image.BOX).resize((w, h), Image.BICUBIC), float)
    return a - b                                                             # without the slow light, which may differ


rows = []
for s in json.loads((repo / "docs/track-shots.json").read_text(encoding="utf-8"))["shots"]:
    i = s["id"]; f = next((cap / (i + e) for e in (".bgr", ".png") if (cap / (i + e)).exists()), None)
    if not f or (only and i not in only): continue
    old, new = Image.open(refs / f"{i}.png"), load(f); h = round(W * old.height / old.width)
    w = new.height * old.width / old.height; box = None if i[0] == "z" else (new.width / 2 - w / 2, 0, new.width / 2 + w / 2, new.height)
    a, b = gray(old, W, h), gray(new, W, h, box); n = found = 0; off = []; miss = []
    for y in range(R, h - P - R + 1, P):
        for x in range(R, W - P - R + 1, P):
            p = a[y:y + P, x:x + P]; p = p - p.mean(); e = np.sqrt((p * p).sum())
            if e < 6 * P: continue                                           # sky, plain road: nothing to hold on to
            n += 1; q = np.lib.stride_tricks.sliding_window_view(b[y - R:y + P + R, x - R:x + P + R], (P, P)); m = q.mean((2, 3)); d = np.sqrt(np.maximum((q * q).sum((2, 3)) - P * P * m * m, 1))
            c = np.einsum("ijkl,kl->ij", q, p) / (d * e); k = np.unravel_index(c.argmax(), c.shape); r = np.hypot(k[0] - R, k[1] - R) / W * 100
            if c.max() > .45 and r <= 1: found += 1; off.append(r)
    rows.append((found / max(n, 1), i, s["name"], n, float(np.median(off)) if off else 99))
for r in sorted(rows): print(f"{r[1]:18s} {r[2]:22s} found {r[0]:4.0%} of {r[3]:3d}   off {r[4]:.2f} %")
