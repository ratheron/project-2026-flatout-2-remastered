"""Makes quarters of a DXT3 or DXT5 picture darker without touching its alpha: only the two end colours of every block are changed, in all levels. Bright leaves lose more than dark twigs (soft shoulder).
usage: tone.py in.dds out.dds quarter:factor[:shoulder] ...      quarters 0 1 / 2 3"""
import struct, sys, numpy as np; from pathlib import Path
d = bytearray(Path(sys.argv[1]).read_bytes()); h, w = struct.unpack_from("<II", d, 12); n = struct.unpack_from("<I", d, 28)[0]; assert d[84:88] in (b"DXT3", b"DXT5"); p = 128; F = {int(a.split(":")[0]): [float(v) for v in (a + ":.6").split(":")[1:3]] for a in sys.argv[3:]}
def dark(c, k, s):
    v = np.stack([(c >> 11 & 31) / 31, (c >> 5 & 63) / 63, (c & 31) / 31], -1); v = v * (k / (1 + s * np.maximum(v @ [.3, .59, .11] - .4, 0)))[..., None]; q = np.round(v * [31, 63, 31]).astype(np.uint16); return q[..., 0] << 11 | q[..., 1] << 5 | q[..., 2]
for l in range(n):
    a, b = max(1, (w >> l) + 3 >> 2), max(1, (h >> l) + 3 >> 2)
    if min(a, b) >= 2:
        B = np.frombuffer(d, "<u2", a * b * 8, p).reshape(b, a, 8).copy()
        for q, (k, s) in F.items(): S = np.s_[q // 2 * b // 2:(q // 2 + 1) * b // 2, q % 2 * a // 2:(q % 2 + 1) * a // 2, 4:6]; B[S] = dark(B[S], k, s)
        d[p:p + a * b * 16] = B.tobytes()
    p += a * b * 16
assert p == len(d); o = Path(sys.argv[2]); o.parent.mkdir(parents=True, exist_ok=True); t = o.with_suffix(".tmp"); t.write_bytes(d); t.replace(o)
