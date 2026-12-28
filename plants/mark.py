"""Marks a bough picture: the smallest level becomes magenta. The branch shader (leaf.hlsl) then keeps the plain look of the game and only fades out cards seen edge on. usage: mark.py in.dds out.dds"""
import struct, sys; from pathlib import Path
d = bytearray(Path(sys.argv[1]).read_bytes()); h, w = struct.unpack_from("<II", d, 12); assert d[84:88] in (b"DXT3", b"DXT5") and struct.unpack_from("<I", d, 28)[0] == max(w, h).bit_length(), "needs DXT3 or DXT5 with all levels"
d[-8:] = struct.pack("<HHI", 0xF81F, 0xF81F, 0); o = Path(sys.argv[2]); o.parent.mkdir(parents=True, exist_ok=True); o.write_bytes(d)
