"""Lists the pictures in BFS archives whose sides are not multiples of 4.

The game shrinks a loading screen (loading_*.tga) to the size of the screen and
makes a DXT1 texture of it, which needs such sides. A picture that is smaller
than the screen and has other sides gives no texture, and the game ends (4K
Menus 1.1, loading_default_169 with 1520x855). Menu backgrounds stay
uncompressed, there any size works. Reads only the first bytes of every picture.

usage: find-odd-pictures.py bfstool.exe archive.bfs [archive.bfs ...]
"""
import re, struct, subprocess, sys, zlib

ROW = re.compile(r'^\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\S+\s*\|\s*([0-9a-fA-F]+)\s*\|\s*(.+?)\s*\|\s*$')

def head(f, method, offset, packed):
    f.seek(offset)
    raw = f.read(min(packed, 4096))
    if method.lower() in ('none', 'store', 'stored', 'raw', '-'): return raw[:128]
    return zlib.decompressobj().decompress(raw, 128)

def size(name, h):
    if name.endswith('.dds'):
        fmt = h[84:88].decode('ascii', 'replace') if struct.unpack('<I', h[80:84])[0] & 4 else 'RGB%d' % struct.unpack('<I', h[88:92])[0]
        return struct.unpack('<I', h[16:20])[0], struct.unpack('<I', h[12:16])[0], fmt
    return struct.unpack('<HH', h[12:16]) + ('TGA%d' % h[16],)

for archive in sys.argv[2:]:
    out = subprocess.run([sys.argv[1], 'list', '-f', 'v2a', '-q', archive], capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
    rows = [m.groups() for m in map(ROW.match, out.splitlines()) if m]
    seen = odd = 0
    with open(archive, 'rb') as f:
        for method, _, packed, offset, name in rows:
            low = name.lower()
            if not low.endswith(('.tga', '.dds')): continue
            seen += 1
            w, h, fmt = size(low, head(f, method, int(offset, 16), int(packed)))
            if w % 4 or h % 4: odd += 1; print(f'  {name} {w}x{h} {fmt}')
    print(f'{archive}: {len(rows)} files, {seen} pictures, {odd} with odd sides\n')
