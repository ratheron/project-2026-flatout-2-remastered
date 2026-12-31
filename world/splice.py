"""splice.py build old.bfs folder new.bfs   a new archive: every file of old.bfs, those that lie in folder (data/...) taken from there. Packed blobs of the others are copied as they are, nothing is unpacked, the names and their order stay.
splice.py check old.bfs folder new.bfs      proof: reads both archives, compares every packed blob, and unpacks the replaced ones against the folder
The game's format v2a: header with 24 bytes per file (method, offset, size, packed size, 0, name); the entries are found by their numbers, which bfstool lists. A size that is a multiple of 131,072 stops the game at the start, so then 4,096 bytes more."""
import sys, os, struct, zlib, subprocess, hashlib
from concurrent.futures import ThreadPoolExecutor
TOOL = os.environ.get('BFSTOOL', 'bfstool.exe'); A = 4096
def listing(p):
    R = []
    for l in subprocess.run([TOOL, 'list', '-q', '-f', 'v2a', p], capture_output=True, text=True, check=True).stdout.splitlines():
        c = [x.strip() for x in l.strip('|').split('|')]
        if len(c) == 6 and c[1].isdigit(): assert c[3] == '0+0'; R.append((c[5], int(c[1]), int(c[2]), int(c[4], 16), c[0]))
    return R
def folder(d): return {os.path.relpath(os.path.join(r, f), d).replace('\\', '/').lower(): os.path.join(r, f) for r, _, F in os.walk(d) for f in F}
mode, old, src, new = sys.argv[1:5]; L = listing(old); S = folder(src); names = {x[0].lower() for x in L}; assert not set(S) - names, set(S) - names
if mode == 'build':
    assert not os.path.exists(new), 'exists already'; f = open(old, 'rb'); first = min(x[3] for x in L); head = bytearray(f.read(first)); assert struct.unpack_from('<I', head, 12)[0] == len(L)
    def pack(n): b = open(S[n], 'rb').read(); return n, len(b), zlib.compress(b, 9)
    with ThreadPoolExecutor(3) as ex: P = {n: (s, z) for n, s, z in ex.map(pack, S)}
    with open(new, 'wb') as g:
        g.write(head); pos = first
        for n, size, zs, off, m in sorted(L, key=lambda x: x[3]):
            assert m == 'zlib'; at = head.find(struct.pack('<III', off, size, zs)); assert at > 0 and head.find(struct.pack('<III', off, size, zs), at + 1) < 0, n
            if n.lower() in P: size, z = P[n.lower()]; g.write(z); k = len(z)
            else:
                f.seek(off); k = zs; left = zs
                while left: b = f.read(min(left, 1 << 22)); g.write(b); left -= len(b)
            struct.pack_into('<III', head, at, pos, size, k); g.write(b'\0' * (-k % A)); pos += k + -k % A
        if pos % 131072 == 0: g.write(b'\0' * A)
        g.seek(0); g.write(head)
    print(new, os.path.getsize(new), 'bytes, rest by 131072:', os.path.getsize(new) % 131072)
M = listing(new); assert [x[0] for x in L] == [x[0] for x in M] and all(x[1] == y[1] or x[0].lower() in S for x, y in zip(L, M)); a, b = open(old, 'rb'), open(new, 'rb'); diff = []; md = {}
for x, y in zip(sorted(L, key=lambda x: x[3]), sorted(M, key=lambda x: x[3])):
    assert x[0] == y[0]; a.seek(x[3]); b.seek(y[3]); p, q = a.read(x[2]), b.read(y[2])
    if p != q: diff.append(x[0])
    if x[0].lower() in S: assert zlib.decompress(q) == open(S[x[0].lower()], 'rb').read(), x[0]
print(len(L), 'files, different packed data:', len(diff)); print('\n'.join(sorted(diff))); same = [n for n in S if n not in {d.lower() for d in diff}]; assert {d.lower() for d in diff} <= set(S); print('in the folder but the same as before:', same)
h = hashlib.md5(); b.seek(0)
while (c := b.read(1 << 22)): h.update(c)
print('md5', h.hexdigest(), os.path.getsize(new))
