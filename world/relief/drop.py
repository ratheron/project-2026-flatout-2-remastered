"""A picture (DDS) without its largest levels; the levels that stay are the same bytes. small.py uses it, and by itself it makes the four grounds of the canal that World 1.4 has at 2048 instead of 4096.
usage: drop.py package-folder out-folder [name.dds ...]   (names below package-folder, default: the four grounds)"""
import struct
CANAL=[f'data/tracks/canal/textures/{n}.dds' for n in ('sdm_side_walkwaya','sdm_road_tarmac_mark','sdm_road_concrete_tile','sdm_road_dirt')]
def drop(b,k):
    h,w=struct.unpack_from('<2I',b,12); n=struct.unpack_from('<I',b,28)[0]; f=b[84:88]; bs=8 if f==b'DXT1' else 16; p=128; o=bytearray(b[:128])
    for l in range(k): p+=max(1,(w>>l)+3>>2)*max(1,(h>>l)+3>>2)*bs
    struct.pack_into('<2I',o,12,h>>k,w>>k); struct.pack_into('<I',o,28,n-k); q=struct.unpack_from('<I',o,20)[0]
    if q: struct.pack_into('<I',o,20,max(1,(w>>k)+3>>2)*max(1,(h>>k)+3>>2)*bs if struct.unpack_from('<I',b,8)[0]&0x80000 else q>>k)
    return bytes(o)+b[p:]
if __name__=='__main__':
    import sys; from pathlib import Path; S,O=map(Path,sys.argv[1:3]); T=0
    for n in sys.argv[3:] or CANAL:
        b=(S/n).read_bytes(); c=drop(b,1); T+=len(b)-len(c); (O/n).parent.mkdir(parents=True,exist_ok=True); (O/n).write_bytes(c); print(n,struct.unpack_from('<2I',b,12)[::-1],'->',struct.unpack_from('<2I',c,12)[::-1])
    print(round(T/2**20,1),'MB less')
