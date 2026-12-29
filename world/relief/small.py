"""Less memory in the city and the canal: per layout, pictures whose full size is never on the screen along the road (lods.py with DIRS=4: camera ahead, right, back, left, at 3840x2160) lose their largest level; never seen at all: two levels. The remaining levels are the same bytes,
so everything drawn from them is the same picture. They go into the layout's own textures folder, where the game looks first; other layouts keep the full size. Pictures with heights stay (their shader counts levels). WORLD = the package with the relief in it. usage: small.py out-folder"""
import sys; from paths import WORLD as S; import json,struct,areas,lay,far; from pathlib import Path
O=Path(sys.argv[1]); T=0
def drop(b,k):
    h,w=struct.unpack_from('<2I',b,12); n=struct.unpack_from('<I',b,28)[0]; f=b[84:88]; bs=8 if f==b'DXT1' else 16; p=128; o=bytearray(b[:128])
    for l in range(k): p+=max(1,(w>>l)+3>>2)*max(1,(h>>l)+3>>2)*bs
    struct.pack_into('<2I',o,12,h>>k,w>>k); struct.pack_into('<I',o,28,n-k); q=struct.unpack_from('<I',o,20)[0]
    if q: struct.pack_into('<I',o,20,max(1,(w>>k)+3>>2)*max(1,(h>>k)+3>>2)*bs if struct.unpack_from('<I',b,8)[0]&0x80000 else q>>k)
    return bytes(o)+b[p:]
for L in 'city1a city1b city1c city2a city2b city2c canal1a canal1b canal1c'.split():
    a,t,l=lay.split(L); r=json.load(open(f'tmp/lods_{L}.json')); ra=json.load(open(f'tmp/lodsa_{L}.json')); both={n:[max(x,y) if i>4 else x for i,(x,y) in enumerate(zip(r[n],ra[n]))] for n in r if n in ra}; r={**r,**ra,**both}; g=0; D=O/'data/tracks'/a/t/l/'textures'; U=[]
    for n,x in r.items():
        mb,_,w,h,f,m0,m1,m15,seen,w0,w1,w15,ws=x
        if mb<1.2 or n in areas.H.get(a,{}) or n in('alpha_dynamic','dyn_boxes','alpha_treebranch') or 'background' in n: continue        # loose things come close to the camera, plants are drawn by other shaders
        k=2 if w15==0 and ws<.3 else 1 if w0<=.25 and m0<=.0015 and w1<=2.5 and m1<=.02 else 0
        if not k or n in areas.M.get(a,{}) and w15>0: continue
        p=S/a/t/l/'textures'/(n+'.dds'); p=p if p.exists() else S/a/'textures'/(n+'.dds'); b=p.read_bytes(); c=drop(b,k); D.mkdir(parents=True,exist_ok=True); (D/(n+'.dds')).write_bytes(c); g+=(len(b)-len(c))/2**20; T+=len(c); U.append(f'{n} {w>>k}x{h>>k} ({w0:.2f}/{w1:.2f} %)')
    for n,(k,d,tpp,p) in far.far(L).items():      # loose things far from the road
        if k<1 or S not in p.parents or p.stat().st_size<300000 or n in areas.H.get(a,{}): continue
        b=p.read_bytes(); w,h=struct.unpack_from('<2I',b,12)[::-1]; c=drop(b,k); f=D/(n+'.dds')
        if f.exists():
            if f.stat().st_size<=len(c): continue
            g-=(len(b)-f.stat().st_size)/2**20; T-=f.stat().st_size
        D.mkdir(parents=True,exist_ok=True); f.write_bytes(c); g+=(len(b)-len(c))/2**20; T+=len(c); U.append(f'{n} {w>>k}x{h>>k} (nearest {d:.0f} m, {tpp:.1f} texels per pixel there)')
    print(f'{L}: {g:.1f} MB less |','; '.join(U),flush=True)
print('files together',round(T/2**20,1),'MB')
