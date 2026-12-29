"""Relief for all landscapes: which surfaces, how steep, what stays flat. usage: areas.py check area... | build area... | geo area... out-stage     (reads src/world, writes out/)"""
import sys,os,json,numpy as np; from pathlib import Path; from paths import NEW; import lay
from pack_relief import pack,mark; from dds import find; from track import materials
ROCK=(.05,.10,.16,.20,.22,.24,.22,.15,.08,.04); HILL=(.07,.14,.21,.24,.23,.20,.15,.09,.05,.03); GROUND=(.08,.16,.2,.2,.18,.12,.08,.05,.03); BRICK=(.08,.16,.24,.30,.32,.32,.26,.12,.05); CONC=(.08,.15,.20,.22,.20,.15,.10,.06,.04); FACADE=(.10,.20,.28,.28,.22,.16,.12,.07,.04,.03); up=lambda g:(g[0]*.75,)+g
O=NEW
def rects(*R,dark=False,feather=6):
    """these places (fractions x0 y0 x1 y1) stay flat: windows, doors, signs, painted metal, lamps; dark: also what is nearly black in the picture"""
    def f(H,rgb=None):
        h,w=H.shape; W=np.zeros((h,w),np.float32); f_=feather*max(1,w/2048); y,x=np.mgrid[0:h,0:w].astype(np.float32); o=H.copy()
        for x0,y0,x1,y1 in R:
            d=np.minimum(np.minimum(x-x0*w if x0>0 else 1e9+0*x,x1*w-x if x1<1 else 1e9+0*x),np.minimum(y-y0*h if y0>0 else 1e9+0*y,y1*h-y if y1<1 else 1e9+0*y)); m=np.clip(d/f_+.5,0,1); m=m*m*(3-2*m); rim=(m>.02)&(m<.98); o=o*(1-m)+m*(H[rim].mean() if rim.any() else 0)
        return o
    f.cover=lambda s:1-min(.9,sum((x1-x0)*(y1-y0) for x0,y0,x1,y1 in R)); return f
def dark(H,rgb):
    from hmap import gauss
    k=(rgb.max(-1)<.05).astype(np.float32); g=gauss(*H.shape,3); k=np.clip(np.fft.irfft2(np.fft.rfft2(k)*g,s=H.shape)*3,0,1); return H*(1-k)+k*np.median(H[k<.1])
def both(f): return lambda H,rgb:dark(f(H),rgb)
C=lambda g=CONC,**k:dict(gain=g,micro=.25,**k); G=lambda **k:dict(gain=GROUND,micro=.2,**k); B=lambda g=BRICK,**k:dict(gain=g,micro=.2,**k); F=lambda **k:dict(gain=FACADE,micro=.2,**k); R=lambda **k:{**dict(gain=ROCK,micro=.2,cap=30),**k}
def foot(H):
    v=np.arange(1024); e=np.clip(np.maximum((v-912)/6,(64-v)/8),0,1); w=(e*e*(3-2*e))[:,None].astype(np.float32); r=H.mean(1,keepdims=True); d=r[905:920].min(); return (1-w)*H+w*(d+.1*(r-d)+.25*(H-r))
def base(y0,soft=.03,size=4.5):
    """below y0 (fraction) the broad swelling goes (it lights up the whole strip) and the wall goes on level from there; grain, pores and cracks and everything above stay as they are"""
    def f(H):
        from hmap import gauss
        h,w=H.shape; y=(np.arange(h)+.5)/h; e=np.clip((y-y0)/soft,0,1); e=(e*e*(3-2*e))[:,None].astype(np.float32); B=np.fft.irfft2(np.fft.rfft2(H)*gauss(h,w,size*w/2048),s=(h,w)).astype(np.float32); return H-e*(B-B[int(y0*h)].mean())
    return f
# heights in a free alpha: picture -> settings (metres = size of a tile, else the median of the track); marks: gloss pictures whose own brightness gives the relief (1 plain, 2 and 3 = dark lines are cracks, 4 = deep cracks, calm grains)
H={'desert':{'new_rock':dict(metres=66,**R(detail=True)),'rock_wall':dict(metres=33,light=-.03,**R(detail=True)),'desert_smallrock':dict(metres=9,gain=(.07,.14,.20,.22,.24,.24,.2,.15,.10),micro=.2,cap=30),'dm_terrain_desert':dict(metres=5,**G()),
     'sdm_desert_walkway':C(g=up(CONC)),'desertbuildingsix_wallsa':B(light=.03,g=tuple(.7*x for x in up(BRICK)),flat=rects((.475,.395,1,1),(.065,.735,.43,.96),(.88,0,1,.39)))},
 'city':{'parkwall':dict(metres=6,**B(flat=foot)),'concrete_b':dict(metres=10,**C()),'groundfloor1':dict(metres=16,**F()),'groundfloor3':F(flat=rects((.09,.14,.5,1),(.68,.505,1,.89))),'shop_a':F(light=.03,flat=rects((.175,.25,.5,.46),(.675,.25,1,.455),(.165,.755,.5,.96),(.675,.75,1,.96))),
     'nearwall':B(strips=True),'concrete':C(),'alley_wall_a':dict(lum=True),'freeway_wall':C(strips=True,lines=2),'construction_pack':C(up(CONC),flat=rects((.5,0,1,1)),lines=2),'highway_bottom':C(CONC[1:]),'stonewall':B(light=-.03,joints=(.35,.95),lines=2),'undergroundparking_wall_tile':C(tuple(.8*x for x in CONC)),'undergrparking_hallwall2':C(),'tunnel':C(light=-.03,flat=rects((.34,.35,.64,.46))),'mainstunnel':C(),'undergroundparking_walls':dict(lum=True)},
 'canal':{'warehouse_building_b':C(up(CONC),flat=rects((.64,.05,.92,.15),(.63,.41,.71,.5),(.73,.69,.82,.8),(.9,.69,.98,.78))),'warehouse_c':C(up(CONC),flat=base(.835,soft=.02)),'wall':C(up(CONC)),'warehouse_b':B(up(BRICK),joints=(.5,.8),flat=rects((.41,.29,.57,.46),(.455,.83,.55,.94))),'tunnel_roof':C(),'tunnel_wall':C(),
     'shopscanal_wallsbacka':B(tuple(.45*x for x in up(BRICK)),flat=rects((.045,.02,.955,.235)),lines=.8,limit=2),'warehouse_a':C(up(CONC))},
 'fields':{'dm_terrain_forest':G(),'underpass_stone_wall':B(light=-.03)},
 'racing':{t:dict(lum=True) for t in ('dm_mountain_low','dm_mountain_medium','dm_mountain_rock','rac_tunnel_a','rac_building_over_road_concrete_wall')},        # lum: the picture stays DXT1 as it is, the shader takes the relief from its brightness (0 MB); looks as good as the height maps of 2026-12-28 did, without the scales on the slope of Motor Raceway 3
 'nascar':{'concretewall_plain':C(CONC[1:])},
 'arena':{'dm_terrain_forest':G(light=-.03),'nascar_stand_concrete':C(),'concretewall_plain':C()},        # wall_a, wall_c, wall_d, bridge_support left out 2026-12-29: painted or plain concrete, the estimate invents wrinkles and patches of lumps there
 'derby':{'derby_structure_tile':C(CONC[1:]),'derby_concrete':C(CONC[1:],lines=2),'concrete_roof':C(),'concrete':C(CONC[1:]),'concrete_b':C(CONC[1:]),'concrete_side':C()},
 'stunt':{'stadion_structure_b':C(lines=2),'concrete_structure_a':C(up(CONC)),'stadion_structure_d':C(lines=2)}}
M={'desert':dict(sdm_road_medium=1,sdm_side_desert=1,dm_gorge=1,sdm_road_tarmac_tile=2,sdm_side_gorge=1,dm_gorge_start=1),
 'city':dict(sdm_road_tarmac_tile=3,sdm_road_tarmac=3,sdm_side_city=2,sdm_road_mud_tile=1,sdm_sidewalktile=2),
 'canal':dict(sdm_road_tarmac_tile=3,sdm_road_tarmac_mark=3,sdm_road_concrete_tile=2,sdm_road_concrete_tile_b=3,sdm_side_walkwaya=2,sdm_side_walkwayb=2,sdm_road_dirt=1,sdm_road_dirt_side=2),
 'fields':dict(sdm_road_medium=1,sdm_side_forest=1,sdm_side_forest_ditch=1,sdm_bank_erosion_middle=4,sdm_bank_erosion_start=4,sdm_roadside=1,sdm_bridge_rock=2,sdm_bridge_wood=2),
 'racing':dict(sdm_road_edge=4,sdm_road_center=4,sdm_sand=1,sdm_curb=1,sdm_curb_sand=1),
 'nascar':dict(sdm_road_concrete=3,sdm_road_concrete_tile=3,sdm_road_concrete_mark=3,sdm_road_tarmac_tile=1,sdm_side_grass=2),
 'arena':dict(sdm_road_medium=1,sdm_terrain_sand=1,sdm_side_forest=1,sdm_road_medium_sandfade=1,sdm_road_plate_tile=2,sdm_road_concrete_tile_edge=2,sdm_jumpmiddle=1),
 'derby':dict(sdm_road_soft_tile=1,sdm_road_soft_slope=1,sdm_road_soft_reset=1,sdm_road_cement_tile=2,sdm_road_tarmac_tile=4,sdm_road_tarmac_reset=4,sdm_road_asphalt_tile=4,sdm_road_mud_tile=1,sdm_road_mud_reset=1,sdm_fence_concrete=2,sdm_fence_mud_concrete=1,sdm_side_walkwaya=2,sdm_roadcenter=1,sdm_bank_erosion_middle=1,sdm_arena_jump_table=1,sdm_road_cement_tile_mark=2),
 'stunt':dict(sdm_road_tarmac_tile=4)}
def patch(b,a):
    """0 -> 31 and 1 -> 29 for pictures with heights, 2 -> 28 for marked gloss pictures; nothing else, so no picture is read with the wrong meaning"""
    import struct; o=bytearray(b); done=[]
    for m in materials(b):
        k=m.ints[3]
        if m.ints[0] or k not in(0,1,2): continue
        t=m.textures[1 if k else 0].lower().rsplit('.',1)[0]
        if t not in (M if k==2 else H)[a]: continue
        p=m.offset+4+len(m.name.encode('latin1'))+1+12; assert struct.unpack_from('<i',b,p)[0]==k; struct.pack_into('<i',o,p,{0:31,1:29,2:28}[k]); done.append((m.name,t,k))
    return bytes(o),done
def geoms(a): return [(L,lay.folder(L)/'geometry/track_geom.w32') for L in lay.AREAS[a]]
def check(a):
    """who else uses the pictures that get heights (their alpha was empty before) or a mark; formats; names nobody uses"""
    use={}
    for L,g in geoms(a):
        for m in materials(g.read_bytes()):
            for i,t in enumerate(m.textures):
                t=t.lower().rsplit('.',1)[0]
                if t in H[a] or t in M[a]: use.setdefault(t,{}).setdefault((m.ints[3],m.ints[0],i),set()).add(L[-2:]+':'+m.name)
    for t in list(H[a])+list(M[a]):
        f=find(a,t).read_bytes()[:128]; ok={(0,0,0),(1,0,1)} if t in H[a] else {(2,0,1)}; bad={k:sorted(v)[:4] for k,v in use.get(t,{}).items() if k not in ok}; fm=f[84:88].decode(); print(a,t,fm,'UNUSED' if t not in use else '','FORMAT!' if (fm=='DXT1')!=(t in H[a]) else '',f'other uses {bad}' if bad else '')
def build(a,only=None):
    T=json.load(open(f'tmp/tiles_{a}.json')); o=O/a/'textures'
    for t,k in H[a].items():
        if only and t not in only: continue
        if k.get('lum'): (o/f'{t}.dds').unlink(missing_ok=True); continue
        k=dict(k); m=k.pop('metres',None) or round((T[t]['u']*T[t]['v']*w_h(a,t))**.5,1); pack(a,t,o,m,**k)
    for t,g in M[a].items():
        if not only or t in only: mark(a,t,o,g)
def w_h(a,t): b=find(a,t).open('rb').read(32); w,h=int.from_bytes(b[16:20],'little'),int.from_bytes(b[12:16],'little'); return w/h
def geo(a,out=O):
    for L,g in geoms(a):
        b,d=patch(g.read_bytes(),a); p=Path(out)/g.relative_to(lay.S); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b); print(L,len(d),'materials,',' '.join(sorted({t for _,t,_ in d})))
if __name__=='__main__':
    for a in sys.argv[2:]: {'check':check,'build':build,'geo':geo}[sys.argv[1]](a)
