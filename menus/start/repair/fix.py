"""Repair passes of the title picture at 2x to 3.5x size: each box is enlarged, painted by SDXL with the tile control, set back through its mask, colours locked to what was there.
usage: fix.py <in 5120x2160> <tag> <key=strength/hold/end/blur,...> <seeds>  -> out/fix/<tag>_<key>_s<seed>.png (box at canvas size);   fix.py apply <in> <out> <tag> <key=seed[:share],...>"""
import sys; from mg import *
O=W/"out/fix"; O.mkdir(exist_ok=True); PH=", RAW sports photo, natural daylight, sharp focus, fine detail"
WH="close-up photo of an old dirty dirt track race car wheel, worn black rubber tyre with deep tread blocks, brown dust in the grooves, side wall, old silver grey steel rim with five oval slots, hub and five wheel nuts, scratches, rust spots"+PH
CR="many small distant spectators sitting close together on wooden bleachers of a county fair grandstand, summer clothes, caps, hats, sunglasses, faces turned to the track, steel fence posts, wire mesh fence, wooden benches, dusty sunlight, telephoto"+PH
CA="two wrecked 1970s muscle cars in a demolition derby crash, dented worn sheet metal, scratches, chipped paint, rust edges, dirt splashes, crumpled steel, chrome bumper and grille, flying dust and clods of dirt"+PH
E_=lambda cx,cy,rx,ry,al=0: [(cx+rx*np.cos(t)*np.cos(al)-ry*np.sin(t)*np.sin(al),cy+rx*np.cos(t)*np.sin(al)+ry*np.sin(t)*np.cos(al)) for t in np.linspace(0,2*np.pi,60)]
DE="torn bent pieces of old car body sheet metal flying through the air after a car crash, scratched grey and white paint, bare steel, rust, crumpled edges, frozen motion, dirt track behind"+PH
# key: box, enlargement, prompt, mask polygons, feather, latent tile (None = one piece), colour lock radius
B={"wA":((2264,856,2584,1176),3.6,WH,[E_(2424,1036,142,140)],7,None,40),"wB":((2360,1240,2680,1560),3.6,WH,[[(2446,1384),(2443,1312),(2443,1284),(2500,1276),(2580,1284),(2630,1340),(2638,1410),(2612,1470),(2560,1506),(2470,1506),(2444,1490),(2464,1458),(2480,1436),(2472,1414),(2460,1391)]],4,None,40),"wC":((3056,1340,3376,1660),3.6,WH,[E_(3214,1500,124,122)],7,None,40),
"cL":((0,620,1376,1196),2.,CR,[[(-60,560),(420,640),(700,760),(820,860),(980,900),(1330,1000),(1330,1140),(980,1150),(640,1130),(-60,1100)]],12,128,60),"cR":((3072,640,5184-64,1216),2.,CR,[[(3100,960),(3400,960),(3860,860),(4240,790),(4600,740),(5200,560),(5200,1184),(4420,1180),(3800,1170),(3100,1130)]],12,128,60),
"cM":((3072,680,4224,1192),2.25,CR,[[(3176,975),(3230,935),(3400,905),(3700,830),(3860,745),(4060,728),(4060,1160),(3700,1158),(3400,1162),(3290,1160),(3230,1090)]],14,128,60),"dA":((760,1300,1080,1556),3.6,DE,[[(780,1325),(840,1325),(1025,1410),(1030,1520),(930,1520),(790,1430)]],5,None,30),"dB":((4168,1240,4488,1496),3.6,DE,[[(4220,1390),(4230,1350),(4340,1310),(4440,1340),(4440,1375),(4300,1415),(4225,1420)]],5,None,30),
"cO":((1216,864,1920,1216),2.95,CR,[[(1506,1008),(1600,1006),(1800,1006),(1890,1012),(1900,1050),(1800,1100),(1660,1118),(1476,1108)]],10,128,60),"cN":((3968,600,5120,1208),2.25,CR,[[(4060,728),(4240,690),(4400,680),(4412,775),(4590,765),(4600,655),(5200,560),(5200,1178),(4420,1172),(4060,1160)]],14,128,60),
"car":((1600,560,3584,1664),2.,CA,[[(1640,1290),(1800,1180),(1900,900),(2180,640),(2400,590),(2720,760),(3080,960),(3340,1260),(3520,1540),(3440,1600),(1960,1620),(1700,1540)]],16,128,40)}
def crop(v,b): return v[:,:,b[1]:b[3],b[0]:b[2]]
if sys.argv[1]=="apply":
    v=rd(sys.argv[2]); tag=sys.argv[4]
    v0=v.clone(); sc=(F.max_pool2d(rd(W/"out/generic6_bg/T2_scat_mask_old.png")[:,:1],13,1,6)>.08).float(); sc=gauss(sc,2.).clamp(0,1)      # the flying parts stay exactly as they are
    for a in sys.argv[5].split(","):
        k,s=a.split("="); s,sh=(s.split(":")+["1"])[:2]; b,_,_,P,fe,_,r=B[k]; h,w=b[3]-b[1],b[2]-b[0]; g=crop(v,b).clone(); o=lock(rd(O/f"{tag}_{k}_s{s}.png"),g,r); m=polys([[(x-b[0],y-b[1]) for x,y in p] for p in P],h,w,fe,ref=w)*float(sh); v[:,:,b[1]:b[3],b[0]:b[2]]=g*(1-m)+o*m
    if not sys.argv[5].startswith("d"): v=v*(1-sc)+v0*sc
    wr(v,sys.argv[3],compress_level=1); print("applied",sys.argv[5])
else:
    v=rd(sys.argv[1]); tag=sys.argv[2]; J=[a.split("=") for a in sys.argv[3].split(",")]; g=Gen([B[k][2] for k,_ in J],NEG+", blurry, out of focus, melted, deformed, bokeh")
    for k,q in J:
        if k[0]=="c" and k!="car":      # the stands are painted without the flying parts in front of them
            b=B[k][0]; sc=(F.max_pool2d(crop(rd(W/"out/generic6_bg/T2_scat_mask_old.png")[:,:1],b),17,1,8)>.06).float(); g0=crop(v,b); free=1-sc; bg=torch.zeros_like(g0); w=torch.zeros_like(free)
            for q_ in (3,8,20,50): n_=gauss(free,q_); t_=(n_*5).clamp(0,1)*(1-w); bg=bg+t_*gauss(g0*free,q_)/n_.clamp(min=1e-4); w=w+t_
            m_=gauss(sc,2.5).clamp(0,1); v[:,:,b[1]:b[3],b[0]:b[2]]=g0*(1-m_)+bg/w.clamp(min=1e-3)*m_
        b,z,t,_,_,tl,_=B[k]; st,ho,en,bl=map(float,q.split("/")); h,w=b[3]-b[1],b[2]-b[0]; H,Wd=(int(round(x*z/64))*64 for x in (h,w)); c=size(crop(v,b),H,Wd)
        for s in map(int,sys.argv[4].split(",")): t0=time.time(); f=O/f"{tag}_{k}_s{s}.png"; o=g.paint(c,{TILE:(gauss(c,bl),ho,en)},[t],[],st,seed=s,steps=30,cfg=5.,tile=tl); wr(size(o,h,w),f); print(f.name,f"{time.time()-t0:.0f}s",flush=True)
