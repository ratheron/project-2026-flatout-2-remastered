from rwlib import *
import traceback
only=sys.argv[1:]
SIGN="photo of old weathered painted metal shop signs, rusty scratched metal surface, chipped and peeling paint, dirt, crisp lettering"
TEXT={"E1474E3AAE33":SIGN,"B4F07E62F8F6":SIGN,"A53A14F073A4":SIGN,"7B93DFDA930B":SIGN,
 "EB3C51BB7434":"photo of a weathered desert shop building, painted corrugated metal, stucco walls, glass windows, clean crisp painted lettering",
 "713DD4D23CAA":"photo of a weathered painted metal billboard with bold white letters and a car tire, above a rough concrete wall",
 "40B4328FCB4D":"photo of fabric shop awnings, woven canvas with seams and soft folds, striped cloth, crisp printed letters",
 "8979B5A0644D":"photo of a shop front, painted brick wall, stucco, glass windows with white letters, reflections in the glass",
 "ECE08A22A30F":"photo of a shop front, grey painted metal panels with pipes, metal roller shutter, glass windows with posters, brick",
 "4166CF5B5A39":"photo of rusty corrugated metal sheets, steel tread plate, weathered concrete, wooden windows, white painted letters",
 "92600561480F":"photo of big blue painted metal letters mounted on a riveted corrugated metal wall, scratched worn paint, rust",
 "4DA167B325BC":"photo of the parts of a yellow delivery truck, glossy painted car body panels, black rubber tires, chrome, metal door with hinges and latch, crisp printed lettering",
 "C4AEB675F86F":"photo of an old victorian brick house facade with ornate carved stone cornice, brackets, stone reliefs, sash windows with curtains",
 "688DB9D01772":"photo of an old victorian brick house facade with ornate carved stone cornice, dentils, zigzag friezes, sash windows with curtains",
 "A97DC06EFD4E":"photo of an old brownstone house facade with ornate carved stone cornice, dentils, floral relief frieze, arched windows with curtains",
 "34A4C85A2A35":"photo of an old brownstone house facade with carved stone cornice, stone rosettes, sash windows with curtains"}
def ref(h):
    f=T/f"ref_{h}.png"
    if f.exists(): return np.asarray(Image.open(f)).copy()
    s=own("seedvr2",h); o=redo(s,TEXT[h],.75,.6,6.,2 if s.shape[0]>=1024 else 4,8.*s.shape[0]/2048 if s.shape[0]<2048 else 8.,neg=NEGT); Image.fromarray(o).save(f); return o
def text(h):
    s,x,r=own("seedvr2",h),own("sdxl",h),ref(h); keep(h,calm_colour(surface(r,x,s,lo=.02,hi=.06),s))
def harlem(h):
    s,x,r=own("seedvr2",h),own("sdxl",h),ref(h); n=surface(r,x,s,lo=.02,hi=.06); H=s.shape[0]
    if h!="A97DC06EFD4E": n=mix(n,x,1-soft(s.shape,(0,-.1,1.1,{"C4AEB675F86F":.36,"688DB9D01772":.33,"34A4C85A2A35":.31}[h]),H*.01)) if h=="C4AEB675F86F" else n
    keep(h,n)
def whb(h):
    b,s=own("sdxl",h),own("seedvr2",h); B=((.655,.062,.085,.085),(.825,.062,.085,.085),(.638,.415,.075,.085))
    for i,q in enumerate(B):
        s=grey_shadow(s,(q[0]-.03,q[1]-.03,q[2]+.06,q[3]+.06)); p="photo of two small round white outdoor floodlight lamps on short metal arms, mounted on a stucco wall, side view, long hard shadow on the wall" if i<2 else "photo of a small grey metal security light box on a black wall bracket, side view, hard dark shadow on a stucco wall"
        b=spot(b,s,q,p,.55,.7,6.,768,.45)
    keep(h,b)
def fan(h="BABE22B7E1D0"):
    b,s=own("sdxl",h),own("seedvr2",h); g=np.stack([gaussian_filter(s[...,i].astype(np.float32),2.2) for i in range(3)],-1); hub=np.zeros(s.shape[:2],np.float32); yy,xx=np.mgrid[:2048,:2048]; hub[(xx/2048-.4905)**2+(yy/2048-.3785)**2<.027**2]=1; s2=mix(s,np.stack([gaussian_filter(s[...,i].astype(np.float32),9) for i in range(3)],-1).astype(np.uint8),gaussian_filter(hub,3)[...,None])
    keep(h,spot(b,s2,(.428,.313,.13,.135),"photo of a square galvanized steel exhaust fan set in a brick wall, smooth round motor hub, five clean dark fan blades, thin round metal rim, four screws",.55,.7,6.,1024,.25))
def pipes(h="2FC117C62574"):
    b,s=own("sdxl",h),own("seedvr2",h); b=mix(b,redo(s,"photo of smooth galvanized steel pipe with pipe clamps, zinc surface, clean grey metal",.6,.7,5.,1,16.),soft(b.shape,(-.1,.502,1.2,.245),14)); keep(h,spot(b,s,(.155,.525,.07,.08),"close-up photo of one round slotted brass screw head, clean straight slot, in a galvanized steel pipe clamp",.5,.75,6.,768,.4))
def gate(h="1FAFE5227D0C"):
    b,s=own("sdxl",h),own("seedvr2",h); r=redo(s,"photo of a weathered metal race start gate, checkered pattern, black painted letters, laurel wreath, brushed steel frame, green painted pipes",.7,.65,6.,2,6.,neg=NEGT); n=surface(r,b,s,lo=.02,hi=.06)
    for q,c in (((.905,.018,.09,.09),"green"),((.803,.24,.098,.095),"red")): n=spot(n,s,q,f"close-up photo of a round {c} glass signal lamp with faceted {c} glass lens, glossy reflections, thin black metal rim, dark background",.6,.55,6.,768,.12,feather=5)
    keep(h,n)
def cargo(h="4DA167B325BC"):
    text(h); n=np.asarray(Image.open(O/f"{h}_a.png")).copy(); s=own("seedvr2",h)
    n=spot(n,s,(.315,.29,.055,.03),"close-up photo of a black plastic car door handle on a glossy yellow truck door",.6,.6,6.,768,.6); n=spot(n,s,(.665,.885,.09,.07),"close-up photo of a chrome latch handle and hinge on a yellow cargo truck door",.55,.65,6.,768,.4); keep(h,n)
def ball(h="560013B03720"):
    s=own("seedvr2",h); q="painted comic illustration of an american football player, red helmet with white face mask, white jersey, drawn face, airbrush artwork, blue painted background"; N="blurry, jpeg artifacts, photo of a real face, realistic skin, wrinkles, text, deformed"
    r=redo(s,q,.65,.6,6.,2,6.,neg=N); f=redo(s,q,.35,.8,5.,2,4.,neg=N); keep(h,mix(r,f,soft(s.shape,(.37,.16,.27,.2),30)))
    keep(h,mix(own("sdxl",h),f,soft(s.shape,(.35,.12,.31,.28),24)),"b")
def truck(h="4F507381DCCA"):
    c,_=src(h); p,cn=pipe(); G.NEG=NEG0+", letters, graffiti, moss, green, plants"; f=T/"truck.png"
    if not f.exists(): Image.fromarray(G.generate(p,cn,c,"photo of a weathered light grey concrete wall with fine cracks and dark stains, orange painted stripe, grey steel roller door, extremely detailed, sharp focus",.75,.5,6.,wrap=True,scale=4)).save(f)
    n=np.asarray(Image.open(f)).copy(); s=own("seedvr2",h); f=T/"truck_ref.png"
    if not f.exists(): Image.fromarray(redo(s,"photo of a truck terminal wall, blue painted signs with white letters, concrete, grey steel door, windows with blinds, yellow and black hazard stripes",.6,.7,5.,1,16.,neg=NEGT)).save(f)
    r=np.asarray(Image.open(f)).copy()
    for q in ((.055,.672,.33,.063),(.4,.672,.6,.063),(.03,.932,.47,.03),(.585,.83,.065,.13),(.715,.855,.065,.085),(.87,.855,.06,.085)): n=mix(n,r,soft(n.shape,q,20))
    keep(h,calm_colour(n,s,5.,6.))
JOBS=[(h,lambda h=h: harlem(h) if h in ("C4AEB675F86F","688DB9D01772","A97DC06EFD4E","34A4C85A2A35") else text(h)) for h in TEXT if h!="4DA167B325BC"]+[("CE8C60BC4EB0",lambda: whb("CE8C60BC4EB0")),("45AB5F41D99F",lambda: whb("45AB5F41D99F")),("BABE22B7E1D0",fan),("2FC117C62574",pipes),("1FAFE5227D0C",gate),("4DA167B325BC",cargo),("560013B03720",ball),("4F507381DCCA",truck)]
for h,f in JOBS:
    if only and h not in only or not only and (O/f"{h}_a.png").exists(): continue
    t=time.time()
    try: f(); print("  ",round(time.time()-t),"s",flush=True)
    except Exception: print("FAILED",h); traceback.print_exc(); torch.cuda.empty_cache()
print("J1 DONE")
