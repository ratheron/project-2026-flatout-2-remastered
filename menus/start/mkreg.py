import json
Q=", RAW photo, warm low evening light, brown dusty air, fine detail, film grain"
R={}
def a(n,box,p,**k): R[n]=dict(box=box,p=p+Q,**k)
C2="low long 1970s american muscle car, wrecked demolition derby race car, faded grey blue paint, dark red brown rust and burnt paint around the front wheel arch, dents, scratches, bare metal edges, dirt"
a("ram",[2540,1060,4460,1860],"side view of a "+C2+", rounded sloping nose with a tubular steel bull bar, torn open bonnet with engine parts sticking out, windscreen frame without glass, roll cage, steel wheels, flying low over rough asphalt, thin dust",size=1600,st=.6,hold=.75,line=.35,bl=3.)
a("nose",[2540,1160,3340,1800],"front of a "+C2+", rounded sloping nose with a round steel tube bull bar, torn crumpled bonnet, engine parts, exhaust stubs, bright sparks under the front, steel wheel with worn tyre",size=1408)
C1="old wrecked demolition derby race car flying through the air on its side, warm off-white body with blue-black stripes, black bonnet, dents, scratches, chipped paint, rust, dirt"
a("fly",[1080,780,2640,1700],C1+", hand painted number 19 on the roof, roll cage, steel tube side protection bars, open radiator opening with two round headlamps, car in the air above the road, hard shadow below",size=1536,st=.55,hold=.75,line=.3,bl=2.5)
a("front",[2140,1040,2680,1680],"front end of an "+C1+", open grille with radiator, two round headlamps in square white housings, black opening frame, bent bumper beam, steel brackets",size=1280)
FA="facade of an old concrete office building, projecting bays with slanted sides, deep window reveals, steel window frames, slightly dirty glass reflecting pale cool sky, stone ledge, concrete with fine cracks, water stains and joints"
WB="dark stone wall band of an old city building, thin orange painted line, "
X=[0,1210,2420,3640]
for i,x in enumerate(X):
    a(f"a{i}",[x,0,x+1480,760],FA+(", light dust haze" if i==3 else ""),size=1536,st=.5,hold=.75,line=.45,le=.7,bl=2.,cl=20.,ck=.8)
    a(f"b{i}",[x,620,x+1480,1480],(WB+"window with white frame, dark lower wall, road at its foot",WB+"wrecked "+C1+", another wrecked grey blue car behind it",WB+"glass doors with metal frame, long light streaks of sparks, wrecked grey blue race car",  "long exposure light trails of sparks streaking through brown dust behind a speeding wrecked race car")[i],size=1536,st=.5,hold=.65,line=.25 if i in (0,2) else 0.,bl=2.5)
    a(f"c{i}",[x,1300,x+1480,2160],"old rough asphalt road, coarse gravel grain, black tyre marks, small stones, glass splinters, long hard shadows, low evening sun"+(", light trails and thin dust" if i==3 else ""),size=1536,st=.6,hold=.55,bl=3.5,end=.75)
a("car2",[1660,600,2300,1060],"bonnet and roof of a wrecked grey blue demolition derby car behind, crumpled sheet metal, torn edges, bent wires, scratches, dirt",size=1408,st=.5,hold=.7)
D=dict(size=1408,st=.40,hold=.6,line=.2,bl=2.,end=.8,ll=40.,lk=.7)
a("z_nose",[2520,1200,3320,1800],"close photo of the front of a "+C2+", rounded sloping nose, bent round steel tube bull bar, torn crumpled bonnet, engine parts, scratched bare metal, steel wheel with worn tyre",**D)
a("z_door",[3180,1160,4080,1720],"close photo of the door and cabin of a "+C2+", open side window without glass, black racing seat, roll cage tubes, windscreen frame without glass, scratched door, weld seams, rust edges",**D)
a("z_rear",[3760,1140,4500,1760],"close photo of the rear wing of a "+C2+", peeling white paint, steel wheel with worn tyre, thin dust",**D)
a("z_bon",[1080,800,1900,1440],"close photo of the black bonnet of an "+C1+", painted white number and white painted ornament, bolted metal plate, torn sheet metal edges",**D)
a("z_roof",[1660,920,2380,1500],"close photo of the roof of an "+C1+", painted number 19, scratched chipped paint, dents, rust",**D)
a("z_front",[2140,1040,2620,1680],"close photo of the front of an "+C1+", open grille with radiator, two round lamp holes in square white housings, bent bumper beam",**D)
a("z_side",[1460,1300,2440,1720],"close photo of the side of an "+C1+", steel side protection bar, open side windows without glass, underside, hard shadow on the road below",**D)
a("arch",[3780,1330,4340,1760],"close photo of the rear wheel in the dark wheel arch of a "+C2+", peeling white paint, spinning steel wheel with worn tyre, deep black shadow in the wheel arch, thin dust",size=1408,st=.5,hold=.6,line=.2,bl=2.5,end=.8,ll=40.,lk=.7)
a("cab",[3250,1132,3730,1402],"photo of a young man with a buzz cut, black t-shirt and thin gold chain driving a wrecked demolition derby race car, both hands on the black steering wheel, seen through the open side window, black racing seat, roll cage tube, dark dusty cabin, warm side light",size=1536,st=.30,hold=.75,line=0.,bl=1.,end=.9,ll=14.,lk=.8,cl=8.,ck=.8)
a("seam",[520,1440,1760,2160],"old rough asphalt road, even coarse gravel grain, small stones, soft edge of a long shadow, low evening sun",size=1408,st=.62,hold=.5,bl=9.,end=.6,ll=70.,lk=.9,cl=40.,ck=.9)
a("seam2",[520,1440,1760,2160],"old rough asphalt road surface, uniform grain, soft edge of a long shadow, low evening sun",size=1408,st=.48,hold=.62,bl=9.,end=.6,ll=70.,lk=.9,cl=40.,ck=.9)
json.dump(R,open("reg.json","w"),indent=1)
