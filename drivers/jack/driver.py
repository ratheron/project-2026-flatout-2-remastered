"""Jack Benton. Plate measurements are native pixels. Model dimensions in mm."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
name,gender,skin='jack','male','male_2'
origin=np.array([0.,748.,-126.7])
scale=np.array([.249,-.249,.249])     # pixels of the pictures are square; .253 made the head 1.6 % too wide and too deep
world=dict(top=743,eye=601,chin=495,shoulder=344,wrist=720,end=834,elbow=410,
           centre=0,armpit=212,cuff=713,base=422,stripe=344,bottom=286,
           hem=-128,belt=-80,crotch=-244,knee=-563,ankle=-992,sole=-1094.63,
           rear=-143,axis=-8,toe=179)
marks={
 'front':dict(y=dict(top=71,eye=182,chin=268,base=289,shoulder=385,bottom=451,belt=685,hem=734,crotch=834,knee=1078,ankle=1388,sole=1464),
              x=dict(centre=766,armpit=938,elbow=1082,cuff=1312,wrist=1318,end=1393)),
 'back': dict(y=dict(top=74,eye=185,chin=267,base=290,shoulder=389,bottom=455,belt=690,hem=726,crotch=834,knee=1076,ankle=1412,sole=1464),
              x=dict(centre=766,armpit=931,elbow=1083,cuff=1309,wrist=1315,end=1388)),
 'left': dict(y=dict(top=72,eye=194,chin=282,base=295,shoulder=392,bottom=460,belt=690,hem=731,crotch=834,knee=1078,ankle=1409,sole=1464),
              z=dict(rear=659,axis=741,toe=900))}
# Portrait V -> source row, measured on the midline and at the eyes.
side_y=[(20,19),(325,318),(535,519),(587,576),(661,636),(750,711),(783,748),(864,830),(902,872),(1017,993),(1254,1247)]
rear_y=[(18,19),(507,503),(725,711),(863,857),(939,906),(1254,1254)]
front_axis=[(315,635),(551,646),(592,647.5),(766,655),(866,652),(980,646),(1100,630)]
skull_axis=630
back_axis=625
# Half-width from centre, front row, horizontal profile coordinate.
# Left/right paired points mirror in space. Portrait colour retains natural asymmetry.
landmarks=dict(
 crown=(0,140,487), occiput=(0,403,201), nape=(0,844,320),
 highTemple=(266,301,578), temple=(285,478,590), hinge=(265,639,594),
 forehead=(0,323,890), foreheadMid=(0,444,932), glabella=(0,539,953),
 browRoot=(66,554,943), browPeak=(142,538,913), browTail=(216,534,812),
 innerEye=(71,598,843), upperLid=(126,573,866), outerEye=(179,591,813),
 lowerLid=(126,607,861), tear=(85,602,855), outerLid=(165,580,836),
 socket=(128,631,859), outerSocket=(186,631,828),
 radix=(0,583,938), bridge=(0,655,967), ridge=(0,713,1000),
 tip=(0,750,1015), columella=(0,784,977), subnasal=(0,795,961),
 tipSide=(29,749,1001), ala=(68,754,927), nostril=(40,764,952), wingBase=(55,778,923),
 upperCheek=(192,675,844), cheek=(249,677,737), hollow=(217,765,740),
 fold=(93,784,886), philtrum=(0,823,962), cupid=(0,843,970), peak=(25,838,966),
 lipSeam=(0,864,947), lowerLip=(0,887,956), lipBase=(0,904,940),
 mouthCorner=(95,866,885), lipWing=(63,853,933), lipLowerWing=(57,889,927),
 mentalFold=(0,925,929), chin=(0,958,933), chinTip=(0,1009,893),
 chinBase=(0,1017,853), underChin=(0,1010,801), chinSide=(88,985,842),
 mandible=(146,943,747), jawCorner=(209,870,591), ramus=(227,810,587), jawFront=(198,862,720),
 earTop=(307,515,468), earOuter=(331,554,411), earHelix=(313,637,430),
 tragus=(280,619,540), lobe=(258,723,536), earCanal=(290,625,523),
 throat=(0,1040,726), neckFront=(0,1285,695), neckSide=(228,1285,488), neckBack=(0,1285,302),
 neckLeft=(211,929,477))
# 3/4 registration, horizontal and vertical offsets from portrait coordinates.
oblique=dict(angle=38,centre=619,depth=537,
             rows=[(20,20),(324,320),(590,581),(750,723),(866,832),(1017,985),(1254,1243)])
head_frame=(.322,(0.,.592,.019))
neck_edge=112     # mm from the middle: outside of the collar, where the shoulder line starts
collar=(415,535)  # mm: heights between which the collar follows the outlines
# head_left pixels: hairline from the forehead over temple, sideburn, ear to the nape
shell=dict(centre=(520,560),paint=12,tips=1,narrow=3,beside=1.,grown=dict(temples=dict(rows=(400,455),top=(335,375)),rise=55.,ear=.08,ear_rise=16.,ear_wide=1.,ear_fold=1,ear_skin=(.07,.07),ear_edge=((0,520),(.08,505),(.15,478),(.25,452),(.37,433),(.48,415),(.6,398),(.7,380)),waves=.25,waves_side=.2,flat=(.8,14.),clean=41,over=(.87,.97),relief=3.,front=(.3,.55),front_row=470,crown=(790,360,285,.75),clumps=(70.,3.),quiff=18.,triangles=16000,fit=dict(size=31,below=4.,soft=15),spikes=dict(),hair34=(.78,.92),repaint=1))
ear_under=ear_back=neck_ring=neck_even=True
neck_rows=dict(front=(1046,95),side=(825,70),back=(872,16))   # plain skin of the neck in the portraits: middle row and range
no_collar=dict(yb=(420,427,456,462,462),h=(440,446.5,464,472,471))
# edges of the collar: where it is in the body pictures (top, low: pixels of a picture 1254 wide) and its real shape with its places in the portraits (mm)
collar3d=dict(fold=False,under=2.5,bulge=0.,mirror=15,mirror_back=22,mirror_left=22,behind=(100,126),tuck=4,zip=dict(at=((234.3,46.5),(242.9,44.5),(247.9,42.),(251.6,39.),(255.3,34.5),(258.8,29.8),(263.7,24.5),(270.2,21.),(275.9,19.6),(300,19.6)),slope=.3,shade=.4),grow=4,edge=2,sink=3,
 top=[(71,238,657,244),(62,217,636,233),(52,204,606,217),(40,192,583,210),(0,202,569,207)],low=[(34,256,652,269),(55,250,628,260),(62,244,602,248),(56,237,576,241),(0,237,560,239)],
 # x, y, z, then head_front (half width, row), head_left (column, row), head_back (half width, row)
 mm=dict(top=[(109,460,55, 435,1143, 723,1132, 365,1126),(100,480,36, 414,1078, 648,1082, 355,1090),(89,501,15, 372,1008, 565,1027, 335,1040),(75.5,520,-7, 328,946, 478,974, 310,990),(66.5,530.5,-26, 285,890, 403,938, 285,945),(54,531,-42, 232,845, 340,917, 250,917),(36,530,-54, 205,835, 300,908, 170,908),(0,529,-63, 0,830, 260,898, 0,906)],
         low=[(52,434,49, 205,1251, 706,1251, 330,1150),(71,446,30, 200,1200, 620,1250, 345,1140),(85,455,6, 215,1100, 530,1226, 360,1130),(90,462,-20, 230,1040, 430,1180, 360,1126),(83,466,-41, 230,980, 350,1139, 330,1120),(62,468.5,-58, 225,920, 290,1124, 250,1120),(0,470,-72, 0,900, 222,1114, 0,1121)],
         # lower edge of the inside: beside the neck
         inner=[(53,436,47, 215,1250, 706,1251, 330,1150),(58,442,33, 226,1238, 640,1240, 340,1140),(62,448,15, 238,1205, 570,1220, 340,1130),(63,456,-5, 238,1165, 490,1200, 330,1126),(61,464,-25, 235,1110, 410,1160, 300,1120),(49,466,-42, 225,1050, 350,1139, 230,1120),(32,467,-53, 218,990, 300,1124, 150,1120),(0,467.5,-60, 0,950, 270,1114, 0,1121)]),
         teeth=dict(line=((413,1189),(403,1197),(370,1215),(330,1233),(300,1241)),half=8.5,wide=5.,out=(.5,-.85,.35)),
 area=dict(front=[(412,822),(383,840),(363,860),(333,900),(290,960),(262,1000),(222,1060),(202,1100),(195,1140),(200,1160),(240,1196),(280,1216),(340,1239),(390,1254),(437,1254),(420,1200),(402,1150),(396,1040),(396,1000),(408,960),(412,900)],
  left=[(258,900),(300,913),(340,922),(400,940),(460,966),(500,992),(560,1030),(620,1070),(680,1110),(700,1119),(715,1128),(725,1140),(727,1165),(715,1200),(705,1254),(600,1254),(540,1230),(500,1214),(460,1196),(420,1175),(380,1154),(350,1140),(300,1126),(240,1119),(221,1113),(224,1080),(235,1020),(248,980),(251,930)],
  back=[(430,905),(400,910),(380,917),(360,936),(350,960),(340,1000),(320,1040),(300,1080),(280,1104),(268,1130),(300,1121),(450,1121),(625,1123),(950,1121),(982,1130),(970,1104),(950,1080),(930,1040),(910,1000),(900,960),(890,936),(870,917),(850,910),(820,905)]))
lay_fade=(.08,.5)
hem_line=((0,-127),(25,-124),(45,-115),(60,-108),(75,-101),(90,-96),(110,-100),(125,-108),(140,-108),(155,-105),(180,-102))
cuff_end=(708,((714.5,715,720),(721,726,729),(714.5,717,717),(718,722,722)),.138,-.175)
# yellow band at the ends of the sleeves, measured in body_front and body_back (his right side is on the right of body_back)
cuff_band=dict(wide=12.5,rows=dict(front=(360.5,433.),back=(365.,438.)),ends={(-1,'front'):(714,714,713.5,715.8,719.5),(1,'front'):(720.6,722,723.6,725.2,727.5),(-1,'back'):(720.6,723,723.6,724.5,723.6),(1,'back'):(716.9,716.9,718.2,718.4,718.2)})
ear_low=560      # triangles of an ear in the shared model
# hands (tools/grip.py): ring finger and end of the thumb in body_front.png
fist={-1:dict(roll=((178.,403.2),(152.5,405.8),5.),thumb=((160.4,394.4),(161.6,376.8),5.4)),1:dict(roll=((1358.5,404.),(1385.,406.8),5.),thumb=((1377.1,394.4),(1375.4,376.8),5.4))}; palm_free=.42; sleeve_open={(-1,'front'):726,(-1,'back'):731,(1,'front'):735,(1,'back'):725}
keep_in=True
yoke_tuck=4
armpit_soft=14
inner_side=True
sleeve_blend=(4,14)
side_top=(-10,25)
tone_to=600
neck_full=.35
face_up=dict(at=((462,0),(480,.6),(494,1.3),(510,2.2),(525,3.5),(538,4.6),(548,5.),(564,3.2),(590,1.),(606,0)),wide=(30,64),deep=(38,74))
top_line=((66,469),(80,468),(100,464.5),(110,463),(120,461.5),(130,460),(140,458.5),(150,457),(165,454.5),(180,451.5),(200,447),(220,441),(245,434))
nape_line=((375,-128),(400,-120),(420,-111),(430,-106),(440,-99),(450,-92),(460,-85))
neckline_at=dict(even=(24,31,42,50),at=(0,15,30,45,60,90,135,180),r=(45,45.5,47.5,51,53.5,57,54,50),h=(441,441.8,444.2,448,452,457,464,470),wide=20,seam=((47,71,435),(67,77.5,446.5),(86,86,455.5),(102,92,462.5),(116,93,466),(133,85,468.5),(155,76,469.5),(180,72,469.5)))
neck_shadow=.74
ear_rim=((0,1,2,3.5,8,12,18,24,30,36,42,48,52),(78.2,79.9,80.7,81.0,81.1,80.7,79.5,77.8,76.4,74.9,72.8,70.5,68.9))
ear_back_rows=(502,709)
ear_strip=(2280,366,420,130)
top_leather=dict(view='back',at=(-125,125,190,385),up=(.60,.84),back=(427,.1,8,135))
leather_in=46     # pixels: at the sides the leather already begins under the collar, its lower edge lies further in than the seam there

depth34=dict(steady=1,most=30.,share=.7,rows=(625,700))     # head_34 is turned 40 degrees; it wants cheek, mouth corner and jaw further forward; the eyes stay where head_left shows them
jaw_front=dict(neck=0)     # the neck was right before: only the edge of the jaw
midline=dict(cheeks=1)        # forehead, nose, lips, chin and throat on the outline of head_left
nose_side=(1.,1.6,12.)
neck_match,neck_fade=.2,.2     # colours of the neck as in the pictures, only at the jaw brought to the head
neck_front=8.     # tendons, shadow and mole from head_front
leather_grain=dict(view='back',rows=(1145,1245),cols=(330,920),thin=6.,gain=1.8)     # body_back shows pale veins, the head pictures an even grain

# hands (HANDS.md, "Men"): nails drawn in the colour of the picture
nail_made=dict(rgb=(236,192,178),long=(12.5,9.),gloss=.13,wide=.52,end=.1,fold=.1,cover=.5,soft=.9)
# end of the hands
