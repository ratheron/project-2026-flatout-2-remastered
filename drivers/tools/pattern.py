"""Jack Benton. Plate measurements are native pixels. Model dimensions in mm."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
name,gender,skin='jack','male','male_2'
origin=np.array([0.,748.,-129.])
scale=np.array([.253,-.249,.253])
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
shell=dict(centre=(520,560),paint=12,tips=1,narrow=3,beside=1.,grown=dict(rise=55.,relief=8.))
neck_rows=dict(front=(1046,95),side=(825,70),back=(872,16))   # plain skin of the neck in the portraits: middle row and range
no_collar=True
collar3d=dict(fold=False,bulge=0.,top=[(71,238,657,244),(62,217,636,233),(52,204,606,217),(40,192,583,210),(0,202,569,207)],low=[(34,256,652,269),(55,250,628,260),(62,244,602,248),(56,237,576,241),(0,237,560,239)])
