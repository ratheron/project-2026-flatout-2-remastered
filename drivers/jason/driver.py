"""Jason Walker: shaved head, the hair is only painted on."""
from auto import make
globals().update(make('jason',aspect=1.,ear=dict(top=(502,425),lobe=(554,653),out=327,mirror=1,sink=7.,shell=(405,617),front=(436,648),seam=1,root_hue=.8,top_round=24,behind_shade=.34,same=1,hole=1,lobe_on=1.),neck=dict(front=39.,back=-92.,side=67.,bottom=412.,mid=(66.5,-16.)),extra=dict(nape=(0,830,314)),
    shell=dict(centre=(520,560),paint=12,tips=1,narrow=3,beside=1.,grown=dict(rise=55.,relief=1.4,grain=4.,own=0.,crown_up=4.,temples=dict(crown=dict(),cheek=(.38,.54),cheek_far=(.55,.71),within=1,cheek_tone=.5,lift=.6,tone_far=.5,spots=[(819.5,696,13)],burn=(.45,.62),middle=1)))))
no_collar=dict(r=(48,55,62,64,63),h=(420,436,474,480,478))      # his neck is thicker than that of the others
dome=dict(centre=(520,560),crown=.92,fold=150,round=1.,behind=[(0,400),(300,320),(360,300),(400,287),(432,276),(457,269),(490,263),(518,258),(557,249),(600,242),(700,240),(1254,400)])
jaw_front=dict(rows=(930,1040),ring=1.,even=7,soft=9.)
nape=dict(line=[(600,220),(630,203),(660,193),(690,181),(720,175),(750,172),(780,172),(810,175),(840,181),(870,189),(900,199),(930,212),(955,226),(980,246)],hair=1,wide=(-30,-4),rim=(684,762),side=(604,662,4,22),front=dict(at=33,reach=[(700,300),(800,262),(860,246),(890,243),(1000,243),(1060,262),(1110,320),(1300,400)])); mouth_depth=dict(drop=4.); neck_full=.3; low_side=48; low_front=.97; lips_closed=1; neck_follow=0.; neck_fade=.12; yoke_rise=((0,40,65,90,115,140,180),(0,0,5,11,10,5,1)); yoke_dip=((0,20,40,60,75,90,180),(13,15,16,16,9,0,0)); chin_under=0; throat=6.; midline=1; profile_fit=True; face_up=.7; foot_fit=True; trousers=lambda c: c[...,2]-c[...,0]>14
neck_spots=dict(rear=[(771,856,16)],low=[(370,859,15)],front=[(407,856,15)]); neck_keep=dict(left=(545,880,13))
bare=dict(turn=(180,180),size=((0,90,135,180),(14,14,14,12),(6,9,7,2)))
# shirt and gold chain around the foot of the neck, measured in the portraits
necklace=dict(turn=(56,130),join=(1,),ring=((0,20,40,60,75,90,115,130,142,150,160,180),(59,61,67,75,81,85,84.5,84.5,86.2,85.2,81.5,76.5)),wide=((0,40,65,90,115,135,180),(1,1.15,1.5,1.6,1.45,1.1,1)),
 edge=dict(front=[(330,972),(335,1050),(340,1068),(360,1095),(380,1118),(400,1137),(420,1154),(440,1168),(460,1180),(480,1190),(500,1199),(520,1206),(540,1212),(560,1217),(580,1221),(600,1224),(620,1226),(640,1227),(660,1226),(680,1225),(700,1222),(720,1218),(740,1212),(760,1206),(780,1199),(800,1190),(820,1178),(840,1165),(860,1149),(880,1129),(900,1106),(920,1076),(935,1040),(944,975)],
  left=[(252,1020),(260,1021),(280,1024),(300,1027),(320,1032),(340,1038),(360,1044),(380,1052),(400,1062),(420,1072),(440,1085),(460,1097),(480,1111),(500,1124),(520,1137),(540,1149),(560,1160),(580,1171),(600,1181),(620,1189),(640,1198),(660,1204),(680,1210),(700,1214),(720,1216),(738,1212)],
  back=[(328,985),(360,987),(380,990),(400,994),(420,997),(440,1000),(460,1002),(480,1005),(500,1007),(520,1009),(540,1011),(560,1012),(580,1013),(600,1015),(640,1015),(660,1014),(680,1013),(700,1012),(720,1010),(740,1009),(760,1006),(780,1004),(800,1001),(820,998),(840,995),(860,992),(880,989),(922,986)]),
 chain=dict(front=[(334,978),(344,1016),(359,1050),(384,1088),(409,1116),(434,1141),(469,1166),(506,1188),(550,1204),(594,1214),(638,1219),(681,1216),(730,1203),(774,1186),(816,1158),(846,1137),(880,1105),(906,1066),(919,1025),(924,988)],
  left=[(261,1002),(300,1002),(331,1011),(362,1019),(394,1031),(425,1050),(456,1070),(488,1092),(519,1114),(550,1136),(588,1161),(625,1182),(662,1200),(700,1212),(725,1214),(732,1209)],
  back=[(331,981),(362,974),(406,978),(444,984),(481,989),(519,994),(562,998),(606,1000),(650,1001),(694,998),(738,994),(781,989),(825,981),(862,977),(900,975),(922,981)]))
# places that are the same in head_front, head_left and head_34 (px); the surface passes through mole and tip of the sideburn. They give the camera of head_34, which gives the depth of the cheeks (cheeks.py)
rounding=False
cheeks=dict(on=('mole','burn'),sure=dict(mole=((459,619),(832,616),(638,607)),neck=((407,856),(545,880),(450,857)),eartop=((326,439),(496,430),(345,431)),lobe=((376,646),(548,655),(413,644)),burn=((376,519),(633,528),(463.6,523)),notch=((375,585),(566,591),(425,584)),tragus=((369,551),(558.6,558.6),(411,544))))
# corners of the skull (skull.py), measured against head_34 and head_rear
skull=dict(front=((20,60,110,170,230,275,310),(-3,-4,-4.5,-4.5,-3.5,-1.5,0)),back=((20,60,110,170,230,290,350,380,410,450,490,530,590,650,700,740),(.5,.5,1,2,3.5,4.5,4.5,4.3,3.6,2.2,-.3,-2.5,-3.5,-3.5,-1.5,0)),fill=(260,420,.85))
# the ear as a body (tools/pinna.py). limb = crest of the front arm: (column, row in head_left, distance from the middle in head_front); camera of head_rear; rear = back of the ear there: (row, edge at the head, groove, edge at the face);
# edge = how far the head in front of the ears reaches in head_front: (row, right, left)
ear_['pinna']=dict(tuck=((455,560,7,15),),limb=((529,463,307),(533,473,297),(536,487,287),(537,503,277),(533,516,269)),arm_rows=(432,462),round=10.,root=((488,482,13,22),),lobe_roll=15.,around=76,lobe_run=30.,lobe_end=4.,calm=1.8,side=1.3,
 camera=dict(B=[[-3.335, -0.0, 2.23259], [0.0, -3.89702, 0.0]],o=[0.0, 738.294, -154.993],t=[279.16, -45.595]),
 rear=((411,839,845,865),(420,834,842,880),(430,827,836,870),(446,816,821,859),(472,803,821,853),(486,799,821,851),(512,793,821,850),(545,792,821,849),(578,795,821,848),(593,812,824,855),(607,824,828,862),(629,826,832,861),(640,832,838,846)),
 back=((409,935,936,937),(415,922,926,950),(425,908,919,955.5),(430,906,920,958),(440,903,922,960),(450,900,924,960.5),(460,895.5,924,961),(470,893,924,960),(480,891,923,959),(490,889,923,956),(500,887.5,924.5,952.5),(510,886.5,925.5,950),(520,885.5,924.5,947),(530,883.5,922.5,945),(540,881.5,919,943),(550,879.5,915,941),(560,876.5,909,937.5),(570,873.5,902,932.5),(578,873.5,893,928),(590,878,888,921),(600,880,888,917.5),(610,878,885,911),(618,876,881,900),(622,882,885,888)),
 edge=((470,268,259),(480,265.5,256.5),(500,264,256),(520,260.5,253.5),(540,258.5,251.5),(560,256.5,247.5),(580,253.5,243.5),(600,251.5,240.5),(620,249.5,238.5),(640,248.5,235.5),(660,246.5,233.5)))
# nose from the side (tools/nose.py, Sofia's version): points in head_left; back = mm from the tip to the back edge of the wing
nose_flank=dict(tip=(1041,600),wing=(921,605),base=(945,638),nostril=((961,626),(987,614),(1009,622)),back=31.5,high=.27,wide=16.8,shape=((-1,.7),(0,.76),(2,.85),(4,.94),(6,1.),(10,.99),(12,.98),(14,.89),(16,.82),(20,.745),(24,.655),(28,.61)),floor=0.,slant=(1.25,2.3),beside=(1.5,5.))
arm_skin=dict()      # tools/arms.py: arms and hands in the one tone of body_front
neck_even=dict(z=(465,580),rows=(655,775),light=.75)      # tools/nape.py: no pale stripe down from the ear lobe
# hands (tools/grip.py): ring finger and end of the thumb in body_front.png (r/s/nail.py); the nail of his left thumb is the clean one, both hands take it
fist={-1:dict(roll=((141.,326.2),(114.5,329.6),4.3),thumb=((1127.2,306.2),(1126.,300.9),3.05)),1:dict(roll=((1110.5,325.),(1137.,329.2),4.3),thumb=((1127.2,306.2),(1126.,300.9),3.05))}; palm_free=.42

# hands (HANDS.md, "Men"): nails drawn in the colour of the picture
nail_made=dict(rgb=(234,183,162),long=(12.5,9.),gloss=.13,wide=.52,end=.1,fold=.1,cover=.5,soft=.9)
# end of the hands
ink_hand={-1:(750.,765.)}      # the tips of the tattoo in his right palm are ink, no gaps (costume.py, read_)
# the front picture shows the irises cut off straight by the lower lid, with corners; tools/iris.py paints them round (iris and pupil: x, y, radius in pixels of head_front)
round_iris={-1:dict(iris=(523.85,462.2,21.3),pupil=(524.4,462.5,7.)),1:dict(iris=(755.75,463.6,20.9),pupil=(753.7,464.,6.9))}
