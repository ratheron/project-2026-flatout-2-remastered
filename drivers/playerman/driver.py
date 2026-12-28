"""The player (man)."""
from auto import make
globals().update(make('playerman',aspect=1.,face_up=((543,0),(590,3),(653,6),(751,9),(799,8),(867,6),(913,6),(980,7),(1054,9),(1150,0)),neck=dict(front=37.,back=-54.,side=62.,bottom=428.,mid=(53.,-9.)),ear=dict(wall_rear=[(552,852,860),(560,850,858),(569,849,856),(586,845,856),(608,842,858),(630,840,860),(652,840,861),(673,843,865),(691,850,867),(704,858,868),(712,858,868)],rear_rows=(511,748),wall_tone=(1.05,1.10,1.16),wall_ends=.8,bend=1.,bow=1.,thick=1.5,fill=(676,716,860,900),seam=1,shell=(514,744),front=(533,777),top=(497,534),lobe=(570,773),out=345,back=[(500,950),(560,926),(620,908),(690,897),(750,892)]),body=dict(move=dict(front=dict(ankle=-10),left=dict(chin=10,shoulder=16,bottom=16,belt=16,hem=15,ankle=12))),
    shell=dict(centre=(520,560),reach=13,paint=12,grown=dict(rise=55.,ear=.08,ear_rise=16.,ear_wide=1.,ear_fold=1,ear_root=((560,285),(640,277),(710,270),(760,252),(810,225)),mirror=1,behind=1,whorl=(230,330,760,860),temples=dict(seam=(.46,.60),late=(.56,.72,415,530),wisps=(425,450),calm=1.,middle=1),crown_arc=(-45.,16.,45.,62.),unwaved=1,area=1,back_arc=(430,24),front_arc=(720,22),rear_top=(.42,100,170,.9,.98,.62,.78,400,330,540),crown_long=(560,.66,.3),ear_shade=(1.36,1.55,640),crown_from=40,crown=(330,430,740,850),round=1,corners=4.,waves=1.,quiff=(120,372,190),keep=6,triangles=19000),nape=770,tips=1,narrow=3,strict_nape=1,beside=1.,free_to=420,nape_skin=1)))
neck_bins,neck_full,neck_waist,neck_rim,throat=180,.35,-.02,(205,235),38.
depth34=1
jaw_front=1
midline=dict(size=1.025)
neck_match,neck_shadow,neck_front,neck_side,neck_soft,neck_dips=0.,.1,6.,(.5,.8),14.,14.
mouth_depth=dict(points=[(104,868,935),(142,857,918),(121,924,919),(137,764,916)],still=[(62,765),(75,700),(140,700),(248,711),(205,955),(110,1005),(235,900),(215,790)])
nose_side=(.8,1.3)
nose_flank=dict(at=((1808,3028),(640,3732)),size=(328,362),front=(1992,1456,440,146),wide=16.7,back=30.,mid=-.7,under=558.4,lower=1.,outer=2.4,pins_mm=1,pins=[((112.6,563.),(1027,739.5)),((118.6,559.6),(1045,749)),((102.3,559.),(979,759))],foot=(-6.,3.5),edge=(-.6,2.4),light=.3,deep=0.,flank=0.,roof=0.,top=(4.9,6.),shape=((-1,.5),(.4,.63),(1.6,.76),(2.8,.87),(4.5,.945),(6.4,.985),(8.3,1.),(10.2,.993),(12.4,.966),(14.8,.91),(17.2,.84),(19.6,.76),(22,.65)))
nape_line=dict(rows=(558,512))
twin=dict(side=1,y=(572,584,637,650),z=(20,29,60.5,67))
# hands (tools/grip.py): ring finger and end of the thumb in body_front.png (the thumb nail of his left hand for both: that of the right has a bright edge); column from which on the pictures show bare skin only
fist={-1:dict(roll=((185.,418.1),(164.,421.),4.8),thumb=((1363.4,409.6),(1362.7,400.6),4.4)),1:dict(roll=((1349.,418.5),(1371.5,421.6),4.8),thumb=((1363.4,409.6),(1362.7,400.6),4.4))}; palm_from,palm_free=.125,.307
sleeve_open={(-1,'front'):214.5,(1,'front'):1319.5,(1,'back'):215.,(-1,'back'):1318.}; hand_holes=.7
hair_even=(14,1.35,1.3,1.065)
no_collar,chest_join,neck_clear=True,True,4.
yoke_rise=((0,30,45,60,90,135,180),(13,9,4,3,4,5,1),(58,105))
slope=((60,6),(110,2),(135,-4),(155,-11),(290,-11),(345,-2),(400,0))
# collar: head = the same points in the portraits (half width and row in front, column and row beside, half width and row behind); open = lower edge of what lies inside of it in body_front
collar3d=dict(fold=False,bulge=0.,top=[(78,256,664,273),(66,238,640,257),(54,221,612,235),(42,209,585,222),(0,208,561,220)],low=[(40,264,655,280),(56,260,628,270),(62,254,600,259),(54,243,578,252),(0,240,558,250)],
    head=dict(top=[(467,1236,684,1220,470,1190),(392,1107,646,1176,405,1130),(337,1006,559,1058,333,1032),(248,936,414,965,256,951),(0,900,287,939,0,931)],
              low=[(242,1251,668,1286,470,1200),(340,1243,600,1284,430,1190),(374,1222,495,1245,385,1172),(332,1150,380,1190,333,1158),(0,1120,270,1172,0,1160)]),
    mm=dict(top=[(115,450,66),(111,458,35),(103,473,17),(97,485,5),(90,497,-11),(82,509,-31),(73,516,-51),(56,520,-64),(0,521,-68)],
            low=[(59,444,58),(78,446,38),(90,450,12),(94,456,-14),(90,462,-42),(60,466,-66),(0,467,-76)]),
    edge=[(467,1238),(242,1253)],zip=[(300,1250),(400,1250),(449,1249),(466,1247)],lip=3.6,turn=(62,84),inside=(1.17,.1),hem=5,tone=dict(front=1.08,left=.95,back=.98),open=[(24.5,259.6),(31,261),(36.7,258),(42.5,257),(65,256),(79,254),(85,245)],open_back=[(0,241.5),(45,242),(55,243.5),(62,246),(70,249)])
cloth=dict(even=.9,leather=.45,weave=.8,shoulder=1.18)
grey_bands=dict(front=[(477,556,325,465),(977,1057,325,465)],back=[(480,558,325,470),(978,1056,325,470)])
side_free,side_margin,lay=900,34,(8,50)
hem_down=(6,10,14,29,44)
stripes=dict(row=400,rows=(340,456),inside=3.5,lines={(-1,'front'):(490,512,521,543),(-1,'back'):(989,1011,1020,1043),(1,'front'):(989,1011,1020,1042),(1,'back'):(492,515,524,547)})      # the red lines around the sleeves
arm_fit,crotch_fade,shoes=(3.,5.),45.,(45.,25.)
instep=dict(z=(20,37,108,130,172),row=(1374,1383,1420,1428,1445),toe=-1058.,x=(102.,89.,1.12),sole=11)
cuffs=dict(cloth={(-1,'front'):227.,(1,'front'):1307.,(1,'back'):224.,(-1,'back'):1311.},box=[(1344,1572,1784,1650),(1344,1662,1784,1740)])

# hands (HANDS.md, "Men"): nails drawn in the colour of the picture
nail_made=dict(rgb=(222,169,153),long=(12.5,9.),gloss=.13,wide=.52,end=.1,fold=.1,cover=.5,soft=.9)
# end of the hands
