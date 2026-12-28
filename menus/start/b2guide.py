"""B2, template: the 2006 picture at 5120x2160 with the building redrawn on its own lines (vanishing point measured), the sides continued, cabin empty, streak blots on the ramming car filled.
usage: b2guide.py <O2x.png> <out>"""
import sys, numpy as np; from pathlib import Path; from PIL import Image, ImageDraw; from scipy.ndimage import gaussian_filter as gf, zoom
Image.MAX_IMAGE_PIXELS=None; L=np.array([.299,.587,.114],np.float32); o=np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(np.float32)/255; H,Wd=o.shape[:2]; n=np.random.default_rng(26)
def noise(h,w,*sc):
    a=np.zeros((h,w),np.float32)
    for s,k in sc: q=max(1,int(s/3)); z=gf(n.normal(0,1,(h//q+3,w//q+3)).astype(np.float32),s/q); z/=z.std(); a+=k*zoom(z,q,order=1)[:h,:w]
    return a
def pmask(P,b,s): m=Image.new("L",(b[2]-b[0],b[3]-b[1])); ImageDraw.Draw(m).polygon([(x-b[0],y-b[1]) for x,y in P],fill=255); m=np.asarray(m).astype(np.float32)/255; return gf(m,s) if s else m
def fill(P,okf,S=(10,24,60),soft=3.,tex=.03,pad=90):
    b=(max(min(p[0] for p in P)-pad,0),max(min(p[1] for p in P)-pad,0),min(max(p[0] for p in P)+pad,Wd),min(max(p[1] for p in P)+pad,H)); c=o[b[1]:b[3],b[0]:b[2]]; m=pmask(P,b,0); ok=((m<.5)&okf(c@L,c)).astype(np.float32); f=np.zeros_like(c); got=np.zeros(ok.shape,np.float32)
    for s in S: g=gf(ok,s); t=np.dstack([gf(c[...,i]*ok,s) for i in range(3)])/np.maximum(g,1e-6)[...,None]; k=np.clip(g/.12,0,1)*(1-got); f+=t*k[...,None]; got+=k
    f=(f+t*(1-got)[...,None])*(1+noise(*m.shape,(2,tex),(9,tex)))[...,None]; e=np.clip(gf(m,soft)*1.4,0,1)[...,None]; o[b[1]:b[3],b[0]:b[2]]=c*(1-e)+f*e
# ---------------- building
FH=700; K=2; im=Image.new("RGB",(Wd*K,FH*K),(120,95,70)); D=ImageDraw.Draw(im)
def P(X,Y,bay=False):
    if bay: Y=540+1.06*(Y-588)
    return ((X+8.7e-5*(X-2540)*(Y-588))*K,(Y+.0105*(X-2540))*K)
def Q(x0,y0,x1,y1,c,bay=False): D.polygon([P(x0,y0,bay),P(x1,y0,bay),P(x1,y1,bay),P(x0,y1,bay)],fill=tuple(int(v) for v in c))
def poly(pts,c): D.polygon([P(*p) for p in pts],fill=tuple(int(v) for v in c))
WALL,DARK,SIDE,JAMB=(142,114,86),(76,52,34),(128,105,70),(106,80,57)
def pillar(x0,x1,c=WALL,joint=275): Q(x0,-90,x1,592,c); Q(x0,joint,x1,joint+4,[v*.72 for v in c]); Q(x0,joint+4,x1,joint+7,[min(255,v*1.1) for v in c]); Q(x0,-90,x0+5,592,[v*.8 for v in c]); Q(x1-5,-90,x1,592,[v*1.08 for v in c])
def pipes(x0,x1,seed=0):
    w=x1-x0; Q(x0,-90,x1,592,(66,44,28)); r=np.random.default_rng(seed)
    for a,b_,c in ((0,.10,(112,84,48)),(.10,.13,(38,24,15)),(.40,.44,(34,22,14)),(.45,.54,(108,80,44)),(.54,.57,(34,22,14)),(.58,.66,(100,73,40)),(.66,.70,(36,23,15)),(.93,1.,(44,29,19))): Q(x0+a*w+r.uniform(-2,2),-90,x0+b_*w,592,c)
WIN=[]
def bayface(x0,x1,wins,rows=((-120,-40),(35,200),(333,505)),bay=False,seed=0,tint=(236,250,240)):
    """recess x0..x1 with one window group wins=(left, mullions..., right)"""
    Q(x0,-150,x1,592,DARK,bay); a,b_=wins[0],wins[-1]; r=np.random.default_rng(seed)
    for y0,y1 in rows:
        Q(x0,y0-20,x1,y1+16,SIDE,bay); Q(x0,y0-24,x1,y0-15,(58,39,25),bay); Q(x0,y0-15,x1,y0-9,(150,124,84),bay)                       # lintel
        Q(x0,y0-9,x0+16,y1+8,[v*.75 for v in SIDE],bay); Q(x1-13,y0-9,x1,y1+8,[v*1.15 for v in SIDE],bay)
        Q(a-13,y0-10,b_+13,y1+10,(70,52,30),bay); Q(a-8,y0-6,b_+8,y1+7,(96,76,42),bay)                                                      # frame, two steps deep
        for i in range(len(wins)-1):
            l,rr=wins[i]+(0 if i==0 else 5),wins[i+1]-(0 if i==len(wins)-2 else 5); t=1-.05*r.random(); Q(l,y0,rr,y1,[v*t for v in tint],bay); Q(l,y0,rr,y0+7,(150,152,132),bay); Q(l,y0,l+4,y1,(172,172,148),bay); WIN.append((l,y0,rr,y1,bay,int(r.integers(1e6))))
        Q(a-20,y1+8,b_+20,y1+17,(158,132,92),bay); Q(x0,y1+17,x1,y1+22,(124,100,66),bay); Q(x0-4,y1+22,x1+4,y1+31,(46,31,20),bay)       # sill and its shadow
        Q(x0,y1+31,x1,y1+40,(62,42,28),bay)
def jamb(x0,x1): Q(x0,-90,x1,592,JAMB); Q(x0,-90,x0+4,592,[v*.7 for v in JAMB])
def front(x0,x1,wins,s0,s1,seed=0,tint=(238,251,242)):      # bay that stands out: slanted sides s0..x0 and x1..s1
    poly([(s0,-90),(x0,-140),(x0,543),(s0,588)],(150,121,93)); poly([(s0,276),(x0,212),(x0,216),(s0,281)],(100,78,58)); poly([(x1,-140),(s1,-90),(s1,592),(x1,543)],(118,90,64)); poly([(x1,212),(s1,276),(s1,281),(x1,217)],(84,62,43))
    bayface(x0,x1,wins,((-60,-10),(35,200),(333,505)),True,seed,tint); Q(x0,-150,x0+9,588,(134,106,78),True); Q(x1-9,-150,x1,588,(120,93,66),True); poly([(x0,540),(x1,540),(s1,592),(s0,592)],(48,33,22)); poly([(x0,540),(x1,540),(x1+6,549),(x0-6,549)],(98,74,50))
# 2006 part
pillar(1175,1333); pipes(1333,1488,1); pillar(1488,1585); jamb(1585,1606); bayface(1606,1845,(1651,1722,1793),seed=1); jamb(1845,1858); pillar(1858,1965); pipes(1965,2113,2)
pillar(2700,2795); jamb(2795,2812); bayface(2812,3160,(2857,2927,3037,3112),seed=3); jamb(3160,3179); pillar(3179,3374); jamb(3374,3390); bayface(3390,3735,(3436,3508,3614,3682),seed=4,tint=(226,240,222)); jamb(3735,3746); pillar(3746,3850)
front(2204,2592,(2257,2342,2457,2535),2114,2700,2)
# continued, no copies
pipes(3850,3998,5); front(4086,4372,(4148,4229,4310),3998,4462,6,(224,238,220)); pillar(4462,4560,joint=290); jamb(4560,4577); bayface(4577,5010,(4632,4716,4800,4884,4958),seed=7,tint=(222,236,216)); jamb(5010,5026); pillar(5026,5250)
jamb(1158,1175); bayface(850,1158,(902,972,1096),seed=8,tint=(230,240,226)); jamb(836,850); pillar(712,836,joint=262); pipes(566,712,9); front(196,476,(246,336,426),110,566,10,(228,240,226)); pillar(-10,110); 
# ledge
for y0,y1,c in ((588,601,(118,90,56)),(601,607,(40,27,18)),(607,621,(110,83,50)),(621,628,(58,40,26)),(628,664,(76,54,36)),(664,700,(40,28,20))): Q(-200,y0,5400,y1,c)
F=np.asarray(im.resize((Wd,FH),Image.LANCZOS)).astype(np.float32)/255
# panes: dirt, slanted shadows, blinds
yy,xx=np.mgrid[0:FH,0:Wd].astype(np.float32); pm=lambda pts: (lambda m: gf(np.asarray(m.resize((Wd,FH),Image.LANCZOS)).astype(np.float32)/255,.7))((lambda im2: (ImageDraw.Draw(im2).polygon(pts,fill=255),im2)[1])(Image.new("L",(Wd*K,FH*K))))
dirt=noise(FH,Wd,(5,.35),(24,.6),(70,.5))
for i,(x0,y0,x1,y1,bay,sd) in enumerate(WIN):
    if y1<0: continue
    r=np.random.default_rng(sd); m=pm([P(x0,y0,bay),P(x1,y0,bay),P(x1,y1,bay),P(x0,y1,bay)]); g=(yy-P(x0,y0,bay)[1]/K)/max(8,(y1-y0)); a=1.0-.08*np.clip(g,0,1)*r.random()-.035*np.clip(dirt,0,2.5)
    if r.random()<.3: a*=1-.10*(np.sin(yy*.9+r.random()*6)>.2)*np.clip((r.uniform(.3,.7)-g)/.03,0,1)      # blinds
    F=F*(1-m[...,None])+F*np.clip(a,0,1)[...,None]*m[...,None]
def shade(x0,y0,x1,y1,pts,k=.52,bay=False):      # slanted shadow inside a window group
    m=pm([P(*p,bay) for p in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))])*gf(pm([P(*p,bay) for p in pts]),2.5); F[:]=F*(1-m[...,None]*(1-np.array([k,k*1.02,k*.92],np.float32)))
shade(2257,333,2535,505,((2412,505),(2535,425),(2540,510)),bay=True); shade(2857,333,2925,505,((2850,470),(2925,438),(2930,510),(2850,510)),.72); shade(3436,35,3682,200,((3590,200),(3690,120),(3690,205)),.78); shade(1651,35,1793,200,((1640,150),(1722,60),(1640,60)),.86); shade(4632,333,4958,505,((4750,505),(4960,400),(4960,510)),.66); shade(902,333,1096,505,((980,505),(1100,430),(1100,510)),.6); shade(246,35,426,200,((240,205),(350,205),(240,120)),.62,True)
win=np.clip((F@L-.66)/.12,0,1); st=noise(FH,Wd,(1.6,.025),(8,.035),(55,.05)); run=zoom(gf(n.normal(0,1,(12,Wd//4)).astype(np.float32),(1.5,1.7)),(FH/12,4),order=1)[:FH,:Wd]; run/=run.std(); F=F*(1+(st+.05*run)*(1-win))[...,None]
lt=.80+.34*np.exp(-((xx-3500)/1500)**2)-.10*np.exp(-((xx-2050)/500)**2)+.10*(yy/FH); F=F*(lt*(1-win)+win)[...,None]
hz=.60*np.exp(-((xx-4060)/640)**2-((yy-760)/520)**2)+.10*np.exp(-((xx-3300)/700)**2-((yy-640)/300)**2)+.13*np.exp(-((xx-900)/420)**2-((yy-560)/300)**2); hz=np.clip(hz*(1+.22*noise(FH,Wd,(120,1.),(45,.4))),0,.7)[...,None]; F=F*(1-hz)+np.array([.77,.64,.43],np.float32)*hz
e=np.clip((672-yy-.0105*(xx-2540))/12,0,1); car=pmask([(1770,700),(1800,660),(2110,650),(2150,700),(2150,760),(1770,760)],(0,0,Wd,FH),2); e=e*(1-car); O0=o[:FH].copy(); o[:FH]=O0*(1-e[...,None])+np.clip(F,0,1)*e[...,None]
# ---------------- left side below the ledge: wall, window and kerb instead of the old dust
yy,xx=np.mgrid[0:H,0:1160].astype(np.float32); w=np.zeros((H,1160,3),np.float32)+np.array([.165,.115,.075],np.float32); w*=(1+noise(H,1160,(2,.05),(12,.07),(60,.09)))[...,None]
kk=8.7e-5*(yy-588); XX=(xx+2540*kk)/(1+kk); Yl=yy-.0105*(xx-1120)      # straight lines of the wall, seen as in the original
def lay(m,c): m=np.clip(m,0,1)[...,None]; w[:]=w*(1-m)+np.array(c,np.float32)*m
box1=lambda a,b_,c,d,e=1.: np.clip((XX-a)/e+.5,0,1)*np.clip((b_-XX)/e+.5,0,1)*np.clip((Yl-c)/e+.5,0,1)*np.clip((d-Yl)/e+.5,0,1)
lay(box1(-900,2000,660,832),(.150,.098,.062)); 
for y_ in (712,770): lay(.5*box1(-900,2000,y_,y_+3),(.07,.045,.03))
for x_,a_ in ((60,712),(330,712),(560,712),(860,712),(1050,712),(200,770),(470,770),(720,770),(980,770)): lay(.45*box1(x_,x_+3,a_,a_+58),(.07,.045,.03))
w*=(1+noise(H,1160,(3,.10),(14,.08))*(yy<832))[...,None]
lay(box1(-900,2000,832,846),(.25,.165,.095)); lay(box1(-900,2000,846,858),(.47,.30,.115)); lay(box1(-900,2000,858,868),(.09,.055,.035))
for y_ in (1010,1160): lay(.55*box1(-900,2000,y_,y_+3),(.07,.05,.035))
for x_ in (170,470,770): lay(.55*box1(x_,x_+3,868,1310),(.07,.05,.035))
pane=box1(1004,1200,920,1250); cur=.5+.5*np.sin((XX-1000)*.16+1.2*np.sin((XX-1000)*.05)); g_=np.clip((Yl-930)/300,0,1)[...,None]
w=w*(1-pane[...,None])+pane[...,None]*((np.array([.17,.16,.075],np.float32)*(1-g_)+np.array([.075,.06,.035],np.float32)*g_)*(.65+.7*cur[...,None]*(1-.6*g_)))
lay(box1(996,1005,912,1256),(.62,.53,.42)); lay(box1(996,1200,912,921),(.70,.60,.48)); lay(box1(996,1130,1247,1256),(.60,.50,.39)); lay(box1(1005,1011,921,1247),(.05,.04,.025))
g0=np.dstack([gf(o[1310:,:,i],(8,40)) for i in range(3)]); gr=np.zeros((H,1160,3),np.float32); gr[1310:]=g0[:,1180:1181]*np.ones((1,1160,1),np.float32); far=np.clip((1090-xx)/620,0,1); far=far*far*(3-2*far); s_=(np.clip((yy-1640)/240,0,1)*far)[...,None]; gr[1310:]=gr[1310:]*(1-s_[1310:])+np.dstack([gf(o[1310:,:1160,i],6) for i in range(3)])*s_[1310:]      # the shadow of the car runs out to the left
an=zoom(noise(H,1160//5+2,(1.5,.05),(4,.05),(12,.03)),(1,5),order=1)[:H,:1160]; gr*=(1+an+noise(H,1160,(1.4,.05)))[...,None]; q=np.clip((yy-1300)/10,0,1)[...,None]; w=w*(1-q)+gr*q; k_=np.clip(1-np.abs(yy-1326)/20,0,1)[...,None]*.55; w=w*(1-k_)+np.array([.60,.50,.38],np.float32)*k_
x=np.arange(1160,dtype=np.float32); kx=1140+(1168-1140)*np.clip((1160-yy)/240,0,1)-np.clip((yy-1160)/90,0,1)*36; inw=(yy>922)&(yy<1246); bl=np.where(inw,np.clip((kx-xx)/3,0,1),np.clip((1122-x)/16,0,1)[None])[...,None]; yb=np.clip((np.arange(H)-660)/14,0,1)[:,None,None]; bl=bl*yb; rs=np.clip((1150-x)/150,0,1)[None,:,None]; q_=np.clip((np.arange(H)-1420)/60,0,1)[:,None,None]; bl=bl*(1-q_)+rs*q_; o[:,:1160]=o[:,:1160]*(1-bl)+np.clip(w,0,1)*bl
# ---------------- ramming car: light blots on the door and the grey veil on the rear, empty cabin
def dark(P,th,okf,S=(10,24,60),grow=5.,tex=.05,ps=1.):      # takes the bright pixels inside P out and fills them from the surroundings
    b=(max(min(p[0] for p in P)-80,0),min(p[1] for p in P)-80,min(max(p[0] for p in P)+80,Wd),max(p[1] for p in P)+80); c=o[b[1]:b[3],b[0]:b[2]].copy(); P_=pmask(P,b,ps); m=np.clip(gf(((c@L>th)&(P_>.5)).astype(np.float32),grow)*5,0,1)*P_; ok=((m<.02)&okf(c@L,c)).astype(np.float32); f=np.zeros_like(c); got=np.zeros(ok.shape,np.float32)
    for q_ in S: g=gf(ok,q_); t=np.dstack([gf(c[...,k]*ok,q_) for k in range(3)])/np.maximum(g,1e-6)[...,None]; k=np.clip(g/.1,0,1)*(1-got); f+=t*k[...,None]; got+=k
    f=(f+t*(1-got)[...,None])*(1+noise(*m.shape,(2,tex),(8,tex)))[...,None]; o[b[1]:b[3],b[0]:b[2]]=c*(1-m[...,None])+f*m[...,None]
def flat(P,c,s=2.,tex=.05): b=(min(p[0] for p in P)-40,min(p[1] for p in P)-40,max(p[0] for p in P)+40,max(p[1] for p in P)+40); m=pmask(P,b,s)[...,None]; o[b[1]:b[3],b[0]:b[2]]=o[b[1]:b[3],b[0]:b[2]]*(1-m)+np.array(c,np.float32)*(1+noise(b[3]-b[1],b[2]-b[0],(3,tex),(18,tex)))[...,None]*m
gnd=lambda y,c:(y>.12)&(y<.45)
dark([(3190,1516),(3270,1516),(3290,1700),(3215,1690)],.42,lambda y,c:y<.3,grow=6)
dark([(3300,1545),(3720,1545),(3720,1612),(3440,1628),(3300,1640)],.34,lambda y,c:(y<.28),grow=6)
flat([(3690,1425),(3965,1392),(3990,1400),(3968,1440),(3962,1500),(3690,1516)],(.42,.345,.265),5.,.025); flat([(3560,1522),(3690,1512),(3962,1496),(3955,1560),(3962,1588),(3700,1604),(3560,1612)],(.25,.185,.125),5.,.025)
flat([(3400,1536),(3690,1514),(3966,1494),(3960,1586),(3700,1610),(3400,1634)],(.29,.235,.175),4.,.03); flat([(3400,1532),(3690,1510),(3966,1490),(3966,1497),(3690,1518),(3400,1540)],(.14,.10,.07),1.5,.02); flat([(3400,1624),(3700,1600),(3962,1576),(3962,1588),(3700,1614),(3400,1638)],(.13,.095,.065),2.,.02); flat([(3400,1612),(3700,1588),(3962,1564),(3962,1568),(3700,1592),(3400,1617)],(.46,.36,.24),1.2,.02)      # sill
fill([(3104,1116),(3152,1112),(3166,1204),(3106,1208)],lambda y,c:(y>.12)&(y<.40),(12,30,70),2.,.03); fill([(2752,718),(2822,718),(2826,812),(2752,812)],lambda y,c:y<.25,(12,30,70),3.,.04); fill([(2846,1000),(2900,1000),(2900,1060),(2846,1060)],lambda y,c:y<.45,(12,30,70),2.,.03); fill([(1574,748),(1598,748),(1598,772),(1574,772)],lambda y,c:y<.25,(8,20,50),2.,.04); fill([(2630,740),(2712,740),(2712,784),(2630,784)],lambda y,c:y<.18,(12,30,70),2.,.04)      # blots nobody can read
dark([(3540,1168),(3700,1164),(3790,1169),(3900,1200),(4010,1252),(3900,1252),(3700,1192),(3540,1192)],.58,lambda y,c:(y>.28)&(y<.56),(8,20,50),4,.03)       # light blot on the end of the roof
dark([(3215,1604),(3700,1590),(3950,1578),(3975,1640),(4010,1726),(3215,1720)],.50,gnd,(20,50,110),6,.03)
dark([(2505,1535),(2620,1535),(2700,1600),(2745,1612),(2830,1650),(2900,1672),(2990,1672),(2990,1715),(2505,1715)],.60,gnd,(20,50,110),6,.03)
flat([(3398,1434),(3606,1428),(3612,1496),(3398,1510)],(.42,.345,.265),6.,.02)                                   # lettering on the door
flat([(1926,1000),(1990,1004),(2052,1012),(2046,1034),(2000,1052),(1926,1036)],(.60,.52,.41),5.,.02); flat([(1728,1306),(1850,1332),(1962,1354),(1956,1408),(1900,1402),(1722,1372)],(.50,.41,.30),6.,.02)   # small lettering on the roof
def road(P,c,s): b=(max(min(p[0] for p in P)-60,0),min(p[1] for p in P)-60,max(p[0] for p in P)+60,max(p[1] for p in P)+60); h,w=b[3]-b[1],b[2]-b[0]; m=pmask(P,b,s)[...,None]; t=1+zoom(noise(h,w//4+2,(1.4,.08),(4,.07)),(1,4),order=1)[:h,:w]+noise(h,w,(1.3,.07)); o[b[1]:b[3],b[0]:b[2]]=o[b[1]:b[3],b[0]:b[2]]*(1-m)+np.array(c,np.float32)*t[...,None]*m
road([(2500,1618),(2660,1622),(2760,1640),(2900,1690),(2990,1696),(2980,1716),(2500,1712)],(.34,.255,.155),7.); road([(3235,1672),(3700,1640),(3950,1612),(3985,1650),(4010,1700),(3600,1712),(3235,1704)],(.25,.185,.115),7.)
xx,yy=np.arange(Wd,dtype=np.float32)[None],np.arange(1500,1800,dtype=np.float32)[:,None]      # light lying on the ground, soft
pool=(.20*np.exp(-((xx-2660)/170)**2-((yy-1672)/26)**2)+.13*np.exp(-((xx-3640)/360)**2-((yy-1676)/24)**2))*np.clip((yy-1600-(np.clip(3100-xx,0,300)*0))/50,0,1); car=pmask([(2700,1500),(2740,1625),(2800,1645),(2870,1675),(2990,1682),(3000,1760),(3200,1780),(3250,1660),(3700,1605),(3990,1580),(3990,1400),(2700,1400)],(0,1500,Wd,1800),2.); pool*=1-car
o[1500:1800]=1-(1-np.clip(o[1500:1800],0,1))*(1-pool[...,None]*np.array([1.,.80,.50],np.float32))
lo=lambda y,c:(y>.12)&(y<.42)
fill([(3380,1354),(3440,1352),(3436,1392),(3388,1392)],lambda y,c:(y>.22)&(y<.5),(10,24,60),2.,.03)                     # the old driver's arm on the door
fill([(3455,1216),(3480,1211),(3536,1213),(3548,1250),(3566,1278),(3604,1322),(3600,1334),(3470,1347),(3392,1348),(3402,1312),(3412,1284),(3444,1262)],lambda y,c:(y>.16)&(y<.36),(12,30,70),2.,.05)      # the old driver
def draw(P,c,s=1.):
    b=(0,1100,3900,1400); m=pmask(P,b,s)[...,None]; o[b[1]:b[3],b[0]:b[2]]=o[b[1]:b[3],b[0]:b[2]]*(1-m)+np.array(c,np.float32)*m
draw([(3556,1236),(3622,1234),(3640,1262),(3654,1282),(3690,1300),(3694,1330),(3500,1346),(3530,1318),(3552,1290)],(.075,.055,.04))     # seat, whole
draw([(3568,1242),(3614,1240),(3630,1266),(3560,1300)],(.12,.09,.065),4.)
draw([(3476,1292),(3483,1291),(3452,1349),(3444,1349)],(.10,.075,.055)); draw([(3440,1322),(3470,1318),(3470,1324),(3440,1328)],(.16,.12,.09))      # steering wheel from the side
fill([(3308,1240),(3392,1246),(3392,1264),(3308,1256)],lo,(8,20,50),2.,.03); fill([(3215,1262),(3312,1278),(3312,1296),(3215,1280)],lo,(8,20,50),2.,.03)
# ---------------- light trails run on over the old seam (x 3850-4000)
def trail(P,w0,w1,a0,a1,col=(1.,.86,.58)):
    K_=2; b=(int(min(p[0] for p in P))-60,int(min(p[1] for p in P))-60,min(int(max(p[0] for p in P))+60,Wd),int(max(p[1] for p in P))+60); t=np.array(P,float); d=np.r_[0,np.cumsum(np.hypot(*np.diff(t,axis=0).T))]; u=np.linspace(0,d[-1],int(d[-1]/2)); X=np.interp(u,d,t[:,0]); Yy=gf(np.interp(u,d,t[:,1]),12,mode="nearest"); m=np.zeros(((b[3]-b[1])*K_,(b[2]-b[0])*K_),np.float32); im=Image.fromarray(m); dr=ImageDraw.Draw(im)
    for i in range(0,len(u)-1): f=i/len(u); w=(w0+(w1-w0)*f)*K_; a=a0+(a1-a0)*f; dr.line([((X[i]-b[0])*K_,(Yy[i]-b[1])*K_),((X[i+1]-b[0])*K_+1,(Yy[i+1]-b[1])*K_)],fill=float(a),width=max(1,round(w)))
    m=np.asarray(im.resize((b[2]-b[0],b[3]-b[1]),Image.BOX)); m=np.dstack([gf(m,.8)+.10*gf(m,5)*c for c in (1,.72,.4)]); c=o[b[1]:b[3],b[0]:b[2]]; o[b[1]:b[3],b[0]:b[2]]=1-(1-np.clip(c,0,1))*(1-np.clip(m*np.array(col,np.float32),0,1))
dark([(3430,1096),(3880,1096),(3920,1130),(3930,1214),(3880,1196),(3770,1163),(3430,1146)],.60,lambda y,c:(y>.25)&(y<.62),(8,20,50),5,.03,22.)
for a in ([(3450,1113),(3600,1131),(3750,1142),(3850,1152)],3,5,.9,.9),([(3395,1134),(3560,1141),(3720,1146),(3850,1160)],3,4,.85,.9),([(3400,1088),(3600,1100),(3750,1110),(3850,1118)],3,5,.8,.9),([(3490,1102),(3700,1108),(3840,1136)],3,5,.8,.9),([(3860,815),(4000,803),(4200,792),(4460,786)],9,2,.9,.0),([(3850,1093),(4000,1104),(4200,1110),(4500,1112)],8,2,.95,.15),([(3850,1118),(4000,1124),(4200,1126),(4420,1122)],7,2,.9,.1),([(3840,1138),(4000,1142),(4200,1152),(4500,1158)],8,8,.9,.8),([(3850,1152),(3960,1176),(4100,1205),(4260,1217),(4600,1230)],5,2,.9,.05),([(3850,1160),(3950,1188),(4060,1212),(4200,1232)],4,2,.8,0),([(3740,1022),(3900,1010),(4100,992),(4300,980)],6,2,.7,.0),([(3580,1051),(3800,1046),(4050,1036)],4,2,.7,0): trail(*a)
Image.fromarray((np.clip(o,0,1)*255+.5).astype(np.uint8)).save(sys.argv[2],compress_level=1)
