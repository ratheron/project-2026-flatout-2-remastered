"""The driver in the ramming car. jcab.py prep <P4 5120> <driver.png|-> <wheel.png> <out 1920x1080>   = cabin at 4x: interior, seat, driver, behind pillar and door
jcab.py paint <in> <out prefix> <seeds> [st hold]     = cabin and driver painted together, gently        jcab.py back <P4> <cabin> <out 5120>"""
import sys, numpy as np; from PIL import Image, ImageDraw; from scipy.ndimage import gaussian_filter as gf, zoom
B=(3250,1132,3730,1402); Q=4; w,h=(B[2]-B[0])*Q,(B[3]-B[1])*Q; rd=lambda f,m="RGB": np.asarray(Image.open(f).convert(m)).astype(np.float32)/255; sv=lambda a,f: Image.fromarray((a*255+.5).clip(0,255).astype(np.uint8)).save(f)
def pm(P,s): m=Image.new("L",(w,h)); ImageDraw.Draw(m).polygon([((x-B[0])*Q,(y-B[1])*Q) for x,y in P],fill=255); return gf(np.asarray(m).astype(np.float32)/255,s)
OPEN=[(3458,1207),(3560,1203),(3642,1204),(3700,1262),(3696,1326),(3640,1335),(3560,1341),(3470,1347),(3386,1350),(3390,1338),(3424,1284)]      # side window of the car
def lay(o,P,c,s,k=1.): m=pm(P,s)[...,None]*k; return o*(1-m)+np.array(c,np.float32)*m
if sys.argv[1]=="prep":
    full=Image.open(sys.argv[2]).convert("RGB"); o=np.asarray(full.crop(B).resize((w,h),Image.LANCZOS)).astype(np.float32)/255; n=np.random.default_rng(4); f=lambda s: (lambda z: z/z.std())(gf(n.normal(0,1,(h,w)),s)); i=o.copy(); yy,xx=np.mgrid[0:h,0:w]; X,Y=xx/Q+B[0],yy/Q+B[1]
    wall=np.array([.285,.205,.13],np.float32)*(1+.012*f(2)+.018*f(12)+.035*f(60))[...,None]*(1.08-.35*np.clip((Y-1210)/90,0,1))[...,None]; m=pm([(3440,1190),(3700,1190),(3700,1246),(3556,1246),(3552,1300),(3515,1345),(3370,1352),(3400,1290)],3.)[...,None]; i=i*(1-m)+wall*m
    i=lay(i,[(3380,1306),(3480,1303),(3552,1300),(3552,1350),(3370,1356)],(.095,.07,.05),7.); i=lay(i,[(3370,1302),(3560,1297),(3560,1301),(3370,1307)],(.33,.25,.17),2.5,.8); i=lay(i,[(3540,1204),(3552,1204),(3560,1302),(3546,1302)],(.16,.115,.08),4.); i=lay(i,[(3440,1196),(3660,1194),(3660,1210),(3440,1213)],(.085,.064,.047),4.,.95)      # far door, its edge, far pillar, underside of the roof
    i=lay(i,[(3554,1237),(3562,1233),(3614,1232),(3622,1237),(3636,1262),(3650,1281),(3682,1295),(3690,1306),(3696,1330),(3512,1352),(3522,1326),(3549,1299),(3552,1262)],(.062,.050,.040),2.5); i=lay(i,[(3558,1240),(3563,1237),(3612,1236),(3616,1239),(3563,1242),(3560,1262),(3557,1290),(3554,1290)],(.24,.185,.13),2.5,.8); i=lay(i,[(3572,1250),(3608,1248),(3622,1274),(3570,1286)],(.095,.076,.06),12.)      # seat with a light edge
    def put(i,file,k,gam,dark):
        a=rd(file,"RGBA"); s=.137*Q; r=np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(a[...,c]*(a[...,3] if c<3 else 1))).resize((round(a.shape[1]*s),round(a.shape[0]*s)),Image.LANCZOS)) for c in range(4)]); al=np.clip(r[...,3:],0,1); c=np.clip(r[...,:3]/np.maximum(al,.02),0,1)
        x0=round((3494-B[0])*Q-1310*s); y0=round((1213-B[1])*Q-22*s); H_,W_=al.shape[:2]; ys,xs=max(y0,0),max(x0,0); ye,xe=min(y0+H_,h),min(x0+W_,w); c=c[ys-y0:ye-y0,xs-x0:xe-x0]; al=al[ys-y0:ye-y0,xs-x0:xe-x0]; al=gf(al[...,0],.9)[...,None]
        c=c**gam*k; sh=np.ones(c.shape[:2],np.float32); Yl,Xl=np.mgrid[ys:ye,xs:xe]; Yl,Xl=Yl/Q+B[1],Xl/Q+B[0]; sh*=1-.42*np.clip((Xl-3480)/80,0,1); sh*=1-.35*np.clip((Yl-1290)/45,0,1); sh*=.72+.28*np.clip((Yl-1212)/22,0,1); c=c*(1-dark+dark*sh)[...,None]; g_=(c@np.array([.299,.587,.114],np.float32))[...,None]; c=(g_+(c-g_)*.86)*np.array([1.03,.97,.86],np.float32)
        i=i.copy(); z=i[ys:ye,xs:xe]; ao=gf(al[...,0],14)[...,None]*.45; z=z*(1-ao); i[ys:ye,xs:xe]=z*(1-al)+c*al; return i
    i=put(i,sys.argv[4],.75,1.1,.6) if sys.argv[3]=="-" else put(i,sys.argv[3],.74,1.22,1.)
    dust=np.clip(.5+.22*f(60),0,1)[...,None]*.07; i=i*(1-dust)+np.array([.55,.43,.28],np.float32)*dust; m=pm(OPEN,2.2)[...,None]; m=m*(1-pm([(3638,1204),(3650,1204),(3732,1282),(3732,1300)],2.)[...,None]); sv(o*(1-m)+i*m,sys.argv[5])
elif sys.argv[1]=="paint":
    from mg import *
    v=rd_=rd(sys.argv[2]) if False else torch.from_numpy(np.asarray(Image.open(sys.argv[2]).convert("RGB")).copy()).cuda().float().permute(2,0,1)[None]/255; st,ho=(float(x) for x in (sys.argv[5:7] or (.3,.75))); c=size(v,896,1600)
    p="photo of a young man with a buzz cut and thin gold chain, black t-shirt, driving an old wrecked demolition derby race car, hands on the black steering wheel, seen through the open side window, focused look ahead, stubble, natural skin, black racing seat, dusty dark cabin, warm side light, telephoto, RAW photo, film grain" if "nod" not in sys.argv[3] else "empty cabin of an old wrecked demolition derby race car seen through the open side window, black racing seat, black steering wheel, dusty, dark, RAW photo, film grain"
    g=Gen([p],NEG+", helmet, glasses, beard, long hair, deformed face, extra fingers")
    for s in map(int,sys.argv[4].split(",")):
        o=g.paint(c,{TILE:(gauss(c,1.5),ho,.9)},[p],[],st,seed=s,steps=36,cfg=4.5); o=(o+.8*(gauss(c,30)-gauss(o,30))).clamp(0,1); wr(size(o,h,w),f"{sys.argv[3]}_s{s}.png"); print(s,flush=True)
else:
    o=np.asarray(Image.open(sys.argv[2]).convert("RGB")).astype(np.float32); c=np.asarray(Image.open(sys.argv[3]).convert("RGB").resize((B[2]-B[0],B[3]-B[1]),Image.LANCZOS)).astype(np.float32); e=[(3440,1200),(3646,1200),(3716,1268),(3706,1336),(3640,1346),(3470,1358),(3372,1360),(3376,1338),(3412,1280)]; m=np.asarray(Image.fromarray(pm(e,16.)).resize((B[2]-B[0],B[3]-B[1]),Image.BOX))[...,None]; o[B[1]:B[3],B[0]:B[2]]=o[B[1]:B[3],B[0]:B[2]]*(1-m)+c*m; Image.fromarray((o+.5).clip(0,255).astype(np.uint8)).save(sys.argv[4],compress_level=1)
