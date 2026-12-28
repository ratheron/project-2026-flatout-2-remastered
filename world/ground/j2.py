from rwlib import *
import traceback
from scipy.ndimage import median_filter, label, distance_transform_edt
only=sys.argv[1:]; lum=lambda a: (a[...,:3].astype(np.float32)*[.299,.587,.114]).sum(2)
def free(q,H,W,col=(128,128,128),seed=1,cfg=5.,neg=NEG0):   # a surface from nothing, tiles seamlessly
    p,c=pipe(); G.NEG=neg; return G.generate(p,c,np.full((H,W,3),col,np.uint8),q+", extremely detailed, sharp focus",1.,0.,cfg,scale=1,wrap=True,lock=0,seed=seed)
def grain(q,H,W,std,seed=1,hp=40):   # only the fine structure of such a surface, as brightness offsets
    f=T/f"grain_{abs(hash_(q))}_{H}x{W}_{seed}.png"
    if not f.exists(): Image.fromarray(free(q,H,W,seed=seed)).save(f)
    y=lum(np.asarray(Image.open(f).convert("RGB"))); y=y-gaussian_filter(y,hp,mode="wrap"); y=np.clip(y/y.std(),-3.5,3.5); return (y/y.std()*std)[...,None]
def hash_(s):
    import zlib; return zlib.crc32(s.encode())
def up(a,W,H=None): return np.stack([np.asarray(Image.fromarray(a[...,i].astype(np.float32),"F").resize((W,H or W),Image.BICUBIC)) for i in range(a.shape[-1])],-1)
def flat(im,pal,edge,smooth,vis=None):
    """im: float HxWx3. Every pixel goes to the nearest palette colour, edges are rounded off, each area gets its own slow shading"""
    d=np.stack([((im-np.array(c,np.float32))**2).sum(-1) for c in pal],-1); lab=d.argmin(-1); M=[]
    for i in range(len(pal)): m=gaussian_filter((lab==i).astype(np.float32),edge); M.append(m)
    M=np.stack(M,-1); best=M.argmax(-1); out=np.zeros_like(im); w=np.zeros(im.shape[:2]+(1,),np.float32)
    for i in range(len(pal)):
        core=(best==i)&(d[...,i]<3500); core=core.astype(np.float32); den=gaussian_filter(core,smooth)+1e-4; c=np.stack([gaussian_filter(im[...,k]*core,smooth)+1e-4*pal[i][k] for k in range(3)],-1)/den[...,None]
        a=gaussian_filter((best==i).astype(np.float32),.9)[...,None]; out+=c*a; w+=a
    return out/w,best
PAINT="photo of a flat smooth painted metal sheet, matte paint, very subtle fine scratches and scuffs, evenly lit, no cracks"
def sign(h,pal,box=None):
    W=2048; s=size(own("seedvr2",h),W).astype(np.float32); s=np.stack([gaussian_filter(s[...,i],1.5) for i in range(3)],-1); o,b=flat(s,pal,3.,22.); o=o+grain(PAINT,W,W,3.2)
    o=o.clip(0,255).astype(np.uint8)
    if box: r=redo(size(own("seedvr2",h),W),"photo of a rusty scratched grey metal plate with a big red painted cross",.6,.6,6.,1,12.); o=mix(o,r,soft(o.shape,box,2))
    keep(h,o)
def grass(h):
    c,_=src(h); n=c.shape[0]; p,cn=pipe(); G.NEG=NEG0+", soil, gravel, stones, flowers, fur, hair, carpet"; y0=lum(c); far=h=="4F19E40BE20A"
    for v,k,q in (("a",4096//n,"photo of a dense lawn seen straight from above, thousands of thin grass blades lying in all directions, overlapping green grass blades, small dark gaps between the blades"),("b",2048//n,"photo of a natural meadow seen straight from above, short wild grass tufts, thin long grass blades, overlapping")):
        soft_=np.stack([gaussian_filter(c[...,i].astype(np.float32),n/256,mode="wrap") for i in range(3)],-1); soft_=((soft_-soft_.mean())*1.0+128).clip(0,255).astype(np.uint8)
        o=G.generate(p,cn,soft_,q+", extremely detailed, sharp focus",1.,.15,5.,scale=k,wrap=True,lock=0,seed=3)
        o=size(o,2048); y=lum(o); y=y-gaussian_filter(y,60,mode="wrap"); low=gaussian_filter(y0,n/85,mode="wrap"); low=up(low[...,None]-low.mean(),2048)[...,0]
        t=min(y0.std(),46.); y=np.clip(y/y.std(),-2.6,2.6)*t*.9+low*.8; y=y-y.mean()+y0.mean(); keep(h,np.repeat((y.clip(0,255)+.5).astype(np.uint8)[...,None],3,2),v)
def lines(h):
    e=L[h]; f=Image.open(A/"fixed"/f"{h}.png"); a0=np.asarray(f)[...,3].astype(np.float32); W,H=f.width*2,f.height*2; full=np.asarray(Image.open(Path.home()/"fo2work/gen/lines"/f"{h}_rgb.png").convert("RGB")); m=full.reshape(-1,3).mean(0); s=size(full,W,H,Image.BICUBIC)
    yellow=(full[...,2].astype(float)<full[...,0]*.8).mean(); col="yellow" if yellow>.8 else "white" if yellow<.2 else "yellow and white"
    q=f"macro photo of thick {col} thermoplastic road marking paint on a road, seen straight from above, rough grainy painted surface, fine hairline cracks, small chipped spots, tire wear"
    tall=np.concatenate([s]*max(1,1024//H)); o=redo(tall,q,.82,.35,5.5,1,20.)[:H]; y=lum(o); hp=y-gaussian_filter(y,14,mode="wrap"); z=hp/hp.std()
    chip=((-z-1.7)/1.0).clip(0,1); al=up(a0[...,None],W,H)[...,0]/a0.max(); al=al.clip(0,1); hard=((a0>a0.max()*.15)&(a0<a0.max()*.85)).mean()<.12
    from scipy.ndimage import gaussian_filter as g
    rough=g(np.random.default_rng(5).standard_normal((H,W)),2.2,mode="wrap"); rough/=rough.std(); rough2=g(np.random.default_rng(6).standard_normal((H,W)),7,mode="wrap"); rough2/=rough2.std()
    if hard: x=g(al,3.5,mode="wrap")+.075*rough+.07*rough2+.03*z; al=((x-.5)*3.2+.5).clip(0,1)
    else: al=(g(al,2,mode="wrap")*(1+.22*z.clip(-2,1.5)*(1-al*.6))).clip(0,1)
    al*=1-.8*chip; keep(h,o,"a",(al*a0.max()+.5).astype(np.uint8)); print("   ",e["area"],col,"hard" if hard else "soft",W,H,flush=True)
def holes(a,K):
    """anti-slip slots and round holes of the stair plates, drawn instead of upscaled. a: 128x128 alpha -> (holes 0..1, plate without holes)"""
    n=a.shape[0]; W=n*K; H=np.zeros((W,W),np.float32); yy,xx=np.mgrid[:W,:W].astype(np.float32); top=a.copy(); fill=a.astype(np.float32).copy()
    def seg(x0,y0,x1,y1,r):
        ax,ay,bx,by=[v*K for v in (x0,y0,x1,y1)]; R=r*K; lo_x,hi_x,lo_y,hi_y=int(max(min(ax,bx)-R-2,0)),int(min(max(ax,bx)+R+3,W)),int(max(min(ay,by)-R-2,0)),int(min(max(ay,by)+R+3,W))
        X,Y=xx[lo_y:hi_y,lo_x:hi_x]+.5,yy[lo_y:hi_y,lo_x:hi_x]+.5; dx,dy=bx-ax,by-ay; l=dx*dx+dy*dy; t=np.clip(((X-ax)*dx+(Y-ay)*dy)/l,0,1) if l else 0; d=np.hypot(X-ax-t*dx,Y-ay-t*dy); H[lo_y:hi_y,lo_x:hi_x]=np.maximum(H[lo_y:hi_y,lo_x:hi_x],(R-d+.5).clip(0,1))
    step=39
    bl=(a[step:]==0); ys,xs=np.nonzero(bl); S=set(zip(ys,xs)); used=set()
    for y,x in sorted(S):
        if (y,x) in used: continue
        if (y-1,x+1) in S: continue            # start of a slot = its upper right end
        k=[(y,x)]
        while (k[-1][0]+1,k[-1][1]-1) in S: k.append((k[-1][0]+1,k[-1][1]-1))
        for i in range(0,len(k),3):            # long diagonals become slots of three
            p=k[i:i+3]; used|=set(p); seg(p[0][1]+.5-.05,p[0][0]+step+.5+.05,p[-1][1]+.5+.05,p[-1][0]+step+.5-.05,.40)
    fill[step:][bl]=204
    d=a[:step]<150; lb,m=label(d)
    for i in range(1,m+1):
        ys,xs=np.nonzero(lb==i); w=(204.-a[:step][ys,xs])
        if len(ys)>12: continue
        cx,cy=(xs*w).sum()/w.sum()+.5,(ys*w).sum()/w.sum()+.5; seg(cx,cy-.25,cx,cy+.25,.78)
    t=fill[:step]; t[(t<204)&(maximum(d))]=204; return H,fill
def maximum(d):
    from scipy.ndimage import binary_dilation; return binary_dilation(d,np.ones((3,3)))
def stairs(h):
    K=8; c,a=src(h); H,fill=holes(a,K); W=128*K; s=size(own("sdxl",h),W,W,Image.BICUBIC); o=redo(s,"photo of galvanized steel stadium stairs, brushed metal stair treads, steel handrail tubes, perforated steel panel, small bolts, fine scratches",.55,.55,5.5,1,10.)
    b=up(gaussian_filter(fill,.45)[...,None],W)[...,0].clip(0,255); al=b*(1-H); y=gaussian_filter(H,1.6); sh=np.roll(y,(2,2),(0,1))-np.roll(y,(-2,-2),(0,1)); rim=(gaussian_filter(H,2.6)*(1-H))
    q=(o.astype(np.float32)*(1-.35*rim[...,None])+(sh*62)[...,None]).clip(0,255).astype(np.uint8); keep(h,q,"a",(al+.5).clip(0,255).astype(np.uint8))
def seats(h):
    c,a=src(h); col={"E6CD20DC459E":"dark blue and light blue","080EC0BC4E26":"light brown and salmon coloured","AE834DD7B758":"blue and orange","E7D2E58F938E":"white, light grey and red"}[h]; rgb=bleed(c,a).copy(); p,cn=pipe(); G.NEG=NEG0.replace("plastic, ","")+", wood, wood grain, leather, fabric, people"
    q=f"photo of rows of empty {col} moulded plastic stadium folding seats seen from the front, smooth glossy hard plastic, backrest and folded seat, small number plate, fine scratches"
    o=G.generate(p,cn,rgb,q+", extremely detailed, sharp focus",.85,.5,6.,scale=8,wrap=True,cond_blur=.55,lock=2.5); o=redo(o,q,.5,.6,6.,2,8.,neg=G.NEG)
    b=(a>127).astype(np.float32); al=up(gaussian_filter(np.repeat(np.repeat(b,8,0),8,1),4.5)[...,None],1024)[...,0]; al=((al-.42)*2.2/.5+.5).clip(0,1); keep(h,o,"a",(al*255+.5).astype(np.uint8))
def cones(h):
    c,_=src(h); W=512; f=c.astype(np.float32); f=np.stack([median_filter(f[...,i],3) for i in range(3)],-1); u=up(f,W); g=grain("photo of a flat smooth plastic surface, traffic cone material, matte, faint scuffs and scratches, dust",1024,1024,3.5)[:W,:W]; yy,xx=np.mgrid[:W,:W]/W+.5/W
    def disc(cx,cy,r,s=2.): return ((r-np.hypot(xx-cx,yy-cy))*W/s+.5).clip(0,1)[...,None]
    if h=="F2BCA34256D3":
        o,_=flat(u,[(34,34,34),(228,16,26),(226,232,230)],5.,30.); base=u.copy(); d=disc(.742,.247,.092); o=o*(1-d)+np.array([36,36,35])*d; d=disc(.742,.247,.085); o=o*(1-d)+(np.array([228,18,28])*(1.06-.25*np.hypot(xx-.725,yy-.225)/.085)[...,None])*d
    else:
        o,_=flat(u,[(186,56,4),(208,205,202)],5.,34.); d=disc(.468,.838,.125); o=o*(1-d)+np.array([182,48,2])*d; d=disc(.480,.834,.118); o=o*(1-d)+np.array([226,214,205])*d; d=disc(.470,.840,.113); o=o*(1-d)+np.array([8,6,6])*d
    keep(h,(o+g).clip(0,255).astype(np.uint8))
def window(h="C4A70EA9282D"):
    c,a=src(h); K=16; W=64*K; gl=(a<160); fr=~gl; col=np.nonzero(gl[10])[0]; row=np.nonzero(gl[:,4])[0]; runs=lambda v: [(int(r[0]),int(r[-1])+1) for r in np.split(v,np.nonzero(np.diff(v)>1)[0]+1)]; X,Y=runs(col),runs(row); print("panes",len(X),len(Y))
    rng=np.random.default_rng(3); g=grain("photo of a flat dark painted steel surface, matte paint, faint dirt and scratches",1024,1024,3.); dirt=grain("photo of a dirty glass window pane with dust and faint rain streaks, seen from the front",1024,1024,1.)[...,0]
    o=np.tile(np.array([35.,37.,33.]),(W,W,1))+g; al=np.full((W,W),255.); f=c.astype(np.float32); w=gl.astype(np.float32); den=gaussian_filter(w,2.2)+1e-3; glass=up(np.stack([gaussian_filter(f[...,i]*w,2.2)/den for i in range(3)],-1),W)
    yy,xx=np.mgrid[:W,:W]+.5
    for x0,x1 in X:
        for y0,y1 in Y:
            l,r,t,b=x0*K+1,x1*K-1,y0*K+1,y1*K-1; d=np.minimum(np.minimum(xx-l,r-xx),np.minimum(yy-t,b-yy)); m=(d+.5).clip(0,1); edge=np.exp(-d.clip(0)/9.); k=1+rng.uniform(-.06,.06)
            z=glass*k*(1+.10*((yy-t)/(b-t)-.5))[...,None]*(1-.35*edge)[...,None]+dirt[...,None]*2.5; o=o*(1-m[...,None])+z*m[...,None]; al=al*(1-m)+(66+26*edge+dirt.clip(-1,2.5)*4)*m
            out=((d+4.)/1.).clip(0,1)*(1-m); lit=((yy<t+0)|(xx<l+0)); o+=out[...,None]*np.where(((yy>b)|(xx>r)),20.,-14.)[...,None]    # the edge of each bar catches light on one side
    keep(h,o.clip(0,255).astype(np.uint8),"a",al.clip(0,255).astype(np.uint8))
def plantkey():
    sys.argv=["x","none"]; import plants_b as P; return P
def bush(h,quad,q,v=(.85,.45,5.5,8,.5)):
    P=plantkey(); c,a=P.src(h); bg=P.BLUE; r=(c*a+np.array(bg)*(1-a)+.5).clip(0,255).astype(np.uint8); p,cn=pipe(); G.NEG=NEG0+", close-up, macro, curls, tangled strings, fur, white outlines, shadow on the ground"
    base=np.asarray(Image.open(A/"fixed"/f"{h}.png")).copy(); W=base.shape[1]
    for i,s in enumerate((1,2)):
        o=Image.fromarray(G.generate(p,cn,r,q+", isolated on a plain blue background, extremely detailed, sharp focus",v[0],v[1],v[2],scale=v[3],cond_blur=v[4],seed=s)).resize((2048,2048),Image.LANCZOS); o.save(T/f"bush_{h}_{i}.png")
        k=np.asarray(P.key(h,np.asarray(o).astype(np.float32),bg)); n=base.copy(); x0,y0=int(quad[0]*W),int(quad[1]*W); n[y0:y0+W//2,x0:x0+W//2]=k[y0:y0+W//2,x0:x0+W//2]; keep(h,n[...,:3],"ab"[i],n[...,3])
def planter(h="6A0BAC32BB71"):
    c,a=src(h); s=size(own("sdxl",h),1024); p,cn=pipe(); q0="photo of dense low green ground cover plants in a planter seen from above, many small fresh green leaves, clover, moss between them"
    G.NEG=NEG0; strip=c[:,20:84]; tile=np.concatenate([strip,strip[:,::-1]],1); o=G.generate(p,cn,np.concatenate([tile]*1,1),q0+", extremely detailed, sharp focus",.92,.4,6.,scale=8,wrap=True,cond_blur=.8,lock=5.); o=size(o,512,1024)[:, :256]
    n=s.copy().astype(np.float32); m=np.zeros((1024,1024),np.float32); m[:,26*4:76*4+2]=1; m=gaussian_filter(m,2.)[...,None]; full=n.copy(); full[:,80:336]=o; n=(n*(1-m)+full*m)
    P=plantkey(); import types
    cf,af=c.astype(np.float32),a[...,None].astype(np.float32)/255; R=np.rot90(cf[:,128:],-1); Ra=np.rot90(af[:,128:],-1)      # flowers up
    bg=np.array(P.W); im=(R*Ra+bg*(1-Ra)+.5).clip(0,255).astype(np.uint8); G.NEG=NEG0+", close-up, macro, fur, curls, white outlines, shadow, vase, pot"
    w=G.generate(p,cn,np.ascontiguousarray(im),"photo of yellow daylily flowers and yellow buds on thin green stems with long narrow green leaves, whole plants side by side seen from the side, isolated on a plain white background, extremely detailed, sharp focus",.85,.5,6.,scale=8,wrap=False,cond_blur=.4); Image.fromarray(w).save(T/"planter_w.png")
    old=P.src; P.src=lambda _h:(R.astype(np.float32),Ra.astype(np.float32)); sq=P.L[h]; P.L[h]=dict(sq,w=w.shape[1],h=w.shape[0]); k=np.asarray(P.key(h,w.astype(np.float32),P.W)); P.src=old; P.L[h]=sq
    k=np.rot90(k,1); kh=np.asarray(Image.fromarray(np.ascontiguousarray(k),"RGBA").resize((512,1024),Image.BOX)); al=np.full((1024,1024),255,np.uint8); al2=np.asarray(Image.fromarray(a).resize((1024,1024),Image.BICUBIC)); al[:, :]=al2; al[:,520:]=kh[:,8:,3]; n=n.clip(0,255).astype(np.uint8); n[:,520:]=kh[:,8:,:3]; keep(h,n,"a",al)
def tires(h="4E6CBCAC9FF5"):
    s=own("seedvr2",h); q="close-up photo of painted rubber car tire treads, deep black tread grooves, worn orange, white and red paint on tire rubber, stacked race track tire barrier"; keep(h,calm_colour(redo(s,q,.7,.6,6.,2,8.),s,9.,6.))
def roof(h="C74331269C3F"):
    x=own("sdxl",h); s=own("seedvr2",h); H=1024; y0=.527; lo=np.stack([gaussian_filter(s[...,i].astype(np.float32),(26,26)) for i in range(3)],-1); m=lo[int(.6*H):int(.97*H)].reshape(-1,3).mean(0)
    f=T/"concrete.png"
    if not f.exists(): Image.fromarray(free("photo of a plain cast concrete floor seen straight from above, smooth grey beige concrete, fine pores, faint stains and hairline cracks",1024,1024,(150,140,124),2)).save(f)
    t=np.asarray(Image.open(f)).astype(np.float32); t=t-np.stack([gaussian_filter(t[...,i],90,mode="wrap") for i in range(3)],-1); t=t/t.std()*8.5+m; keep(h,mix(x,t.clip(0,255).astype(np.uint8),1-soft(x.shape,(-.1,-.2,1.2,.2+y0),2)))
def fallen(h="FBF850C661A5"):
    s=own("seedvr2",h); c,_=src(h); p,cn=pipe(); G.NEG=NEG0+", dead leaves on the ground, flowers, purple"; g=lambda q,st,k,v=0: G.generate(p,cn,c,q+", extremely detailed, sharp focus",st,k,6.,scale=4,wrap=True,cond_blur=v)
    b=g("close-up photo of the bark of an old pine tree trunk, thick reddish brown bark plates with deep vertical furrows, patches of green moss and lichen",.8,.5,.4); l=g("photo of dense shrub foliage, small green, yellow and dark red autumn leaves on bushes",.75,.5); d=g("close-up photo of dark grey tree bark with vertical furrows",.8,.5,.4)
    n=mix(b,l,soft(s.shape,(-.2,-.2,.2+.312,.2+.615),5)); n=mix(n,d,soft(s.shape,(-.2,.625,.2+.312,.6),8)); keep(h,calm_colour(n,s,12.,8.))
def lamp(h="9FFE17210BEF"):
    c,_=src(h); f=np.stack([median_filter(c[...,i],3) for i in range(3)],-1).astype(np.float32); u=up(f,1024,512); yy,xx=np.mgrid[:512,:1024]; d=np.minimum(np.minimum(yy-70,268-yy),xx-36).astype(np.float32); rr=((d+.5)/2).clip(0,1); dark=np.array([34,38,52.]); wall=dark+grain("photo of a dark concrete tunnel wall, rough, dirty",1024,1024,7.)[:512]
    v=(yy-70)/198.; tube=np.exp(-((v-.3)/.13)**2)+np.exp(-((v-.72)/.13)**2); body=np.stack([188+58*tube.clip(0,1)]*3,-1)*np.array([1.,1.,.965]); cap=(xx<84)&(d>0); body=np.where(cap[...,None],np.array([150,152,152])+(v[...,None]-.5)*-50,body); st=(wall*(1-rr[...,None])+body*rr[...,None]).clip(0,255).astype(np.uint8); Image.fromarray(st).save(T/"lamp0.png")
    o=redo(np.concatenate([st,st[::-1]]),"photo of a fluorescent tunnel light fixture, long white frosted plastic cover with two glowing tubes behind it, grey end cap with a screw, mounted on a dark concrete tunnel wall",.6,.6,6.,1,16.,neg=NEG0.replace("plastic, ",""))[:512]; keep(h,size(o,512,256))
def light(h="CA09834A9C7C"):
    c,_=src(h); s=size(own("seedvr2",h),1024,1024,Image.BICUBIC); f=np.stack([gaussian_filter(s[...,i].astype(np.float32),5) for i in range(3)],-1); yy,xx=np.mgrid[:1024,:1024]/1024.; C=((.445,.5615,(30,150,70)),(.6605,.5615,(225,150,20)),(.873,.5615,(190,26,24)))
    q="photo of a yellow painted metal traffic light housing, smooth glossy paint, black round lamp visors, few small scratches"; N=NEG0+", machinery, engine, bolts, wires, gears"; o=redo(f.astype(np.uint8),q,.5,.7,5.,1,16.,neg=N)
    for cx,cy,k in C:
        r=np.hypot(xx-cx,yy-cy); m=((.079-r)*1024/3+.5).clip(0,1)[...,None]; shade=(1.12-.75*(r/.079)**2)[...,None]; b=o*(1-m)+(np.array(k,np.float32)*shade+30*np.exp(-((xx-cx+.02)**2+(yy-cy+.025)**2)/.0003)[...,None])*m; o=b.clip(0,255).astype(np.uint8)
    for (cx,cy,k),n in zip(C,("green","amber yellow","red")): o=spot(o,o,(cx-.09,cy-.09,.18,.18),f"close-up photo of one round {n} traffic light lens, {n} ribbed glass, glossy, dark metal rim",.55,.6,6.,768,.15,feather=6)
    keep(h,size(o,256))
def rail(h="C493FCF1CB8C"):
    c,_=src(h); m=c.reshape(-1,3).mean(0); g=grain("photo of an old dark steel railway rail surface, fine rust, small scratches along the rail, dark grey metal",1024,1024,lum(c).std()*1.1); o=np.tile(m,(1024,1024,1)); keep(h,size((o+g*[1.03,1.,.97]).clip(0,255).astype(np.uint8),512))
JOBS=[("78E62A579B7D",lambda: sign("78E62A579B7D",[(213,117,57),(190,220,212),(48,52,70)])),("41FDD0164110",lambda: sign("41FDD0164110",[(46,152,200),(190,220,212),(48,58,78)])),("9A28BA97E654",lambda: sign("9A28BA97E654",[(162,166,168),(200,62,34),(255,246,40),(44,44,56)],(.672,.757,.34,.25)))]
JOBS+=[(h,lambda h=h: grass(h)) for h in ("FD8787BA184F","A52C68FEE661","4F19E40BE20A")]+[(h,lambda h=h: lines(h)) for h in ("C82F6C936A4C","24FA34E2C0B4","69FD8EEDC02A","21FB1B700AC2","9B57171148C4","5510A7C7C75A","66060BE5328C","64EECDF83B26")]
JOBS+=[(h,lambda h=h: stairs(h)) for h in ("616FF981C810","AC2537B6C51C","BD42D7F0B4D6")]+[(h,lambda h=h: seats(h)) for h in ("E7D2E58F938E","080EC0BC4E26","E6CD20DC459E","AE834DD7B758")]+[(h,lambda h=h: cones(h)) for h in ("F2BCA34256D3","A8D5F2472137")]
JOBS+=[("C4A70EA9282D",window),("6A0BAC32BB71",planter),("4E6CBCAC9FF5",tires),("C74331269C3F",roof),("FBF850C661A5",fallen),("9FFE17210BEF",lamp),("CA09834A9C7C",light),("C493FCF1CB8C",rail)]
JOBS+=[("E087E9B78B9C",lambda: bush("E087E9B78B9C",(0,0),"photo of a wild desert bush with bright silvery white leaves and white blossoms, thin brown twigs")),("AC93548D498C",lambda: bush("AC93548D498C",(.5,0),"photo of one dense bush with glossy dark red and green leaves and many small white and pink blossoms"))]
if __name__=="__main__":
    for h,f in JOBS:
        if only and h not in only or not only and (O/f"{h}_a.png").exists(): continue
        t=time.time()
        try: f(); print("  ",round(time.time()-t),"s",flush=True)
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc(); torch.cuda.empty_cache()
    print("J2 DONE")
