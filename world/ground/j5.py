from j4 import *
def cross(v,t=.5):   # positions (0..1) where a 1D profile passes the threshold
    n=len(v); r=[]
    for i in range(n-1):
        if (v[i]-t)*(v[i+1]-t)<0: r.append((i+.5+(t-v[i])/(v[i+1]-v[i]))/n)
    return r
def cones2(h):
    c,_=src(h); W=512; f=c.astype(np.float32); g=grain(PAINT,2048,2048,3.)[:W,:W]; yy,xx=(np.mgrid[:W,:W]+.5)/W; lowf=up(np.stack([gaussian_filter(median_filter(f[...,i],5),5) for i in range(3)],-1),W)
    disc=lambda cx,cy,r,s=2.: ((r-np.hypot(xx-cx,yy-cy))*W/s+.5).clip(0,1)[...,None]
    bar=lambda p,a,b,s=1.8: (((p-a)*W/s+.5).clip(0,1)*((b-p)*W/s+.5).clip(0,1))[...,None]
    if h=="F2BCA34256D3":
        red=lambda k: np.array([228.,17,27])*k; sat=(f[...,0]-f[...,2]); rows=cross((f[...,0].mean(1)-40)/160); print("rows",[round(r,3) for r in rows]); y0,y1=[r for r in rows if r>.4][0],[r for r in rows if r>.4][-1] if len([r for r in rows if r>.4])>1 else 1.01
        band=f[int((y0+.08)*len(f)):int((y1-.08)*len(f))]; cols=cross(band[...,1].mean(0)/225); print("cols",[round(r,3) for r in cols]); o=np.ones((W,W,3))*np.array([33.,33,32]); m=bar(yy,y0,y1); o=o*(1-m)+red(1.)*m
        for a,b in zip(cols[::2],cols[1::2]): k=m*bar(xx,a,b); o=o*(1-k)+np.array([224.,231,229])*k
        d=disc(.742,.247,.085); o=o*(1-d)+red((1.05-.2*np.hypot(xx-.725,yy-.225)/.085)[...,None])*d
    else:
        rows=cross((f[...,2].mean(1)-10)/200); rows=[r for r in rows if r<.75]; print("rows",[round(r,3) for r in rows]); o=np.ones((W,W,3))*np.array([184.,55,5])
        k=(lum(lowf)/lum(lowf).mean())[...,None]; o*=(.75+.25*k)
        for a,b in zip(rows[::2],rows[1::2]): m=bar(yy,a,b); o=o*(1-m)+np.array([212.,209,205])*m
        d=disc(.480,.834,.118); o=o*(1-d)+np.array([226,214,205])*d; d=disc(.470,.840,.113); o=o*(1-d)+np.array([8,6,6])*d
    keep(h,(o+g).clip(0,255).astype(np.uint8))
JOBS5=[(h,lambda h=h: cones2(h)) for h in ("F2BCA34256D3","A8D5F2472137")]
if __name__=="__main__":
    for h,f in JOBS5:
        if only and h not in only: continue
        try: f()
        except Exception: print("FAILED",h,L[h]["name"]); traceback.print_exc()
    print("J5 DONE")
