"""Flying parts for the title picture (CPU). cut: takes the painted single pieces off their sky -> out/parts/cut/*.png and a contact sheet.  place: puts them into a 5120x2160 picture, away from the point of impact.
usage: scatter.py cut   |   scatter.py place <in> <out> [seed] [plan.json]      coordinates of the plan: 1920x810 (x 2.667 = full size)"""
import sys, json, numpy as np; from pathlib import Path; from PIL import Image; from scipy.ndimage import gaussian_filter as gf, label, find_objects, binary_dilation, binary_fill_holes, convolve
Image.MAX_IMAGE_PIXELS=None; W=Path.home()/"fo2work/menu26"; P=W/"out/parts"; C=P/"cut"; L=np.array([.299,.587,.114],np.float32); rd=lambda p,m="RGB": np.asarray(Image.open(p).convert(m)).astype(np.float32)/255
def cut():
    C.mkdir(exist_ok=True); [q.unlink() for q in C.glob("*.png")]; N=[]
    for f in sorted(P.glob("*_*.png")):
        a=rd(f); h,w,_=a.shape; y,x=np.mgrid[0:h,0:w]/h-.5; B=np.stack([np.ones_like(x),x,y,x*x,y*y,x*y],-1).reshape(-1,6); m=np.ones(h*w,bool); A=a.reshape(-1,3)
        for _ in range(8): c=np.linalg.lstsq(B[m][::7],A[m][::7],rcond=None)[0]; d=np.abs(A-B@c).max(1); m=d<max(.035,np.percentile(d[m],75)*1.6)
        bg=(B@c).reshape(h,w,3); d=gf(np.abs(a-bg).max(2),.8); al=np.clip((d-.07)/.13,0,1); solid=binary_fill_holes(gf(al,1.)>.5); al=np.maximum(al,gf(solid.astype(np.float32),.8)*(gf(solid.astype(np.float32),3)>.55)); lab,n=label(binary_dilation(al>.35,iterations=5)); k=0
        for i,s in enumerate(find_objects(lab)):
            q=al*(lab==i+1); area=(q>.5).sum(); hh,ww=s[0].stop-s[0].start,s[1].stop-s[1].start; edge=s[0].start<3 or s[1].start<3 or s[0].stop>h-3 or s[1].stop>w-3
            if area<160 or edge or area>.55*h*w: continue
            y0,y1,x0,x1=max(s[0].start-4,0),s[0].stop+4,max(s[1].start-4,0),s[1].stop+4; z=q[y0:y1,x0:x1,None]; col=np.clip((a[y0:y1,x0:x1]-bg[y0:y1,x0:x1]*(1-z))/np.maximum(z,.05),0,1); col=np.where(z>.02,col,0); z=np.clip((z-.30)/.62,0,1); kind=f.stem.split('_')[0]
            if kind!='glass': yy=(col@L)[...,None]; blue=np.clip((col[...,2:]-np.maximum(col[...,:1],col[...,1:2])+.02)/.06,0,1)*(1. if kind in('dark','dirt','small') else .75); col=col*(1-blue)+yy*np.array([1.03,1.,.95],np.float32)*blue
            k+=1; nm=f"{f.stem}_{k:02d}"; Image.fromarray((np.dstack([col,z])*255+.5).astype(np.uint8),"RGBA").save(C/f"{nm}.png"); N.append((nm,int(area),ww,hh))
    json.dump(N,open(C/"list.json","w")); print(len(N),"pieces"); big=sorted(N,key=lambda t:-t[1])[:70]; S=Image.new("RGB",(1800,1300),(150,180,210))
    from PIL import ImageDraw; D=ImageDraw.Draw(S)
    for i,(nm,ar,ww,hh) in enumerate(big):
        im=Image.open(C/f"{nm}.png"); im.thumbnail((170,150)); X,Y=(i%10)*180+4,(i//10)*185+4; S.paste(im,(X,Y),im); D.text((X,Y+155),nm,fill=(0,0,0))
    S.save(P/"sheet.jpg",quality=90)
def motion(a,l,ang):
    if l<2: return a
    n=int(l)|1; k=np.zeros((n,n),np.float32); t=np.linspace(-(n-1)/2,(n-1)/2,n*4); xs=np.clip(np.round((n-1)/2+t*np.cos(ang)).astype(int),0,n-1); ys=np.clip(np.round((n-1)/2+t*np.sin(ang)).astype(int),0,n-1); np.add.at(k,(ys,xs),1); k/=k.sum(); return np.dstack([convolve(a[...,i],k,mode="constant") for i in range(a.shape[2])])
def coat(a,paint):      # old car paint on a bare sheet: rust stays at the edges, in the creases and in patches
    n=np.random.default_rng(a.shape[0]*7+a.shape[1]); y=a[...,:3]@L; al=a[...,3]; k=max(a.shape[:2])/900; q=gf(y*al,2.5*k)/np.maximum(gf(al,2.5*k),.05); m=al>.5; lo,hi=np.percentile(q[m],[6,96]); q=np.clip((q-lo)/(hi-lo+1e-3),0,1); f=lambda s: (lambda z:z/z.std())(gf(n.normal(0,1,y.shape),s*k)); inner=gf(al,7*k)
    cov=np.clip((f(4)*.35+f(14)*.6+f(34)*.4+(inner-.80)*5.5+.95)/.5,0,1)*al; p=np.array(paint,np.float32)*(.26+.86*q[...,None])*(1+.03*f(1.5)[...,None]); o=a.copy(); o[...,:3]=a[...,:3]*(1-cov[...,None])+np.clip(p,0,1)*cov[...,None]; return o
def strip(nm,pts,wd):      # bent chrome trim strip along a curve
    from PIL import ImageDraw; S=1200; im=Image.new("RGBA",(S,S)); d=ImageDraw.Draw(im); t=np.linspace(0,1,260); P=np.array(pts,float)*S; c=np.zeros((260,2)); m=len(P)-1
    from math import comb
    for i,p in enumerate(P): c+=(comb(m,i)*t**i*(1-t)**(m-i))[:,None]*p
    v=np.gradient(c,axis=0); v/=np.hypot(*v.T)[:,None]; nn=np.stack([-v[:,1],v[:,0]],1); rng=np.random.default_rng(len(nm)); tw=wd*(.55+.45*np.abs(np.cos(t*4.2+.4)))*np.minimum(1,np.minimum(t,1-t)*22+.25); prof=[(-1,.10),(-.82,.35),(-.6,.80),(-.35,.97),(-.12,.62),(.05,.22),(.25,.30),(.5,.66),(.75,.45),(.92,.14),(1,.10)]
    for (a0,l0),(a1,l1) in zip(prof[:-1],prof[1:]):
        for i in range(259):
            g=(l0+l1)/2*(.62+.38*np.sin(i*.055+a0*2)**2)+.03*rng.normal(); col=tuple(int(np.clip(g*z,0,1)*255) for z in (.97,.98,1.02 if nn[i,1]<0 else .93)); d.polygon([tuple(c[i]+nn[i]*tw[i]*a0),tuple(c[i+1]+nn[i+1]*tw[i+1]*a0),tuple(c[i+1]+nn[i+1]*tw[i+1]*a1),tuple(c[i]+nn[i]*tw[i]*a1)],fill=col+(255,))
    im=im.resize((900,900),Image.LANCZOS); im.crop(im.getchannel("A").getbbox()).save(C/f"{nm}.png")
ALL=np.zeros((2160,5120),np.float32); TONE=None; TINT=None
def put(o,nm,cx,cy,size,rot,mv=0,foc=0.,shade=1.,haze=0.,away=None,flip=False,al=1.,paint=None,squash=1.):
    import os
    if os.environ.get("SHARP"): mv,foc=min(mv*.3,2),min(foc*.5,.6)      # frozen motion, sharp
    im=Image.open(C/f"{nm}.png"); im=im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im; a=np.asarray(im).astype(np.float32)/255; a=coat(a,paint) if paint else a; a[...,:3]=np.clip((a[...,:3]@L)[...,None]*np.array(TONE,np.float32),0,1) if TONE else a[...,:3]; a[...,:3]=np.clip(((a[...,:3]@L)[...,None]*(1-TINT[3])+a[...,:3]*TINT[3])*np.array(TINT[:3],np.float32),0,1) if TINT else a[...,:3]; a[...,:3]*=a[...,3:]; k=size/max(im.size); pad=int(size*.3+mv+foc*4+6); chans=[Image.fromarray(a[...,i]) for i in range(4)]; wd,ht=max(2,round(im.size[0]*k*squash)),max(2,round(im.size[1]*k)); r=[np.asarray(c.resize((wd,ht),Image.LANCZOS if k<1 else Image.BICUBIC).rotate(rot,Image.BICUBIC,expand=True)) for c in chans]; r=np.clip(np.dstack(r),0,1); r=np.pad(r,((pad,pad),(pad,pad),(0,0)))
    if away is not None: r=motion(r,mv,away)
    if foc: r=np.dstack([gf(r[...,i],foc) for i in range(4)])
    h,w=r.shape[:2]; X,Y=int(round(cx-w/2)),int(round(cy-h/2)); x0,y0,x1,y1=max(X,0),max(Y,0),min(X+w,5120),min(Y+h,2160)
    if x1<=x0 or y1<=y0: return
    q=r[y0-Y:y1-Y,x0-X:x1-X]; t=o[y0:y1,x0:x1]; m=q[...,3:]*al; ALL[y0:y1,x0:x1]=np.maximum(ALL[y0:y1,x0:x1],m[...,0]); c=q[...,:3]*al*shade; b=np.median(t.reshape(-1,3),0); c=c*(1-haze)+b*m*haze; o[y0:y1,x0:x1]=t*(1-m)+c
if __name__=="__main__":
    if sys.argv[1]=="cut": cut()
    else:
        
        o=rd(sys.argv[2]).copy(); plan=json.load(open(W/"scripts"/(sys.argv[5] if len(sys.argv)>5 else "scatter.json"))); G=np.zeros(o.shape[:2],np.float32) if "tone" in plan else rd(W/"layers/graphics_mask.png","L"); TONE=plan.get("tone"); TINT=plan.get("tint"); rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 1); K=5120/1920; I=[tuple(q) for q in plan.get('impacts',[(800,410),(1308,588)])]; names=json.load(open(C/"list.json"))
        far=lambda x,y: min(I,key=lambda p:(p[0]-x)**2+(p[1]-y)**2); bad=0
        for p in plan["parts"]:
            x,y=p["at"]; c=I[p["from"]] if "from" in p else far(x,y); ang=np.arctan2(y-c[1],x-c[0]); s=p["size"]*K; h=s*.42; y0,y1,x0,x1=[int(v) for v in (y*K-h,y*K+h,x*K-h,x*K+h)]
            if (G[max(y0,0):y1,max(x0,0):x1]>.35).any(): bad+=1; print("lies in the graphics, left out:",p["n"],p["at"]); continue
            put(o,p["n"],x*K,y*K,s,p.get("rot",0),p.get("mv",0)*K,p.get("foc",0),p.get("shade",1.),p.get("haze",0.),ang,p.get("flip",False),1.,p.get("paint"),p.get("squash",1.))
        for q in plan["sprays"]:      # many small ones: thrown from a point into an opening angle, fewer and smaller further out
            pool=[t[0] for t in names if any(t[0].startswith(z) for z in q["kinds"]) and t[1]<q.get("maxarea",9e9)]; n=0; tries=0
            while n<q["n"] and tries<q["n"]*30:
                tries+=1; a=np.deg2rad(rng.uniform(*q["angle"])); d=q["reach"][0]+(q["reach"][1]-q["reach"][0])*rng.random()**1.5; x,y=q["at"][0]+d*np.cos(a),q["at"][1]+d*np.sin(a)
                X,Y=int(x*K),int(y*K)
                if not(20<X<5100 and 20<Y<2140) or any(b[0]<x<b[2] and b[1]<y<b[3] for b in plan['keep']) or (G[max(Y-18,0):Y+18,max(X-18,0):X+18]>.35).any(): continue
                e=(d-q["reach"][0])/(q["reach"][1]-q["reach"][0]); s=np.exp(rng.uniform(np.log(q["size"][0]),np.log(q["size"][1])))*(1.15-.5*e); put(o,pool[int(rng.integers(len(pool)))],X,Y,s*K,float(rng.uniform(0,360)),float(rng.uniform(*q.get("mv",(0,2))))*K,float(rng.uniform(.4,1.4)),float(rng.uniform(.75,1.05)),q.get("haze",.15)*rng.uniform(.6,1.4),a,rng.random()<.5,1.,(lambda z:z[int(rng.integers(len(z)))])(q.get('paints',[None]))); n+=1
        Image.fromarray((np.clip(o,0,1)*255+.5).astype(np.uint8)).save(sys.argv[3],compress_level=1); Image.fromarray((ALL*255).astype(np.uint8)).save(sys.argv[3].replace(".png","_mask.png")); print("parts placed, left out:",bad)
