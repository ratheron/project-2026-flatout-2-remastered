"""Second round for panoramas whose first pass (backdrop2/) is good: only places that are smeared, flat or carry lettering are painted again, the rest stays as it is. The texts and places are in bgfix.json.
bgfix.py mask <area/name>                      -> free/<name>_mask.jpg, what would be painted
bgfix.py test <area/name> <x>:<w>,... <strength>/<cn>/<end>,...
bgfix.py run  <area/name> [seed]               -> free/fix_<name>.png ; post <area/name> -> backdrop4/<area>-<name>.png"""
import sys, json, os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage as nd
import bgfree as B, skygen as K
from sheet1 import W
G=K.G; S=4; DEV=B.DEV; T=B.T; u8=B.u8; C=json.loads((W/"bgfix.json").read_text()); O=W/"free"; EDGE=bool(os.environ.get("EDGE"))
def ridge(al,spans,sig,amp):
    """outline (H x W, 0..1) with stairs -> smooth line with the fine unevenness of a far wood; spans in original px"""
    H,Wd=al.shape; al=al.copy(); solid=al>.5; top=np.where(solid.any(0),solid.argmax(0),H).astype(float); yy=np.arange(H)[:,None]; rng=np.random.default_rng(3); n=sum(nd.gaussian_filter1d(rng.normal(size=Wd),s,mode="wrap")*s**.5*q for s,q in ((1.5,.7),(5,.8),(16,.8))); n=n/n.std()*amp
    for x0,x1,*r in spans:
        s=(r[0] if r else sig)*S; a,b=x0*S,x1*S; q=int(3*s); t=np.pad(top[a:b],q,mode="reflect",reflect_type="odd"); t=nd.gaussian_filter1d(t,s)[q:-q]; e=np.minimum(1,np.minimum(np.arange(b-a),np.arange(b-a)[::-1])/(6.*S)); y=top[a:b]*(1-e)+(t+n[a:b])*e; al[:,a:b]=np.where(yy>top[None,a:b]+24,al[:,a:b],np.clip(yy-y[None]+.5,0,1))
    return al
def conf(n,edge=EDGE):
    """edge: second stage, only the line against the sky is painted, on the finished picture (stairs and knobs of the old outline become tree tops)"""
    c=dict(C[n]); return dict(c,areas=[dict(rule="edge",least=30,grow=0,**q) for q in c["edge"]],plain=[],ridge=[],set=c.get("edgeset",[.6,.4,.5]),matte=1) if edge else c
def load(n,edge=EDGE):
    c=conf(n,edge); src="backdrop3" if edge else "backdrop2"
    im=B.ringed(np.asarray(Image.open(W/f"{src}/{n.replace('/','-')}.png").convert("RGBA")).copy()); al0=im[...,3]/255.; rgb=im[...,:3].astype(np.float32); al=ridge(al0,c.get("ridge",[]),c.get("sig",12),c.get("amp",1.2)); al=al.astype(np.float32)
    solid=al0>.97; i=nd.distance_transform_edt(~nd.binary_erosion(np.pad(solid,3,mode="edge"),iterations=2)[3:-3,3:-3],return_distances=False,return_indices=True); rgb=rgb[i[0],i[1]]
    for x0,y0,x1,y1,*col in c.get("plain",[]):
        if col: q=np.array(col,np.float32)[None,None]*(1+.03*np.linspace(1,-1,y1-y0)[:,None,None])
        else: l,r=np.median(rgb[y0:y1,x0-10:x0-2],(0,1)),np.median(rgb[y0:y1,x1+2:x1+10],(0,1)); q=l*(1-np.linspace(0,1,x1-x0)[None,:,None])+r*np.linspace(0,1,x1-x0)[None,:,None]
        m=np.zeros(al.shape,np.float32); m[y0:y1,x0:x1]=1; m=nd.gaussian_filter(m,1.5)[...,None]; f=np.zeros_like(rgb); f[y0-6:y1+6,x0-6:x1+6]=np.pad(np.broadcast_to(q+np.random.default_rng(1).normal(0,2,(y1-y0,x1-x0,1)),(y1-y0,x1-x0,3)),((6,6),(6,6),(0,0)),mode="edge"); rgb=rgb*(1-m)+f*m
    small=rgb.reshape(256,S,-1,S,3).mean((1,3))/255; sa=al.reshape(256,S,-1,S).mean((1,3))>.5; blur=lambda v,s: nd.gaussian_filter(v,s,mode=("nearest","wrap")); sm=np.stack([blur(small[...,k],2) for k in range(3)],2); Lg=rgb.mean(2)/255; hi=blur(np.abs(Lg-nd.gaussian_filter(Lg,2)).reshape(256,S,-1,S).mean((1,3)),4)/(blur(small.mean(2),6)+.05); r_,g_,b_=(sm[...,k] for k in range(3))
    rules={"calm":hi<c.get("calm",.045),"blue":(b_>1.22*r_)&(b_>g_*1.04),"smooth":hi<c.get("smooth",.03),"yellow":(r_>1.55*b_)&(g_>1.5*b_)&(r_+g_>.6),"all":np.ones(sa.shape,bool)}; dn=lambda v: nd.distance_transform_edt(np.pad(v,((0,0),(40,40)),mode="wrap"))[:,40:-40]; rules["edge"]=(dn(~sa)<=c.get("up",14))&(dn(sa)<=c.get("down",22))&(np.arange(256)[:,None]<240); R=[]
    for a in c["areas"]:
        m=Image.new("L",(4096,256),0 if "where" in a else 255); d=ImageDraw.Draw(m); [d.polygon([tuple(p) for p in g],fill=255) for g in a.get("where",[])]; m=np.asarray(m)>0
        if "rule" in a: m&=np.logical_and.reduce([~rules[q[1:]] if q[0]=="!" else rules[q] for q in a["rule"].split("&")])
        if "not" in a: q=Image.new("L",(4096,256),0); d=ImageDraw.Draw(q); [d.polygon([tuple(p) for p in g],fill=255) for g in a["not"]]; m&=~(np.asarray(q)>0)
        if "rule" in a: m=nd.binary_opening(np.pad(m,((8,8),(8,8)),mode="wrap"),iterations=2); m=nd.binary_closing(m,iterations=6)[8:-8,8:-8]; l,k=nd.label(m); s=nd.sum(m,l,range(k+1)); m=np.isin(l,np.nonzero(s>a.get('least',250))[0])&(l>0)
        if "calm" in a.get("rule",""): m&=hi<c.get("calm",.045)      # closing had filled the roofs in front again
        g_=a.get('grow',2); m=nd.gaussian_filter((nd.binary_dilation(m,iterations=g_) if g_>0 else nd.binary_erosion(np.pad(m,((-g_,0),(0,0)),mode='edge'),iterations=-g_)[-g_:] if g_ else m).astype(np.float32),1.5,mode=("nearest","wrap")); R.append(F.interpolate(torch.from_numpy(m)[None,None].to(DEV),scale_factor=S,mode="bilinear",align_corners=False).cpu())
    X=T(rgb.round().clip(0,255).astype(np.uint8)).permute(2,0,1)[None]; A=torch.from_numpy(al)[None,None].to(DEV).float(); sk=torch.tensor(c.get("sky",[232,236,242]),device=DEV).float()[None,:,None,None]/255
    return X,A,X*A+sk*(1-A),R,torch.stack(R).amax(0).to(DEV)
if __name__=="__main__":
    mode,n=sys.argv[1:3]; t=n.split("/")[1]+("_edge" if EDGE else ""); c=conf(n); X,A,U,R,M=load(n); sv=lambda v,f: Image.fromarray(u8(v[0].permute(1,2,0))).save(f)
    if mode=="mask":
        col=torch.tensor([[1,.2,.2],[.2,.4,1],[1,1,.2],[.2,1,.4],[1,.3,1],[.2,1,1]],device=DEV); o=U.clone()
        for i,r in enumerate(R): r=r.to(DEV); o=o*(1-.45*r)+col[i%6][None,:,None,None]*.45*r
        o=u8(F.avg_pool2d(o,2)[0].permute(1,2,0)); h=o.shape[1]//4; Image.fromarray(np.concatenate([o[:,i*h:(i+1)*h] for i in range(4)])).save(O/f"{t}_mask.jpg",quality=90); print(n,"painted",round(100*float((M*A).mean()/A.mean())),"% of the land"); sys.exit()
    T0=[c["prompt"]]+[a["text"]+", "+c["mood"] for a in c["areas"]]
    if mode in ("test","run"):
        p,cn,D=K.load(sorted(set(T0))); E=[D[q] for q in T0]; cfg=c["set"]; hold=1-M
        J=[tuple(map(int,q.split(":"))) for q in sys.argv[3].split(",")] if mode=="test" else [(0,4096)]; Q=[tuple(map(float,q.split("/"))) for q in sys.argv[4].split(",")] if mode=="test" else [tuple(cfg)]; sd=int(sys.argv[3]) if mode=="run" and len(sys.argv)>3 else 1
        for x,w in J:
            k=lambda v: v[...,x*S:(x+w)*S]
            if mode=="test": sv(k(U),O/f"{t}_{x}_before.png")
            for st,cs,e in Q: t0=time.time(); o=B.paint(p,cn,k(U),k(A),E,[k(r) for r in R],st,cs,e,seed=sd,hold=k(hold)); o=o*k(M)+k(U)*(1-k(M)); sv(o,O/(f"{t}_{x}_fix{st}_{cs}.png" if mode=="test" else f"fix_{t}.png")); print(n,x,st,cs,e,f"{time.time()-t0:.0f} s {torch.cuda.max_memory_allocated()/2**30:.1f} GB",flush=True)
    if mode=="post":
        o=T(np.asarray(Image.open(O/f"fix_{t}.png"))).permute(2,0,1)[None]; al=A
        if c.get("matte"): m=B.matte(o,A,sky=c.get("sky",[232,236,242]),deep=40,haze=0); al=torch.where(M>.5,m,A); nt=torch.zeros_like(A); [nt[...,min(p[1] for p in g)*S-12:max(p[1] for p in g)*S+12,min(p[0] for p in g)*S-12:max(p[0] for p in g)*S+12].fill_(1) for g in {json.dumps(g): g for q in c["areas"] for g in q.get("not",[])}.values()]; hb=G.blur(nt,3) if "where" in c["areas"][0] else nt*0; al=torch.where(hb>.5,A,al)      # ridges with new trees
        o=o*(1-hb)+U*hb if c.get('matte') else o; q=torch.from_numpy(B.tidy(al)).to(DEV).float()[None,None]; from fo2.upscale import bleed
        o=T(bleed(u8(o[0].permute(1,2,0)),(q[0,0].cpu().numpy()>.97).astype(np.uint8)*255)).permute(2,0,1)[None]; y=B.lockcolour(o,X,((A>.9)&(q>.9)).float(),c.get("lock",20),1.); y=B.tone(y,X,A,q) if c.get("tone",1) else y; m=G.blur(M,3); o=o*(1-m)+y*m; r=B.back(np.dstack([u8(o[0].permute(1,2,0)),u8(q[0,0])])); f=W/"backdrop4"/f"{n.replace('/','-')}.png"; Image.fromarray(r).save(f.with_suffix(".tmp"),format="PNG",compress_level=1); os.replace(f.with_suffix(".tmp"),f); print(n,"done")
