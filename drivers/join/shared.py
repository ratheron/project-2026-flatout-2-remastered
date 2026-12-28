"""One model per gender with every character inside (the game loads male.bgm / female.bgm for all of them).

The game draws only the first surface of a driver, so all of them are in one. Each character's u coordinates are moved by the number of the skin (1..5), and the skin carries that
number in one corner. pro_skin.sha draws only the character whose number the skin has. Models with u in 0..1 are always drawn.
Usage: shared.py <out folder>   -> male.bgm, female.bgm, <skin>.bgm (own models), list of what was used"""
import struct,sys,copy,os
from multiprocessing import Pool
from surface import *
import bgm
from simplify import simplify
import seams
from bgm import read_bgm,write_bgm,layout,VertexBuffer
ID=(3968,3968,4096,4096)     # atlas pixels of the number

def model(skin):
    name=next(k for k,v in kit.SKIN.items() if v==skin); f=ROOT/name/'model'/(name+'.npz')
    return dict(np.load(f)),True

def cut(m,q,k,keep):
    """part k of a model, reduced to the points keep(points as rows x columns) of its grid"""
    v0=int(q['verts'][:k].sum()); t0=int(q['tris'][:k].sum()); n,tn=int(q['verts'][k]),int(q['tris'][k]); g={c:m[c][v0:v0+n] for c in('pos','normal','uv','W')}; t=m['tris'][t0:t0+tn]-v0
    if keep is None: return g,t
    cols=int(np.nonzero(np.abs(np.diff(g['uv'][:,1]))>1e-6)[0][0])+1; rows=n//cols
    if n%cols or len(t)>2*(rows-1)*(cols-1): return g,t       # no grid (a small piece of katie's hair): stays whole
    a=np.arange(n).reshape(rows,cols); r,c=keep(rows,cols); a=a[np.ix_(r,c)]; flip=(np.cross(g['pos'][t[:,1]]-g['pos'][t[:,0]],g['pos'][t[:,2]]-g['pos'][t[:,0]])*g['normal'][t].sum(1)).sum(); x=grid(*a.shape); p={k:v[a.ravel()] for k,v in g.items()}
    w=(np.cross(p['pos'][x[:,1]]-p['pos'][x[:,0]],p['pos'][x[:,2]]-p['pos'][x[:,0]])*p['normal'][x].sum(1)).sum()
    x=x if (w>0)==(flip>0) else x[:,::-1]
    if len(t)<2*(rows-1)*(cols-1):       # triangles the builder took out of the grid (frank: hair under the skin) stay out
        have=np.zeros((rows,cols)); np.add.at(have,((t//cols).min(1),(t%cols).min(1)),.5); R,C=np.arange(rows)[r],np.arange(cols)[c]; f=np.array([[have[R[i]:R[i+1],C[j]:C[j+1]].mean() for j in range(len(C)-1)] for i in range(len(R)-1)]); x=x[f[(x//len(C)).min(1),(x%len(C)).min(1)]>=.5]
    return p,x

def slim(skin):
    """the parts of a finished character without the hands, cards and the inner layer of the hair thinned out (the texture stays the same); the outer layer is left to curves(): leaving out every second column tore it open where it lies close to the skin (frank, behind the ears)"""
    name=next(k for k,v in kit.SKIN.items() if v==skin); f=ROOT/name/'model'; m=dict(np.load(f/(name+'.npz'))); q=dict(np.load(f/(name+'.parts.npz'))); out=[]; hands=None
    half=lambda r,c: (np.unique(np.r_[np.arange(0,r,1+(r>5)),r-1]),np.unique(np.r_[np.arange(0,c,2),c-1]))      # strands: all of them stay (every second one was missed on the playerwoman's crown), with fewer rows and columns
    three=lambda r,c: (np.array([0,r//2,r-1]),np.arange(c)); quarter=lambda r,c: (np.unique(np.r_[np.arange(0,r,2),r-1]),np.unique(np.r_[np.arange(0,c,4),np.arange(c//5,c-c//5),c-1]))
    for k,n in enumerate(q['names']):
        if n=='Ear': continue
        g=cut(m,q,k,{'HairIn':quarter,'Strands':half,'Fringe':three}.get(str(n)))
        if n=='Body' and g[0]['pos'][:,1].min()>.4 and (g[0]['uv'].min(0)*4096>(2200,-1)).all() and (g[0]['uv'].max(0)*4096<(4097,1300)).all(): n='Hair'; print('     ',name,'a piece called Body with',len(g[1]),'triangles lies on the hair of the skin: thinned as hair')      # sally: it was thinned like trousers, the waves at the back got saw teeth
        if n=='Hands': hands=g
        else: out.append((str(n),*g))
    # cuffs of their own (playerman): the end of the arm inside them is never seen, but it lies 1-2 mm below and came through when it was thinned
    cuffs=[np.abs(g['pos'][:,0]).min() for n,g,t in out if n=='Arms' and len(t)<1000]
    if cuffs:
        for i,(n,g,t) in enumerate(out):
            if n=='Arms' and len(t)>=1000: x=np.abs(g['pos'][t][:,:,0]).min(1)<min(cuffs)+.006; out[i]=(n,g,t[x]); print('     ',name,int((~x).sum()),'triangles of the arms inside the cuffs left out')
    # nostrils and small things have a version of their own with fewer triangles, ears are thinned here; what has none (frank: the hair behind the ears is also called Ear) is thinned with the hair
    z=np.load(f/(name+'.low.npz')) if (f/(name+'.low.npz')).exists() else None; low=[({c:z[f'{c}_{i}'] for c in('pos','normal','uv','W')},z[f'tris_{i}']) for i in range(sum(k.startswith('tris') for k in z.files))] if z is not None else []
    side=lambda g: np.sign(g['pos'][:,0].mean())*(np.abs(g['pos'][:,0].mean())>.01); alike=lambda g,h: side(g)==side(h) and (np.minimum(g['uv'].max(0),h['uv'].max(0))-np.maximum(g['uv'].min(0),h['uv'].min(0))>.5*np.ptp(g['uv'],0)).all()
    for k,n in enumerate(q['names']):
        if n=='Ear':
            g=cut(m,q,k,None)
            i=next((i for i,(h,_) in enumerate(low) if alike(g[0],h)),None)
            if i is None: out.append(('Hair',*g)); print('     ',name,'no light version of a piece with',len(g[1]),'triangles: thinned with the hair'); continue
            a=behind(*g)
            if 200<a<5000 and len(g[1])>1000:      # an ear (not nostrils, not hair): the full one thinned here is rounder than the light one of the builder, and the playerwoman's light one had no back, so that one looked through it from behind. The rim at the head lies less than 1 mm above hair and skin: it stays closer to the original
                p,t=g; x=np.abs(p['pos'][:,0]); p,t,c,held=weld(p,t,1+7*(1-smooth(x,x.min()+.006,x.min()+.014))); t=simplify(p['pos']*1000,p['uv']*4096,p['W'],t,600,c,.05,True,held); print('     ',name,f'ear {len(g[1])} -> {len(t)} triangles, seen from behind {a:.0f} -> {behind(p,t):.0f} mm2 (light one of the builder: {len(low[i][1])}, {behind(*low[i]):.0f} mm2)'); low[i]=(p,t)
    return out+[('Ear',*g) for g in low],hands

def behind(g,t):
    """mm2 of a piece that face the rear"""
    p=g['pos']; c=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])*5e5; return np.maximum(-c[:,2]*np.sign((c*g['normal'][t].sum(1)).sum(1)),0).sum()

LIMIT=65400     # triangles: the game counts them in 16 bits

KEEP=('Eyes','Strands','Fringe','HairIn','Ear')       # cards, eyes and ears stay as they are
GROUPS=dict(Neck=('Neck','Yoke','Collar'),Body=('Body','Arms','Chest'),Hair=('Hair',),Portrait=('Portrait',))
WORTH=dict(Neck=14.,Body=80.,Hair=.75,Portrait=1.)      # the error at which a group stops being thinned, relative to the others: in the car head and shoulders show

def weld(F,t,cost):
    """points that are the same in everything become one, double triangles go. Triangles with points of their own (lids, lips) are how a builder keeps a place from being thinned: points that were there three times or more are returned as fixed"""
    x=np.column_stack([np.round(F['pos']*1e5),np.round(F['normal']*200),np.round(F['uv']*4096*20),np.round(F['W']*200)]); _,ix,inv=np.unique(x,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); held=np.bincount(inv)>2; c=np.zeros(len(ix)); np.maximum.at(c,inv,cost); t=inv[t]; t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]
    r=t.argmin(1)[:,None]; _,k=np.unique(np.take_along_axis(t,(np.arange(3)[None]+r)%3,1),axis=0,return_index=True); return {k:v[ix] for k,v in F.items()},t[np.sort(k)],c,held

def edge(t,n):
    e=np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1); u,c=np.unique(e,axis=0,return_counts=True); return u[c==1]

def close(p,q,r):
    """which points p lie nearer than r to one of the points q"""
    return np.array([len(q)>0 and ((q-x)**2).sum(1).min()<r*r for x in p],bool)

def backs(rest):
    """parts that are only the back side of another part of the group (frank's collar): the same points, turned round. They are not thinned themselves, but made again from what is left of the front"""
    P=[{tuple(x) for x in np.round(g['pos']*1e5).astype(int)} for _,g,_ in rest]; F=[{frozenset(map(tuple,x)) for x in np.round(g['pos']*1e5).astype(int)[t]} for _,g,t in rest]
    return {j:i for j in range(len(rest)) for i in range(len(rest)) if i!=j and len(F[j])<len(F[i]) and P[j]<=P[i] and len(F[j]&F[i])>.95*len(F[j])}

def curves(parts):
    """thin the closed parts step by step: for every group what is left at which error; cards and eyes stay"""
    ears=[g['pos'] for n,g,t in parts if n=='Ear' and 200<behind(g,t)<5000]; ears=np.concatenate(ears) if ears else np.zeros((0,3))
    known={n for q in GROUPS.values() for n in q}|set(KEEP); parts=[(n if n in known else 'Neck',g,t) for n,g,t in parts if n not in KEEP]; S=[(k,q) for k,q in GROUPS.items() if any(n in q for n,*_ in parts)]
    # where two groups meet (neck and face below the jaw) both keep their points at the common edge: thinned on their own they slid apart and one could look through a slit
    J=[]
    for name,names in S:
        rest=[x for x in parts if x[0] in names]; bk=backs(rest); F={k:np.concatenate([g[k] for i,(_,g,_) in enumerate(rest) if i not in bk]) for k in rest[0][1]}; i=0; T=[]; cost=[]
        for no,(n,g,t) in enumerate(rest):
            if no in bk: continue
            T.append(t+i); i+=len(g['pos']); c=np.full(len(g['pos']),{'Body':.6,'Arms':.8,'Chest':1.4,'Collar':1.2}.get(n,1.))
            if n=='Body': c=c*(1-.45*smooth(-g['pos'][:,1],.1,.25))       # trousers: under the dashboard
            if n=='Arms': x=np.abs(g['pos'][:,0]); c=c*(1+4*smooth(x,x.max()-.09,x.max()-.05))        # the cuffs: inside lies the hand
            if n=='Arms' and len(t)<1000: c=c*0+30.      # cuffs of their own over the arm (playerman) lie less than a millimetre above it
            if n=='Portrait': c=1.5+8*smooth(g['pos'][:,2],.03,.075); c[close(g['pos'],ears,.004)]+=12.       # under the rim of the ears the skin came through (playerman)
            if n=='Hair': z=g['pos'][:,2]*1000; c=1+14*np.exp(-((z+5)/32)**2)*(np.abs(g['pos'][:,0])>.045)       # at the ears it lies close to the skin
            cost.append(c)
        F,t,c,held=weld(F,np.concatenate(T),np.concatenate(cost)); e=edge(t,len(F['pos'])); J.append([name,F,t,c,e,[rest[i] for i in bk],held])
    out={}
    for j,(name,F,t,cost,e,bk,held) in enumerate(J):
        near=[]
        for l,z in enumerate(J):
            if l!=j and len(z[4]): p,q=z[1]['pos'][z[4][:,0]],z[1]['pos'][z[4][:,1]]; near.append(np.concatenate([p+(q-p)*u for u in(0,.25,.5,.75)]))
        i=np.unique(e); fix=held.copy()
        if near and name!='Hair': fix[i[close(F['pos'][i],np.concatenate(near),.0008)]]=True
        st=[]; simplify(F['pos']*1000,F['uv']*4096,F['W'],t,len(t)//25,cost,1. if name in('Body','Neck') else .25,True,fix,st); m=[]
        for _,g,x in bk: at={tuple(p):i for i,p in enumerate(np.round(g['pos']*1e5).astype(int))}; m.append((g,np.array([at.get(tuple(p),-1) for p in np.round(F['pos']*1e5).astype(int)])))
        full=[]
        for c,t in st: full.append((c,[(F,t)]+[(g,(lambda y: y[(y>=0).all(1)][:,::-1])(q[t])) for g,q in m]))
        out[name]=[(c,sum(len(x) for _,x in p),p) for c,p in full]
    return out

def pick(all_,left):
    """the steps of all groups of all characters with the same error (times WORTH) that together have at most left triangles"""
    G=[(i,k,st) for i,c in enumerate(all_) for k,st in c.items()]
    def at(l): return [next((j for j in range(len(st)-1,-1,-1) if st[j][0]<=l*WORTH[k]),0) for _,k,st in G]
    lo,hi=1e-3,1e9
    for _ in range(60):
        l=(lo*hi)**.5; lo,hi=(l,hi) if sum(st[j][1] for j,(_,_,st) in zip(at(l),G))>left else (lo,l)
    r=[{} for _ in all_]
    for j,(i,k,st) in zip(at(hi),G): r[i][k]=st[j]
    return r

def merge(parts):
    """parts -> one model without double points; every part comes with the number to put on u"""
    F=[]; T=[]; i=0
    for (g,t),no in parts: F.append(np.column_stack([g['pos'],g['normal'],np.clip(g['uv'],.0002,.9998)+[no,0],g['W']])); T.append(t+i); i+=len(g['pos'])
    F=np.concatenate(F).astype(np.float32); T=np.concatenate(T); _,ix,inv=np.unique(np.round(F,6),axis=0,return_index=True,return_inverse=True); T=inv.ravel()[T]; ok=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2]); T=T[ok]; use,T=np.unique(T,return_inverse=True); T=T.reshape(-1,3); F=F[ix][use]; return dict(pos=F[:,:3],normal=F[:,3:6],uv=F[:,6:8],W=F[:,8:]),T

def again(name,gender,raw,C,cards):
    """the seams of the thinned body and neck (seams.py): the triangles are larger now, the edges on them follow them again"""
    at={}
    for n,g,_ in raw:
        for q in np.round(np.column_stack([g['pos']*1e5,g['uv']*4e4])).astype(int): at.setdefault(tuple(q),n)
    P=[x for k in('Body','Neck') if k in C for x in C[k][2] if len(x[1])]; c=('pos','normal','uv','W'); m={k:np.concatenate([g[k] for g,_ in P]) for k in c}; o=np.cumsum([0]+[len(g['pos']) for g,_ in P]); m['tris']=np.concatenate([t+i for (_,t),i in zip(P,o)]); L=np.array([at.get(tuple(q),'Hair') for q in np.round(np.column_stack([m['pos']*1e5,m['uv']*4e4])).astype(int)]); print('      seams of',name,{str(a):int(b) for a,b in zip(*np.unique(L,return_counts=True))}); H=[g['pos'][np.unique(t)] for k in C if k not in('Body','Neck') for g,t in C[k][2] if len(t)]+[g['pos'] for g,_ in cards]; H={tuple(q) for q in np.round(np.concatenate(H)*1e4).astype(int)}; lock=np.array([tuple(q) in H for q in np.round(m['pos']*1e4).astype(int)]); print('      points on the seam to head and hair that stay:',int(lock.sum())); step=int(os.environ.get('SEAM_STEP',seams.THIN.get(name,2)))      # 0 nothing, 1 weights, 2 weights and hidden edges
    if step: m=seams.seal(m,L,gender,kit,None,None,seams.AS_IS.get(name,()),lock,talk=name,**(dict(under=0.) if step==1 else {}))
    new={id(x[0]):dict(x[0],pos=m['pos'][o[i]:o[i+1]],W=m['W'][o[i]:o[i+1]]) for i,x in enumerate(P)}
    C={k:(e,n,[(new.get(id(g),g),t) for g,t in p]) for k,(e,n,p) in C.items()}
    if 'Neck' in C and 'Portrait' in C:
        for _ in range(2):
            for a,b in(('Portrait','Neck'),('Neck','Portrait')): (g,t),(h,u)=C[a][2][0],C[b][2][0]; pos,W=seams.stitch(g,t,h,u,kit,talk=f'{name} {a} on {b}:'); C[a][2][0]=(dict(g,pos=pos,W=W),t)
        for a,b in(('Portrait','Neck'),('Neck','Portrait')): (g,t),(h,u)=C[a][2][0],C[b][2][0]; C[a][2][0]=(g,seams.fill(g,t,h,u,talk=f'{name} {a} at {b}:'))
    return C

def join(gender,out,stand_in=None):
    n=5 if gender=='male' else 4; parts=[]; H=[]
    for i in range(1,n+1):
        s=f'{gender}_{i}'; _,new=model(s)
        if not new:
            if not stand_in: raise SystemExit(s+' is not finished')
            s=stand_in[gender]
        p,h=slim(s); parts.append((p,i)); H.append(h); print('  ',f'{gender}_{i}','' if new else 'stand-in '+s,sum(len(g['pos']) for _,g,_ in p),'points',sum(len(t) for *_,t in p),'triangles')
    own=any(len(g['uv'])!=len(H[0][0]['uv']) or np.abs(g['uv']-H[0][0]['uv']).max()>1e-4 or len(t)!=len(H[0][1]) or (t!=H[0][1]).any() for g,t in H)      # the same hands (places on the skin and triangles): one pair is enough for all
    hands=sum(len(t) for _,t in H) if own else len(H[0][1])
    raw=[p for p,_ in parts]; keep=[[(g,t) for k,g,t in p if k in KEEP] for p,_ in parts]; fixed=[sum(len(t) for _,t in p) for p in keep]
    with Pool(3) as pool: C=pool.map(curves,[p for p,_ in parts])
    C=pick(C,LIMIT-hands-sum(fixed)); print('   ears, eyes, cards',fixed)
    for i,c in enumerate(C,1): print(f'   {gender}_{i}',', '.join(f'{k} {n} (error {e:.0f})' for k,(e,n,_) in c.items()),'together',sum(n for _,n,_ in c.values())+fixed[i-1])
    C=[again(next(k for k,v in kit.SKIN.items() if v==f'{gender}_{i}'),gender,r,c,h) for i,(r,c,h) in enumerate(zip(raw,C,keep),1)]
    parts=[(k+[x for _,_,p in c.values() for x in p],i) for (_,i),k,c in zip(parts,keep,C)]; print('   own hands' if own else '   one pair of hands for all'); flat=[]
    h={k:np.mean([g[k] for g,_ in H],0) for k in H[0][0]}; h['normal']=unit(h['normal'])
    # the hands reach 60 mm into the sleeves: in there they get thinner, a thinned cuff lies closer to them (playerman: skin came through)
    end=min(np.abs(np.concatenate([g['pos'][:,0] for k,g,_ in p if k=='Arms'])).max() for p in raw); x=h['pos'][:,0]
    for sg in(-1,1):
        k=np.nonzero(x*sg>0)[0]; e=x[k]*sg; q=h['pos'][k]; hid=e<end-.005; c=np.stack([np.polyval(np.polyfit(e[hid],q[hid,j],1),e) for j in(1,2)],1); w=.25*(1-smooth(e,end-.035,end-.012)); q[:,1:]+=(c-q[:,1:])*w[:,None]; h['pos'][k]=q
    for (p,i),(g,t) in zip(parts,H):
        if own: flat+=[(q,i) for q in p]+[((g,t),i)]; continue
        # the forearms lead to the common hand
        x=g['pos'][:,0]; d=h['pos']-g['pos']
        for sg in(-1,1):
            k=x*sg>0; wrist=np.quantile(x[k]*sg,.02); near=k&(x*sg<np.quantile(x[k]*sg,.3)); mv=d[near].mean(0); mv[0]=0
            for q,_ in p: q['pos']=q['pos']+mv*smooth(q['pos'][:,0]*sg,wrist-.22,wrist)[:,None]
        print('   wrist moved by',(mv*1000).round(1),'mm'); flat+=[(q,i) for q in p]
    if not own: flat.append(((h,H[0][1]),0))
    m,t=merge(flat); np.savez(out/f'{gender}.npz',tris=t,**m); print(gender,len(m['pos']),'points',len(t),'triangles'); assert len(m['pos'])<65535 and len(t)<65535
    b=read_bgm(kit.K/f'base_{gender}.bgm'); l=layout(b,0); st=b.streams[b.surfaces[0].streams[0][0]].stride//4; v=np.zeros((len(m['pos']),st),np.float32); v[:,:3]=m['pos']*kit.MIR; v[:,l['normal']:l['normal']+3]=m['normal']*kit.MIR; v[:,l['uv0']:l['uv0']+2]=m['uv']
    a,qa,c,qc=kit.two(m['W']); v[:,l['color']]=np.ascontiguousarray(np.stack([a,qa,c,qc],1).astype(np.uint8)).view('<f4').ravel(); bgm.replace_surface(b,0,v,t[:,::-1]); write_bgm(b,out/f'{gender}.bgm'); print('  ',(out/f'{gender}.bgm').stat().st_size/1e6,'MB')

def number(dds,skin):
    """writes the number of the skin into the corner of a DXT5 file (top level: the shader reads nothing else there)"""
    d=bytearray(Path(dds).read_bytes()); h,w=struct.unpack('<2I',d[12:20]); assert d[84:88]==b'DXT5'; g=int(skin[-1])*32; c=((g>>3)<<11)|((g>>2)<<5)|(g>>3); block=b'\xff\xff'+bytes(6)+struct.pack('<HHI',c,c,0)
    x0,y0,x1,y1=(int(q*w/4096)//4 for q in ID)
    for y in range(y0,y1):
        o=128+(y*(w//4)+x0)*16; d[o:o+(x1-x0)*16]=block*(x1-x0)
    Path(dds).write_bytes(d)

if __name__=='__main__':
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
    if sys.argv[2:]==['number']:
        for f in out.glob('*male_[1-5].dds'): number(f,f.stem)
        sys.exit()
    # for tests before all are finished: shared.py <out> male_5 female_3 puts these in the empty places
    for g in('male','female'): join(g,out,{a.split('_')[0]:a for a in sys.argv[2:]})
