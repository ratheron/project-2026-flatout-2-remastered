"""Today's look and relief for any layout, with our own renderer. usage: rend.py view layout cam,cam,... [label]        2560x1440 pictures shots/<label>/{0,1}/<layout>_<cam>.bmp (cams = numbers of lay.cams, or x:y:z:tx:ty:tz)
rend.py even area [layout...]    every camera of every layout, before and after: mean brightness, colour and contrast per surface"""
import sys,os,subprocess,struct,json,numpy as np; from pathlib import Path; from PIL import Image; import cam,lay,areas; from paths import SHADERS,WORLD
SUN={'desert1a':(250,180,-10),'desert1b':(90,180,-20),'desert1c':(100,150,255),'city1a':(150,400,250),'city2c':(60,100,60)}; SKY=dict(forest='forest_day',desert='arena_day',city='city_day',canal='canal_day',fields='fields_day',racing='racing_day',nascar='dayclouds7',arena='arena_day',derby='dayclouds8',stunt='arena_day')
VIEW=os.environ.get('VIEW','view.exe')      # plants/view.cpp; needs D3DX = the game's d3dx9_30.dll
SH=SHADERS.as_posix(); FIRST=None      # another shader folder, a folder whose data/tracks/<layout>/textures come first
def game():
    f=Path('gamelight.json'); return json.loads(f.read_text()) if f.exists() else {}      # measured in the game: py/gamelight.py
def sun(L):
    if L in game(): return tuple(game()[L][0])
    f=Path('tmp/suns.json'); d=json.loads(f.read_text()) if f.exists() else {}
    if L not in d: d[L]=SUN.get(L) or lay.best_sun(L)[0][1]; f.write_text(json.dumps(d))
    return tuple(d[L])
def scenes(L):
    a=lay.split(L)[0]; s=lay.scene(L); o=f'view/w/{L}_n.bin'; b=bytearray(open(s,'rb').read()); p=4; low=lambda x:x.split(b'\0')[0].decode().lower().rsplit('.',1)[0]
    for _ in range(struct.unpack_from('<I',b,0)[0]):
        n=[low(bytes(b[p+64*i:p+64*i+64])) for i in range(3)]; k,al,nv,nt=struct.unpack_from('<4i',b,p+192); t=n[2] if n[1]=='colormap' or k in(1,2) else n[1]
        if not al and k in(0,1,2) and t in (areas.M if k==2 else areas.H)[a]: struct.pack_into('<i',b,p+192,{0:31,1:29,2:28}[k])
        p+=208+nv*44+nt*12
    open(o,'wb').write(b); return s,o
def job(L,v,shots,mask=False,static='',ground=''):
    a,t,l=lay.split(L); s,n=scenes(L) if not mask else (lay.scene(L),)*2; J=[f'scene {n if v else s}']+([f'path {FIRST}/data/tracks/{a}/{t}/{l}/textures'] if FIRST and v else [])+([f'path {(areas.O/a/"textures").as_posix()}'] if v else [])+[f'path {lay.S.as_posix()}/{a}/textures',f'path {lay.E.as_posix()}/{a}/textures',f'path {lay.est(L).as_posix()}/lighting']+[f'tex sky_{c} src/data/data/global/skybox/{SKY[a]}_{c}.dds' for c in 'bflru']
    if not mask: J+=[f'shader 2 {SH}/plain_spec.hlsl',f'shader 31 {SH}/relief_static.hlsl RANGE=0.95 DETAIL=7.0 '+static,f'shader 28 {SH}/relief_ground.hlsl HAS_NORMAL=1 RANGE=0.045 '+ground,f'shader 29 {SH}/relief_ground.hlsl HAS_NORMAL=0 RANGE=0.045 '+ground]
    if L in game(): J.append('spec '+' '.join(map(str,game()[L][1])))
    return J+[f'shot {d} {o}' for d,o in shots]
def run(J,name,env={}):
    f=Path(f'tmp/job_{name}.txt'); f.write_text('\n'.join(J)); r=subprocess.run([VIEW,f.as_posix()],env={**os.environ,**env},capture_output=True,text=True); bad=sorted({x for x in r.stdout.splitlines() if 'no picture' in x or 'rror' in x or 'MISSING' in x}); bad and print(name,bad[:6]); assert not r.returncode,r.stdout[-800:]
def dyn(L,c,where):
    C=lay.cams(L,60); e,t=C[int(c)] if ':' not in c else (np.array([float(x) for x in c.split(':')[:3]]),np.array([float(x) for x in c.split(':')[3:]])); p=Path(where); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(cam.cam(e,t,sun(L))); return p.as_posix()
LEAF=f'shader 30 {SH}/leaf.hlsl REACH=0.10 SIDE=0.8 INNER=0.42 GLOW=0.08 SAT=1.0 LEVEL=0.97 KNEE=0.42 SOFT=1.1 DEEP=0.75 MARKED=1 RANGE=32'        # branch cards as in make_sha.py, pictures only; the measuring runs without leaves
def view(L,cams,label,only=(0,1),**k):
    for v in only:
        o=Path(f'shots/{label}/{v}'); o.mkdir(parents=True,exist_ok=True); run([LEAF]+job(L,v,[(dyn(L,c,f'shots/{label}/cam/{L}_{i if ":" in c else c}.dyn'),(o/f'{L}_{i if ":" in c else c}.bmp').as_posix()) for i,c in enumerate(cams)],**k)+[],f'{L}{v}',{'LEAVES':'1'})
def even(a,Ls=None):
    S={}; W=dict(SIZE='1280x720')
    for L in Ls or lay.AREAS[a]:
        C=lay.cams(L,60); o=Path(f'tmp/ev/{L}'); o.mkdir(parents=True,exist_ok=True); d=[dyn(L,str(i),o/f'{i}.dyn') for i in range(len(C))]; low=lambda x:x
        for v in (0,1): run(job(L,v,[(d[i],f'{o.as_posix()}/{i}_{v}.bmp') for i in range(len(C))]),f'e{L}',W)
        run(job(L,0,[(d[i],f'{o.as_posix()}/{i}_m.bmp') for i in range(len(C))],mask=True),f'e{L}',{**W,'MASK':'1'}); G=['']+[g['tex'] if not g['alpha'] and g['tex'] in (areas.M if g['shader']==2 else areas.H if g['shader'] in(0,1) else {}).get(a,{}) else '' for g in lay.groups(lay.scene(L))]
        for i in range(len(C)):
            A,B,m=[np.asarray(Image.open(o/f'{i}_{x}.bmp').convert('RGB')).astype(np.float32) for x in (0,1,'m')]; m=(m[...,0]+256*m[...,1]).astype(int)
            for t in {G[k] for k in np.unique(m)}-{''}:
                q=np.isin(m,[k for k,x in enumerate(G) if x==t])
                if q.sum()>3000: x,y=A[q],B[q]; S.setdefault(t,[]).append((q.sum(),x.mean(0),y.mean(0),x.std(0).mean(),y.std(0).mean(),L,i))
        import shutil; shutil.rmtree(o)
    for t,X in sorted(S.items(),key=lambda x:-sum(q[0] for q in x[1])):
        w=np.array([x[0] for x in X],float); A=sum(x[0]*x[1] for x in X)/w.sum(); B=sum(x[0]*x[2] for x in X)/w.sum(); r=[(x[2].sum()/max(x[1].sum(),1),x[5],x[6]) for x in X if x[1].sum()>30]; lo,hi=min(r),max(r); c=np.average([x[4]/max(x[3],1) for x in X],weights=w); b=(B.sum()/A.sum()-1)*100
        print(f'{t:32s} light {b:+.1f} %{" <<<" if abs(b)>2 else ""}  r g b {(B/A).round(3)}  contrast x{c:.2f}  darkest {lo[0]:.3f} {lo[1]}@{lo[2]}  brightest {hi[0]:.3f} {hi[1]}@{hi[2]}  ({len(X)} views)')
if __name__=='__main__':
    if sys.argv[1]=='view': view(sys.argv[2],sys.argv[3].split(','),sys.argv[4] if len(sys.argv)>4 else 'w')
    else: even(sys.argv[2],sys.argv[3:] or None)
