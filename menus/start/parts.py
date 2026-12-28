"""Library of flying scrap for the title picture: single real looking pieces before a plain pale sky. out/parts/<kind>_<seed>.png"""
from mg import *
O=W/"out/parts"; O.mkdir(parents=True,exist_ok=True); T=", flying through the air, isolated against a plain empty pale blue sky, fast shutter sports photo, RAW photo, sunlight, sharp"
K={"white":("one torn bent piece of dented car body sheet metal, dirty white paint scraped off, rust, jagged edges",5),"red":("one torn crumpled piece of car body sheet metal, faded red paint, bare steel, jagged edges",3),"dark":("one jagged torn piece of dark rusty steel sheet metal from a car wreck",6),
"trim":("one long thin twisted chrome trim strip torn off an old car, bent",5),"glass":("many small splinters and shards of broken car window glass bursting apart, transparent pieces",4),"dirt":("clods of dry brown earth and crumbs of soil bursting apart, dirt spray",6),
"cap":("one single dented old chrome hubcap",3),"bumper":("one bent broken end piece of an old chrome car bumper, scratched",3),"plastic":("one broken black piece of a car grille, torn rubber hose and bracket",4),"small":("a few small rusty car parts, bolts, bracket, bent washer, far apart from each other",4)}
g=Gen([t+T for t,_ in K.values()],NEG+", people, ground, clouds, frame, hand, bird, aircraft, several cars, whole car"); y=torch.linspace(0,1,896,device="cuda")[None,None,:,None]; sky=torch.tensor([.60,.72,.86],device="cuda")[None,:,None,None]*(1+.06*y).expand(1,3,896,896)
for k,(t,n) in K.items():
    for s in range(1,n+1):
        f=O/f"{k}_{s}.png"
        if not f.exists(): t0=time.time(); wr(g.paint(sky.clamp(0,1),{},[t+T],[],.97,cfg=5.5,steps=24,seed=100+s),f); print(f.name,f"{time.time()-t0:.0f}s",flush=True)
