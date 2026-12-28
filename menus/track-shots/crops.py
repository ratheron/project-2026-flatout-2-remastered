# where each tile of the track atlases sits in its loading picture (or event picture): refs/crops.json
import sys, io, re, json, glob, os; sys.path.append('pylib')
import numpy as np, cv2; from PIL import Image
M = 'orig-data/data/menu/'
def dds(f):
    b = bytearray(open(f, 'rb').read())
    if b[76] == 24: b[76] = 32
    return np.array(Image.open(io.BytesIO(bytes(b))).convert('RGBA'))
def tiles(n):
    t = open(M + n + '.bed', encoding='latin1').read(); s = [float(x) for x in re.search(r'_size\s*=\s*\{\s*([\d.]+)\s*,\s*([\d.]+)', t).groups()]
    return s, {m[1]: [float(x) for x in m.groups()[1:]] for m in re.finditer(r'(\w+)\s*=\s*\{\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)', t) if not m[1].endswith('_size')}
STUNT = {1:'curling',2:'stoneskipping',3:'ringoffire',4:'royalflush',5:'darts',6:'highjump',7:'baseball',8:'soccer',9:'basketball',10:'bowling',11:'fieldgoal',12:'skijump'}
BIG4 = dict(curling='curling', skipping='stoneskipping', ring='ringoffire', blackjack='royalflush', darts='darts', highjump='highjump', baseball='baseball', soccer='soccer', basketball='basketball', bowling='bowling', fieldgoal='fieldgoal', skijump='skijump')
AREAS = dict(racing='racing', desert='desert', forest='forest', fields='fields', field='fields', city='city', canal='canal', canals='canal')
RT = {1:'forest',2:'fields',3:'desert',4:'canal',5:'city',6:'racing'}
def ref(name):
    m = re.match(r'track_images_([a-z]+)_big$', name)
    if m and m[1] in BIG4: return 'o_' + BIG4[m[1]]
    m = re.match(r'tracktype_([a-z]+)', name)
    if m and m[1] in AREAS: return 'r_' + AREAS[m[1]]
    m = re.match(r'race_type_(?:image)?(\d)', name)
    if m: return 'r_' + RT[int(m[1])]
    m = re.match(r'track_images_([a-z]+)(\d+)', name)
    if not m: return None
    a, k = m[1], int(m[2])
    if a in ('forest','fields','racing','city'): i = f"{a}{(k-1)//3+1}{'abc'[(k-1)%3]}"
    elif a == 'canals': i = f"canal1{'abc'[k-1]}"
    elif a == 'desert': i = f"desert1{'abc'[k-1]}"
    elif a == 'oval': i = f"oval1{'abc'[min(k,3)-1]}"
    elif a == 'dirt': i = f'arena{k}'
    elif a == 'derby': i = f'derby{k}'
    elif a == 'stunt': i = STUNT[k]
    else: return None
    return 'o_' + i
g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype('f4')
def find(t, mask, p):
    """best crop of p (1024x768) for tile t: scale (tile pixels per picture pixel) and offset. Coarse at a quarter size, then
    at full size only around that place"""
    H, W = t.shape; d = 4 if min(H, W) > 160 else 2 if min(H, W) > 70 else 1
    ts = cv2.resize(t, (W//d, H//d), interpolation=cv2.INTER_AREA); ps = cv2.resize(p, None, fx=1/d, fy=1/d, interpolation=cv2.INTER_AREA); best = None
    for s in np.geomspace(max(ts.shape[1]/ps.shape[1], ts.shape[0]/ps.shape[0])*1.001, 1.6, 90):
        q = cv2.resize(ps, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if q.shape[0] < ts.shape[0] or q.shape[1] < ts.shape[1]: continue
        _, v, _, o = cv2.minMaxLoc(cv2.matchTemplate(q, ts, cv2.TM_CCOEFF_NORMED))
        if best is None or v > best[0]: best = (v, s, o)
    if not best: return None
    _, s, (ox, oy) = best; v = [s, s, ox*d/s, oy*d/s]                  # scale x, scale y, left, top in the picture
    def cost(v):
        q = cv2.warpAffine(p, np.array([[1/v[0], 0, v[2]], [0, 1/v[1], v[3]]]), (W, H), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); return cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)[0, 0]
    if s < 0.7: p0 = p; p = cv2.GaussianBlur(p0, (0, 0), 0.45/s)
    st = [0.01*s, 0.01*s, 4/s, 4/s]; c = cost(v)
    while st[2] > 0.05/s:
        moved = False
        for i in range(4):
            for sg in (1, -1):
                u = list(v); u[i] += sg*st[i]; k = cost(u)
                if k > c: c, v, moved = k, u, True
        for sg in (1, -1):                                              # both scales together, about the middle
            u = list(v); u[0] += sg*st[0]; u[1] += sg*st[1]; u[2] += W/2*(1/v[0]-1/u[0]); u[3] += H/2*(1/v[1]-1/u[1]); k = cost(u)
            if k > c: c, v, moved = k, u, True
        if not moved: st = [x/2 for x in st]
    return c, v
only = sys.argv[1:]; out = json.load(open('refs/crops.json')) if only and os.path.exists('refs/crops.json') else {}
for n in sorted((os.path.basename(f)[:-4] for f in glob.glob(M+'single_player_track_images*.bed')+glob.glob(M+'track_images*.bed')+glob.glob(M+'multiplayer_track_images*.bed')+glob.glob(M+'race_type_images*.bed')+[M+'event_type_icons.bed']), key=lambda n: (len(n), n)):
    if only and n not in only: continue
    a = dds(M+n+'.dds'); (w, h), ts = tiles(n); k = a.shape[1]/w
    for name, (x, y, tw, th) in ts.items():
        r = ref(name)
        if not r or not os.path.exists(f'refs/{r}.png'): print(n, name, 'no reference', r); continue
        t = a[round(y*k):round((y+th)*k), round(x*k):round((x+tw)*k)]; al = t[..., 3] > 250; H, W = al.shape
        if n.startswith(('single', 'race_type', 'multiplayer')): y0, y1 = 32, H-32
        else: ys = np.where(al.sum(1) > W*0.5)[0]; y0, y1 = ys[0]+1, ys[-1]-1
        x0 = max(np.where(al[q])[0][0] for q in range(y0, y1, 4))+1; x1 = min(np.where(al[q])[0][-1] for q in range(y0, y1, 4))-1
        b = find(g(t[y0:y1, x0:x1, :3]), None, g(np.array(Image.open(f'refs/{r}.png').convert('RGB'))))
        if not b: print(n, name, r, 'nothing'); continue
        v, (sx, sy, l, tp) = b; e = dict(atlas=n, tile=name, ref=r, score=round(float(v), 3), scale=round(float(sx), 4), scale_y=round(float(sy), 4), left=round(float(l-x0/sx), 2), top=round(float(tp-y0/sy), 2), width=round(float(W/sx), 2), height=round(float(H/sy), 2)); out[f'{n}/{name}'] = e
        if v < 0.9 or n[0] != 's': print(n, name, r, e['score'], e['scale'], e['scale_y'], e['left'], e['top'], e['width'], e['height'], flush=True)
json.dump(out, open('refs/crops.json', 'w'), indent=1); v = [e['score'] for e in out.values()]; print(len(v), 'tiles, score min/median', min(v), np.median(v)); sp = [e for e in out.values() if e['atlas'][0] == 's']; print({k: (min(e[k] for e in sp), float(np.median([e[k] for e in sp])), max(e[k] for e in sp)) for k in ('scale', 'scale_y', 'left', 'top')})
