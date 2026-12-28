# two pictures of a track are often taken from almost the same place: looks for the first one's camera around the second one's (a bend with
# kerbs looks alike every few metres, so the camera can fit the road and still be wrong). beside.py <id> <other id> [radius m] [step m] -> poses2/<id>.json if it is better
import sys, json, itertools
from polish2 import *
i, o = sys.argv[1:3]; Rm = float(sys.argv[3]) if len(sys.argv) > 3 else 4; st = float(sys.argv[4]) if len(sys.argv) > 4 else 2; gpu.start()
j, k = [json.load(open(P2/f'{x}.json')) for x in (i, o)]; im = cv2.cvtColor(cv2.imread(str(R0/f'refs/{i}.jpg')), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
if w > 1280: im = cv2.resize(im, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
v = np.array([j['centre'][0]*w, j['centre'][1]*h, j['height']]); f = j['f']*w/j['w']; tr = track(j['layout']); mine, other = np.array(j['cam']), np.array(k['cam'])
print('now', j['check'], np.round(mine[3,:3], 1), 'other', np.round(other[3,:3], 1), flush=True); best = None
for turn in (mine[:3,:3], other[:3,:3]):
    for dx, dz in sorted(itertools.product(np.arange(-Rm, Rm+.1, st), repeat=2), key=lambda q: np.hypot(*q)):
        c = other.copy(); c[:3,:3] = turn; c[3,:3] += [dx, 0, dz]; b = go(im, tr, c, f, v, [False]*3, ((60, 96, 4), (36, 72, 3)))
        if best is None or value(b[4]) > value(best[4]): best = b; print('  ', dx, dz, best[4], np.round(best[1][3,:3], 1), flush=True)
b = go(im, tr, best[1], best[2], best[3], [True]*3, NEAR); b = b if b[0] > best[0]+0.02 else best; _, cam, f, v, q = b; print('=>', q, np.round(cam[3,:3], 2), 'value', round(value(q), 3), 'before', round(value(j['check']), 3))
rgb = draw(tr, cam, f, w, h, v, False)[0]; e = im.copy(); e[cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 80, 200) > 0] = (255, 0, 255); new = Image.fromarray(np.concatenate([im, rgb, e], 1).astype('u1')); new.save(f'beside_{i}.jpg', quality=88)
if value(q) > value(j['check'])+0.02 or '-f' in sys.argv:
    json.dump(dict(id=i, layout=j['layout'], cam=cam.tolist(), f=f, w=w, h=h, centre=[v[0]/w, v[1]/h], height=float(v[2]), check=q, good=good(dict(check=q)), hfov=float(np.degrees(2*np.arctan(w/2/f))), vfov=float(np.degrees(2*np.arctan(h/2/f))), roll=float(np.degrees(np.arcsin(np.clip(cam[0,1],-1,1)))), pitch=float(np.degrees(np.arcsin(cam[2,1])))), open(P2/f'{i}.json', 'w'), indent=1); new.save(P2/f'{i}.jpg', quality=88); print('written')
