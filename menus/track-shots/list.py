"""Writes docs/track-shots.json, the shooting list of the menus' track pictures, from the cameras found.
list.py <refs/shots.json> <poses folder> <levels.bed>
Per shot: level (index in levels.bed), start place and weather where the level fixes them, camera (rows right, up,
forward, position), the same as x y z / yaw / pitch / roll, the original's vertical angle of view and the horizontal
one of the 21:9 picture taken from there, where the original was cut out (centre: how far the picture's middle lies right of
and below the camera's axis, in parts of the 21:9 width and of the height; height: how much it is stretched in height), how well
it fits the original (check: verify.py, near: near.py; fits: both good and looked at), and the files made from it."""
import json, math, re, sys, os
from pathlib import Path
shots, poses, bed = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3]).read_text('latin1')
near = json.load(open(poses/'near.json')) if (poses/'near.json').exists() else {}
LOOKED = {'z_ringoffire': True}      # by eye: it fits, but its fire leaves too few pieces to measure
STUNT = dict(highjump='HIGHJUMP', bowling='BOWLING', skijump='SKIJUMP', curling='CURLING', stoneskipping='STONESKIPPING', ringoffire='RINGOFFIRE', fieldgoal='FIELDGOAL', royalflush='BLACKDANNY', basketball='BASKETBALL', darts='DARTS', baseball='BASEBALL', soccer='SOCCER')
levels = {}
for m in re.finditer(r'\[(\d+)\] = \{(.*?)\n\t\}', bed.replace('\r', ''), re.S):
    g = lambda k: (re.search(k + r'\s*=\s*(.+?),?\s*(?:--.*)?$', m[2], re.M) or [None, None])[1]
    if g('StagePath') and int(m[1]) not in (58, 68): levels[int(m[1])] = dict(name=g('Name').strip('"'), stage=g('StagePath').split('"')[1].strip('/').lower(), stunt=(g('StuntType') or '').replace('STUNT_', ''), start=g('StartPosition'), weather=g('Weather'), icon=g('TrackIcon').strip('"'), image=g('TrackImage').strip('"'))
def level(i, layout):
    kind, n = i.split('_', 1); s = STUNT.get(n)
    for k, l in levels.items():
        if s and l['stunt'] == s: return k
        if n.startswith('stunt') and kind == 'e' and l['icon'] == 'track_images_' + n: return k
        if not l['stunt'] and layout and l['stage'] == layout: return k
def feeds(i, k):
    kind, n = i.split('_', 1); l = levels[k] if k else None
    if kind == 'z': return [f'loading_bg_{n}']
    if kind == 'o': return [f"single_player_track_images: {l['image']}", f"track_images, track_images_big: {l['icon']}"]
    return [{'e': f'{n}_bg', 't': f'bg_{n}', 'r': f'race_type_images, event_type_icons: {n}'}[kind]]
out, open_ = [], []
for i, s in shots.items():
    if i[:2] == 'zp': continue                       # the same place as z_, 4:3
    f = poses / f'{i}.json'; p = json.load(open(f)) if f.exists() else None
    if p: ok = LOOKED.get(i, bool(p.get('good')) and (near.get(i) is None or near[i] >= 0.4)); p['good'] = ok
    k = level(i, p['layout'] if p else s['layouts'][0] if len(s['layouts']) == 1 else None); e = dict(id=i, original=s['src'], level=k)
    if k: e['name'] = levels[k]['name']; e.update({x: int(levels[k][x]) for x in ('start', 'weather') if levels[k][x] is not None})
    e['for'] = feeds(i, k) if k or i[0] != 'o' else []
    if p:
        c = p['cam']; v = math.radians(p['vfov']); W = 5120 / 2160; q = p.get('centre', [0, 0])
        e.update(layout=p['layout'], fits=bool(p.get('good')), check=p.get('check'), near=near.get(i), position=[round(x, 3) for x in c[3][:3]], yaw=round(math.degrees(math.atan2(c[2][0], c[2][2])), 3), pitch=round(math.degrees(math.asin(max(-1, min(1, c[2][1])))), 3), roll=round(math.degrees(math.atan2(c[0][1], c[1][1])), 3), vfov=round(p['vfov'], 3), hfov_21_9=round(math.degrees(2 * math.atan(math.tan(v / 2) * W)), 3), centre=[round(-q[0] * p['w'] / p['h'] / W, 5) + 0.0, round(-q[1], 5) + 0.0], height=round(p.get('height', 1), 5), camera=[[round(x, 6) for x in r] for r in c])
    if not p or not p.get('good'): open_.append(i)
    out.append(e)
o = Path(__file__).resolve().parents[2] / 'docs/track-shots.json'
o.write_text('{\n "_": "Made by menus/track-shots/list.py. yaw 0 = +z, positive towards +x; pitch and roll in degrees; camera = rows right, up, forward, position.",\n "shots": [\n  ' + ',\n  '.join(json.dumps(e) for e in out) + '\n ]\n}\n', encoding='utf-8')
print(len(out), 'shots,', len(out) - len(open_), 'with a camera that fits, open:', *open_)
no = [e['id'] for e in out if not e['level']]; print('no level yet:', *no)
