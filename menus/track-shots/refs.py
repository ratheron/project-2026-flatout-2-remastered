# every original picture that shows a place on a track -> refs/<id>.png, and refs/shots.json (id, size, layouts to search)
import json, re, glob, os
from PIL import Image
M, Z = 'orig-data/data/menu/', 'orig-zoom/data/menu/'
AREA = {'canal':'canal','city':'city','desert':'desert','fields':'fields','forest':'forest','racing':'racing','oval':'nascar','arena':'arena','derby':'derby'}
STUNT = 'baseball basketball bowling curling darts fieldgoal highjump ringoffire royalflush skijump soccer stoneskipping'.split()
shots = {}
def add(i, im, layouts, src): im.convert('RGB').save(f'refs/{i}.png'); shots[i] = dict(size=im.size, layouts=layouts, src=src)
def layout(n):
    m = re.match(r'([a-z]+?)(\d)([abc]?)$', n)
    if n in STUNT: return ['stunt/stunt1/a', 'stunt/stunt2/a']
    a = AREA[m[1]]; t = 'nascar1' if m[1] == 'oval' else m[1] + m[2]
    return [f'{a}/{t}/{m[3] or "a"}']
for f in sorted(glob.glob(Z + 'loading_bg_*_219.tga')):
    n = os.path.basename(f)[11:-8]; add('z_' + n, Image.open(f), layout(n), 'zoom ' + os.path.basename(f))
    add('zp_' + n, Image.open(Z + f'loading_bg_{n}.tga'), layout(n), 'zoom 4:3')
    add('o_' + n, Image.open(M + f'loading_bg_{n}.tga'), layout(n), 'data loading_bg_' + n)
for i in range(1, 7): add(f'e_derby{i}', Image.open(M + f'derby{i}_bg.tga'), [f'derby/derby{i}/a'], f'derby{i}_bg'); add(f'e_dirt{i}', Image.open(M + f'dirt{i}_bg.tga'), [f'arena/arena{i}/a'], f'dirt{i}_bg')
for i in range(1, 4): add(f'e_oval{i}', Image.open(M + f'oval{i}_bg.tga'), [f'nascar/nascar1/{"abc"[i-1]}'], f'oval{i}_bg')
for i in range(1, 13): add(f'e_stunt{i}', Image.open(M + f'stunt{i}_bg.tga'), ['stunt/stunt1/a', 'stunt/stunt2/a'], f'stunt{i}_bg')
for n, a in dict(forest='forest', field='fields', desert='desert', canals='canal', city='city', racing='racing').items():
    ls = {'forest':['forest1','forest2'],'fields':['fields1','fields2'],'desert':['desert1'],'canal':['canal1'],'city':['city1','city2'],'racing':['racing1','racing2']}[a]
    add('t_' + n, Image.open(M + f'bg_{n}.tga'), [f'{a}/{l}/{c}' for l in ls for c in 'abc'], 'bg_' + n)
R = [('race_type_images1', 0, 'forest'), ('race_type_images1', 1, 'fields'), ('race_type_images2', 0, 'desert'), ('race_type_images2', 1, 'canal'), ('race_type_images3', 0, 'racing'), ('race_type_images3', 1, 'city')]
for f, k, a in R:
    im = Image.open(M + f + '.dds'); bg = im.convert('RGB').crop((0, 438 * k, 664, 438 * k + 438))
    ls = {'forest':['forest1','forest2'],'fields':['fields1','fields2'],'desert':['desert1'],'canal':['canal1'],'city':['city1','city2'],'racing':['racing1','racing2']}[a]
    add('r_' + a, bg, [f'{a}/{l}/{c}' for l in ls for c in 'abc'], f'{f} {k}')
json.dump(shots, open('refs/shots.json', 'w'), indent=1); print(len(shots))
