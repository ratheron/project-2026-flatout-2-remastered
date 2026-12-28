"""Checks the unpacked menu parts against the game's own files, without the game.
check_parts.py <game files unpacked: data> <zoom_platform unpacked> <part folder> [<part folder> ...]
1. every level that a menu, a cup or a loading screen can name exists, and the empty ones cannot be reached
2. every picture of a part replaces one the game has (a wrong name would be dead weight), is whole, and has the same proportions
3. for each part alone and all together: every picture the menu scripts name is there, for every shape of screen"""
import sys, os, re, struct, itertools
from pathlib import Path
data, zoom, parts = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]; bad = []; warn = []
code = lambda p: re.sub(r'--.*', '', p.read_text('latin-1'))
low = lambda r: {str(p.relative_to(r)).replace('\\', '/').lower(): p for p in r.rglob('*') if p.is_file()}

def head(p):                                                                      # width, height, problem
    b = p.open('rb').read(148); n = p.stat().st_size
    if b[:4] == b'DDS ':
        h, w, _, _, mips = struct.unpack('<5I', b[12:32]); four = b[84:88]; bits = struct.unpack('<I', b[88:92])[0]; mips = max(1, mips); need = 128
        for m in range(mips):
            x, y = max(1, w >> m), max(1, h >> m)
            need += max(1, (x+3)//4)*max(1, (y+3)//4)*(8 if four == b'DXT1' else 16) if four[:3] == b'DXT' else x*y*bits//8
        return w, h, '' if n == need else f'{n} bytes, needs {need}'
    if p.suffix.lower() == '.tga':
        w, h, bits = struct.unpack('<HHB', b[12:17]); need = 18+b[0]+w*h*bits//8
        return w, h, '' if (b[2] == 10 and n > 18) or (b[2] == 2 and n >= need) else f'type {b[2]}, {n} bytes, needs {need}'
    return 0, 0, 'neither DDS nor TGA'

# 1. levels
for f in sorted(list(data.rglob('levels.bed'))+list(zoom.rglob('levels.bed'))):
    t = code(f); body = t[t.index('Levels'):]; k = [(int(m[1]), m.end()) for m in re.finditer(r'^\t\[(\d+)\]\s*=\s*\{', body, re.M)]
    full = {n for (n, a), e in zip(k, [a for _, a in k[1:]]+[len(body)]) if 'TrackType' in body[a:e] or 'Name' in body[a:e]}; empty = {n for n, _ in k}-full
    offered = {n for (n, a), e in zip(k, [a for _, a in k[1:]]+[len(body)]) if re.search(r'TrackType\s*=', body[a:e])}
    named = {}; s = data/'scripts/loadingscreens/loadingscreenlist.bed'
    for m in re.finditer(r'Image\s*=\s*"([^"]+)"\s*,\s*Level\s*=\s*(\d+)', code(s)): named[int(m[2])] = m[1]
    idx = {m[1]: int(m[2]) for c in list(data.rglob('*.bed'))+list(zoom.rglob('*.bed')) for m in re.finditer(r'^\s*(\w+)\s*=\s*(\d+)\s*,', code(c), re.M) if re.match(r'(Forest|Fields|Desert|Canal|City|Racing|Arena|Oval|Nascar|Stunt|Derby)', m[1])}
    cups = {m[1] for c in list(data.rglob('classes.bed'))+list(zoom.rglob('classes.bed')) for m in re.finditer(r'LevelIndex\.(\w+)', code(c))}
    lost = {c: idx.get(c) for c in cups if idx.get(c) in empty}
    print(f'{f.parent.name}/levels.bed: {len(full)} levels, empty numbers {sorted(empty)}; offered in the menus {len(offered)}, of them empty {sorted(offered & empty)}; loading pictures for empty levels {sorted(set(named) & empty)}; cups in empty levels {lost}; without an own loading picture {sorted(full-set(named))}')
    if offered & empty or lost: bad.append(f'{f}: an empty level can be reached')

# 2. the parts' own files
game = {}; [game.update(low(r)) for r in (data, zoom)]; files = []
stem = lambda n: n.rsplit('.', 1)[0]; have = {stem(n): p for n, p in game.items() if n.startswith('menu/') and n.endswith(('.dds', '.tga'))}
for part in parts:
    f = {n[5:] if n.startswith('data/') else n: p for n, p in low(part).items()}; files.append(f); n_ok = 0
    for n, p in f.items():
        if not (n.startswith('menu/') and n.count('/') == 1 and n.endswith(('.dds', '.tga'))): continue
        w, h, why = head(p)
        if why: bad.append(f'{part.name} {n}: {why}')
        if max(w, h) > 8192: bad.append(f'{part.name} {n}: {w}x{h} is too large')
        if stem(n) not in have: bad.append(f'{part.name} {n}: the game has no such picture'); continue
        a, b, _ = head(have[stem(n)])
        if a and b and abs((w/h)/(a/b)-1) > 0.01: warn.append(f'{part.name} {n}: {w}x{h}, the original {a}x{b}')
        n_ok += 1
    print(f'{part.name}: {n_ok} pictures replace one of the game')

# 3. what the scripts name
for n in range(len(parts)+1):
    for c in itertools.combinations(range(len(parts)), n):
        now = dict(game)
        for k in c: now.update(files[k])
        pics = {stem(x) for x in now if x.endswith(('.dds', '.tga'))}; miss = set(); count = 0
        for x, p in now.items():
            if not (x.startswith('scripts/') and x.endswith('.bed')): continue
            for m in re.finditer(r'"data/(menu/[\w/.-]+)\.(tga|dds|bed)"', code(p), re.I):
                y = m[1].lower(); count += 1
                if m[2].lower() == 'bed': ok = any(f'{d}{y.split("/", 1)[1]}.bed' in now for d in ('menu/', 'menu/16_9/', 'menu/16_10/', 'menu/21_9/'))
                else: ok = y in pics or any(y+s in pics for s in ('_169', '_219', '_1610', '_720'))
                if not ok: miss.add((x, y+'.'+m[2]))
        name = ' + '.join(parts[k].name for k in c) or "the game's own files"
        if not n: own = miss
        new = miss-own; print(f'{name}: {count} names in the scripts, {len(miss)} without a file, {len(new)} of them new'); [bad.append(f'{name}: {a} names {b}, which is missing') for a, b in sorted(new)]
    if not n: print('   missing in the game itself:', ', '.join(sorted({b for _, b in own})) or 'none')
print(f'\n{len(warn)} with other proportions'); print(*warn, sep='\n'); print(f'\n{len(bad)} problems'); print(*bad, sep='\n')
