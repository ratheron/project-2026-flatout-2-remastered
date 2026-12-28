#!/bin/bash
# cams.sh: finds the camera of every original track picture, in the order that worked (README.md): places all over the tracks, first try, once more with views from higher up for the wrong ones, then the fine fit.
cd ~/fo2work/menupart; R="bash run.sh"
$R bank.py $(cat layouts.txt); $R pose.py "z_*" "o_*" "e_*" "t_*" "r_*"
mkdir -p poses/weak; for i in $(python3 -c "
import json,glob
print(*[f[6:-5] for f in glob.glob('poses/?_*.json') if not json.load(open(f)).get('good')])"); do mv poses/$i.json poses/$i.jpg poses/weak/; done; rm -f poses/*.none
$R bank.py --high $(cat layouts.txt); $R pose.py "e_*" "o_*" "z_*" "t_*" "r_*"
$R polish.py; $R polish2.py $(python3 -c "
import json,glob,os
d={os.path.basename(f)[:-5]:json.load(open(f))['layout'] for f in glob.glob('poses/weak/?_*.json')+glob.glob('poses/?_*.json')}
print(*sorted(d,key=lambda i:d[i]))")      # still wrong after this: wide.py, family.py, around.py <id>, by hand
