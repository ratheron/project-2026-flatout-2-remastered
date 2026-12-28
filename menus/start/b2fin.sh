#!/bin/bash
# last steps of B2: common sharpness, marks, cabin with and without the driver, flying parts, sparks, grain and the game's graphics. usage: b2fin.sh <driver seed> <sv share>
cd ~/fo2work/menu26; export PATH=$HOME/.pixi/bin:$PATH; py="nice pixi run --manifest-path $HOME/fo2work/gen/pixi.toml python"; B=out/orig2006_bg
$py -c "
from PIL import Image; import sys
a=Image.open('$B/P3b.png').convert('RGB'); b=Image.open('$B/P3sv.png').convert('RGB'); Image.blend(a,b,float(sys.argv[1])).save('$B/P3m.png',compress_level=1)" $2
$py scripts/b2post.py marks $B/P3m.png $B/O2x.png $B/P4a.png
$py -c "
import numpy as np; from PIL import Image; from scipy.ndimage import gaussian_filter as gf      # light step at the old seam taken out of the template of the strip
a=np.asarray(Image.open('$B/P4a.png').convert('RGB')).astype(np.float32); b=a[1400:,300:1960].copy(); x=np.arange(300,1960); w=np.exp(-((x-1110)/170.)**2)[None,:,None]; s=np.dstack([gf(b[...,k],(26,110)) for k in range(3)]); l=np.dstack([gf(b[...,k],(26,14)) for k in range(3)]); a[1400:,300:1960]=np.clip(b*(1+(s/np.maximum(l,4)-1)*w),0,255); Image.fromarray(a.astype(np.uint8)).save('$B/P4g.png',compress_level=1)"
[ -s out/b2/sm_seam_s1.png ] || $py scripts/reg.py $B/P4g.png sm seam 1 < /dev/null
$py scripts/compose.py $B/P4a.png $B/P4.png 60 out/b2/sm_seam_s1.png:seam:640,1700,820,1620,1060,1580,1180,1620,1300,1690,1330,1800,1250,2000,1190,2300,640,2300:80
$py scripts/jcab.py prep $B/P4.png src/jason_seat.png src/jason_wheel.png out/b2/cab_in.png; $py scripts/jcab.py prep $B/P4.png - src/jason_wheel.png out/b2/cab_nod_in.png
rm -f out/b2/cab_s*.png out/b2/cab_nod_s*.png; $py scripts/jcab.py paint out/b2/cab_in.png out/b2/cab $1 .22 .85 < /dev/null; $py scripts/jcab.py paint out/b2/cab_nod_in.png out/b2/cab_nod 1 .42 .6 < /dev/null
s=${1%%,*}; for q in "cab_s$s B2" "cab_nod_s1 B2_nodriver"; do set -- $q
 $py scripts/jcab.py back $B/P4.png out/b2/$1.png $B/P5_$2.png; $py scripts/scatter.py place $B/P5_$2.png $B/P6_$2.png 5 scatter_b2.json | tail -1; $py scripts/b2post.py sparks $B/P6_$2.png $B/P7_$2.png; $py scripts/finish.py $B/P7_$2.png next_race_bg $2 grain=2.2 sharp=.35 contrast=.04 gain=1.04 gamma=.94 | tail -1; done; echo FIN
