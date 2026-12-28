#!/bin/bash
# Second round for the start and loading screen (4K Menus 1.1.2): real wheels, sharp stands, one sharpness all over.
# The scripts lie in ~/fo2work/menu26/scripts beside those of the first round. In: out/generic6_bg/T3_pre2.png (first round, before its last step) and T2_rep.png.
# Needs Blender 5 for the wheels. The seeds are the ones we picked by eye.
cd ~/fo2work/menu26; export PATH=$HOME/.pixi/bin:$PATH; py="nice -n 15 pixi run --manifest-path $HOME/fo2work/gen/pixi.toml python"; set -e
O=out/fix; G=out/generic6_bg; mkdir -p $O; cp -n $G/T2_scat_mask.png $G/T2_scat_mask_old.png
# box of 320 canvas px, 4 px each; centre of the rim, tyre radius, tilt, direction of the axis, width, roll, seed
w(){ nice -n 15 blender -b -P scripts/wheel.py -- $PWD/$O/w$1.png 320 4 "${@:2}"; }
w A 166 165 126 27 0 .64 10 1; w B 128 151 95 52 -110 .84 25 2; w C 183 156 114 38 0 .66 40 3
$py scripts/place.py $G/T3_pre2.png $O/placed.png $O                                                              # into the scene, light of the old wheels
$py scripts/fix.py $O/placed.png P2 wA=.32/.7/.8/1,wB=.34/.7/.8/1,wC=.32/.7/.8/1,car=.36/.75/.85/1 1,2              # SDXL over wheels and cars
$py scripts/fix.py $O/placed.png P3 cL=.5/.55/.7/2,cM=.46/.6/.75/2,cN=.5/.55/.7/2,cO=.46/.55/.7/2 1,2,3             # stands, without the parts in front of them
$py scripts/clean.py $O/placed.png $O/b.png; bash scripts/sv.sh $O/b.png $O/b_sv.png 2560 32; $py scripts/mix.py $O/b.png $O/b_sv.png $O/m.png
SHARP=1 $py scripts/scatter.py place $O/m.png $O/s.png; cp $O/s_mask.png $G/T2_scat_mask.png                         # the flying parts again, not blurred
$py scripts/spots.py $O/s.png F2 "parts*" 1; $py scripts/spots.py apply $O/s.png $O/t.png F2 partsA=1,partsB=1,partsC=1,partsD=1,partsE=1
$py scripts/finish.py $O/t.png generic6_bg T4 grain=1.4 sharp=0
