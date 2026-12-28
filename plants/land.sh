#!/bin/bash
# draft of one layout outside the forest: grass map, cover map, meadow with its own sheet; trees and everything else stay. usage: land.sh fields|racing|desert layout(fields/fields1/a) [step ...]
. "$(dirname "$0")/env.sh"; A=$1; L=$2; N=${L#*/}; N=${N//\//_}; W=tmp/lay/$N; O=src/data/data/tracks/$L; shift 2; ST=${*:-map cover plants}; export LAYDIR=$W; set -e; SH=tmp/lab/sheet_$A.png;
case $A in
fields) export KINDS=terrain_forest:1,terrain_field:1,terrain_sand:1,sdm_side_forest:2,sdm_side_forest_ditch:2,ditch_start:1,ditch_middle:1,sdm_bank_erosion_start:1,sdm_bank_erosion_middle:1; export SOFT=${KINDS//:[12]/} ROADS=sdm_road_medium OTHER=shrub:.10,daisies:.10,buttercups:.10 STRAW=1.22,.98,.50 FITD=.45 MIX=.98,1.04,.50,1.10,1.00,.42,1.0 LEVEL=.94,.66,.42;;
racing) SH=tmp/lab/sheet32.png; export KINDS=sdm_sand:2,sdm_curb:2,dm_mountain_low:1,dm_mountain_medium:1,dm_mountain_grass:1; export SOFT=${KINDS//:[12]/} ROADS=sdm_road_center,sdm_road_edge OTHER=daisies:.12,buttercups:.16,"low parsley":.04 MOWN=9,.135,84 TALLER=.8 LEVEL=.96,.62,.42 STRAW=1.10,1.02,.55 FITD=.4;;
desert) export BREAK=1.7 KINDS=sdm_terrain_x:1,dm_terrain_sand_side:2,sdm_side_gorge:2; export SOFT=${KINDS//:[12]/} ROADS=sdm_road_x,sdm_road_tarmac OTHER=shrub:.35,"bare shrub":.8,"cow parsley":0 STRAW=1.18,1.00,.62 FITD=.40 MIX=1.02,1.02,.62,1.12,1.00,.56,1.0 LEVEL=.92,.80,.42 OWN=1.35,1.02,1.5 MEADOWS=.60;;
esac
for s in $ST; do case $s in
map) py $CODE/grassmap.py $O $W/ground.npz src/world/data/tracks/$A/textures $W/grass.npz > $W/map.log 2>&1 || { tail -4 $W/map.log; exit 1; }; tail -1 $W/map.log | cut -c1-250;;
cover) py $CODE/cover.py $A $O $W/ground.npz $W/grass.npz $W/lightfit.npy $W/cover.npz tmp/cover_$A.png | cut -c1-900;;
plants) env COVER=$W/cover.npz MEADOW=${MEADOWS:-1} VIEWCAP=${CAP:-74000} LONGER=1.0 WILD=1.0 GREEN=.45 LIFT=1.4 OWN=${OWN:-.95,1.02,1.17} OWN2=1.16,1,1 FIT=.25 FIT2=.65 KEEP=10,3.8,.7,.25,.12 BIG=1.5 DIM=.15 RED=.04 ROUTES=22,40 TUFT=.70,1.58,.10,1,.08 SHADE=.06 nice -n 15 ${PYTHON:-python} -B $CODE/lawn_w.py $O $W/ground.npz $W/grass.npz $O/lighting/lightmap1_w2.dds $W/plants 2.3 $SH src/data/data/tracks/$A/textures/plants.dds > $W/plants.log 2>&1 || { tail -6 $W/plants.log; exit 1; }; grep "in one view\|new kinds\|too bright\|size lines\|mark in" $W/plants.log | cut -c1-420; tail -1 $W/plants.log | cut -c1-200;;
esac; done
