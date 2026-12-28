#!/bin/bash
# one forest layout with the approved recipe: grass map, meadow, trees, boxes. usage: layout.sh forest/forest1/b [step ...]   -> tmp/lay/<name>/{grass.npz,plants,trees,bvh}
. "$(dirname "$0")/env.sh"; L=$1; N=${L#*/}; N=${N//\//_}; W=tmp/lay/$N; O=src/data/data/tracks/$L; shift; ST=${*:-map plants trees boxes}; export LAYDIR=$W; set -e
AREA=${L%%/*};
for s in $ST; do case $s in
map) py $CODE/grassmap.py $O $W/ground.npz src/world/data/tracks/$AREA/textures $W/grass.npz > $W/map.log; tail -1 $W/map.log | cut -c1-200;;
plants) env MEADOW=1 VIEWCAP=74000 LONGER=1.0 WILD=1.0 GREEN=.45 LEVEL=.94,.62,.42 LIFT=1.4 OWN=.95,1.02,1.17 OWN2=1.16,1,1 FIT=.12 FIT2=.65 TONED="${TONED:-}" KEEP=10,3.8,.7,.25,.12 BIG=1.5 DIM=.15 RED=.04 ROUTES=22,40 TUFT=.70,1.58,.10,1,.08 SHADE=.06 nice -n 15 ${PYTHON:-python} -B $CODE/lawn_w.py $O $W/ground.npz $W/grass.npz $O/lighting/lightmap1_w2.dds $W/plants 2.3 ${SHEET2:-tmp/lab/sheet32.png} src/data/data/tracks/$AREA/textures/plants.dds > $W/plants.log 2>&1 || { tail -5 $W/plants.log; exit 1; }; tail -2 $W/plants.log | cut -c1-300;;
trees) mkdir -p $W/trees; cp -r $W/base/lighting $W/base/data $W/trees/; FAR=${FARTREES:-1.8} SIDES=1.0 GAIN=1 PINES=1 nice -n 15 ${PYTHON:-python} -B $CODE/bigtrees.py $W/base $W/ground.npz $O/lighting/lightmap1_w2.dds $W/trees 1.0 > $W/trees.log 2>&1 || { tail -5 $W/trees.log; exit 1; }; tail -1 $W/trees.log | cut -c1-300;;
boxes) mkdir -p $W/bvh/geometry; py $CODE/boxes.py $O $W/trees $W/bvh > $W/boxes.log; tail -2 $W/boxes.log | cut -c1-250;;
esac; done
