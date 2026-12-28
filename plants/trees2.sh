#!/bin/bash
# fuller trees and bushes for a layout of fields, racing or desert (broadtrees.py) and their boxes. Needs ground.npz of prep.py. usage: trees2.sh area/layout [amount]  -> tmp/lay/<name>/{trees2,bvh2}/geometry
. "$(dirname "$0")/env.sh"; set -e; L=$1; A=${L%%/*}; N=${L#*/}; N=${N//\//_}; W=tmp/lay/$N; O=src/data/data/tracks/$L; D=src/world/data/tracks/$L; rm -rf "${W:?}"/{tbase,trees2,bvh2}; mkdir -p $W/tbase $W/bvh2/geometry $W/trees2 tmp/pics_$A
cp -r $O/data $D/geometry $D/lighting $W/tbase/; cp -r $O/data $D/lighting $W/trees2/; T=src/world/data/tracks/$A
case $A in fields) R=sdm_road_medium;; racing) R=sdm_road_center,sdm_road_edge;; desert) R=sdm_road_x,sdm_road_tarmac; export BUSH=${BUSH:-1.5,2,.80};; esac
for f in tree bush; do [ -s tmp/pics_$A/alpha_${f}branch.dds ] || py $CODE/mark.py $T/textures/alpha_${f}branch.dds tmp/pics_$A/alpha_${f}branch.dds; done      # the mark for the shader
P=boughs; [ $A = desert ] && P=bare; py $CODE/broadtrees.py $W/tbase $W/ground.npz $W/trees2 $R $P ${2:-1}; py $CODE/boxes.py $O $W/trees2 $W/bvh2
