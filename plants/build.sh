#!/bin/bash
# Builds the prototype of one forest layout into stage/<name> and packs it as mods archive <name>. usage: build.sh forest1/a density name [half]
# All pictures go into the textures folder of the layout, which the game searches before the one of the area: the other layouts keep theirs.
# Needs ready made: ht/*.dds (heights.py), tex/lawn.dds (grass_tex.py), tex/alpha_*.dds (sprites.py, then mips.py), tmp/ground_*.npz, tmp/grass_*.npz (grassmap.py)
. "$(dirname "$0")/env.sh"; set -e; L=$1; K=${2:-1}; T=stage/$3; N=${L//\//_}
[ -e $T ] && { echo "$T exists"; exit 1; }
O=src/data/data/tracks/forest/$L; WD=src/world/data/tracks/forest/$L; G=tmp/ground_$N.npz; H=$(ls ht/*.dds | xargs -n1 basename | sed 's/.dds//' | paste -sd,)
S=$T/data; mkdir -p $S/shader $S/tracks/forest/$L/textures $S/tracks/forest/$L/geometry $S/tracks/forest/$L/lighting tmp/t
GRASS="MEADOW 1,FOOT .70,TOP 1.58" py $REPO/shaders/make_sha.py $S/shader plants src/data | grep -v lines; py $CODE/shaderlib.py src/data/data/shader/shaderlib_pro.ini $S/shader/shaderlib_pro.ini
cp ht/*.dds tex/alpha_*.dds $S/tracks/forest/$L/textures/; cp tex/lawn.dds $S/tracks/forest/$L/textures/plants.dds
py $CODE/bump_materials.py $WD/geometry/track_geom.w32 $S/tracks/forest/$L/geometry/track_geom.w32 $H
py $CODE/treelight.py $WD/geometry/track_geom.w32 $WD/lighting/vertexcolors_w2.w32 $O/lighting/lightmap1_w2.dds $S/tracks/forest/$L/lighting/vertexcolors_w2.w32
py $CODE/lawn_w.py $O $G tmp/grass_$N.npz $O/lighting/lightmap1_w2.dds $S/tracks/forest/$L $K
powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w $CODE/pack.ps1)" -Stage "$(cygpath -w $WORK/$T)" -Out "$(cygpath -w $WORK/$3.bfs)"
