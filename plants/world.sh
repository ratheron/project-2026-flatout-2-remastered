#!/bin/bash
# the plants for the World update: shaders, pictures once per area, geometry per layout (hard links), then the archive. usage: world.sh out-folder archive-name layout...  (layout = forest/forest1/b; FIRST = name of the stage build.sh made for forest1/a)
. "$(dirname "$0")/env.sh"; set -e; OUT=$1; NAME=$2; shift 2; FIRST=${FIRST:-first}; mkdir -p $OUT/data/shader
for f in stage/$FIRST/data/shader/*; do cp -lf $f $OUT/data/shader/; done
for L in "$@"; do AREA=${L%%/*}; N=${L#*/}; N=${N//\//_}; W=tmp/lay/$N; O=$OUT/data/tracks/$L; T=$OUT/data/tracks/$AREA/textures; mkdir -p $O/geometry $O/lighting $T
 if [ $L = forest/forest1/a ]; then S=stage/$FIRST/data/tracks/$L; cp -lf $S/geometry/{track_geom.w32,track_bvh.gen,plant_vdb.gen} $W/plants/geometry/plant_geom.w32 $O/geometry/; cp -lf $W/plants/lighting/plantcolors_w2.w32 $S/lighting/sh_w2.ini $O/lighting/; cmp $S/lighting/vertexcolors_w2.w32 src/world/data/tracks/$L/lighting/vertexcolors_w2.w32
 elif [ $AREA != forest ]; then cp -lf $W/plants/geometry/* $W/trees2/geometry/track_geom.w32 $W/bvh2/geometry/track_bvh.gen $O/geometry/; cp -lf $W/plants/lighting/* $O/lighting/
 else cp -lf $W/plants/geometry/* $W/trees/geometry/track_geom.w32 $W/bvh/geometry/track_bvh.gen $O/geometry/; cp -lf $W/plants/lighting/* $O/lighting/; cmp $W/trees/lighting/vertexcolors_w2.w32 src/world/data/tracks/$L/lighting/vertexcolors_w2.w32; fi
 if [ $AREA = forest ]; then cp -lf stage/$FIRST/data/tracks/forest/forest1/a/textures/* $T/; else cp -lf tmp/pics_$AREA/*.dds $T/; fi
done
echo "$OUT: $(find $OUT -type f | wc -l) files, $(du -sm $OUT | cut -f1) MB"
powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w $CODE/pack.ps1)" -Stage "$(cygpath -w $(realpath $OUT))" -Out "$(cygpath -w $WORK/$NAME.bfs)"
