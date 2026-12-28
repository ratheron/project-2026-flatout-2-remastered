#!/bin/bash
# last step for every layout: no plant of the original brighter than the grass beside it, soft feet, nothing hanging in the air on slopes. Reads and writes the package folder. usage: light.sh package-folder layout ...
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"; set -e; OUT=$1; shift
for l in "$@"; do A=${l%%/*}; N=${l#*/}; N=${N//\//_}; T=$OUT/data/tracks/$A/textures; O=$OUT/data/tracks/$l; W=tmp/light; mkdir -p $W/$A
 [ -s $W/$A/plants.dds ] || { py "$CODE/feet.py" picture $T/plants.dds $W/$A/plants.dds; cp --remove-destination $W/$A/plants.dds $T/; }
 if [ $A = desert ] && [ ! -s $W/$A/alpha_bushbranch.dds ]; then S=src/data/data/tracks/desert/textures      # the two pale shrubs of the desert: cards, leaf sprites, far picture
  py "$CODE/tone.py" $T/alpha_bushbranch.dds $W/$A/alpha_bushbranch.dds 0:.80 1:.76; py "$CODE/tone.py" $S/alpha_bushsprite.dds $W/$A/alpha_bushsprite.dds 0:.78 1:.75; py "$CODE/tone.py" $S/alpha_bushlod.dds $W/$A/alpha_bushlod.dds 0:.92 1:.88; cp --remove-destination $W/$A/alpha_bush*.dds $T/; fi
 RIPE=; [ $A = fields ] && RIPE=2; export RIPE; py "$CODE/feet.py" place $O tmp/lay/$N/ground.npz $W/$l; py "$CODE/glow.py" $W/$l $T/plants.dds $W/$l | tail -1
 cp --remove-destination $W/$l/geometry/plant_geom.w32 $O/geometry/; cp --remove-destination $W/$l/lighting/plantcolors_w2.w32 $O/lighting/; done
