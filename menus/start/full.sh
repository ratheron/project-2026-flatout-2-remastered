#!/bin/bash
# full.sh <picture> <global png> <name> [car mid full strength] [seed]: enlargement (SDXL) and last sharpening (SeedVR2) in one turn, about 6 minutes. Finished steps are skipped.
export PATH=$HOME/.pixi/bin:$PATH; cd ~/fo2work/menu26; n=$1; g=$2; v=$3; a=${4:-.4}; b=${5:-.4}; c=${6:-.3}; s=${7:-1}
[ -f out/$n/${v}_full.png ] || pixi run --manifest-path ~/fo2work/gen/pixi.toml python scripts/refine.py $n "$g" $v $a $b $c $s || exit 1
[ -f out/$n/${v}_sv.png ] || bash scripts/sv.sh out/$n/${v}_full.png out/$n/${v}_sv.png 2560 32
[ -f out/$n/${v}_sv.png ]
