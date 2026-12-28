#!/bin/bash
# plants and other cut-outs, drawn on a plain ground and cut out again; after run-all.sh, never beside it
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1; cd ~/fo2work/gen
nice pixi run python plants_b.py gen 2>&1 | grep --line-buffered -v "Loading\|deprec"
nice pixi run python plants_b.py key 2>&1 | grep --line-buffered -v "deprec"; echo PLANTSDONE
