#!/bin/bash
# slrun.sh <track> <base> "<name>:<options with + between>" ...   variants of the close-up levels, looked at slanted like in the game
export PATH=$HOME/.pixi/bin:$PATH; cd ~/fo2work/world26/fdet; t=$1; b=$2; shift 2; N=""
for v in "$@"; do n=${v%%:*}; o=${v#*:}; nice -n 15 pixi run --manifest-path $HOME/fo2work/gen/pixi.toml python lawnfix.py $b $n $t small=1024 ${o//+/ } & N=$N,$n; done; wait
PYTHONPATH=~/repos/project-2026-flatout-2-remastered/python nice -n 15 ~/repos/project-2026-flatout-2-remastered/.pixi/envs/default/bin/python slant.py $t 16 today,h6$N out/sl-$t.png; echo finished
