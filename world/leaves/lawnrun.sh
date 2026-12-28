#!/bin/bash
# lawnrun.sh <from> <to> "<nascar options>" "<stunt options>" "<arena options>": three grounds side by side, measure, sheets
export PATH=$HOME/.pixi/bin:$PATH; cd ~/fo2work/world26/fdet; R="nice -n 15 pixi run --manifest-path $HOME/fo2work/gen/pixi.toml python"
$R lawnfix.py $1 $2 nascar $3 & $R lawnfix.py $1 $2 stunt $4 & $R lawnfix.py $1 $2 arena $5 & wait
$R lawnstd.py $2 | cut -d"|" -f1,3; $R lawnsee.py out/lawn new $2 | grep -o "^[a-z]*\|seams.*"; echo finished
