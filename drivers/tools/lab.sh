#!/bin/bash
# lab.sh <driver...>: hair mattes and surface normals on the lab (GPU) -> tools/cache/maps (after detect.sh)
cd "$(dirname "$0")/.."; H=${FO2_LAB:-gpu-pc}; mkdir -p tools/cache/maps; scp -q tools/lab_maps.py $H:fo2work/face/
A=""; B=""; for n in "$@"; do for v in ${HEADS-front 34 left back low}; do [ -f $n/head_$v.png ] && { scp -q $n/head_$v.png $H:fo2work/face/in/${n}_$v.png; A="$A ${n}_$v"; }; done; for v in ${BODIES-front left back}; do scp -q $n/body_$v.png $H:fo2work/face/in/${n}_body_$v.png; B="$B ${n}_body_$v"; done; done
ssh $H "cd ~/fo2work/face; export CUDA_VISIBLE_DEVICES=; venv/bin/python lm.py > lm.log 2>&1; for f in $A; do venv/bin/python seg.py \$f.png 2>/dev/null | grep True; done"
scp -q $H:fo2work/face/lm.json tools/cache/lm.json; for f in $A; do scp -q "$H:fo2work/face/out/${f}_*.png" tools/cache/masks/; done
ssh $H "cd ~/fo2work/face; export PATH=\$HOME/.pixi/bin:\$PATH; nice pixi run --manifest-path ../gen/pixi.toml python lab_maps.py matte $A 2>&1 | tail -30; nice pixi run --manifest-path ../gen/pixi.toml python lab_maps.py normal $A $B 2>&1 | tail -40"
for f in $A; do scp -q $H:fo2work/face/out/${f}_matte.png $H:fo2work/face/out/${f}_normal.npy tools/cache/maps/; done; for f in $B; do scp -q $H:fo2work/face/out/${f}_normal.npy tools/cache/maps/; done
