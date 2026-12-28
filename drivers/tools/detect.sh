#!/bin/bash
# detect.sh <driver...>: face points and hair masks of the pictures (MediaPipe on the lab) -> tools/cache/lm.json, tools/cache/masks
cd "$(dirname "$0")/.."; H=${FO2_LAB:-gpu-pc}; PY=${PYTHON:-python}
for n in "$@"; do
  $PY -c "
from PIL import Image; import sys
i=Image.open('$n/body_front.png').convert('RGB'); s=i.width/1254; c=i.crop([int(v*s) for v in (497,0,757,260)]).resize((1040,1040),3); c.save('tools/cache/$n-face.png')"
  for v in front 34 left back; do scp -q $n/head_$v.png $H:fo2work/face/in/${n}_$v.png; done; scp -q tools/cache/$n-face.png $H:fo2work/face/in/${n}_body.png
done
ssh $H "cd ~/fo2work/face; export CUDA_VISIBLE_DEVICES=; venv/bin/python lm.py 2>&1 | grep 'nose\|no face'; for n in $*; do venv/bin/python seg.py \"\${n}_[fl3b][!o]*.png\" 2>&1 | grep 'True'; venv/bin/python seg.py \"\${n}_back.png\" 2>&1 | grep 'True'; done"
scp -q $H:fo2work/face/lm.json tools/cache/lm.json; mkdir -p tools/cache/masks; for n in "$@"; do scp -q "$H:fo2work/face/out/${n}_*" tools/cache/masks/; done
