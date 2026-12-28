#!/bin/bash
# Every car texture with SDXL (chosen for all cars after a comparison). SeedVR2 makes the picture SDXL paints over, its version is kept as well. Runs on the lab, in blocks of five cars, can be stopped and started again at any time: finished pictures are skipped.
#   nohup nice bash ~/fo2work/cars26/scripts/cars-all.sh > ~/fo2work/cars26/all.log 2>&1 &
#   ONLY="car_1-skin1 car_5-skin2" bash cars-all.sh     only these (with their damaged versions)
#   cars-all.sh plan       only says what is left to do and how long it takes
# Results: cars26/done/{seedvr2,sdxl}/<car>-<skin>.png (RGBA, 4096). Nothing is installed.
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1 MODELS="seedvr2 sdxl"; C=$HOME/fo2work/cars26; S=$C/scripts; cd ~/fo2work/gen; py="nice pixi run python"
need(){ # waits until that many MiB of the GPU are free (other jobs go first)
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do echo "waiting for $1 MiB on the GPU $(date +%H:%M)"; sleep 60; done; }
if [ "$1" = plan ]; then exec $py $S/plan.py plan; fi
$py $S/groups.py || exit 1
for b in $($py $S/plan.py blocks); do
  N=$($py $S/plan.py names $b); L=$($py $S/plan.py lead $b); [ -n "$N" ] || continue
  [ "$(df --output=avail -BG $C | tail -1 | tr -dc 0-9)" -ge 25 ] || { echo "less than 25 GB free on the disk, stopped"; exit 1; }      # a picture takes about 180 MB with all its steps
  echo "BLOCK $b: $(echo $N | wc -w) pictures $(date '+%d.%m. %H:%M')"
  need 20000; $py $S/look.py $L 2>&1 | grep -v Loading
  $py $S/prep.py $N
  need 23000; bash $S/sv.sh sv $N | grep -v joined
  need 15000; $py $S/sxall.py sx .65 .55 -- $N 2>&1 | grep "GB\|rror"
  need 3000;  $py $S/alpha.py $N > /dev/null
  $py $S/make.py $($py $S/plan.py clean $b) | cut -c1-200
  echo "BLOCKDONE $b $(date '+%d.%m. %H:%M')"
done
echo ALLDONE
