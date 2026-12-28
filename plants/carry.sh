#!/bin/bash
# grass and trees for several layouts of fields, racing and desert, one after another: a layout needs up to 7 GB of memory. usage: carry.sh area/layout ...   tmp/lay/<name>/good.txt marks a layout that keeps all rules
. "$(dirname "$0")/env.sh"; HT=$(ls ht/*.dds | xargs -n1 basename | sed 's/.dds//' | paste -sd,)
for l in "$@"; do N=${l#*/}; N=${N//\//_}; W=tmp/lay/$N; [ -e $W/good.txt ] && continue; mkdir -p $W
 py $CODE/prep.py $l $W $HT > $W/prep.log 2>&1 && bash $CODE/land.sh ${l%%/*} $l map cover plants > $W/land.log 2>&1 && py $CODE/tidy.py $W > $W/tidy.log 2>&1 || { echo "== $l failed, see $W/*.log"; continue; }
 a=$(py $CODE/check.py $l $W 2>&1 | grep "BAD\|GOOD"); echo "== $l $a"; [[ $a == *"ALL GOOD"* ]] && bash $CODE/trees2.sh $l && touch $W/good.txt; done
