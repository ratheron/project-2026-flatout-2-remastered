#!/bin/bash
# upscales one film in pieces: intro.sh <name>  (in: src/<name>.avi, out: intro/<name>_up/part_*.mp4). A piece starts 4 frames early; those are dropped.
cd ~/fo2work/video; n=$1; I=$PWD/intro; O=$I/${n}_up; mkdir -p $O; L=$O/log.txt
T=$(ffmpeg -v error -i $I/$n.avi -an -vf fps=30 -f null -progress - - | grep '^frame=' | tail -1 | tr -dc 0-9); N=268; echo "$n $T frames $(date +%T)" >> $L
for ((s=0; s<T; s+=N)); do k=$(printf %05d $s); [ -f $O/part_$k.ok ] && continue
  while [ $(df --output=avail -m / | tail -1) -lt 2500 ]; do echo "disk full, waiting" >> $L; sleep 120; done
  a=$((s>=4 ? s-4 : 0)); d=$((s-a)); rm -rf $O/w $O/w.mkv
  ffmpeg -v error -y -i $I/$n.avi -an -vf "fps=30,select='between(n,$a,$((s+N-1)))',setpts=N/30/TB" -c:v ffv1 -r 30 $O/w.mkv
  ./seed.sh $O/w.mkv $O/w 1088 17 --chunk_size 136 >> $O/seed.log 2>&1
  p=$(dirname $(find $O/w -name "*.png" | head -1)); c=$(ls $p | wc -l)
  ffmpeg -v error -y -framerate 30 -pattern_type glob -i "$p/*.png" -vf "trim=start_frame=$d,setpts=N/30/TB,crop=1920:1088,format=yuv420p" -c:v libx264 -crf 6 -preset fast $O/part_$k.mp4 && touch $O/part_$k.ok
  echo "part $k $c frames $(date +%T)" >> $L; rm -rf $O/w $O/w.mkv
done
echo "ALLDONE $(date +%T)" >> $L
