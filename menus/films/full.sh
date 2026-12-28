#!/bin/bash
# the two parts of the film behind the main menu (the flag at the start, then the cars), enlarged with SeedVR2
cd ~/fo2work/video
./seed.sh $PWD/full/flag.mkv $PWD/full/flag_out 1440 17 --chunk_size 136
./seed.sh $PWD/full/main.mkv $PWD/full/main_out 1440 17 --chunk_size 340
echo ALLDONE
