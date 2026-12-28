#!/bin/bash
# run.sh <script.py> <args..>: runs a script of this folder on the PC with the graphics card. DEV=cpu run.sh ... for the finishing steps that need no card.
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GPUCAP=${GPUCAP:-20000}; [ "$DEV" = cpu ] && export CUDA_VISIBLE_DEVICES=
cd ~/fo2work/world26; exec nice -n 15 pixi run --manifest-path ~/fo2work/gen/pixi.toml python "$@"
