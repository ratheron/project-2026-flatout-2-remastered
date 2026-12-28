#!/bin/bash
# run.sh <script.py> <arguments>: runs a script of this folder on the PC with the graphics card. MENU_INTEL=1 run.sh ... draws on the processor's own graphics instead (polish2.py is as fast there).
cd ~/fo2work/menupart; ulimit -c 0; export HF_HUB_OFFLINE=1; [ -n "$MENU_INTEL" ] && export CUDA_VISIBLE_DEVICES= __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json OMP_NUM_THREADS=3
exec nice -n 15 ~/fo2work/gen/.pixi/envs/default/bin/python -u "$@"
