#!/bin/bash
# second try for pictures the first run got wrong (rework.json); after run-all.sh, never beside it
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1; cd ~/fo2work/gen
nice pixi run python redo.py gen "$@" 2>&1 | grep -v Loading
nice pixi run python redo.py white
[ -n "$1" ] || (cd seedvr2 && nice pixi run --manifest-path ../pixi.toml python inference_cli.py ../all/redo/seedin --output ../all/redo/seedout --output_format png --model_dir ../models/seedvr2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution 2304 --batch_size 1 --color_correction wavelet --vae_encode_tiled --vae_decode_tiled --dit_offload_device cpu --vae_offload_device cpu --blocks_to_swap 24 --swap_io_components --cache_dit --cache_vae 2>&1 | grep -i "error\|completed\|memory" | tail -5)
nice pixi run python redo.py key; echo REDODONE
