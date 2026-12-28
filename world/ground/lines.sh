#!/bin/bash
# pictures whose light and dark lines (alpha) need a run of their own; after run-all.sh, never beside it
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1
cd ~/fo2work/gen
nice pixi run python lines.py prep
nice pixi run python lines.py sdxl 2>&1 | grep -v Loading
for d in lines/alpha_[0-9]*; do case $d in *_out) continue;; esac
 (cd seedvr2 && nice pixi run --manifest-path ../pixi.toml python inference_cli.py ../$d --output ../${d}_out --output_format png --model_dir ../models/seedvr2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution ${d##*_} --batch_size 1 --color_correction wavelet --vae_encode_tiled --vae_decode_tiled --dit_offload_device cpu --vae_offload_device cpu --cache_dit --cache_vae) 2>&1 | grep -i "error\|completed successfully"; done
nice pixi run python lines.py join; echo LINESDONE
