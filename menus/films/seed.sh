#!/bin/bash
# seed.sh <in dir or video> <out dir> <short side> <batch> [extra]
cd ~/fo2work/gen/seedvr2; i=$1; o=$2; r=$3; b=$4; shift 4
nice ~/.pixi/bin/pixi run --manifest-path ../pixi.toml python inference_cli.py $i --output $o --output_format png --model_dir ../models/seedvr2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution $r --batch_size $b --uniform_batch_size --temporal_overlap 3 --dit_offload_device cpu --vae_offload_device cpu --tensor_offload_device cpu --blocks_to_swap 20 --swap_io_components --vae_encode_tiled --vae_decode_tiled "$@"
