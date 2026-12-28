#!/bin/bash
# sv.sh <png in> <png out> <canvas width shown to SeedVR2> [blocks to swap]
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1; M=~/fo2work/menu26; i=$(realpath $1); o=$(realpath -m $2); w=$3; sw=${4:-30}; d=$M/out/svt_$(echo "$o$w" | md5sum | cut -c1-8); py="pixi run --manifest-path $HOME/fo2work/gen/pixi.toml python"
$py $M/scripts/sv.py cut $i $d $w || exit 1; rm -rf ${d}_out; W=$(cd $M/out && $py -c "from PIL import Image;Image.MAX_IMAGE_PIXELS=None;print(round(640*Image.open('$i').size[0]/$w))")
x=""; [ $sw -gt 0 ] && x="--blocks_to_swap $sw --swap_io_components"
cd ~/fo2work/gen/seedvr2 && $py inference_cli.py $d --output ${d}_out --output_format png --model_dir ../models/seedvr2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution $W --batch_size 1 --color_correction wavelet --vae_encode_tiled --vae_decode_tiled --dit_offload_device cpu --vae_offload_device cpu --cache_dit --cache_vae $x 2>&1 | grep -i "error\|completed\|peak\|VRAM" | tail -8
$py $M/scripts/sv.py join ${d}_out $i $o $w && rm -rf $d ${d}_out
