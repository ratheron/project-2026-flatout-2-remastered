#!/bin/bash
# all track pictures: describe -> per block of 100 textures SDXL, SeedVR2, join. Can be started again, skips what exists.
export PATH=$HOME/.pixi/bin:$PATH
cd ~/fo2work/gen
export HF_HUB_OFFLINE=1
echo "describe $(date +%H:%M)"; nice pixi run python all_describe.py 2>&1 | grep -v "Loading" || exit 1
[ -f all/prompts.json ] || { echo NOPROMPTS; exit 1; }
for a in 0 100 200 300 400 500 600 700; do b=$((a+100))
  echo "block $a sdxl $(date +%H:%M)"; nice pixi run python all_run.py sdxl $a $b 2>&1 | grep -v "Loading"
  echo "block $a seedvr2 $(date +%H:%M)"; nice pixi run python all_run.py tiles $a $b
  for d in all/tiles/$(printf %04d $a)-*; do case $d in *_out) continue;; esac; [ -d $d ] || continue; s=${d##*_}
    [ "$(ls ${d}_out 2>/dev/null | wc -l)" -ge "$(ls $d | wc -l)" ] && continue
    (cd seedvr2 && nice pixi run --manifest-path ../pixi.toml python inference_cli.py ../$d --output ../${d}_out --output_format png --model_dir ../models/seedvr2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution $s --batch_size 1 --color_correction wavelet --vae_encode_tiled --vae_decode_tiled --dit_offload_device cpu --vae_offload_device cpu --cache_dit --cache_vae) 2>&1 | grep -i "error\|completed successfully"
  done
  nice pixi run python all_run.py join $a $b; echo "BLOCKDONE $a $(date +%H:%M)"
done
echo ALLDONE
