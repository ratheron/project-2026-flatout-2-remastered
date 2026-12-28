# sv.sh <outdir under cars26> name...   : SeedVR2 for the given textures (tiles -> model -> join), skips what exists.
# Every batch gets tile folders of its own (tag from the names and the age of their de-blocked versions), so nothing has to be cleaned up in between.
export PATH=$HOME/.pixi/bin:$PATH HF_HUB_OFFLINE=1; cd ~/fo2work/gen; o=$1; shift; C=../cars26; tag=$( (echo "$@"; for n in "$@"; do stat -c "%n %Y" $C/pre/$n.png 2>/dev/null; done) | md5sum | cut -c1-8)
nice pixi run python $C/scripts/sv.py tiles $o $tag "$@" || exit 1
for d in $C/$o/tiles_${tag}_*; do case $d in *_out) continue;; esac; [ -d $d ] || continue; s=${d##*_}
  [ "$(ls ${d}_out 2>/dev/null | wc -l)" -ge "$(ls $d | wc -l)" ] && continue
  t0=$(date +%s); (cd seedvr2 && nice pixi run --manifest-path ../pixi.toml python inference_cli.py ../$d --output ../${d}_out --output_format png --model_dir ../models/seedvr2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution $s --batch_size 1 --color_correction wavelet --vae_encode_tiled --vae_decode_tiled --dit_offload_device cpu --vae_offload_device cpu --cache_dit --cache_vae) 2>&1 | grep -i "error\|completed successfully"
  echo "$(ls $d | wc -l) tiles in $(( $(date +%s)-t0 )) s"
done
nice pixi run python $C/scripts/sv.py join $o $tag "$@"; echo SVDONE
