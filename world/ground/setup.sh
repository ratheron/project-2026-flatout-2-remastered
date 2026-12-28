#!/bin/bash
# setup.sh: on the PC with the graphics card (24 GB or more, Linux). Python environment (pixi.toml here), SeedVR2 and all models, in ~/fo2work/gen. About 45 GB.
set -e; export PATH=$HOME/.pixi/bin:$PATH; cd ~/fo2work/gen
[ -d seedvr2 ] || { git clone -q https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler seedvr2; git -C seedvr2 checkout -q f7362118d67db1045f4374428a0f5c814c7d0b7a; }
pixi install; pixi run python dl.py                                # SeedVR2 7B sharp, RealVisXL 5.0, the tile ControlNet, the repaired SDXL VAE, Qwen3-VL-8B
# SeedVR2 ships two small text embeddings as pickle files. We load no pickles: emb.py copies the numbers out, and the loader takes those.
pixi run python emb.py
sed -i -E "s/torch\.load\(os\.path\.join\(script_directory, '(pos|neg)_emb\.pt'\), weights_only=True\)/__import__('safetensors.torch').torch.load_file(os.path.join(script_directory, '\1_emb.safetensors'))['emb']/" seedvr2/src/core/generation_utils.py
grep -c "_emb.safetensors" seedvr2/src/core/generation_utils.py    # 2
