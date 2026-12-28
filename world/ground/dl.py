from huggingface_hub import snapshot_download as d, hf_hub_download as f
for x in ("seedvr2_ema_7b_sharp_fp16.safetensors","ema_vae_fp16.safetensors"): print(f("numz/SeedVR2_comfyUI", x, local_dir="models/seedvr2"), flush=True)
print(d("SG161222/RealVisXL_V5.0", local_dir="models/realvis", allow_patterns=["*.json","*.txt","*/*.fp16.safetensors"]), flush=True)
print(d("xinsir/controlnet-tile-sdxl-1.0", local_dir="models/cn-tile", allow_patterns=["config.json","diffusion_pytorch_model.safetensors"]), flush=True)
if "menus" in __import__("sys").argv:                                # only for menus/start: dl.py menus
    for x in ("config_promax.json","diffusion_pytorch_model_promax.safetensors"): print(f("xinsir/controlnet-union-sdxl-1.0", x, local_dir="../menu26/models/cn-union"), flush=True)
print(d("madebyollin/sdxl-vae-fp16-fix", local_dir="models/vae-fix", allow_patterns=["config.json","diffusion_pytorch_model.safetensors"]), flush=True)
print(d("Qwen/Qwen3-VL-8B-Instruct", local_dir="models/qwen3vl", allow_patterns=["*.json","*.txt","*.safetensors"]), flush=True)
