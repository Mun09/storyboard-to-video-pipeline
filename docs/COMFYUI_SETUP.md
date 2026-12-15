# Local GPU & ComfyUI Setup Guide (8 GB+ VRAM)

You do **not** need a GPU or ComfyUI to run `s2v demo`, `s2v assemble` (on existing clips/images), `s2v audit-audio`, or CPU `s2v upscale --backend ffmpeg`.

To generate new AI motion/lip-sync clips and run GPU Real-ESRGAN 1080p upscaling, follow this checklist.

## 1. Hardware Requirements
- **Minimum**: NVIDIA GPU with **8 GB VRAM** (tested on RTX 5060 Laptop 8 GB), 16 GB+ system RAM, 30 GB+ free SSD space.
- **Software**: Python 3.10–3.12, FFmpeg (with `soxr` support — standard in Gyan/BtbN Windows builds and Ubuntu/macOS Homebrew builds), ComfyUI Portable or standalone.

## 2. Install ComfyUI & Required Custom Nodes
1. Download ComfyUI (Windows Portable or Git clone from [comfyanonymous/ComfyUI](https://github.com/comfyanonymous/ComfyUI)).
2. Install the GGUF loader custom node into `ComfyUI/custom_nodes/`:
   - `ComfyUI-GGUF` (provides `UnetLoaderGGUF` for running Wan 2.2 14B Q4_K_M on 8 GB VRAM).

## 3. Recommended Models & Folder Placement

Place each downloaded model in the corresponding `ComfyUI/models/` folder:

| Purpose | Recommended Model File | ComfyUI Folder |
|---|---|---|
| Wan 2.2 I2V High Noise (8 GB VRAM) | `Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf` | `models/unet/` |
| Wan 2.2 I2V Low Noise (8 GB VRAM) | `Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf` | `models/unet/` |
| LightX2V 4-Step LoRA (High) | `wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` | `models/loras/` |
| LightX2V 4-Step LoRA (Low) | `wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` | `models/loras/` |
| Text Encoder | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `models/text_encoders/` |
| Video VAE | `wan_2.1_vae.safetensors` | `models/vae/` |
| 1080p AI Upscaler | `RealESRGAN_x4plus.pth` | `models/upscale_models/` |

## 4. Verify ComfyUI Connection
Start ComfyUI (`http://127.0.0.1:8188`), then run:

```bash
s2v doctor --comfyui-url http://127.0.0.1:8188
```

If you run ComfyUI on a separate GPU laptop on your LAN, point `comfyui.url` in `project.yaml` to that machine (e.g., `http://192.168.x.x:8188` or via SSH tunnel `ssh -L 8188:127.0.0.1:8188 gpu-host`).

## 5. GPU Upscaling Dependencies (Optional)
If running `s2v upscale --backend realesrgan` directly in your Python environment:

```bash
pip install -r requirements-gpu.txt
s2v upscale output/master_540p.mp4 output/final_1080p.mp4 \
  --backend realesrgan \
  --model /path/to/RealESRGAN_x4plus.pth
```

- **8 GB VRAM note**: 960×540 → 4× (`RealESRGAN_x4plus`) → bicubic downscale to 1920×1080 peaks at ~4.3 GB VRAM in fp16 (~1.6 s/frame on RTX 5060 Laptop). If OOM occurs on larger inputs, `upscale_realesrgan()` automatically falls back to 512 px overlapping tiles (~2.5 GB VRAM).
