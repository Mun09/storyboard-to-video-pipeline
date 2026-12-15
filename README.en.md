# Storyboard-to-Video Pipeline (`s2v`)

> **[한국어 README](README.md)** | **[Architecture Deep Dive](docs/WORKFLOW.md)** | **[ComfyUI / GPU Setup](docs/COMFYUI_SETUP.md)** | **[Troubleshooting](docs/TROUBLESHOOTING.md)**

A beginner-friendly, production-tested local AI video workflow that turns storyboard slides and voice scripts into polished, lip-synced, text-clean, Full HD videos on consumer GPUs (8 GB+ VRAM).

## Quickstart (Runs in ~10 seconds with NO GPU)

```bash
git clone https://github.com/Mun09/storyboard-to-video-pipeline.git
cd storyboard-to-video-pipeline

# Windows PowerShell: .\scripts\setup.ps1
# macOS / Linux:      bash scripts/setup.sh

s2v doctor     # Verify Python, FFmpeg, optional CUDA GPU & ComfyUI
s2v demo       # Generate & render a 3-scene demo video end-to-end
s2v init my_video
```

## Key Features
- **Unified Canvas Geometry (`geometry.py`)**: Mixes 16:9 and 3:2/4:3 storyboard images cleanly with matching Gaussian-blurred side bands.
- **TTS Audio Cleanup & Acoustic Take Picker (`audio/`)**: `soxr` 48 kHz resampling, stray-click trimming, abrupt-ending fade, narrator hiss taming, `-19 dBFS` active speech leveling, and automatic pitch-contour take auditing (`s2v audit-audio`).
- **Wan 2.2 I2V & S2V Production Patterns (`generate/`)**: 1.0 s silence padding (eliminates first-latent decode blur), speaker close-up cropping for wide multi-person scenes, and trailing silent mouth-flapping trimming (`talk_tail.py`).
- **AI Video Artifact Repair (`repair/`)**: Light-preserving static text freeze, SIFT homography moving-panel text tracking, bidirectional DIS optical-flow cut/join smoothing, I2V brightness swell leveling, and per-pixel median clean-plate artifact removal.
- **Zero-Drift Assembly, BGM Ducking & HD Export (`assemble/`)**: Sample-accurate per-segment audio alignment, zero-AAC-priming-drift multi-part concatenation (`s2v concat`), smooth speech-ducking BGM looping, fade-through-black transition pauses, GPU Real-ESRGAN 1080p upscaling (with automatic 8 GB VRAM tiling fallback), and mobile 2-pass export.

## Commands
```bash
s2v validate my_video/project.yaml
s2v assemble my_video/project.yaml
s2v upscale my_video/output/my_video.mp4 my_video/output/my_video_1080p.mp4 --backend ffmpeg
s2v upscale my_video/output/my_video.mp4 my_video/output/my_video_1080p_ai.mp4 \
  --backend realesrgan --model /path/to/RealESRGAN_x4plus.pth
```

## License
[MIT License](LICENSE)
