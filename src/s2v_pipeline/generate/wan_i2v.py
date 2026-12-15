"""Wan 2.2 I2V (14B GGUF + LightX2V 4-step) workflow builder for ComfyUI.

Supports three production patterns proven on 8 GB+ VRAM GPUs:
  - FLF (First-Last-Frame): pins start and end images to prevent cartoon face drift.
  - Keyframe-chaining: pins each 81-frame piece to an intermediate pose frame to eliminate 5-second pose loops.
  - Chain mode: unpinned continuation from the previous piece's last frame for walking / camera-pan shots.
"""
from __future__ import annotations

from typing import Any

from ..config import ComfyUISettings

DEFAULT_NEG = (
    "overexposed, static, blurry details, subtitles, watermark, worst quality, low quality, "
    "JPEG artifacts, ugly, deformed face, deformed hands, extra fingers, fused fingers, "
    "photorealistic skin drift, flickering text"
)


def build_i2v_graph(
    image_name: str,
    prompt: str,
    prefix: str,
    cfg: ComfyUISettings,
    *,
    end_image_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
    length: int | None = None,
    seed: int = 42,
    steps: int = 4,
    split: int = 2,
    fps: int = 16,
    neg_extra: str = "",
) -> dict[str, Any]:
    """Construct a ComfyUI API graph for Wan 2.2 I2V (High/Low noise GGUF + LightX2V 4-step LoRA)."""
    w = width or cfg.i2v_width
    h = height or cfg.i2v_height
    n = length or cfg.i2v_piece_frames
    neg_text = DEFAULT_NEG + (", " + neg_extra if neg_extra else "")

    graph: dict[str, Any] = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": cfg.i2v_high_model}},
        "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": cfg.i2v_low_model}},
        "3": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": cfg.i2v_high_lora, "strength_model": 1.0},
        },
        "4": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["2", 0], "lora_name": cfg.i2v_low_lora, "strength_model": 1.0},
        },
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": cfg.text_encoder, "type": "wan", "device": "default"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": neg_text}},
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": cfg.vae}},
        "11": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "12": {
            "class_type": "ImageScale",
            "inputs": {"image": ["11", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"},
        },
        "13": {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["8", 0],
                "negative": ["9", 0],
                "vae": ["10", 0],
                "width": w,
                "height": h,
                "length": n,
                "batch_size": 1,
                "start_image": ["12", 0],
            },
        },
        "14": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["5", 0],
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["13", 0],
                "negative": ["13", 1],
                "latent_image": ["13", 2],
                "start_at_step": 0,
                "end_at_step": split,
                "return_with_leftover_noise": "enable",
            },
        },
        "15": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["6", 0],
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["13", 0],
                "negative": ["13", 1],
                "latent_image": ["14", 0],
                "start_at_step": split,
                "end_at_step": steps,
                "return_with_leftover_noise": "disable",
            },
        },
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["10", 0]}},
        "17": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "fps": float(fps)}},
        "18": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["17", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"},
        },
    }

    if end_image_name:
        graph["11b"] = {"class_type": "LoadImage", "inputs": {"image": end_image_name}}
        graph["12b"] = {
            "class_type": "ImageScale",
            "inputs": {"image": ["11b", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"},
        }
        graph["13"] = {
            "class_type": "WanFirstLastFrameToVideo",
            "inputs": {
                "positive": ["8", 0],
                "negative": ["9", 0],
                "vae": ["10", 0],
                "width": w,
                "height": h,
                "length": n,
                "batch_size": 1,
                "start_image": ["12", 0],
                "end_image": ["12b", 0],
            },
        }
    return graph
