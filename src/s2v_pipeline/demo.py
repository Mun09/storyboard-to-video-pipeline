"""Built-in synthetic demo project so beginners can test the entire workflow in ~10 seconds with NO GPU."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

from .assemble.assembler import assemble_project
from .config import load_config


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    if pcm.ndim == 1:
        ch = 1
        data = (pcm * 32767).astype("<i2").tobytes()
    else:
        ch = pcm.shape[1]
        data = (pcm * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)


def _synth_voice_tone(duration_sec: float, freqs: list[float], sr: int = 48000) -> np.ndarray:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    env = np.sin(np.pi * np.clip(t / max(duration_sec, 1e-3), 0, 1)) ** 0.4
    mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.5 * t)
    sig = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) / max(len(freqs), 1)
    return (0.22 * sig * env * mod).astype(np.float32)


def _synth_ambient_bgm(duration_sec: float, sr: int = 48000) -> np.ndarray:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    chord_l = (
        0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 277.18 * t)
        + 0.25 * np.sin(2.0 * np.pi * 329.63 * t)
    )
    chord_r = (
        0.35 * np.sin(2.0 * np.pi * 220.5 * t)
        + 0.25 * np.sin(2.0 * np.pi * 277.5 * t)
        + 0.25 * np.sin(2.0 * np.pi * 330.1 * t)
    )
    pad = 0.12 * (0.8 + 0.2 * np.sin(2.0 * np.pi * 0.25 * t))
    return np.stack([chord_l * pad, chord_r * pad], axis=1).astype(np.float32)


def _draw_slide(path: Path, bg_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int], title: str, subtitle: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1280, 720), bg_rgb)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 1280, 96), fill=accent_rgb)
    d.rounded_rectangle((120, 160, 1160, 580), radius=24, fill=(248, 250, 252), outline=accent_rgb, width=5)
    font_lg = ImageFont.load_default()
    d.text((64, 38), "STORYBOARD-TO-VIDEO DEMO", fill=(255, 255, 255), font=font_lg)
    d.text((180, 260), title, fill=(15, 23, 42), font=font_lg)
    d.text((180, 340), subtitle, fill=(71, 85, 105), font=font_lg)
    img.save(path)


def create_starter_project(target_dir: str | Path, with_synthetic_assets: bool = True) -> Path:
    """Scaffold a ready-to-run starter project (optionally populated with synthetic demo assets)."""
    root = Path(target_dir).resolve()
    (root / "assets" / "images").mkdir(parents=True, exist_ok=True)
    (root / "assets" / "audio").mkdir(parents=True, exist_ok=True)
    (root / "assets" / "bgm").mkdir(parents=True, exist_ok=True)
    (root / "work" / "clips").mkdir(parents=True, exist_ok=True)
    (root / "work" / "masks").mkdir(parents=True, exist_ok=True)
    (root / "output").mkdir(parents=True, exist_ok=True)

    if with_synthetic_assets:
        _draw_slide(
            root / "assets/images/scene_01.png",
            (18, 35, 68),
            (37, 99, 235),
            "Scene 01: Introduction",
            "Storyboard image + cleaned voice-over with automatic BGM ducking.",
        )
        _draw_slide(
            root / "assets/images/scene_02.png",
            (20, 52, 48),
            (16, 185, 129),
            "Scene 02: Core Explanation",
            "Supports Wan 2.2 I2V/S2V clips, close-up pasting, and crisp text freeze.",
        )
        _draw_slide(
            root / "assets/images/scene_03.png",
            (49, 26, 72),
            (139, 92, 246),
            "Scene 03: Thank You for Listening!",
            "Preceded by a smooth 2.0-second fade-through-black transition pause.",
        )
        _write_wav(root / "assets/audio/01_intro.wav", _synth_voice_tone(2.2, [210.0, 420.0]))
        _write_wav(root / "assets/audio/02_explain.wav", _synth_voice_tone(2.5, [245.0, 490.0]))
        _write_wav(root / "assets/audio/03_closing.wav", _synth_voice_tone(2.0, [265.0, 530.0]))
        _write_wav(root / "assets/bgm/ambient_demo.wav", _synth_ambient_bgm(20.0))

    storyboard = {
        "segments": [
            {
                "id": "01_intro",
                "kind": "narr",
                "image": "scene_01.png",
                "audio": "01_intro.wav",
                "prompt": "Gentle cinematic camera push-in, crisp lighting, clean presentation scene.",
                "text": "Welcome to the Storyboard-to-Video Pipeline demo.",
            },
            {
                "id": "02_explain",
                "kind": "narr",
                "image": "scene_02.png",
                "audio": "02_explain.wav",
                "prompt": "Subtle natural movement while keeping board text sharp and legible.",
                "text": "Every segment is aligned sample-accurately with zero A/V drift.",
            },
            {
                "id": "03_closing",
                "kind": "line",
                "image": "scene_03.png",
                "audio": "03_closing.wav",
                "prompt": "Friendly presenter smiling and waving toward the camera.",
                "text": "Thank you for listening!",
            },
        ]
    }
    (root / "storyboard.json").write_text(json.dumps(storyboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cfg_dict = {
        "name": root.name,
        "paths": {
            "storyboard": "storyboard.json",
            "images": "assets/images",
            "audio": "assets/audio",
            "clips": "work/clips",
            "masks": "work/masks",
            "output": "output",
        },
        "video": {
            "width": 960,
            "height": 540,
            "fps": 16,
            "crf": 18,
            "show_labels": False,
            "talk_delay_frames": 2.0,
        },
        "audio": {
            "sample_rate": 48000,
            "speech_target_db": -19.0,
            "bgm_path": "assets/bgm/ambient_demo.wav",
            "bgm_bed_db": 12.0,
            "bgm_duck_db": 5.0,
            "bgm_hold_sec": 0.4,
            "bgm_release_sec": 1.5,
        },
        "repair": {
            "enable_text_freeze": True,
            "enable_morph": True,
            "enable_still_skip": True,
            "enable_talk_tail_trim": True,
        },
        "pauses_before": {
            "03_closing": [10, 12, 10],
        },
        "comfyui": {
            "url": "http://127.0.0.1:8188",
        },
    }
    (root / "project.yaml").write_text(yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return root


def run_demo(target_dir: str | Path = "demo_workspace") -> dict:
    """Create a synthetic demo project and assemble a real playable MP4 end-to-end."""
    root = create_starter_project(target_dir, with_synthetic_assets=True)
    cfg = load_config(root / "project.yaml")
    return assemble_project(cfg)
