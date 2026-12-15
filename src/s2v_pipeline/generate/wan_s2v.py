"""Audio-padding helper and speaker close-up crop prep for Wan 2.2 S2V talking clips.

Key production lessons encoded here:
1. Prepend 1.0 s of silence (16 frames at 16 fps) before the speech WAV fed into Wan S2V.
   Wan S2V's first latent block (frames 0-1) often decodes with ghosting/blur; trimming the first
   16 frames during assembly yields a razor-sharp frame 0 while preserving exact lip sync.
2. For wide multi-person scenes, cropping around the active speaker (e.g., 630x420 -> 720x480)
   gives the face ~4x more VAE latent cells, dramatically preventing distorted eyes and faces.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image


def pad_speech_wav(
    wav_in: str | Path,
    wav_out: str | Path,
    *,
    lead_silence_sec: float = 1.0,
    sample_rate: int = 16000,
) -> Path:
    """Prepend exact lead silence to a speech WAV for Wan S2V generation."""
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(wav_in),
            "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    speech = np.frombuffer(raw, np.float32)
    pad = np.zeros(int(round(lead_silence_sec * sample_rate)), np.float32)
    joined = np.clip(np.concatenate([pad, speech]), -1.0, 1.0)
    out = Path(wav_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((joined * 32767).astype("<i2").tobytes())
    return out


def crop_speaker_region(
    image_path: str | Path,
    crop_box: tuple[int, int, int, int],
    out_path: str | Path,
    target_size: tuple[int, int] = (720, 480),
) -> Path:
    """Crop (x, y, w, h) around a speaker and resize cleanly to S2V generation resolution."""
    x, y, w, h = crop_box
    img = Image.open(image_path).convert("RGB")
    cropped = img.crop((x, y, x + w, y + h)).resize(target_size, Image.LANCZOS)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(out)
    return out
