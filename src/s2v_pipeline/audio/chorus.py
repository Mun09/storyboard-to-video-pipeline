"""Multi-voice chorus mixer: blends multiple speaker takes with subtle micro-delays and stereo spread."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .voice_fix import load_mono, normalize_speech_rms


def mix_chorus(
    voice_paths: list[str | Path],
    out_wav: str | Path,
    *,
    sample_rate: int = 48000,
    max_jitter_ms: float = 35.0,
    target_db: float = -19.0,
    seed: int = 42,
) -> Path:
    """Layer multiple voice takes into a natural group chant WAV."""
    if not voice_paths:
        raise ValueError("mix_chorus requires at least one input audio file.")
    rng = np.random.default_rng(seed)
    tracks: list[tuple[np.ndarray, int, float]] = []
    max_len = 0
    for idx, vp in enumerate(voice_paths):
        pcm, _ = normalize_speech_rms(load_mono(vp, sample_rate), sample_rate, target_db)
        delay = 0 if idx == 0 else int(rng.uniform(0.0, max_jitter_ms) / 1000.0 * sample_rate)
        pan = float(np.linspace(-0.5, 0.5, len(voice_paths))[idx]) if len(voice_paths) > 1 else 0.0
        tracks.append((pcm, delay, pan))
        max_len = max(max_len, delay + len(pcm))

    mix = np.zeros((max_len, 2), np.float32)
    scale = 1.0 / np.sqrt(len(tracks))
    for pcm, delay, pan in tracks:
        gl = float(np.cos((pan + 1.0) * np.pi / 4.0)) * scale
        gr = float(np.sin((pan + 1.0) * np.pi / 4.0)) * scale
        mix[delay : delay + len(pcm), 0] += pcm * gl
        mix[delay : delay + len(pcm), 1] += pcm * gr

    peak = float(np.abs(mix).max())
    if peak > 0.95:
        mix *= 0.95 / peak

    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(mix, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return out
