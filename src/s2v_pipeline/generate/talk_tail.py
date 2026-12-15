"""Trim trailing silent mouth-flapping frames at the end of Wan S2V talking clips.

Wan S2V clips typically extend 7-11 frames past their input audio duration, and the model continues
opening and closing the speaker's mouth in silence during those extra frames. Computing the exact
input-audio end frame (plus a 1-frame safety margin past the delayed TTS line) cuts those frames cleanly.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

SR = 16000


def _pcm(path: str | Path, start_sec: float = 0.0) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", str(start_sec), "-i", str(path),
            "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32)


def last_loud_frame(pcm: np.ndarray, fps: int = 16, threshold_ratio: float = 0.01) -> float:
    """Frame index right after the last sample exceeding threshold_ratio * peak."""
    if len(pcm) == 0:
        return 0.0
    peak = float(np.max(np.abs(pcm)))
    if peak <= 1e-8:
        return 0.0
    loud = np.flatnonzero(np.abs(pcm) > peak * threshold_ratio)
    return (loud[-1] + 1) / SR * fps if len(loud) else 0.0


def clip_audio_end_frame(mp4: str | Path, skip_frames: int = 16, fps: int = 16) -> float:
    """Frame index (counted from skip_frames) where the S2V clip's embedded audio stream ends."""
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=duration", "-of", "csv=p=0", str(mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    txt = r.stdout.strip()
    if not txt or txt == "N/A":
        return float("inf")
    return float(txt) * fps - skip_frames


def compute_shown_frames(
    mp4: str | Path,
    wav: str | Path | None,
    available_frames: int,
    *,
    skip_frames: int = 16,
    fps: int = 16,
    delay_frames: float = 2.0,
) -> tuple[int, float, float]:
    """Return (frames_to_show, clip_audio_end_frame, speech_end_frame)."""
    aend = clip_audio_end_frame(mp4, skip_frames, fps)
    if not math.isfinite(aend):
        aend = float(available_frames)
    src_pcm = _pcm(wav) if wav is not None and Path(wav).exists() else _pcm(mp4, skip_frames / fps)
    speech_end = last_loud_frame(src_pcm, fps) + delay_frames
    shown = min(available_frames, max(math.ceil(aend) + 1, math.ceil(speech_end) + 1))
    return shown, aend, speech_end
