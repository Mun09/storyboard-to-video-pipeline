"""TTS audio cleanup: stray-sound trimming, abrupt-ending fade, hiss taming, and loudness leveling.

Why this exists:
1. Neural TTS models (e.g., Qwen3-TTS) often emit faint stray clicks/breaths before or after speech,
   or terminate abruptly on a still-sounding codec frame.
2. Default FFmpeg resampling from 24 kHz to 48 kHz leaves mirrored Nyquist aliasing above 12 kHz;
   high-precision soxr resampling eliminates that metallic sheen.
3. Normalizing every segment by active speech RMS (20 ms hops above -40 dBFS) keeps dialogue and
   narration consistent across cuts without pumping silence noise.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

SOXR_AF = "aresample=48000:resampler=soxr:precision=28"
SILENCE_DB = -40.0
GAP_SEC = 0.15
STRAY_MAX_SEC = 0.15
FADE_SEC = 0.025
END_FADE_SEC = 0.030
END_LOUD_DB = -36.0


def load_mono(path: str | Path, sample_rate: int = 48000, start_sec: float = 0.0) -> np.ndarray:
    """Decode any audio/video file to mono float32 PCM using high-precision soxr resampling."""
    af = f"aresample={sample_rate}:resampler=soxr:precision=28"
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-ac", "1", "-af", af,
        "-ar", str(sample_rate), "-f", "f32le", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    pcm = np.frombuffer(raw, np.float32)
    skip = int(round(start_sec * sample_rate))
    return pcm[skip:].copy() if skip > 0 else pcm.copy()


def trim_stray_sounds(x: np.ndarray, sample_rate: int = 48000) -> tuple[np.ndarray, float, float, bool]:
    """Zero out isolated short clicks/breaths before the first word and after the last word,
    keeping timestamps intact (essential for lip-sync alignment) and fading abrupt endings.

    Returns (cleaned_pcm, trimmed_start_sec, trimmed_end_sec, end_faded).
    """
    if len(x) == 0:
        return x.copy(), 0.0, 0.0, False

    hop = max(1, sample_rate // 100)  # 10 ms frames
    n_frames = len(x) // hop
    if n_frames == 0:
        return x.copy(), 0.0, 0.0, False

    rms = np.sqrt((x[: n_frames * hop].reshape(n_frames, hop) ** 2).mean(axis=1))
    active = rms > 10.0 ** (SILENCE_DB / 20.0)
    if not active.any():
        return x.copy(), 0.0, 0.0, False

    # Find contiguous active islands
    islands: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            islands.append((i, j))
            i = j
        else:
            i += 1

    # Merge islands separated by less than GAP_SEC
    gap_f = int(round(GAP_SEC * 100))
    merged: list[list[int]] = [[islands[0][0], islands[0][1]]]
    for s, e in islands[1:]:
        if s - merged[-1][1] < gap_f:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    stray_f = int(round(STRAY_MAX_SEC * 100))
    while len(merged) > 1 and (merged[0][1] - merged[0][0]) < stray_f:
        merged.pop(0)
    while len(merged) > 1 and (merged[-1][1] - merged[-1][0]) < stray_f:
        merged.pop()

    y = x.copy()
    keep_s = merged[0][0] * hop
    keep_e = min(len(y), merged[-1][1] * hop)
    fade = int(round(FADE_SEC * sample_rate))

    ds = 0.0
    if keep_s > 0:
        s0 = max(0, keep_s - fade)
        y[:s0] = 0.0
        if keep_s > s0:
            y[s0:keep_s] *= np.linspace(0.0, 1.0, keep_s - s0, dtype=np.float32)
        ds = keep_s / sample_rate

    de = 0.0
    if keep_e < len(y):
        e1 = min(len(y), keep_e + fade)
        if e1 > keep_e:
            y[keep_e:e1] *= np.linspace(1.0, 0.0, e1 - keep_e, dtype=np.float32)
        y[e1:] = 0.0
        de = (len(y) - keep_e) / sample_rate

    # Fade abrupt endings where TTS terminated while still sounding
    end_faded = False
    tail_win = min(len(y), int(round(0.02 * sample_rate)))
    if tail_win > 0:
        tail_rms = float(np.sqrt(np.mean(y[-tail_win:] ** 2)))
        if tail_rms > 10.0 ** (END_LOUD_DB / 20.0):
            ef = min(len(y), int(round(END_FADE_SEC * sample_rate)))
            y[-ef:] *= np.linspace(1.0, 0.0, ef, dtype=np.float32)
            end_faded = True

    return y, ds, de, end_faded


def tame_narration_hiss(
    x: np.ndarray,
    sample_rate: int = 48000,
    shelf_hz: float = 6500.0,
    shelf_db: float = -9.0,
    lp_hz: float = 11000.0,
) -> np.ndarray:
    """Apply a zero-phase high-shelf attenuation and gentle low-pass to tame TTS high-frequency hiss."""
    if len(x) < 32:
        return x.copy()
    nyq = sample_rate * 0.5
    y = x.astype(np.float64)
    if 0 < shelf_hz < nyq and shelf_db != 0.0:
        sos_hi = butter(2, shelf_hz / nyq, btype="highpass", output="sos")
        hi = sosfiltfilt(sos_hi, y)
        g = 10.0 ** (shelf_db / 20.0)
        y = (y - hi) + hi * g
    if 0 < lp_hz < nyq:
        sos_lp = butter(4, lp_hz / nyq, btype="lowpass", output="sos")
        y = sosfiltfilt(sos_lp, y)
    return y.astype(np.float32)


def normalize_speech_rms(
    x: np.ndarray,
    sample_rate: int = 48000,
    target_db: float = -19.0,
    peak_ceiling: float = 0.98,
) -> tuple[np.ndarray, float]:
    """Scale speech so active 20 ms blocks average target_db without clipping above peak_ceiling."""
    hop = max(1, sample_rate // 50)
    n = len(x) // hop
    if n == 0:
        return x.copy(), 0.0
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    on = rms > 10.0 ** (-40.0 / 20.0)
    if not on.any():
        return x.copy(), 0.0
    cur_db = 20.0 * np.log10(float(np.sqrt((rms[on] ** 2).mean())) + 1e-12)
    gain = 10.0 ** ((target_db - cur_db) / 20.0)
    peak = float(np.abs(x).max())
    if peak > 0:
        gain = min(gain, peak_ceiling / peak)
    return (x * gain).astype(np.float32), float(20.0 * np.log10(max(gain, 1e-12)))
