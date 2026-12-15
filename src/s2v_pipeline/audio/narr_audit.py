"""Acoustic pitch-contour audit & automatic best-take selector for TTS narration.

Neural TTS takes vary wildly in prosody (sing-song swing, awkward upward inflection at sentence end,
or abrupt cutoffs). This module scores candidate WAV takes using autocorrelation F0 tracking and picks
the steadiest, cleanest declarative take without requiring manual listening to hundreds of files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .voice_fix import load_mono


@dataclass
class TakeMetrics:
    path: Path
    duration_sec: float
    median_hz: float
    swing_st_per_sec: float   # smoothed pitch velocity (semitones/sec)
    end_peak_st: float        # max rise above median in final 0.8 s
    end_span_st: float        # pitch range in final 0.8 s
    final_st: float           # mean pitch over final 0.3 s relative to median (negative = declarative drop)
    passed: bool
    score: float


def estimate_f0(x: np.ndarray, sr: int = 16000, fmin: float = 75.0, fmax: float = 420.0) -> np.ndarray:
    """Fast autocorrelation F0 estimator at 10 ms hop; returns NaN on unvoiced/silent frames."""
    hop = sr // 100
    win = int(sr * 0.04)
    n = max(0, (len(x) - win) // hop)
    f0 = np.full(n, np.nan, np.float32)
    min_lag = max(1, int(sr / fmax))
    max_lag = min(win - 1, int(sr / fmin))
    for i in range(n):
        seg = x[i * hop : i * hop + win]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < 0.015:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        if ac[0] <= 1e-8:
            continue
        ac /= ac[0]
        region = ac[min_lag : max_lag + 1]
        if len(region) == 0:
            continue
        k = int(np.argmax(region))
        if region[k] > 0.45:
            f0[i] = sr / float(min_lag + k)
    return f0


def audit_take(
    wav_path: str | Path,
    max_swing: float = 18.5,
    max_end_peak: float = 4.5,
    max_end_span: float = 9.0,
    max_final: float = -1.5,
) -> TakeMetrics:
    p = Path(wav_path)
    sr = 16000
    x = load_mono(p, sample_rate=sr)
    dur = len(x) / sr
    f0 = estimate_f0(x, sr)
    voiced = f0[~np.isnan(f0)]
    if len(voiced) < 10:
        return TakeMetrics(p, dur, 0.0, 99.0, 99.0, 99.0, 99.0, False, 999.0)

    med = float(np.median(voiced))
    st = 12.0 * np.log2(np.maximum(f0, 1e-6) / med)
    valid_idx = np.flatnonzero(~np.isnan(st))
    # Linearly interpolate short unvoiced gaps for smooth contour analysis
    interp = np.interp(np.arange(valid_idx[0], valid_idx[-1] + 1), valid_idx, st[valid_idx])
    # 150 ms moving average
    k_sm = min(15, max(1, len(interp)))
    sm = np.convolve(interp, np.ones(k_sm) / k_sm, mode="valid")
    swing = float(np.mean(np.abs(np.diff(sm))) * 100.0) if len(sm) > 1 else 0.0

    tail80 = interp[max(0, len(interp) - 80) :]
    tail30 = interp[max(0, len(interp) - 30) :]
    end_peak = float(np.max(tail80))
    end_span = float(np.max(tail80) - np.min(tail80))
    final_st = float(np.mean(tail30))

    passed = (
        swing <= max_swing
        and end_peak <= max_end_peak
        and end_span <= max_end_span
        and final_st <= max_final
    )
    penalty = (
        max(0.0, swing - max_swing) * 0.5
        + max(0.0, end_peak - max_end_peak) * 2.0
        + max(0.0, end_span - max_end_span) * 1.0
        + max(0.0, final_st - max_final) * 2.5
        + swing * 0.05
    )
    return TakeMetrics(p, dur, med, swing, end_peak, end_span, final_st, passed, float(penalty))


def pick_best_take(candidates: list[str | Path]) -> TakeMetrics:
    """Audit candidate takes and return the highest-scoring (lowest penalty) take."""
    if not candidates:
        raise ValueError("No candidate audio files provided.")
    metrics = [audit_take(c) for c in candidates]
    metrics.sort(key=lambda m: (not m.passed, m.score))
    return metrics[0]
