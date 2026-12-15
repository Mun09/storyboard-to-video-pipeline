"""Optical-flow in-betweening, cut-jump detection, and I2V brightness leveling.

Fixes three common AI video stitching artifacts:
1. Pose jumps at I2V piece boundaries or cuts: replaced with bidirectional DIS optical-flow
   in-between frames (Super SloMo intermediate flow formulation).
2. Brightness dip at piece joins: smoothly leveled along a linear color-channel ramp.
3. Mid-piece brightness swell in keyframe-pinned I2V pieces: robustly fitted per channel against
   the linear endpoint interpolation and removed without affecting moving foreground subjects.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

_DIS = None


def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _DIS.calc(a, b, None)


def morph_frames(frame_a: Image.Image, frame_b: Image.Image, count: int) -> list[Image.Image]:
    """Generate `count` bidirectional optical-flow in-between frames from frame_a to frame_b."""
    a = np.asarray(frame_a.convert("RGB"), np.float32)
    b = np.asarray(frame_b.convert("RGB"), np.float32)
    ga = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    f01, f10 = _flow(ga, gb), _flow(gb, ga)
    h, w = ga.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out: list[Image.Image] = []
    for k in range(1, count + 1):
        t = k / (count + 1)
        ft0 = -(1.0 - t) * t * f01 + t * t * f10
        ft1 = (1.0 - t) * (1.0 - t) * f01 - t * (1.0 - t) * f10
        wa = cv2.remap(a, xx + ft0[..., 0], yy + ft0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, xx + ft1[..., 0], yy + ft1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(Image.fromarray(np.clip((1.0 - t) * wa + t * wb, 0, 255).round().astype(np.uint8)))
    return out


def mean_luma(frames: list[Image.Image]) -> float:
    return float(np.mean([np.asarray(f.convert("L"), np.float32)[::4, ::4].mean() for f in frames]))


def detect_jump(frames: list[Image.Image], idx: int) -> tuple[float, float]:
    """Measure how much frames[idx] jumps from frames[idx - 1] vs local median motion.

    Returns (ratio_to_local_motion, mean_grey_difference).
    """
    lo = max(0, idx - 5)
    hi = min(len(frames) - 1, idx + 4)
    g = [np.asarray(frames[i].convert("L"), np.float32)[::2, ::2] for i in range(lo, hi + 1)]
    diffs = [float(np.abs(g[i] - g[i - 1]).mean()) for i in range(1, len(g))]
    k = idx - lo - 1
    if k < 0 or k >= len(diffs):
        return 0.0, 0.0
    dj = diffs[k]
    others = [diffs[i] for i in range(len(diffs)) if i != k]
    base = float(np.median(others)) if others else 1.0
    return dj / max(base, 0.3), dj


def level_join(
    frames: list[Image.Image],
    join_idx: int,
    before: int = 10,
    after: int = 24,
    ease: int = 4,
    gmin: float = 0.9,
    gmax: float = 1.1,
) -> list[Image.Image]:
    """Smooth out sudden brightness drops across an I2V piece join."""
    lo, hi = join_idx - before, join_idx + after
    if lo < 0 or hi >= len(frames):
        return list(frames)
    means = np.array([np.asarray(frames[i].convert("RGB"), np.float32)[::4, ::4].reshape(-1, 3).mean(0) for i in range(lo, hi + 1)])
    start, end = means[:4].mean(0), means[-4:].mean(0)
    out = list(frames)
    n = hi - lo
    for k in range(4, n - 3):
        t = k / n
        gain = np.clip((start * (1.0 - t) + end * t) / np.maximum(means[k], 1e-3), gmin, gmax)
        w = min(1.0, (k - 3) / ease, (n - 3 - k) / ease)
        gain = 1.0 + (gain - 1.0) * w
        arr = np.asarray(frames[lo + k].convert("RGB"), np.float32) * gain[None, None, :]
        out[lo + k] = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))
    return out


def _robust_linear_fit(f: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    if float(np.std(ref)) < 1e-6:
        return float(np.mean(f) - np.mean(ref)), 1.0, 1.0
    b, a = np.polyfit(ref, f, 1)
    r = f - (a + b * ref)
    r = np.abs(r - np.median(r))
    keep = r < 2.5 * 1.4826 * (np.median(r) + 1e-3)
    if keep.sum() < 100 or float(np.std(ref[keep])) < 1e-6:
        return float(a), float(b), float(keep.mean())
    b, a = np.polyfit(ref[keep], f[keep], 1)
    return float(a), float(b), float(keep.mean())


def level_piece(
    frames: list[Image.Image],
    gmin: float = 0.8,
    gmax: float = 1.25,
    amax: float = 40.0,
    min_share: float = 0.5,
) -> tuple[list[Image.Image], float]:
    """Remove mid-piece brightness swell in keyframe-pinned I2V clips."""
    n = len(frames)
    if n < 3:
        return list(frames), 0.0
    small = [np.asarray(im.convert("RGB"), np.float32)[::4, ::4].reshape(-1, 3) for im in frames]
    A, G = np.zeros((n, 3), np.float32), np.ones((n, 3), np.float32)
    ok = np.ones(n, bool)
    for t in range(1, n - 1):
        u = t / (n - 1)
        lin = (1.0 - u) * small[0] + u * small[-1]
        shares = []
        for c in range(3):
            A[t, c], G[t, c], s = _robust_linear_fit(small[t][:, c], lin[:, c])
            shares.append(s)
        if min(shares) < min_share or np.any(G[t] < gmin) or np.any(G[t] > gmax) or np.any(np.abs(A[t]) > amax):
            ok[t] = False

    good = np.flatnonzero(ok)
    if len(good) >= 2 and not ok.all():
        xs = np.arange(n)
        for c in range(3):
            A[:, c] = np.interp(xs, good, A[good, c])
            G[:, c] = np.interp(xs, good, G[good, c])

    out = [frames[0]]
    max_off = 0.0
    for t in range(1, n - 1):
        arr = np.asarray(frames[t].convert("RGB"), np.float32)
        fixed = (arr - A[t][None, None, :]) / np.maximum(G[t][None, None, :], 1e-3)
        max_off = max(max_off, float(np.abs(A[t]).max()))
        out.append(Image.fromarray(np.clip(fixed, 0, 255).round().astype(np.uint8)))
    out.append(frames[-1])
    return out, max_off
