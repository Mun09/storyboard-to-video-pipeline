"""Per-pixel median clean-plate builder and selective patcher for removing AI-hallucinated artifacts
(such as stray passers-by or unintended objects drifting across a static background region).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def build_clean_plate(
    box_frames: list[np.ndarray],
    seed_slice: slice,
    threshold: float = 18.0,
    rounds: int = 2,
) -> np.ndarray:
    """Compute a clean background plate (H, W, 3 float32) from a sequence of box crops."""
    stack = np.stack([f.astype(np.float32) for f in box_frames])
    plate = np.median(stack[seed_slice], axis=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for _ in range(rounds):
        bad_list = []
        for g in stack:
            d = g - plate
            off = np.median(d.reshape(-1, 3), axis=0)
            m = (np.abs(d - off).max(axis=2) > threshold).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            bad_list.append(cv2.dilate(m, kernel).astype(bool))
        bad = np.stack(bad_list)
        cnt = (~bad).sum(axis=0)
        ok = cnt >= max(4, len(stack) // 6)
        x = np.where(bad[..., None], np.nan, stack)
        x[:, ~ok] = 0.0
        plate = np.where(ok[..., None], np.nanmedian(x, axis=0), plate)
    return plate.astype(np.float32)


def patch_with_clean_plate(
    frame: Image.Image,
    plate: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    threshold: float = 18.0,
    grow: int = 13,
    feather: float = 2.5,
    edge_px: int = 6,
    max_moving_share: float = 0.35,
) -> tuple[Image.Image, bool]:
    """Replace moving outlier pixels inside `box` with tone-matched `plate` pixels."""
    x0, y0, x1, y1 = box
    arr = np.asarray(frame.convert("RGB"), np.float32).copy()
    g = arr[y0:y1, x0:x1]
    d = g - plate
    off = np.median(d.reshape(-1, 3), axis=0)
    m = (np.abs(d - off).max(axis=2) > threshold).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    share = float(m.mean())
    if share == 0.0 or share > max_moving_share:
        return frame, False

    k = max(3, (grow // 2) * 2 + 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), feather)

    h, w = g.shape[:2]
    ry = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    rx = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    ramp = np.clip(np.minimum.outer(ry, rx) / max(edge_px, 1), 0.0, 1.0)
    alpha = (m * ramp)[..., None]

    arr[y0:y1, x0:x1] = g * (1.0 - alpha) + (plate + off[None, None, :]) * alpha
    return Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8)), True
