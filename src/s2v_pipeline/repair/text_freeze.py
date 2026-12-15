"""Light-preserving static text freeze: restores crisp original storyboard text on signs/boards
where video diffusion models garble lettering, while matching each frame's slow lighting and
automatically backing off if a moving hand/person enters the region (safety guard).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .align import global_shift, shift_image


def apply_static_freeze(
    canvas: Image.Image,
    picture_rgb: Image.Image,
    mask_l: np.ndarray,
    *,
    still_bg: bool = False,
    tone_sigma: float = 12.0,
    guard_threshold: float = 20.0,
    max_drift_px: float = 3.5,
) -> tuple[Image.Image, bool]:
    """Composite crisp `picture_rgb` inside `mask_l` (float32 HxW in [0, 1]) with lighting transfer.

    Returns (repaired_image, guard_triggered).
    """
    f = np.asarray(canvas.convert("RGB"), np.float32)
    p = np.asarray(picture_rgb.convert("RGB"), np.float32)
    h, w = f.shape[:2]
    a = mask_l.astype(np.float32)
    if a.shape[:2] != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    w_bin = (a > 0).astype(np.float32)

    if not still_bg:
        gw = np.array([0.299, 0.587, 0.114], np.float32)
        dx, dy, _ = global_shift(f @ gw, p @ gw)
        if np.hypot(dx, dy) > max_drift_px:
            return canvas, False
        p = shift_image(p, dx, dy)

    q = (max(1, w // 4), max(1, h // 4))
    gf = cv2.GaussianBlur(cv2.resize(f.mean(2), q, interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    gp = np.pad(cv2.GaussianBlur(cv2.resize(p.mean(2), q, interpolation=cv2.INTER_AREA), (0, 0), 1.5), 1, mode="edge")
    d = np.min([np.abs(gf - gp[y : y + q[1], x : x + q[0]]) for y in range(3) for x in range(3)], axis=0)
    bad = d > guard_threshold

    guard_hit = False
    if bad.any() and (cv2.resize(w_bin, q, interpolation=cv2.INTER_AREA) > 0)[bad].any():
        bad_dil = cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        a = a * (1.0 - cv2.resize(cv2.GaussianBlur(bad_dil, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR))
        guard_hit = True

    num = cv2.GaussianBlur(cv2.resize((f - p) * w_bin[..., None], q, interpolation=cv2.INTER_AREA), (0, 0), tone_sigma / 4.0)
    den = cv2.GaussianBlur(cv2.resize(w_bin, q, interpolation=cv2.INTER_AREA), (0, 0), tone_sigma / 4.0)
    tone = cv2.resize(num / np.maximum(den, 1e-3)[..., None], (w, h), interpolation=cv2.INTER_LINEAR)
    out = f * (1.0 - a[..., None]) + (p + tone) * a[..., None]
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8)), guard_hit


def build_static_mask_from_frames(
    frames: list[Image.Image],
    picture_rgb: Image.Image,
    text_mask: np.ndarray,
    diff_threshold: float = 14.0,
    dilate_moving_px: int = 8,
) -> np.ndarray:
    """Create a static freeze mask where `text_mask` pixels never move more than `diff_threshold`."""
    p = np.asarray(picture_rgb.convert("RGB"), np.float32)
    h, w = p.shape[:2]
    gw = np.array([0.299, 0.587, 0.114], np.float32)
    pg = p @ gw
    max_diff = np.zeros((h, w), np.float32)

    for im in frames:
        f = np.asarray(im.convert("RGB"), np.float32)
        dx, dy, _ = global_shift(f @ gw, pg)
        ps = shift_image(p, dx, dy)
        d = cv2.GaussianBlur(np.abs(f - ps).mean(2), (0, 0), 6.0)
        max_diff = np.maximum(max_diff, d)

    moving = (max_diff >= diff_threshold).astype(np.uint8)
    if dilate_moving_px > 0:
        k = dilate_moving_px * 2 + 1
        moving = cv2.dilate(moving, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    keep = (text_mask > 0) & (moving == 0)
    return cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5)
