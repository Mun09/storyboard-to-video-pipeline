"""Feathered compositing of speaker close-up S2V clips back into wide storyboard frames.

Generating a close-up crop around the active speaker (e.g., 630x420 -> 720x480) gives Wan S2V
~4x more latent resolution on the face, eliminating distorted eyes/mouths in multi-person scenes.
This module smoothly pastes the close-up clip back into its exact wide-shot coordinates.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..geometry import placement

_MASK_CACHE: dict[tuple[int, int, float], Image.Image] = {}


def smoothstep_feather_mask(w: int, h: int, feather_ratio: float = 0.04) -> Image.Image:
    key = (w, h, feather_ratio)
    if key not in _MASK_CACHE:
        f = max(2, int(round(feather_ratio * min(w, h))))
        rx = np.clip(np.minimum(np.arange(w), np.arange(w)[::-1]) / f, 0.0, 1.0)
        ry = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / f, 0.0, 1.0)
        a = np.outer(ry, rx)
        a = a * a * (3.0 - 2.0 * a)
        _MASK_CACHE[key] = Image.fromarray((a * 255).round().astype(np.uint8), "L")
    return _MASK_CACHE[key]


def paste_closeup_frame(
    closeup_frame: Image.Image,
    wide_background: Image.Image,
    src_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
    core_offset: tuple[int, int] = (0, 0),
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
    feather_ratio: float = 0.04,
) -> Image.Image:
    """Paste a close-up S2V frame back into `wide_background` with smoothstep feathered edges."""
    ow, oh = wide_background.size
    s, ox, oy = placement(src_size[0], src_size[1], ow, oh)
    x, y, w, h = crop_box
    cx0 = int(round((core_offset[0] + x) * s + ox))
    cy0 = int(round((core_offset[1] + y) * s + oy))
    cw, ch = max(1, int(round(w * s))), max(1, int(round(h * s)))

    canvas = wide_background.copy()
    resized = closeup_frame.convert("RGB").resize((cw, ch), Image.LANCZOS)
    mask = smoothstep_feather_mask(cw, ch, feather_ratio)
    canvas.paste(resized, (cx0, cy0), mask)

    # Restore excluded sub-regions (e.g., neighboring person's face overlapping box edge)
    if exclude_boxes:
        for ex0, ey0, ex1, ey1 in exclude_boxes:
            ew, eh = ex1 - ex0, ey1 - ey0
            if ew > 0 and eh > 0:
                emask = smoothstep_feather_mask(ew, eh, feather_ratio=0.12)
                canvas.paste(wide_background.crop((ex0, ey0, ex1, ey1)), (ex0, ey0), emask)
    return canvas
