"""Unified canvas geometry for fitting storyboard images and generated clips.

Supports both 16:9 pictures (which fill the canvas) and taller aspect ratios such as 3:2 or 4:3
(fitted whole by height so subjects' feet/edges are never cropped, with matching Gaussian-blurred
side bands derived from the image's core content).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BAND_SIGMA_RATIO = 30.0 / 1920.0


def placement(src_w: int, src_h: int, canvas_w: int = 960, canvas_h: int = 540) -> tuple[float, float, float]:
    """Return (scale, offset_x, offset_y) fitting src_w x src_h whole and centered inside canvas."""
    scale = min(canvas_w / src_w, canvas_h / src_h)
    ox = (canvas_w - src_w * scale) / 2.0
    oy = (canvas_h - src_h * scale) / 2.0
    return scale, ox, oy


def to_canvas(
    box: tuple[int, int, int, int],
    src_size: tuple[int, int],
    canvas_size: tuple[int, int] = (960, 540),
) -> tuple[int, int, int, int]:
    """Map an (x0, y0, x1, y1) box from source image pixels to canvas pixels."""
    s, ox, oy = placement(src_size[0], src_size[1], canvas_size[0], canvas_size[1])
    x0, y0, x1, y1 = box
    return (
        int(round(x0 * s + ox)),
        int(round(y0 * s + oy)),
        int(round(x1 * s + ox)),
        int(round(y1 * s + oy)),
    )


def frame_rect(
    src_size: tuple[int, int],
    gen_w: int,
    gen_h: int,
    core_crop: tuple[int, int, int, int] | None = None,
    canvas_size: tuple[int, int] = (960, 540),
) -> tuple[int, int, int, int]:
    """Compute (x, y, w, h) on the canvas where a generated gen_w x gen_h clip lands.

    Mirrors ComfyUI's common_upscale('center') aspect crop on the source core region.
    """
    sw, sh = src_size
    x0, y0, x1, y1 = core_crop if core_crop is not None else (0, 0, sw, sh)
    cw, ch = x1 - x0, y1 - y0
    if cw / ch > gen_w / gen_h:
        uw, uh = ch * gen_w / gen_h, float(ch)
    else:
        uw, uh = float(cw), cw * gen_h / gen_w
    s, ox, oy = placement(sw, sh, canvas_size[0], canvas_size[1])
    return (
        int(round((x0 + (cw - uw) / 2.0) * s + ox)),
        int(round((y0 + (ch - uh) / 2.0) * s + oy)),
        int(round(uw * s)),
        int(round(uh * s)),
    )


def fit_picture_to_canvas(
    image: Image.Image | str | Path,
    canvas_w: int = 960,
    canvas_h: int = 540,
    core_crop: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Fit a storyboard picture onto a canvas_w x canvas_h RGB canvas.

    If aspect ratio matches the canvas, resizes directly with Lanczos.
    Otherwise fits whole by height/width and fills the letterbox/pillarbox bands
    with a smooth Gaussian-blurred extension of the core image.
    """
    src = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
    s, ox, oy = placement(src.width, src.height, canvas_w, canvas_h)
    if abs(ox) < 0.5 and abs(oy) < 0.5:
        return src.resize((canvas_w, canvas_h), Image.LANCZOS)

    x0, y0, x1, y1 = core_crop if core_crop is not None else (0, 0, src.width, src.height)
    core = src.crop((x0, y0, x1, y1))
    cover_scale = max(canvas_w / core.width, canvas_h / core.height)
    big = core.resize(
        (int(round(core.width * cover_scale)), int(round(core.height * cover_scale))),
        Image.LANCZOS,
    )
    bx, by = (big.width - canvas_w) // 2, (big.height - canvas_h) // 2
    band = cv2.GaussianBlur(
        np.asarray(big.crop((bx, by, bx + canvas_w, by + canvas_h)), np.float32),
        (0, 0),
        BAND_SIGMA_RATIO * canvas_w,
    )
    canvas = Image.fromarray(np.clip(band, 0, 255).round().astype(np.uint8))
    fit = src.resize((int(round(src.width * s)), int(round(src.height * s))), Image.LANCZOS)
    cx0, cy0, cx1, cy1 = (int(round(v * s)) for v in (x0, y0, x1, y1))
    canvas.paste(fit.crop((cx0, cy0, cx1, cy1)), (int(round(ox)) + cx0, int(round(oy)) + cy0))
    return canvas
