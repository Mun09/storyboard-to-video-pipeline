"""Sub-pixel global frame drift estimation via phase correlation."""
from __future__ import annotations

import cv2
import numpy as np


def global_shift(
    frame_gray: np.ndarray,
    ref_gray: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[float, float, float]:
    """Estimate (dx, dy, response) shifting ref_gray onto frame_gray using Hann-windowed phase correlation."""
    if roi is not None:
        x0, y0, x1, y1 = roi
        f = frame_gray[y0:y1, x0:x1].astype(np.float32)
        r = ref_gray[y0:y1, x0:x1].astype(np.float32)
    else:
        f = frame_gray.astype(np.float32)
        r = ref_gray.astype(np.float32)

    h, w = f.shape[:2]
    if h < 16 or w < 16:
        return 0.0, 0.0, 0.0
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(r, f, hann)
    return float(dx), float(dy), float(response)


def shift_image(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate an HxWxC float32 image by (dx, dy) pixels with edge replication."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return arr
    h, w = arr.shape[:2]
    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
