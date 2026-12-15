"""SIFT homography panel tracking & occlusion-aware text line freeze for moving cameras / handheld boards.

Tracks every frame directly against the crisp original storyboard image (never frame-to-frame,
so passing people cannot drag the homography away) and warps text regions into each frame when
unoccluded.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def estimate_panel_homography(
    ref_gray: np.ndarray,
    frame_gray: np.ndarray,
    panel_box: tuple[int, int, int, int] | None = None,
    ratio_thresh: float = 0.8,
    ransac_px: float = 2.0,
    min_inliers: int = 12,
) -> np.ndarray | None:
    """Compute 3x3 homography H mapping ref_gray -> frame_gray using SIFT + Lowe ratio + RANSAC."""
    sift = cv2.SIFT_create()
    mask = None
    if panel_box is not None:
        x0, y0, x1, y1 = panel_box
        mask = np.zeros(ref_gray.shape[:2], np.uint8)
        mask[y0:y1, x0:x1] = 255

    kp1, des1 = sift.detectAndCompute(ref_gray, mask)
    kp2, des2 = sift.detectAndCompute(frame_gray, None)
    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < ratio_thresh * n.distance]
    if len(good) < min_inliers:
        return None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(pts1, pts2, cv2.RANSAC, ransac_px)
    if H is None or inliers is None or int(inliers.sum()) < min_inliers:
        return None
    return H.astype(np.float32)


def warp_text_region(
    frame: Image.Image,
    picture: Image.Image,
    H: np.ndarray,
    region_mask: np.ndarray,
    occ_threshold: float = 40.0,
) -> tuple[Image.Image, bool]:
    """Warp crisp storyboard pixels into `frame` along homography `H` if unoccluded."""
    f = np.asarray(frame.convert("RGB"), np.float32)
    p = np.asarray(picture.convert("RGB"), np.float32)
    h, w = f.shape[:2]

    warped_p = cv2.warpPerspective(p, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_m = cv2.warpPerspective(region_mask.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR)
    active = warped_m > 0.1
    if not active.any():
        return frame, False

    diff = cv2.GaussianBlur(np.abs(f - warped_p).mean(2), (0, 0), 6.0)
    if float(diff[active].max()) > occ_threshold:
        return frame, False

    # Match slow lighting offset on the tracked region
    offset = np.median((f - warped_p)[active], axis=0)
    out = f * (1.0 - warped_m[..., None]) + (warped_p + offset[None, None, :]) * warped_m[..., None]
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8)), True
