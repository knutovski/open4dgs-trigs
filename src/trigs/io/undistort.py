"""Per-camera undistortion maps to the pinhole images the renderer produces.

Kept free of torch so it can be tested without a GPU build. The renderer only
projects with a pinhole model, so every source model (perspective or OpenCV
fisheye) has to be resampled to pinhole here.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# A pinhole image stretches without bound towards 180 degrees. Fisheye output is
# therefore cropped to this half angle from the optical axis, per image axis.
FISHEYE_MAX_HALF_FOV_DEG = 60.0


def _trim_to_valid(valid: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Shrink ``roi`` until its border has no invalid pixel (worst side first)."""
    x0, y0, x1, y1 = roi
    while x1 > x0 and y1 > y0:
        sides = (
            1.0 - valid[y0:y1, x0].mean(),
            1.0 - valid[y0:y1, x1 - 1].mean(),
            1.0 - valid[y0, x0:x1].mean(),
            1.0 - valid[y1 - 1, x0:x1].mean(),
        )
        worst = int(np.argmax(sides))
        if sides[worst] <= 0.0:
            break
        if worst == 0:
            x0 += 1
        elif worst == 1:
            x1 -= 1
        elif worst == 2:
            y0 += 1
        else:
            y1 -= 1
    return x0, y0, x1, y1


def undistort_maps(camtype: str, K: np.ndarray, params: np.ndarray, width: int, height: int):
    """Return ``(mapx, mapy, K_undist, roi)`` with ``roi = [x, y, w, h]``.

    ``K_undist`` belongs to the full-size map; the caller subtracts the ROI
    origin from the principal point.
    """
    if camtype == "perspective":
        K_undist, roi = cv2.getOptimalNewCameraMatrix(K, params, (width, height), 0)
        mapx, mapy = cv2.initUndistortRectifyMap(
            K, params, None, K_undist, (width, height), cv2.CV_32FC1
        )
        return mapx, mapy, K_undist, list(roi)

    if camtype == "fisheye":
        # Same focal length and principal point: resolution at the image centre
        # is preserved and the periphery is cropped, not squeezed.
        K_undist = np.asarray(K, dtype=np.float64).copy()
        mapx, mapy = cv2.fisheye.initUndistortRectifyMap(
            K_undist, np.asarray(params, dtype=np.float64).reshape(4, 1), np.eye(3),
            K_undist, (width, height), cv2.CV_32FC1,
        )
        lim = math.tan(math.radians(FISHEYE_MAX_HALF_FOV_DEG))
        fx, fy, cx, cy = K_undist[0, 0], K_undist[1, 1], K_undist[0, 2], K_undist[1, 2]
        x0 = max(0, math.ceil(cx - lim * fx))
        x1 = min(width, math.floor(cx + lim * fx) + 1)
        y0 = max(0, math.ceil(cy - lim * fy))
        y1 = min(height, math.floor(cy + lim * fy) + 1)
        valid = (mapx >= 0) & (mapy >= 0) & (mapx <= width - 1) & (mapy <= height - 1)
        x0, y0, x1, y1 = _trim_to_valid(valid, (x0, y0, x1, y1))
        return mapx, mapy, K_undist, [x0, y0, x1 - x0, y1 - y0]

    raise ValueError(f"Unsupported camera type for undistortion: {camtype!r}")
