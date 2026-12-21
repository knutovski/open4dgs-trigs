"""Undistortion maps must land on the pinhole model the renderer uses."""
import cv2
import numpy as np
import pytest

from trigs.io.undistort import FISHEYE_MAX_HALF_FOV_DEG, undistort_maps

W, H = 640, 360


def _project(camtype, K, params, rays):
    zero = np.zeros((3, 1))
    pts = rays.reshape(-1, 1, 3).astype(np.float64)
    fn = cv2.fisheye.projectPoints if camtype == "fisheye" else cv2.projectPoints
    return fn(pts, zero, zero, K, np.asarray(params, np.float64).reshape(-1, 1))[0].reshape(-1, 2)


@pytest.mark.parametrize("camtype,f,params", [
    ("perspective", 440.0, [-0.12, 0.03, 0.001, -0.002]),
    ("fisheye", 245.0, [0.02, -0.01, 0.003, -0.001]),
])
def test_output_pixel_is_pinhole_ray(camtype, f, params):
    # Off-centre principal point: the old fisheye path ignored it.
    K = np.array([[f, 0, 331.0], [0, f, 171.0], [0, 0, 1.0]])
    mapx, mapy, Kn, (x, y, w, h) = undistort_maps(camtype, K, np.array(params, np.float32), W, H)
    u, v = np.meshgrid(np.linspace(x, x + w - 1, 9).astype(int), np.linspace(y, y + h - 1, 7).astype(int))
    u, v = u.ravel(), v.ravel()
    rays = np.stack([(u - Kn[0, 2]) / Kn[0, 0], (v - Kn[1, 2]) / Kn[1, 1], np.ones(len(u))], 1)
    expected = _project(camtype, K, params, rays)
    got = np.stack([mapx[v, u], mapy[v, u]], 1)
    assert np.abs(got - expected).max() < 0.02


def test_fisheye_roi_is_valid_and_limited():
    K = np.array([[110.0, 0, 320.0], [0, 110.0, 180.0], [0, 0, 1.0]])  # very wide
    mapx, mapy, Kn, (x, y, w, h) = undistort_maps("fisheye", K, np.zeros(4, np.float32), W, H)
    mx, my = mapx[y:y + h, x:x + w], mapy[y:y + h, x:x + w]
    assert mx.min() >= 0 and my.min() >= 0 and mx.max() <= W - 1 and my.max() <= H - 1
    half = np.degrees(np.arctan(max(Kn[0, 2] - x, x + w - 1 - Kn[0, 2]) / Kn[0, 0]))
    assert half <= FISHEYE_MAX_HALF_FOV_DEG + 1e-6
    assert w > 300 and h > 300


def test_unknown_type_fails():
    with pytest.raises(ValueError):
        undistort_maps("equirect", np.eye(3), np.zeros(4), W, H)
