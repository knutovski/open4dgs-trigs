"""Gemeinsame Kamerageometrie fuer die Diagnose-Werkzeuge (alle Modelle aus reference_export.json)."""
import json
from pathlib import Path
import numpy as np, cv2

class Cam:
    def __init__(s, c):
        p, m = [float(v) for v in c["params"]], c["camera_model_name"].split(".")[-1]
        s.name, s.model, s.w, s.h = c["folder"], m, c["width"], c["height"]
        if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"): fx = fy = p[0]; cx, cy = p[1:3]; d = p[3:]
        elif m in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"): fx, fy, cx, cy = p[:4]; d = p[4:]
        else: raise SystemExit(f"Kameramodell {m} nicht unterstuetzt")
        s.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        s.D = np.array((d + [0, 0, 0, 0])[:max(4, len(d))])
        s.fisheye = m == "OPENCV_FISHEYE"
        s.R, s.t = np.array(c["R"], float), np.array(c["t"], float).reshape(3)
        s.center = -s.R.T @ s.t
    def rays(s, uv):
        """Einheitsstrahlen im Kamerasystem; NaN, wo sich das Modell nicht umkehren laesst."""
        uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        n = (cv2.fisheye.undistortPoints(uv, s.K, s.D[:4].reshape(4, 1)) if s.fisheye
             else cv2.undistortPoints(uv, s.K, s.D)).reshape(-1, 2)
        n[(np.abs(n) > 1e3).any(1)] = np.nan
        r = np.c_[n, np.ones(len(n))]
        return r / np.linalg.norm(r, axis=1, keepdims=True)

def load(capture):
    return {c["folder"]: Cam(c) for c in json.load(open(Path(capture) / "reference_export.json"))["cameras"]}

def colocated(a, b, cams):
    """True fuer Ausschnitte derselben 360-Kamera (kein Abstand, keine Epipolargeometrie)."""
    c = np.array([k.center for k in cams.values()]); d = np.linalg.norm(c[:, None] - c[None], axis=-1)
    d = d[d > 0]
    return np.linalg.norm(a.center - b.center) <= 1e-3 * np.median(d) if len(d) else True

def epipolar_px(a, b, uva, uvb):
    """Winkel zwischen Strahl b und Epipolarebene, mal Brennweite b (px in der Bildmitte).
    Gilt fuer Fisheye wie Lochkamera; nahe der Bildmitte gleich dem Abstand zur Epipolarlinie."""
    R = b.R @ a.R.T; t = b.t - R @ a.t
    n = np.cross(t, a.rays(uva) @ R.T); n /= np.linalg.norm(n, axis=1, keepdims=True)
    return np.arcsin(np.clip(np.abs((n * b.rays(uvb)).sum(1)), 0, 1)) * b.K[0, 0]
