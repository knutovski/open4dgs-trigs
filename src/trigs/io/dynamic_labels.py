"""Foreground labels of the moving subject: ``<root>/<camera>/<frame>.png``, 0 / 128 (ignore) / 255."""
from __future__ import annotations

from pathlib import Path

import cv2
import torch
from torch import Tensor


class DynamicLabels:
    def __init__(self, root: str | Path, n_cameras: int, n_frames: int):
        folders = sorted(d for d in Path(root).iterdir() if d.is_dir())
        if len(folders) != n_cameras:
            raise ValueError(f"{root}: {len(folders)} camera folders, training has {n_cameras} cameras")
        self.files = [sorted(d.glob("*.png")) for d in folders]
        for d, f in zip(folders, self.files):
            if len(f) != n_frames:
                raise ValueError(f"{d}: {len(f)} labels, training has {n_frames} frames")
        self._cache: dict[tuple[int, int], Tensor] = {}

    def get(self, camera: int, frame: int, device: str | torch.device) -> Tensor:
        key = (int(camera), int(frame))
        if key not in self._cache:
            img = cv2.imread(str(self.files[key[0]][key[1]]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(self.files[key[0]][key[1]])
            self._cache[key] = torch.from_numpy(img)
        return self._cache[key].to(device)
