"""Extra supervision views that no camera filmed (e.g. repaired renders next to a camera).

``<dir>/views.json`` is a list of ``{"image", "frame", "viewmat", "K"}``: image path relative to
the directory, 0-based training frame, 4x4 world-to-camera and 3x3 intrinsics at the image size,
both in the training coordinate system. Image colours must be in the model's own colour space:
no per-camera appearance correction is applied to these views.

``"static": true`` marks a photo without the moving subjects: ``frame`` is then ignored, the view is
used at every frame and rendered from static rows only. ``"mask"`` is an optional image, 0 where the
photo must be ignored (e.g. people who were there only during the walk).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import torch
from torch import Tensor

from trigs.core.camera import CameraConfig


class ExtraViews:
    def __init__(self, directory: str | Path, device: str | torch.device, n_frames: int, seed: int = 0):
        directory = Path(directory)
        entries = json.loads((directory / "views.json").read_text())
        if not entries:
            raise ValueError(f"{directory / 'views.json'} lists no views")
        self.images: List[Tensor] = []
        self.frames: List[int] = []
        self.by_frame: Dict[int, List[int]] = {}
        self.static: List[bool] = []
        self.masks: List[Optional[Tensor]] = []
        for i, e in enumerate(entries):
            static = bool(e.get("static", False))
            frame = 0 if static else int(e["frame"])
            if not 0 <= frame < n_frames:
                raise ValueError(f"extra view {e['image']}: frame {frame} outside 0..{n_frames - 1}")
            img = cv2.imread(str(directory / e["image"]), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(directory / e["image"])
            self.images.append(torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            mask = None
            if e.get("mask"):
                mask = cv2.imread(str(directory / e["mask"]), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != img.shape[:2]:
                    raise ValueError(f"mask {e['mask']} missing or not the size of {e['image']}")
                mask = torch.from_numpy(mask > 127)
            self.masks.append(mask)
            self.static.append(static)
            self.frames.append(frame)
            for f in range(n_frames) if static else (frame,):
                self.by_frame.setdefault(f, []).append(i)
        self.cameras = CameraConfig.from_matrices(
            viewmats=torch.tensor([e["viewmat"] for e in entries], dtype=torch.float32, device=device),
            Ks=torch.tensor([e["K"] for e in entries], dtype=torch.float32, device=device),
            widths=[im.shape[1] for im in self.images], heights=[im.shape[0] for im in self.images],
        )
        # Own generator: drawing an extra view must not shift the frame/camera sample stream.
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.images)

    def draw(self, frame: int) -> Optional[int]:
        """Random view of ``frame``; None if the frame has none."""
        idx = self.by_frame.get(int(frame))
        return self._rng.choice(idx) if idx else None

    def target(self, i: int, device: str | torch.device) -> Tensor:
        return self.images[i].to(device).float().div(255.0)

    def valid(self, i: int, device: str | torch.device) -> Optional[Tensor]:
        """[H, W, 1] bool, False where the photo must be ignored; None = use all of it."""
        return None if self.masks[i] is None else self.masks[i].to(device).unsqueeze(-1)
