"""Optional per-row time window for checkpoints joined from several sections.

``params["window"]`` ([N, 2], seconds) limits each row to ``[start, end]``. Over
``window_ramp`` seconds (top-level checkpoint entry) after ``start`` and before
``end`` the row fades in or out. The weight acts on optical depth,
``opacity = 1 - (1 - opacity) ** w``, and the weights of two sections that share
a ramp sum to one, so solid surfaces stay opaque during the cross-fade.

Checkpoints without ``window`` are unaffected.
"""

from __future__ import annotations

import torch
from torch import Tensor


def window_weight(window: Tensor, ramp: float, t_sec: float) -> Tensor:
    """Weight in [0, 1] per row at ``t_sec``; ``window`` is [N, 2] in seconds."""
    start, end = window[:, 0], window[:, 1]
    if ramp <= 0.0:
        return ((t_sec >= start) & (t_sec < end)).to(window.dtype)
    u = torch.minimum((t_sec - start) / ramp, (end - t_sec) / ramp).clamp(0.0, 1.0)
    return u**2 / (u**2 + (1.0 - u) ** 2)


def apply_window(opacity: Tensor, weight: Tensor) -> Tensor:
    """Scale the optical depth of ``opacity`` by ``weight`` (same shape)."""
    faded = 1.0 - (1.0 - opacity.clamp(max=0.9999)) ** weight
    return torch.where(weight >= 1.0, opacity, faded)
