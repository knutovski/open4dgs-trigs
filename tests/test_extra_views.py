import json

import cv2
import numpy as np
import pytest
import torch

from trigs.core.trainer import TrigsTrainer, TrigsTrainingConfig
from trigs.io.extra_views import ExtraViews


def _write(tmp_path, frames):
    eye = np.eye(4).tolist()
    K = [[20.0, 0, 16], [0, 20.0, 8], [0, 0, 1]]
    out = []
    for i, f in enumerate(frames):
        img = np.zeros((16, 32, 3), np.uint8)
        img[..., 2] = 255  # red on disk (BGR)
        cv2.imwrite(str(tmp_path / f"{i}.png"), img)
        out.append(dict(image=f"{i}.png", frame=f, viewmat=eye, K=K))
    (tmp_path / "views.json").write_text(json.dumps(out))


def test_load_draw_and_colour_order(tmp_path):
    _write(tmp_path, [0, 0, 2])
    ev = ExtraViews(tmp_path, "cpu", n_frames=3)
    assert len(ev) == 3 and ev.cameras.size_for(0) == (32, 16)
    assert {ev.draw(0) for _ in range(40)} == {0, 1}
    assert ev.draw(1) is None and ev.draw(2) == 2
    assert ev.target(0, "cpu")[0, 0].tolist() == [1.0, 0.0, 0.0]


def test_frame_out_of_range(tmp_path):
    _write(tmp_path, [5])
    with pytest.raises(ValueError, match="outside"):
        ExtraViews(tmp_path, "cpu", n_frames=3)


def test_loss_without_camera_appearance():
    img = torch.full((16, 16, 3), 0.5)
    loss = TrigsTrainer._photometric_losses(
        TrigsTrainer(device="cpu"), {}, img[None], torch.ones(1, 16, 16, 1), img, None, 0, 0,
        TrigsTrainingConfig(random_background=True, learn_camera_appearance=True),
    )[0]
    assert float(loss) < 1e-6
