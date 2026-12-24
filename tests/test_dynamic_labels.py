import json

import cv2
import numpy as np
import pytest
import torch

from trigs.core.trainer import _drop_dynamic, _dynamic_label_loss, _ignore_photo
from trigs.io.dynamic_labels import DynamicLabels
from trigs.io.extra_views import ExtraViews


def test_labels_order_and_checks(tmp_path):
    for c, v in (("cam01", 0), ("cam02", 255)):
        (tmp_path / c).mkdir()
        for f in (1, 2):
            cv2.imwrite(str(tmp_path / c / f"{f:06d}.png"), np.full((4, 6), v, np.uint8))
    lab = DynamicLabels(tmp_path, 2, 2)
    assert lab.get(1, 0, "cpu").unique().tolist() == [255] and lab.get(0, 1, "cpu").shape == (4, 6)
    with pytest.raises(ValueError, match="cameras"):
        DynamicLabels(tmp_path, 3, 2)
    with pytest.raises(ValueError, match="frames"):
        DynamicLabels(tmp_path, 2, 3)


def test_loss_ignores_128():
    label = torch.tensor([[0, 255], [128, 128]], dtype=torch.uint8)
    alpha = torch.tensor([[0.25, 0.5], [1.0, 0.0]], requires_grad=True)
    loss = _dynamic_label_loss(alpha.unsqueeze(-1), label)
    loss.backward()
    assert float(loss) == pytest.approx((0.25 + 0.5) / 4)
    assert alpha.grad[1].abs().sum() == 0 and alpha.grad[0, 0] > 0 and alpha.grad[0, 1] < 0


def test_static_views_at_every_frame_with_mask(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((8, 8, 3), np.uint8))
    m = np.full((8, 8), 255, np.uint8)
    m[:4] = 0
    cv2.imwrite(str(tmp_path / "m.png"), m)
    base = dict(image="a.png", viewmat=np.eye(4).tolist(), K=[[4.0, 0, 4], [0, 4.0, 4], [0, 0, 1]])
    (tmp_path / "views.json").write_text(json.dumps([dict(base, static=True, mask="m.png"), dict(base, frame=1)]))
    ev = ExtraViews(tmp_path, "cpu", n_frames=3)
    assert ev.static == [True, False] and ev.draw(0) == 0 and ev.draw(2) == 0
    assert {ev.draw(1) for _ in range(40)} == {0, 1}
    assert ev.valid(1, "cpu") is None
    v = ev.valid(0, "cpu")
    assert v.shape == (8, 8, 1) and not v[:4].any() and v[4:].all()


def test_dropout_only_dynamic_rows():
    torch.manual_seed(0)
    opa = torch.full((4000,), 0.4, requires_grad=True)
    static = torch.arange(4000) < 1000
    out = _drop_dynamic(opa, static, 0.25)
    assert torch.equal(out[:1000], opa[:1000])
    dyn = out[1000:].detach()
    assert 0.2 < float((dyn < 1e-6).float().mean()) < 0.3
    assert float(dyn.max()) == pytest.approx(0.4 / 0.75)
    assert float(dyn.mean()) == pytest.approx(0.4, abs=0.02)


def test_ignored_photo_pixels_cost_nothing():
    torch.manual_seed(0)
    photo = torch.rand(16, 16, 3)
    colors = photo[None].clone()
    colors[:, :, 8:] = 0.0
    colors.requires_grad_(True)
    alphas = torch.ones(1, 16, 16, 1) * 0.5
    ignore = torch.zeros(16, 16, dtype=torch.bool)
    ignore[:, 8:] = True
    params = {"cam_gain": torch.tensor([[1.2, 1.0, 0.9]]), "cam_bias": torch.tensor([[-0.05, 0.0, 0.02]])}
    out, alpha = _ignore_photo(colors, alphas, photo, ignore, params, 0)
    seen = out[0] * params["cam_gain"][0] + params["cam_bias"][0]
    assert torch.allclose(seen[:, 8:], photo[:, 8:], atol=1e-5)
    assert torch.equal(out[0, :, :8], colors[0, :, :8]) and bool((alpha[0, :, 8:] == 1).all())
    out.sum().backward()
    assert colors.grad[:, :, 8:].abs().sum() == 0
