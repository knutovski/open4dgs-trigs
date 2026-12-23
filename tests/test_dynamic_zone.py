import torch

from trigs.core.trainer import _fade_dynamic_outside_zone


def test_only_dynamic_rows_outside_the_box_fade():
    params = {
        "means": torch.tensor([[0.0, 0, 0], [5.0, 0, 0], [5.0, 0, 0], [0.0, 0, 3.0]]),
        "is_static": torch.tensor([[0.0], [0.0], [1.0], [0.0]]),
        "opacities": torch.full((4,), 2.0),
    }
    zone = {"axes": torch.eye(3), "offset": torch.tensor([0.0, 0.0, -2.5]),
            "min": torch.tensor([-1.0, -1.0, -3.0]), "max": torch.tensor([1.0, 1.0, 0.0])}
    assert _fade_dynamic_outside_zone(params, zone) == 2
    alpha = torch.sigmoid(params["opacities"])
    assert alpha[0] > 0.8 and alpha[2] > 0.8
    assert alpha[1] < 0.01 and alpha[3] < 0.01
    assert _fade_dynamic_outside_zone(params, zone) == 0
