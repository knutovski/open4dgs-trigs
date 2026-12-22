"""random_background must make holes in dark regions visible to the loss."""
import torch

from trigs.core.trainer import TrigsTrainer, TrigsTrainingConfig


def _rgb_loss(alpha, random_background):
    torch.manual_seed(0)
    config = TrigsTrainingConfig(random_background=random_background)
    black = torch.zeros(1, 32, 32, 3)
    out = TrigsTrainer._photometric_losses(
        TrigsTrainer(device="cpu"), {}, black, torch.full((1, 32, 32, 1), alpha), black[0].clone(), None, 0, 0, config,
    )
    return float(out[0])


def test_black_hole_is_free_without_and_costly_with_random_background():
    assert _rgb_loss(0.0, False) < 1e-6
    assert _rgb_loss(0.0, True) > 0.05


def test_opaque_black_is_unaffected():
    assert _rgb_loss(1.0, True) < 1e-6
