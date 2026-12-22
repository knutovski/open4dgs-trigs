# SPDX-License-Identifier: AGPL-3.0-only
"""macOS port, phase 3: gsplat-compatible rasterization (mpsplat) on MPS vs. CPU reference.

Fixed scene (500 splats, one camera, SH degree 3). Tolerances (float32):
image max |mps-cpu| < 1e-2, relative gradient error < 5e-3 per parameter
(measured on M5 Max: image <= 4.1e-3, gradients <= 1.3e-3).
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()), reason="needs MPS")


def _scene(dev):
    g = torch.Generator().manual_seed(0)
    N, W, H = 500, 160, 120
    means = (torch.rand(N, 3, generator=g) - 0.5) * 2.0
    means[:, 2] += 4.0
    quats = torch.nn.functional.normalize(torch.randn(N, 4, generator=g), dim=-1)
    scales = torch.rand(N, 3, generator=g) * 0.05 + 0.02
    opac = torch.rand(N, generator=g) * 0.8 + 0.1
    sh = torch.randn(N, 16, 3, generator=g) * 0.3
    K = torch.tensor([[[150.0, 0, W / 2], [0, 150.0, H / 2], [0, 0, 1]]])
    params = [x.to(dev).requires_grad_(True) for x in (means, quats, scales, opac, sh)]
    return params, torch.eye(4)[None].to(dev), K.to(dev), W, H


@pytest.mark.parametrize("mode", ["RGB", "RGB+D"])
def test_rasterization_mps_matches_cpu(mode):
    from gsplat import rasterization
    out = {}
    for dev in ("cpu", "mps"):
        (m, q, s, o, c), V, K, W, H = _scene(dev)
        img, _, info = rasterization(means=m, quats=q, scales=s, opacities=o, colors=c, viewmats=V,
                                     Ks=K, width=W, height=H, sh_degree=3, packed=False, render_mode=mode)
        assert "means2d" in info
        img.square().mean().backward()
        out[dev] = (img.detach().cpu(), [x.grad.detach().cpu() for x in (m, q, s, o, c)])
    (ic, gc), (im, gm) = out["cpu"], out["mps"]
    assert (ic - im).abs().max() < 1e-2
    for a, b in zip(gc, gm):
        assert ((a - b).norm() / (a.norm() + 1e-12)) < 5e-3


def test_points_behind_the_camera_have_finite_and_unchanged_gradients():
    """Cameras inside the scene: 0 * Inf in the projection backward used to turn into NaN."""
    from gsplat import rasterization
    grads = []
    for add_behind in (False, True):
        (m, q, s, o, c), V, K, W, H = _scene("mps")
        P = [x.detach() for x in (m, q, s, o, c)]
        if add_behind:
            back = P[0] * torch.tensor([3.0, 3.0, -1.0], device="mps")   # z = -3 .. -5
            side = P[0] * torch.tensor([3.0, 3.0, 0.0], device="mps")    # z = 0
            P = [torch.cat([P[0], back, side])] + [torch.cat([x, x, x]) for x in P[1:]]
        P = [x.clone().requires_grad_(True) for x in P]
        img, _, _ = rasterization(means=P[0], quats=P[1], scales=P[2], opacities=P[3], colors=P[4], viewmats=V,
                                  Ks=K * torch.tensor([[[5.0], [5.0], [1.0]]], device="mps"),
                                  width=W * 5, height=H * 5, sh_degree=3, packed=False)
        img.square().mean().backward()
        grads.append([x.grad.cpu() for x in P])
    for front, both in zip(*grads):
        assert torch.isfinite(both).all()
        assert torch.allclose(front, both[:500], rtol=1e-3, atol=1e-7)
        assert both[500:].abs().max() == 0
