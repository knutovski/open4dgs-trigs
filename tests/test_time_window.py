"""Row time windows of joined checkpoints (trigs.core.time_window)."""

import pytest
import torch

from tests.test_viewer_watch import N, N_FRAMES, _params, viewer_mod  # noqa: F401
from trigs.core.time_window import apply_window, window_weight

RAMP = 0.24
EARLY, LATE = [-1e6, 1.24], [1.0, 1e6]


def test_weights_of_two_sections_sum_to_one():
    w = torch.tensor([EARLY, LATE])
    for t in (0.5, 1.0, 1.04, 1.12, 1.2, 1.24, 2.0):
        a, b = window_weight(w, RAMP, t)
        assert float(a + b) == pytest.approx(1.0, abs=1e-5)
    assert window_weight(w, RAMP, 0.5).tolist() == [1.0, 0.0]
    assert window_weight(w, RAMP, 2.0).tolist() == [0.0, 1.0]


def test_solid_surface_stays_opaque_during_the_fade():
    o = torch.full((2,), 0.99)
    a, b = apply_window(o, window_weight(torch.tensor([EARLY, LATE]), RAMP, 1.12))
    assert float(1 - (1 - a) * (1 - b)) == pytest.approx(0.99, abs=1e-4)


def test_zero_ramp_is_a_hard_cut():
    w = torch.tensor([[-1e6, 1.0], [1.0, 1e6]])
    assert window_weight(w, 0.0, 0.99).tolist() == [1.0, 0.0]
    assert window_weight(w, 0.0, 1.0).tolist() == [0.0, 1.0]


def _splats(viewer_mod, tmp_path, window):  # noqa: F811
    p = _params(0)
    if window is not None:
        p["window"] = window
    path = tmp_path / f"ckpt_{window is not None}.pt"
    torch.save({"params": p, "fps": 25.0, "n_frames": N_FRAMES, "sh_degree": 3,
                "window_ramp": RAMP}, path)
    cfg = viewer_mod.ConfigTriGS(ckpt=str(path), device="cpu", use_spatial_filter=False)
    return viewer_mod.SplatsTriGS.from_path(cfg.ckpt, cfg, verbose=False)


def test_viewer_hides_and_fades_rows(viewer_mod, tmp_path):  # noqa: F811
    window = torch.tensor([[-1e6, 1e6]]).repeat(N, 1)
    window[: N // 2] = torch.tensor([-1e6, 0.4])
    plain, joined = (_splats(viewer_mod, tmp_path, w) for w in (None, window))

    # before the fade nothing changes
    a, b = plain.deform(0.1), joined.deform(0.1)
    assert all(torch.allclose(x, y) for x, y in zip(a, b))
    # after it only the windowed rows are gone, static rows included
    rows = joined.visible_at(-1, 0.6)[0]
    assert int(rows.min()) >= N // 2
    assert torch.equal(rows, (r := plain.visible_at(-1, 0.6)[0])[r >= N // 2])
    # during it they are weaker, the others are untouched
    a, b = plain.deform(0.3)[2], joined.deform(0.3)[2]
    vis = a > 1e-3
    assert bool((b[: N // 2] < a[: N // 2])[vis[: N // 2]].all())
    assert torch.allclose(b[N // 2:], a[N // 2:])


def test_playback_path_matches_full_deform(viewer_mod, tmp_path):  # noqa: F811
    window = torch.tensor([[-1e6, 0.4]]).repeat(N, 1)
    s = _splats(viewer_mod, tmp_path, window)
    rows, means, quats, opa, _ = s.visible_at(-1, 0.3)
    m, q, o, _ = s.deform(0.3)
    assert torch.allclose(means, m[rows]) and torch.allclose(opa, o[rows])
