"""macos/join_sections.py: several overlapping sections -> one checkpoint."""

import importlib.util
from pathlib import Path

import pytest
import torch

from tests.test_viewer_watch import N, _params, viewer_mod  # noqa: F401

SPEC = importlib.util.spec_from_file_location(
    "join_sections", Path(__file__).parents[1] / "macos" / "join_sections.py")
js = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(js)
FPS = 25.0


def _section(tmp_path, name, seed, static_from=None):
    p = _params(seed)
    p["cam_gain"] = torch.ones(7, 3)  # per camera, must not be joined
    if static_from is not None:
        s = p["is_static"].reshape(-1) > 0.5
        for k in js.SAME:
            p[k][s] = static_from[k][s]
    path = tmp_path / name
    torch.save({"params": p}, path)
    return path, p


def test_join_keeps_static_once_and_shifts_times(tmp_path, capsys):
    a, pa = _section(tmp_path, "a.pt", 0)
    b, pb = _section(tmp_path, "b.pt", 1, static_from=pa)
    c = js.join([(b, 15, 21), (a, 1, 21)], FPS)
    s = pa["is_static"].reshape(-1) > 0.5
    n_s, n_d = int(s.sum()), int((~s).sum())
    p = c["params"]
    assert "identical in all sections" in capsys.readouterr().out
    assert len(p["means"]) == n_s + 2 * n_d and "cam_gain" not in p
    assert c["n_frames"] == 35 and c["window_ramp"] == pytest.approx(6 / FPS)
    assert torch.allclose(p["times"][n_s + n_d:], pb["times"][~s] + 14 / FPS)
    # the ramps of both sections cover the shared frames 15-21
    assert p["window"][n_s].tolist() == pytest.approx([-1e6, 20 / FPS])
    assert p["window"][-1].tolist() == pytest.approx([14 / FPS, 1e6])


def test_join_warns_about_different_static_rows(tmp_path, capsys):
    a, _ = _section(tmp_path, "a.pt", 0)
    b, _ = _section(tmp_path, "b.pt", 1)
    js.join([(a, 1, 21), (b, 15, 21)], FPS)
    assert "NOT identical" in capsys.readouterr().out


@pytest.mark.parametrize("sections", [
    [("a", 1, 10), ("b", 11, 10)], [("a", 1, 10), ("b", 8, 10), ("c", 14, 10)], [("a", 1, 30), ("b", 5, 28), ("c", 7, 40)]])
def test_join_rejects_bad_overlaps(sections):
    with pytest.raises(SystemExit):
        js.join(sections, FPS)


def test_viewer_shows_each_section_in_its_own_time(viewer_mod, tmp_path):  # noqa: F811
    a, pa = _section(tmp_path, "a.pt", 0)
    b, _ = _section(tmp_path, "b.pt", 1, static_from=pa)
    out = tmp_path / "all.pt"
    torch.save(js.join([(a, 1, 21), (b, 15, 21)], FPS), out)
    cfg = viewer_mod.ConfigTriGS(ckpt=str(out), device="cpu", use_spatial_filter=False)
    s = viewer_mod.SplatsTriGS.from_path(cfg.ckpt, cfg, verbose=False)
    n_s = int((pa["is_static"] > 0.5).sum())
    end_a = n_s + N - n_s
    assert cfg.fps == FPS and cfg.total_frames == 35
    assert int(s.visible_at(5, 0.2)[0].max()) < end_a
    late = s.visible_at(30, 1.2)[0]
    assert not bool(((late >= n_s) & (late < end_a)).any())
