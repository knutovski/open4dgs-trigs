"""macos/capture.py and macos/select_pairs.py (no videos, no models needed)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

MACOS = Path(__file__).parents[1] / "macos"
SPEC = importlib.util.spec_from_file_location("capture", MACOS / "capture.py")
capture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture)


def test_view_rotation_directions():
    # panorama frame: x right, y down, z forward; rows of cam_from_pano are the camera axes
    assert np.allclose(capture.view_rotation(0, 0), np.eye(3))
    assert np.allclose(capture.view_rotation(90, 0)[2], [1, 0, 0], atol=1e-12)   # looks right
    assert np.allclose(capture.view_rotation(0, 90)[2], [0, -1, 0], atol=1e-12)  # looks up


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (60, 0), (180, 0), (-120, 35), (17, -80)])
def test_quaternion_matches_rotation(yaw, pitch):
    r = capture.view_rotation(yaw, pitch)
    w, x, y, z = capture.quat_wxyz(r)
    q = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(q, r, atol=1e-9)


def test_views_cover_the_horizon_and_form_one_rig():
    vs = capture.views_360("cam01", dict(views=6, view_fov=90), 7680, 1920)
    assert [v["name"] for v in vs] == [f"cam01_{c}" for c in "abcdef"]
    assert sorted(v["yaw"] for v in vs) == [-180, -120, -60, 0, 60, 120]
    assert {v["size"] for v in vs} == {1920}
    rig, group = capture.rig_and_group("cam01", vs)
    assert len(rig["cameras"]) == 6 and rig["cameras"][0]["ref_sensor"]
    assert group["constant"] and group["params"] == pytest.approx([960, 960, 960, 960])


def test_select_pairs_reads_the_diag_epipolar_log(tmp_path):
    line = "{}-{}: {} matches (cert>0.5) | epipolar error px median 1.00, p75 1.50, p90 2.00, share >2.5px {}%"
    src = (MACOS / "diag_epipolar.py").read_text()
    assert "matches (cert>0.5) | epipolar error px median" in src and "share >2.5px" in src
    log, out = tmp_path / "log.txt", tmp_path / "pairs.json"
    log.write_text("\n".join([line.format("a", "b", 3000, 5), line.format("a", "c", 2000, 10),
                              line.format("b", "c", 3000, 90), "a-d: only 12 confident matches (little shared view)"]))
    subprocess.run([sys.executable, MACOS / "select_pairs.py", log, out], check=True)
    assert json.loads(out.read_text()) == ["a-b", "a-c"]
