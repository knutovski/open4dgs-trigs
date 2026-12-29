# v0.1.0-macos.2 — cameras inside the scene, mixed lenses, 360 cameras

**Please update from v0.1.0-macos.1 if any of your cameras stands inside the scene.** The mpsplat wheel in that release produces NaN gradients for points behind a camera; training then collapses without an error message.

## Fixed
- NaN gradients for points behind the camera (patch for mpsplat, Metal projection backward). Reported independently in [mpsplat pull request 2](https://github.com/zacsmms/mpsplat/pull/2).
- Wrong gradients from empty image tiles in mpsplat ([pull request 3](https://github.com/zacsmms/mpsplat/pull/3) by Zhiheng Jiang, included here). The measurements below were made before this fix was added.
- Training stops on non-finite gradients instead of silently setting positions to 0.
- Fisheye images are undistorted to the pinhole model the renderer uses (output limited to 120°), and each camera uses its own lens type.

## New
- Calibration of mixed rigs: camera groups with their own model and start values (`--camera-groups`), fixed rigs for views cut from 360 cameras (`--rig-config`).
- Point preparation and sync accept explicit camera pairs (`--camera-pairs`, `--pairs`); views of the same 360 camera are never paired.
- Capture tools: extraction of mixed cameras from one `capture.json`, 360-to-perspective views, calibration through a 360 walkthrough. See `macos/capture.py`, `calib_walk.py`, `select_pairs.py`, `eval_views.py` and section 5 of MACOS.md.
- Epipolar diagnosis for all camera models.
- `--config.extra-views-dir`: extra photos that supervise only the static scene, for example frames of a walkthrough of the empty room. `--config.extra-views-per-step` sets how many are used per step.
- `--config.dynamic-zone-json`: moving primitives are allowed only inside a box; everything outside stays static.
- `--config.photo-ignore-root`: masks for photo regions that must not supervise colour.
- `--config.random-background`, `--config.max-sh-degree`, `--gt-cache-size`.
- `--config.dynamic-labels-root`, `--config.dynamic-dropout`, `--config.dynamic-view-dependent`, `--config.update-visited-rows-only`: experimental, off by default; no measured benefit on their own so far.
- Faster playback in the viewer on MPS.
- The PSNR evaluation during training now uses the learned colour correction of each camera.
- `macos/join_sections.py` joins overlapping sections of a long capture into one checkpoint; the viewer and `trigs-export-plys` play it with a cross-fade.
- Messages and help of all scripts in `macos/` are in English.

## Tested
Mac Studio M5 Max, 128 GB. One run per setting, no repeats, so small differences are not significant. PSNR after a per-image colour fit.
- Synthetic mixed rig (4 normal, 3 fisheye, 2 × 360): position error ≤ 3.7 mm in a 10 m room, rotation ≤ 0.05°, focal length < 0.1 %.
- Real orchestra capture (9 cameras, 19 views, 1080p to 8K 360, 25 fps) with a 360 walkthrough: all views registered, mean reprojection error 0.90 px, median RoMa epipolar error 1.09 px.

Short runs on a second take of the orchestra (12 frames, 3,000 steps, half resolution, one camera held out):

| Change | Training cameras | Room, 30 unseen viewpoints | Held-out camera |
| --- | --- | --- | --- |
| Baseline | 25.55 dB | 19.00 dB | 17.97 dB |
| + cameras aligned in time (up to 3 frames apart) | 25.72 dB | 19.00 dB | 17.89 dB |
| + camera colours matched, 203 walkthrough photos | 25.93 dB | 23.76 dB | 16.93 dB (reference photo also colour-matched, not comparable with the rows above) |
| + point matching limited to the players, twice the matches | 27.26 dB | 23.72 dB | 17.02 dB |

One section (111 frames, 1.63 M primitives, 21,000 steps, all cameras trained): 31.0 dB at the training cameras (26.5 dB in moving regions), 25.7 dB for the room at 30 unseen viewpoints. Point preparation 88 min, training 6 h 26 min, peak 26.1 GB.

Whole take (423 frames, 17 s) as one model: four sections of 111 frames, joined after a second training pass (3 h 04 min to 3 h 15 min per section) in which all sections shared the same frozen static rows. Mean change of static image regions across the three joins: 0.47 to 0.58 of 255, compared with 0.21 to 0.27 between frames without a join. The second pass costs 0.2 to 1.1 dB at the training cameras (29.9 to 30.9 dB). It is not part of this release; without it the joins are visible.

- Test suites: open4dgs-trigs 288 passed, 5 failed, 3 skipped, on the CPU and on MPS (29 Dec 2026); the 5 failures are known issues of the upstream tests, listed in MACOS.md; open4dgs-core 246 passed.

## Known limitations
- Sub-frame sync from video (`calculate-sync.py`) failed on the first take (122 frames): motion of about 0.4 px per frame is below the calibration error. The time alignment in the table above was done with a separate script that is not included.
- 360 cameras are used as perspective views; panoramas are not trained directly.
- **Viewpoints between the cameras:** with cameras 3 to 8 m apart (estimated scale), the players break up into fragments away from the camera positions. At a camera the image is good; about 15 cm to the side is usable, from about 60 cm nearby players fall apart. More points and longer training did not change this. The static room is not affected.
- Sections that were trained independently show a colour step when joined (see MACOS.md, section 5).
- An interrupted training run cannot be resumed.
- `dynamic-zone-json`, `extra-views-dir`, `dynamic-labels-root` and `photo-ignore-root` do not work with chunked training.
- Regularisation weights are averaged over all primitives, so long sequences are regularised more weakly per primitive. Raising them (together with the relocation interval) improved a 53-frame test capture from 25.0 to 25.6 dB on the moving person.

## Assets
| File | What it is |
| --- | --- |
| `trigs-0.1.0+macos.2-py3-none-any.whl` | the trainer package of this release |
| `mpsplat-1.5.3+macos.2-py3-none-any.whl` | mpsplat commit `5a6bf1b` (provides `gsplat`) with the two patches in `macos/patches/`, Apache-2.0; tests left out |
| `LICENSE-mpsplat.txt` | mpsplat's license |
| `requirements-macos-lock.txt` | exact versions this release was tested with (torch 2.15.0, Python 3.13) |
| `SHA256SUMS` | checksums of the files above |

Installation: [MACOS.md](https://github.com/knutovski/open4dgs-trigs/blob/macos-port/MACOS.md#install-from-a-github-release-prebuilt-wheels). Unofficial port, based on upstream commits `ed7a84a` (open4dgs-trigs) and `3cac7ba` (open4dgs-core); not affiliated with or endorsed by the original authors.

## License
Trainer code: AGPL-3.0 (source in this repository). mpsplat: Apache-2.0. See THIRD_PARTY_NOTICES.md.
