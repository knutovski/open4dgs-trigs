# Open4DGS on macOS (Apple Silicon)

*Unofficial port; not affiliated with or endorsed by the Open4DGS authors.*

This fork runs the TRiGS trainer (`open4dgs-trigs`) and the main Open4DGS-Core preparation steps on an
Apple Silicon Mac without an NVIDIA GPU, using the PyTorch **MPS** backend. CUDA code paths are kept: on an
NVIDIA host the fork behaves like upstream.

> **Status (29 Dec 2026):** the full pipeline runs on an Apple Silicon Mac: frame extraction, COLMAP
> calibration, sub-frame sync, point preparation (RoMa v2 + MEMFOF on MPS), training, evaluation and PLY
> export. Tested end-to-end with synthetic data, a 4-camera capture and an orchestra capture with nine
> mixed cameras (normal, fisheye, 360) and 423 frames. At the camera positions the results are good; views
> between widely spaced cameras still break up, see [section 8](#8-lessons-from-an-orchestra-capture-9-cameras).

Tested on: Mac Studio, Apple M5 Max, 128 GB unified memory, macOS 27.2.1, Python 3.13.17, PyTorch 2.15.0,
COLMAP 4.2.1 (Homebrew, no GPU), uv 0.13.5.

Upstream base: `ASU-NEM-Labs/open4dgs-trigs@ed7a84a`, `ASU-NEM-Labs/open4dgs-core@3cac7ba`
(both 18 Nov 2026); port branch `macos-port` in both repositories.

## 1. Install

Prerequisites: Xcode Command Line Tools, [uv](https://docs.astral.sh/uv/), git. For preparation also
[Homebrew](https://brew.sh) with `brew install colmap` and `ffmpeg`/`ffprobe` on the `PATH`.

Use one workspace folder holding both forks side by side. Everything else (virtual environment,
Python, model caches) is created inside it.

```bash
mkdir -p ~/Projekte/open4dgs-mac && cd ~/Projekte/open4dgs-mac
git clone -b macos-port https://github.com/knutovski/open4dgs-trigs open4dgs-trigs
git clone -b macos-port https://github.com/knutovski/open4dgs-core  open4dgs-core
open4dgs-trigs/macos/install.sh            # trainer only
open4dgs-trigs/macos/install.sh --prep     # also RoMa v2 + MEMFOF for open4dgs-core/prep
```

`install.sh` clones [mpsplat](https://github.com/zacsmms/mpsplat) at a pinned commit, applies the fixes in `macos/patches/`, creates `.venv`
(Python 3.13 managed by uv inside the workspace) and installs:

| Package | macOS choice |
| --- | --- |
| `torch` / `torchvision` | 2.15.0 / 0.29.2 from PyPI (MPS build). Upstream pins 2.10.0+cu128. |
| `gsplat` | **mpsplat** (same `gsplat` package and API as gsplat 1.5.3, Metal kernels). No CUDA build. |
| `pytorch3d` | not installed; replaced by `trigs.compat.ops` |
| `fused_ssim` | not installed (CUDA only); replaced by `trigs.compat.ops.ssim_fused_compatible` |
| everything else | exact versions from upstream `uv.lock` (`macos/requirements-mac.txt`), e.g. gsply 0.2.16, pycolmap 4.0.3 |

It also runs `macos/fix_libomp.sh`: torch and pycolmap each bundle `libomp.dylib`, and importing both
aborts Python with `OMP: Error #15`. The script points pycolmap's copy at torch's (inside the venv only).
**Re-run it after reinstalling torch or pycolmap.** Do not use `KMP_DUPLICATE_LIB_OK=TRUE` instead.

Model weights (`--prep`, downloaded on first use, ~1.4 GB) go to `<workspace>/.cache` when you
`source open4dgs-trigs/macos/env.sh` first.

### Install from a GitHub release (prebuilt wheels)

Each release of this fork attaches `trigs-*.whl`, `mpsplat-*.whl` (built from the pinned mpsplat commit plus the two fixes in
`macos/patches/`, Apache-2.0, see `LICENSE-mpsplat.txt`) and `requirements-macos-lock.txt` (the exact package
versions the release was tested with). With the two forks cloned as above:

```bash
gh release download v0.1.0-macos.2 -R knutovski/open4dgs-trigs -D release
open4dgs-trigs/macos/install.sh --from-release=release
```

Do not use the mpsplat wheel of `v0.1.0-macos.1`: with a camera inside the scene it produces NaN gradients.

The wheels are pure Python (mpsplat compiles its Metal shaders at run time) and need Python 3.13 on Apple Silicon.

## 2. Check the installation

```bash
cd ~/Projekte/open4dgs-mac && source open4dgs-trigs/macos/env.sh
TRIGS_DEVICE=cpu .venv/bin/python -m pytest open4dgs-trigs/tests -q   # CPU
.venv/bin/python -m pytest open4dgs-trigs/tests -q                    # MPS (auto)
```

Result on the test machine: 288 passed, 5 failed, 3 skipped, on the CPU and on MPS (29 Dec 2026). The 5 failures fail identically with the **unmodified upstream
code** in the same environment (test issues, not port issues):
`test_colmap_mask_loader` (2: expects `.png`, loader default is `.jpg`),
`test_ply_pipeline::test_ply_frames_build_current_canonical_contract` and
`::test_ply_target_count_is_applied_before_initialization` (patch `sys.modules["gsply"]` after `GSTensor`
was already imported), `::test_ply_target_helpers_are_exact_and_reproducible` (depends on a random subset;
whether it passes with upstream torch 2.10 is untested).

## 3. Quick end-to-end run (synthetic data)

```bash
.venv/bin/python open4dgs-trigs/macos/make_synth_dataset.py data/synth01      # 6 cams x 10 frames, 480x270
.venv/bin/trigs-train-colmap --data-dir data/synth01 --npz-path data/synth01/keyframes.npz \
    --output-dir runs/synth01 --start-frame 0 --end-frame 9 --keyframe-step 3 --config.n-steps 1000
.venv/bin/trigs-eval-colmap --data-dir data/synth01 --runs runs/synth01 --step -1 \
    --out-dir runs/synth01/eval --shutter captured
.venv/bin/trigs-export-plys --ckpt-path runs/synth01/trigs_ckpt.pt --output-dir runs/synth01/plys \
    --n-frames 10 --fps 30
.venv/bin/python open4dgs-trigs/macos/render_ply_compare.py data/synth01 runs/synth01/plys compare.png
```

For real captures, `macos/render_real_compare.py <capture> <ply_dir> out.jpg` renders exported PLYs from the
calibrated cameras next to the undistorted source frames.

The generator renders a known scene (static room plus a moving, rotating sphere) with mpsplat and writes
`sparse/0`, `images/camXX/`, and a `keyframes.npz` in the format of `prep-roma-trigs-memory.py`.

### Interactive viewer

```bash
.venv/bin/python -m trigs.core.viewer --ckpt runs/<name>/trigs_ckpt.pt --fps 50 --total-frames <N> \
    --temporal-threshold 0.01 --start-camera-json <capture>/reference_export.json --start-camera cam01
```

Joined checkpoints (section 5) play in the same viewer.

Open http://localhost:8080 in a new browser tab. `--start-camera-json/--start-camera` (added in this fork)
opens the view at a calibrated capture camera; with few cameras the reconstruction is only usable near those
viewpoints. On MPS the viewer renders with `packed=False` (mpsplat has no packed path).

## 4. Real captures: preparation on macOS

Follow upstream [docs/run-pipeline.md](https://github.com/ASU-NEM-Labs/open4dgs-core/blob/main/docs/run-pipeline.md).
macOS specifics:

- `--device` defaults to `auto` (CUDA → MPS → CPU) in `prep-roma-trigs-memory.py`, `calculate-sync.py`,
  `visual-epipolar-sync.py`, `generate_masks.py`, `match_pairs_scaled.py` and the `audit-*` scripts.
- `build-colmap-ref-trigs.py` detects COLMAP 4 option names (`FeatureExtraction.*`/`FeatureMatching.*`)
  and uses CPU SIFT when COLMAP has no GPU support (Homebrew build). Feature extraction is slower than
  with CUDA.
- **Frame rate:** any frame rate works, but many prep scripts default to `--fps 60`. Pass the capture's rate
  (e.g. `--fps 50`) to every step. In 50 Hz mains countries, record artificial light at 50 fps with a
  1/100 or 1/200 s shutter to avoid flicker.
- **Calibration with few identical cameras:** `build-colmap-ref-trigs.py --single-camera --camera-model RADIAL`
  shares one intrinsics set; per-camera `OPENCV` models from one image each were unusable (see section 9).
  `--max-num-features`/`--sift-peak-threshold` raise SIFT density. Prep scripts accept `RADIAL`.
- **Cameras without timecode** (e.g. DJI Osmo Pocket 3): `extract_synced_sequence.py` needs embedded
  timecode. Instead, align the clips frame-accurately (e.g. by audio in an editor), export one file per
  camera with identical start and length, unchanged resolution and frame rate, no stabilisation, and use
  `prep/extract/extract_synthetic_multiview.py`. `calculate-sync.py` then solves the remaining sub-frame
  offsets visually. Make sure the export does not end on a black frame.
- Rolling-shutter readout of other cameras is unknown upstream (15 ms is the Sony RX0 II at 60 fps).
  `calculate-sync.py --rs-mode report` and `prep/sync/audit-rolling-shutter.py` estimate it.
- Default point-prep route in this repo's README (`--roma-input-dir`, `trigs.init.roma_combine`) does not
  match the current trainer (missing `accelerations`, `source_frames`); use the `prep-roma-trigs-memory.py`
  NPZ (upstream issue, not macOS-specific).

## 5. Mixed cameras, 360 cameras and long captures

### Capture and calibration

`macos/capture.py` splits a capture with normal, fisheye and 360 cameras into frames. Put one clip per camera (same start,
length and frame rate) into `<capture>/videos/`, 360 cameras exported as 2:1 equirectangular video:

```bash
.venv/bin/python open4dgs-trigs/macos/capture.py probe   <capture>   # checks the clips, writes a draft capture.json
# edit capture.json: lens, group (identical cameras with identical settings), hfov_deg
.venv/bin/python open4dgs-trigs/macos/capture.py extract <capture>   # images/, camera_groups.json, rig_config.json
```

Each 360 camera becomes six 90° perspective views that share one position. The calibration can use the two files directly
(`build-colmap-ref-trigs.py --camera-groups ... --rig-config ...`) or, if the fixed cameras share too few features, a
walkthrough of the empty or paused scene with a 360 camera (`"lens": "walk"` in `capture.json`):

```bash
.venv/bin/python open4dgs-trigs/macos/capture.py walk <capture>      # sharpest frame per time window
.venv/bin/python open4dgs-trigs/macos/calib_walk.py   <capture>      # sparse/0, reference_export.json, calib_layout.png
.venv/bin/python open4dgs-trigs/macos/diag_epipolar.py <capture> 1 precise | tee epipolar.log
.venv/bin/python open4dgs-trigs/macos/select_pairs.py epipolar.log <capture>/pairs.json
```

Pass the pairs to `prep-roma-trigs-memory.py` with `--camera-pairs` (comma-separated). Views of one 360 camera are never
paired. `macos/eval_views.py` compares exported PLYs with the source frames for all camera models.

### Training options for rooms with few cameras (all off by default)

| Option | Effect |
| --- | --- |
| `--config.random-background` | random colour behind the render, so holes in dark surfaces are penalised |
| `--config.extra-views-dir` | extra photos; entries marked `"static": true` in `views.json` supervise only static rows (format: `src/trigs/io/extra_views.py`) |
| `--config.dynamic-zone-json` | dynamic rows only inside a box; needs static points on the walls and the ceiling, otherwise holes appear |
| `--config.dynamic-labels-root` | per-frame labels where dynamic rows may and may not appear |
| `--config.photo-ignore-root` | photo regions that must not supervise colour |
| `--config.update-visited-rows-only` | Adam updates only rows visible in the step; effect not measured on its own |

`extra-views-dir`, `dynamic-zone-json`, `dynamic-labels-root` and `photo-ignore-root` are rejected with chunked training. `--test-every` is accepted but has no
effect in the COLMAP trainer (as upstream); use `--config.holdout-views` to hold out cameras.

### Joining sections of a long capture

A long capture can be trained in overlapping sections (for example 111 frames each, 7 shared) and joined:

```bash
.venv/bin/python open4dgs-trigs/macos/join_sections.py runs/all/trigs_ckpt.pt \
    runs/s1/trigs_ckpt.pt:1:111 runs/s2/trigs_ckpt.pt:105:111 --fps 25
```

The result is one checkpoint. Dynamic rows carry a time window and cross-fade over the shared frames; the viewer and
`trigs-export-plys` support it. **Sections that were trained independently show a visible colour step.** In our test the step
disappeared only after a second training pass in which all sections shared the same frozen static rows and each section also
learned from the previous one in the shared frames. That pass is not part of this release; `join_sections.py` reports
whether the static rows of the sections are identical.

## 6. What the port changes

| Area | Change |
| --- | --- |
| `src/trigs/compat/device.py` | device selection (`auto`, `TRIGS_DEVICE`), synchronize / empty-cache / seeding / RNG-state / OOM helpers, `f64()` (float64 on the CPU for MPS tensors) |
| `src/trigs/compat/ops.py` | `knn_points` (chunked brute force; exact scipy KD-tree for large inputs), `sample_farthest_points` (batched, `lengths`, per-batch `K`), `ssim_fused_compatible` (reproduces `fused_ssim(padding="valid")`). With pytorch3d installed and CUDA tensors, pytorch3d is used. |
| `src/trigs/io/undistort.py`, `dataset.py` | each camera uses its own lens type; fisheye images become pinhole images (at most 120°) |
| `src/trigs/core/trainer.py` | training stops on non-finite gradients; options of section 5; PSNR evaluation uses the learned camera colours |
| `src/trigs/core/time_window.py` | time windows of joined checkpoints |
| `src/trigs/core/viewer.py` | `packed=False` on MPS; backgrounds passed as `[1, 3]` (upstream passed `[3]`, which gsplat 1.5.3 rejects); optional start view at a calibrated camera |
| `src/trigs/**` | hard-coded `"cuda"`/`torch.cuda.*` (60 places) → helpers; device defaults `"auto"`; float64 math moved off MPS (13 places); float64 relocation kernel runs on the CPU for MPS tensors |
| `open4dgs-core/prep/device_compat.py` | same device selection for prep scripts |
| `open4dgs-core/prep/align/build-colmap-ref-trigs.py` | COLMAP 3/4 option names, CPU fallback; `--camera-groups` and `--rig-config` for mixed cameras; new `--single-camera` (shared intrinsics) and SIFT density options (defaults unchanged) |

Environment variables: `TRIGS_DEVICE` (`cpu`, `mps`, `cuda:N`), `TRIGS_KNN_BUDGET` (default 2^28 distances
per chunk), `TRIGS_KNN_KDTREE_MIN_PAIRS` (default 2^32), `TRIGS_COMPAT_FORCE_TORCH=1` (ignore pytorch3d),
`PYTORCH_ENABLE_MPS_FALLBACK` (not needed so far; keep 0 to see unsupported ops).

## 7. Measurements (M5 Max, 128 GB; measured 19 Nov – 29 Dec 2026)

| What | Result |
| --- | --- |
| Rasterization MPS vs CPU (500 splats, SH 3) | image max diff ≤ 4.1e-3, rel. gradient diff ≤ 1.3e-3 |
| `knn_points`, self query, K=11 | 0.1 M pts 0.03 s, 1 M 0.36 s, 4 M 1.36 s (KD-tree; brute force on MPS: 1 M in 444 s) |
| `sample_farthest_points`, 1 M points | → 1,000: 0.28 s, → 10,000: 2.66 s on MPS (CPU 2.05 s / 20.4 s) |
| Training, synthetic (6 cams, 10 frames, 480×270, 20k primitives) | 1,000 steps in 86.6 s total (~12.5 steps/s, 6 cameras per step), peak memory footprint 8.2 GB |
| Quality after 1,000 steps | `trigs-eval-colmap` 34.8 dB (42 pairs; 6.0 dB at step 0); exported PLYs re-rendered vs ground truth 30.5 dB mean |
| RoMa v2 (precise), 480×270 pair | 1.08 s (first call 5.5 s); epipolar error vs known cameras median 0.11 px |
| MEMFOF, 480×270 triplet | 0.08 s (first call 1.3 s) |

Real capture: 4 cameras, 1920×1080, 50 fps, 230 frames (21 Nov 2026):

| Step | Time / memory |
| --- | --- |
| Frame extraction (`extract_synthetic_multiview.py`, JPEG q2) | 1 s |
| COLMAP reference (`build-colmap-ref-trigs.py`, CPU SIFT, 4 images) | 9–35 s |
| `calculate-sync.py`, 1080p, 72 frame/pair measurements | 168 s, 0.5 GB |
| `prep-roma-trigs-memory.py` (45 keyframes, RoMa v2 + MEMFOF on MPS) | 26 min, peak 9.2 GB |
| Training, 300 steps (108k primitives, 4 cameras per step) | 53 s total, ~8.9 steps/s at the start |
| Training, 10,000 steps | 1 h 51 min, peak 5.4 GB (slowed to ~1 step/s, see section 9) |
| Export 230 PLYs | 3.6 GB, 62–76k primitives per frame |

Real capture: orchestra, 9 cameras, 19 views, half resolution, 25 fps (27–29 Dec 2026):

| Step | Time / memory |
| --- | --- |
| Point preparation, 111 frames (22 keyframes) | 88 min |
| Training, 111 frames, 1.63 M primitives, 21,000 steps | 6 h 26 min, peak 26.1 GB |
| Joined checkpoint, 423 frames | 2.46 M primitives, 924 MB |

## 8. Lessons from an orchestra capture (9 cameras)

- **Camera spacing decides, not training time.** With neighbouring cameras 3 to 8 m apart (estimated scale) the image is good
  at a camera and usable about 15 cm to the side; from about 60 cm nearby players break up. More start points and longer
  training did not help a held-out camera (16.9 to 18.0 dB in four short runs).
- **360 cameras do not add depth by themselves.** All views of a 360 camera share one position. Here only 10 % of the start
  points were confirmed by three or more cameras.
- **The static room can be good everywhere:** 203 photos from a walkthrough (with matched camera colours) raised 30 unseen room
  viewpoints from 19.0 to 23.8 dB.
- **Cut clips can be several frames apart:** nine clips with a common cut were up to 3.3 frames off (at 25 fps).

## 9. Lessons from a 4-camera capture

These are properties of the data and the method, not of macOS, but they decide the result:

- **Calibration:** with one reference frame from 4 static cameras, COLMAP fits its own SIFT tracks well
  (0.46 px) but covered only 38–52 % of each image; dense RoMa matches over the whole image had a median
  epipolar error of 7–13 px, so `prep-roma-trigs-memory.py` rejected 72–79 % of matches at its 2.5 px gate.
  Use more cameras/overlap or additional calibration images; check with a dense-match epipolar test before
  point preparation: `.venv/bin/python open4dgs-trigs/macos/diag_epipolar.py <capture> 1 precise`
  (median well below 2 px is good).
- **Sync observability:** `calculate-sync.py` needs visible motion across epipolar lines. Slow gestures
  (~0.4 px/frame) left every phase estimate at the search boundary. Start each take with a few seconds of
  vigorous motion seen by all cameras.
- **Training speed depends on splat sizes:** after 10k steps a tail of huge splats (image radius p99 700 px,
  max 5,663 px) raised tile intersections 57× and the time per step from ~0.11 s to ~1.1 s
  (upstream options `--config.max-scale-exp` and `--config.max-scale-anisotropy` cap splat size and are
  off by default; their effect on this capture is untested). Measure early runs at more than one point before extrapolating runtimes.

## Known limitations

- An interrupted training run cannot be resumed.
- Untested so far: chunked training, masks (SAM 2, BGMv2: need a clean background plate
  or extra checkpoints), `trigs-train-plys` and `trigs-train-selfcap` paths, learned camera time offsets.
- Not ported: EasyVolCap / 4K4D camera refinement (needs Torch 2.1 + CUDA 11.8 + tiny-cuda-nn),
  VGGT alignment. Neither is part of the main pipeline.
- No distributed (multi-GPU) training on macOS.
- COLMAP from Homebrew has no GPU support; SIFT runs on the CPU.
- RoMa v2 requests bfloat16 autocast for CUDA only; on MPS it runs in float32 (correct, possibly slower).
- mpsplat routes rolling-shutter/ftheta rasterization through PyTorch reference code; TRiGS uses its own
  rolling-shutter model and does not depend on that path.
- Two `device_synchronize()` calls per training step now also run on MPS (they were CUDA-only); their cost
  has not been measured separately.
