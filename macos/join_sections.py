#!/usr/bin/env python3
"""Join TRiGS checkpoints of consecutive, overlapping sections of one capture into a single checkpoint.

Usage: python join_sections.py <out.pt> <ckpt>:<first_frame>:<n_frames> [...] --fps 25
  example: join_sections.py runs/all/trigs_ckpt.pt runs/s1/trigs_ckpt.pt:1:111 runs/s2/trigs_ckpt.pt:105:111 --fps 25

first_frame counts in the whole capture; all neighbours must overlap by the same number of frames (at least 2). Dynamic
rows get a time window (``params["window"]``, see trigs.core.time_window) and cross-fade over the overlap. Static rows are
taken from the first section only. That is seamless only if every section was trained with the same, unchanged static rows;
the script says whether that is the case. All sections must share one coordinate frame. CPU only, no training.
"""
import argparse
from pathlib import Path

import torch

FOREVER = 1e6
SAME = ("means", "scales", "opacities", "sh0", "shN")


def load(path):
    p = torch.load(path, map_location="cpu", weights_only=False)["params"]
    n = len(p["means"])
    if "window" in p:
        raise SystemExit(f"{path} is already a joined checkpoint")
    # per-camera values and training masks are not part of the scene
    rows = {k: v.detach() for k, v in p.items() if torch.is_tensor(v) and v.ndim and len(v) == n and k != "chunk_train_mask"}
    return rows, rows["is_static"].reshape(-1) > 0.5


def join(sections, fps):
    """sections: [(path, first_frame, n_frames), ...] -> checkpoint dict"""
    sections = sorted(sections, key=lambda s: s[1])
    overlap = {a[1] + a[2] - b[1] for a, b in zip(sections, sections[1:])}
    if len(overlap) != 1 or min(overlap) < 2:
        raise SystemExit(f"neighbouring sections must overlap by the same number of frames (>= 2), found {sorted(overlap)}")
    if any(c[1] < a[1] + a[2] for a, c in zip(sections, sections[2:])):
        raise SystemExit("a section may only overlap its direct neighbours")
    ramp, origin, out, first, same = (overlap.pop() - 1) / fps, sections[0][1], {}, None, True
    for i, (path, start, n) in enumerate(sections):
        p, static = load(path)
        t0 = (start - origin) / fps
        if first is None:
            keys, first = list(p), {k: p[k][static] for k in p}
            out = {k: [first[k]] for k in keys}
            out["window"] = [torch.tensor([[-FOREVER, FOREVER]]).repeat(int(static.sum()), 1)]
        else:
            if set(keys) != set(p):
                raise SystemExit(f"{path}: different parameters {sorted(set(keys) ^ set(p))}")
            same &= all(first[k].shape == p[k][static].shape and torch.equal(first[k], p[k][static]) for k in SAME if k in p)
        for k in keys:
            out[k].append(p[k][~static] + t0 if k == "times" else p[k][~static])
        w = [-FOREVER if i == 0 else t0, FOREVER if i == len(sections) - 1 else t0 + (n - 1) / fps]
        out["window"].append(torch.tensor([w]).repeat(int((~static).sum()), 1))
        print(f"{path}: frames {start}-{start + n - 1}, {int((~static).sum()):,} dynamic rows")
    params = {k: torch.cat(v) for k, v in out.items()}
    print(f"static rows of the first section: {len(first['means']):,}; " + ("identical in all sections" if same else
          "NOT identical in the other sections - expect a visible step where the sections meet"))
    last = sections[-1]
    degree = round((params["shN"].shape[1] + 1) ** 0.5) - 1 if "shN" in params else 0
    return dict(params=params, fps=float(fps), n_frames=last[1] + last[2] - origin, sh_degree=degree, window_ramp=ramp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("sections", nargs="+", help="<ckpt>:<first_frame>:<n_frames>")
    ap.add_argument("--fps", type=float, required=True)
    a = ap.parse_args()
    if len(a.sections) < 2:
        ap.error("at least two sections are needed")
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists")
    ckpt = join([(p, int(f), int(n)) for p, f, n in (s.rsplit(":", 2) for s in a.sections)], a.fps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, a.out)
    print(f"{a.out}: {len(ckpt['params']['means']):,} rows, {ckpt['n_frames']} frames, {a.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
