"""Compare exported PLYs with the undistorted source frames, for all camera models (same undistortion as the trainer).
Usage: python eval_views.py <run_dir> <out_prefix> [--holdout cam04] [--frames 0 6 11] [--show cam04 cam03 ...]
Reads run_args.json and plys/. PSNR raw and after a colour fit (gain + offset per channel, because the cameras are
exposed differently). Frames count from 0 = first frame of the run."""
import argparse, json, math
from pathlib import Path
import numpy as np, torch, cv2
from gsplat import rasterization
from trigs.io.dataset import FreeTimeDataset, FreeTimeParser
ap = argparse.ArgumentParser(); ap.add_argument("run", type=Path); ap.add_argument("out"); ap.add_argument("--holdout", nargs="*", default=[])
ap.add_argument("--frames", type=int, nargs="+", default=[0, 6, 11]); ap.add_argument("--show", nargs="*", default=None); a = ap.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"; ra = json.load(open(a.run / "run_args.json"))
P = FreeTimeParser(ra["data_dir"], factor=ra.get("data_factor", 1), start_frame=ra["start_frame"], end_frame=ra["end_frame"] + 1); ds = FreeTimeDataset(P, test_set=[])
def read_ply(p):
    with open(p, "rb") as fh:
        props, n = [], 0
        while (line := fh.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"): n = int(line.split()[-1])
            elif line.startswith("property"): props.append(line.split()[-1])
        arr = np.frombuffer(fh.read(n * 4 * len(props)), np.float32).reshape(n, len(props))
    return {k: arr[:, i] for i, k in enumerate(props)}
psnr = lambda x, y: -10 * math.log10(max(float(((x - y) ** 2).mean()), 1e-12)); res = {n: [] for n in P.camera_names}; show = a.show or (a.holdout + [n for n in P.camera_names if "_" not in n and n not in a.holdout][:5]); tiles = []
for fr in a.frames:
    d = read_ply(sorted((a.run / "plys").glob("frame_*.ply"))[fr]); T = lambda ks: torch.from_numpy(np.stack([d[k] for k in ks], 1).copy()).to(dev)
    nr = len([k for k in d if k.startswith("f_rest_")]); K_sh = nr // 3 + 1
    sh = T(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None]
    if nr: sh = torch.cat([sh, T([f"f_rest_{i}" for i in range(nr)]).reshape(-1, 3, K_sh - 1).transpose(1, 2)], 1)
    g = dict(means=T(["x", "y", "z"]), quats=torch.nn.functional.normalize(T(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=-1), scales=T(["scale_0", "scale_1", "scale_2"]).exp(), opacities=torch.sigmoid(T(["opacity"])[:, 0]), colors=sh)
    for ci, n in enumerate(P.camera_names):
        s = ds[ds.pairs.index((ci, fr))]; gt = s["image"].cpu().numpy() / 255; H, W = gt.shape[:2]
        with torch.no_grad(): im, al, _ = rasterization(**g, viewmats=torch.linalg.inv(s["camtoworld"])[None].to(dev), Ks=s["K"][None].to(dev), width=W, height=H, sh_degree=int(math.isqrt(K_sh) - 1), packed=False)
        r = im[0].clamp(0, 1).cpu().numpy(); fit = r.copy()
        for c in range(3): A = np.c_[r[..., c].ravel(), np.ones(H * W)]; q = np.linalg.lstsq(A, gt[..., c].ravel(), rcond=None)[0]; fit[..., c] = np.clip(r[..., c] * q[0] + q[1], 0, 1)
        res[n].append((psnr(r, gt), psnr(fit, gt), float(al.mean())))
        if n in show and fr == a.frames[len(a.frames) // 2]:
            t = np.concatenate([gt, fit], 1); t = cv2.resize(t, (1600, round(1600 * t.shape[0] / t.shape[1]))); t = (cv2.cvtColor(t.astype(np.float32), cv2.COLOR_RGB2BGR) * 255).astype(np.uint8).copy(); cv2.putText(t, n + (" (not trained)" if n in a.holdout else ""), (15, 40), 0, 1.1, (0, 0, 255), 3); tiles.append((show.index(n), t))
print(f"Splats in frame {a.frames[-1]}: {len(g['means'])}\n{'Camera':10}{'PSNR raw':>10}{'colour fit':>11}{'alpha':>9}")
for n, v in res.items(): m = np.mean(v, 0); print(f"{n:10}{m[0]:10.2f}{m[1]:11.2f}{m[2]:9.2f}" + ("   <- held out" if n in a.holdout else ""))
tr = [np.mean(v, 0)[1] for n, v in res.items() if n not in a.holdout]; print(f"Mean of the training cameras (colour fit): {np.mean(tr):.2f} dB" + "".join(f" | {n}: {np.mean(res[n], 0)[1]:.2f} dB" for n in a.holdout))
cv2.imwrite(a.out + ".jpg", np.concatenate([t for _, t in sorted(tiles, key=lambda x: x[0])], 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
