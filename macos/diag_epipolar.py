"""Epipolarfehler von RoMa-v2-Matches gegen reference_export.json (verzeichnungskorrigiert), je Kamerapaar.
Aufruf: python diag_epipolar.py <capture_dir> [frame] [setting: fast|precise]"""
import sys, itertools
from pathlib import Path
import numpy as np, cv2, torch
C = Path(sys.argv[1]); F = int(sys.argv[2]) if len(sys.argv) > 2 else 1; S = sys.argv[3] if len(sys.argv) > 3 else "precise"
root = Path(__file__).resolve().parents[2]  # workspace (parent of open4dgs-trigs)
sys.path.insert(0, str(root / "open4dgs-core/prep/init"))
from roma_backends import create_roma_backend
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cam_geometry
cams = cam_geometry.load(C)
names = sorted(cams)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
roma = create_roma_backend(backend="v2", device=dev, v2_setting=S)
img = lambda n: C / "images" / n / f"{F:06d}.jpg"
rgb = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
allerr = []
for a, b in itertools.combinations(names, 2):
    if cam_geometry.colocated(cams[a], cams[b], cams): continue
    ia, ib = rgb(img(a)), rgb(img(b))
    dense = roma.build_dense(img(a), img(b), ia, ib)
    pa, pb, cert = roma.sample_points_from_dense(dense, num=6000)
    keep = cert > 0.5; pa, pb = pa[keep], pb[keep]
    if len(pa) < 200: print(f"{a}-{b}: nur {len(pa)} sichere Matches (kaum gemeinsames Bildfeld)"); continue
    e = cam_geometry.epipolar_px(cams[a], cams[b], pa, pb); e = e[np.isfinite(e)]
    allerr.append(e)
    print(f"{a}-{b}: {len(e)} Matches (cert>0.5) | Epipolarfehler px median {np.median(e):.2f}, p75 {np.percentile(e,75):.2f}, p90 {np.percentile(e,90):.2f}, Anteil >2.5px {100*(e>2.5).mean():.0f}%")
e = np.concatenate(allerr)
print(f"GESAMT ({S}, Frame {F}): median {np.median(e):.2f} px, p90 {np.percentile(e,90):.2f}, >2.5px {100*(e>2.5).mean():.0f}%")
