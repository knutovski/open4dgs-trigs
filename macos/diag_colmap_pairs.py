"""Cross-check: epipolar error of COLMAP's own correspondences (same formula as diag_epipolar.py) and image
coverage of the COLMAP points. Usage: python diag_colmap_pairs.py <capture_dir>"""
import sys, itertools
from pathlib import Path
import numpy as np, pycolmap
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cam_geometry
C = Path(sys.argv[1])
rec = pycolmap.Reconstruction(str(C / "sparse/0"))
cams = cam_geometry.load(C)
imgs = {Path(im.name).parent.name: im for im in rec.images.values()}
for n, im in sorted(imgs.items()):
    xy = np.array([p.xy for p in im.points2D if p.has_point3D()])
    if not len(xy): print(f"{n}: 0 observations (pose only through the 360 rig)"); continue
    occ = np.zeros((6, 8), bool); occ[(xy[:, 1] / cams[n].h * 6).astype(int).clip(0, 5), (xy[:, 0] / cams[n].w * 8).astype(int).clip(0, 7)] = True
    print(f"{n}: {len(xy)} observations, coverage {occ.mean()*100:.0f}% of 8x6 cells, y range {xy[:,1].min():.0f}..{xy[:,1].max():.0f}")
for a, b in itertools.combinations(sorted(imgs), 2):
    if cam_geometry.colocated(cams[a], cams[b], cams): continue
    oa = {p.point3D_id: p.xy for p in imgs[a].points2D if p.has_point3D()}
    ob = {p.point3D_id: p.xy for p in imgs[b].points2D if p.has_point3D()}
    common = sorted(set(oa) & set(ob))
    if len(common) < 8: print(f"{a}-{b}: only {len(common)} shared points"); continue
    pa = np.array([oa[i] for i in common]); pb = np.array([ob[i] for i in common])
    e = cam_geometry.epipolar_px(cams[a], cams[b], pa, pb); e = e[np.isfinite(e)]
    print(f"{a}-{b}: {len(common)} COLMAP correspondences | epipolar error median {np.median(e):.2f} px, p90 {np.percentile(e,90):.2f}")
