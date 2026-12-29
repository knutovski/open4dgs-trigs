#!/usr/bin/env python3
"""Calibration through a 360 walkthrough: one COLMAP model from walk/ (many positions) and one frame of every fixed
camera. Only the fixed cameras are exported afterwards (sparse/0 + reference_export.json, y points down).
Usage: python calib_walk.py <cap> [--ref-frame 1] [--resume]
  --resume: reuse features/matches in _colmap_walk/ and redo only mapping and export
Needs capture.py extract and capture.py walk first. Also writes calib_layout.png (top view), calib_report.json and the
full model in _colmap_walk/sparse. Expects open4dgs-core next to open4dgs-trigs."""
import argparse, itertools, json, os, shutil, sqlite3, subprocess, sys, time
from pathlib import Path
import numpy as np
TOOLS = Path(__file__).resolve().parent; sys.path.insert(0, str(TOOLS))

def pair_list(fixed, walk_views, n_walk):
    """Image pairs: all fixed-fixed; all fixed-walk; within the walk close in time (neighbouring views) and every 5th position with each other."""
    P = set(); add = lambda a, b: P.add((min(a, b), max(a, b))) if a != b else None
    V = len(walk_views); name = lambda v, i: f"{walk_views[v % V]}/{i:06d}.jpg"
    rig = lambda n: n.split("/")[0].rsplit("_", 1)[0] if "_" in n.split("/")[0] else n
    for a, b in itertools.combinations(fixed, 2):
        if rig(a) != rig(b): add(a, b)
    for f in fixed:
        for i in range(1, n_walk + 1):
            for v in range(V): add(f, name(v, i))
    for i in range(1, n_walk + 1):
        for d in (1, 2, 3, 5, 8):
            if i + d <= n_walk:
                for v in range(V):
                    for dv in (-1, 0, 1): add(name(v, i), name(v + dv, i + d))
    key = range(1, n_walk + 1, 5)
    for i, j in itertools.combinations(key, 2):
        for v in range(V):
            for w in range(V): add(name(v, i), name(w, j))
    return sorted(P)

def rot_quat_wxyz(R):
    from capture import quat_wxyz
    return quat_wxyz(np.asarray(R))

def write_fixed_model(rec, fixed, A, out):
    """COLMAP text model with the fixed cameras only; A rotates the world (X' = A X)."""
    ims = sorted((im for im in rec.images.values() if im.name in fixed), key=lambda im: im.name)
    ids = {im.image_id for im in ims}; tracks = {}
    for pid, p in rec.points3D.items():
        el = [(e.image_id, e.point2D_idx) for e in p.track.elements if e.image_id in ids]
        if el: tracks[pid] = (p, el)
    out.mkdir(parents=True); new = {}
    with open(out / "images.txt", "w") as f:
        for im in ims:
            T = im.cam_from_world(); R = T.rotation.matrix() @ A.T; q, t = rot_quat_wxyz(R), T.translation
            f.write(" ".join([str(im.image_id), *(repr(float(v)) for v in (*q, *t)), str(im.camera_id), im.name]) + "\n"); row = []
            for k, p2 in enumerate(im.points2D):
                if p2.has_point3D() and p2.point3D_id in tracks:
                    new[(im.image_id, k)] = len(row) // 3; row += [f"{p2.xy[0]:.3f}", f"{p2.xy[1]:.3f}", str(p2.point3D_id)]
            f.write(" ".join(row) + "\n")
    with open(out / "cameras.txt", "w") as f:
        for cid in sorted({im.camera_id for im in ims}):
            c = rec.cameras[cid]; f.write(" ".join([str(cid), c.model.name, str(c.width), str(c.height), *(repr(float(v)) for v in c.params)]) + "\n")
    with open(out / "points3D.txt", "w") as f:
        for pid, (p, el) in tracks.items():
            X = A @ p.xyz; tr = " ".join(f"{i} {new[(i, k)]}" for i, k in el if (i, k) in new)
            f.write(f"{pid} {X[0]!r} {X[1]!r} {X[2]!r} ".replace("np.float64(", "").replace(")", "") + " ".join(str(int(v)) for v in p.color) + f" {float(p.error)!r} {tr}\n")
    return ims, len(tracks)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cap", type=Path); ap.add_argument("--ref-frame", type=int, default=1); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(); C = a.cap.resolve(); W = C / "_colmap_walk"; db, img = W / "database.db", W / "images"; T0 = time.time()
    import importlib.util, pycolmap
    sp = importlib.util.spec_from_file_location("bcr", TOOLS.parents[1] / "open4dgs-core/prep/align/build-colmap-ref-trigs.py"); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
    def sh(cmd, tag):
        t = time.time(); print(f"[{t-T0:6.0f} s] {tag} ...", flush=True)
        with open(W / f"{tag}.log", "w") as f: r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
        if r.returncode: print(open(W / f"{tag}.log").read()[-3000:]); sys.exit(f"{tag} failed")
        print(f"           done after {time.time()-t:.0f} s", flush=True)
    walk = json.load(open(C / "walk/walk.json")); n_walk = len(walk["source_frames"]); wv = walk["group"]["folders"]
    groups = json.load(open(C / "camera_groups.json"))["groups"]; rigs = json.load(open(C / "rig_config.json")) if (C / "rig_config.json").exists() else []
    ff = f"{a.ref_frame:06d}.jpg"; fixed = [f"{f}/{ff}" for g in groups for f in g["folders"]]
    if not a.resume:
        if W.exists(): shutil.rmtree(W)
        for n in fixed: (img / n).parent.mkdir(parents=True); os.link(C / "images" / n, img / n)
        for v in wv:
            (img / v).mkdir(parents=True)
            for i in range(1, n_walk + 1): os.link(C / "walk" / v / f"{i:06d}.jpg", img / v / f"{i:06d}.jpg")
        json.dump(rigs + [walk["rig"]], open(W / "rig_config.json", "w"), indent=1)
        for k, g in enumerate(groups + [walk["group"]]):
            lst = W / f"list{k}.txt"; wk = g is walk["group"]
            lst.write_text("".join(f"{f}/{i:06d}.jpg\n" for f in g["folders"] for i in range(1, n_walk + 1)) if wk else "".join(f"{f}/{ff}\n" for f in g["folders"]))
            sh(["colmap", "feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", lst, "--ImageReader.camera_model", g["model"],
                "--ImageReader.single_camera", int(bool(g["shared"])), "--ImageReader.single_camera_per_folder", int(not g["shared"]),
                *(["--ImageReader.camera_params", ",".join(repr(float(v)) for v in g["params"])] if g.get("params") else []),
                "--FeatureExtraction.use_gpu", 0, "--SiftExtraction.max_num_features", 5000 if wk else 12000,
                "--SiftExtraction.estimate_affine_shape", 1, "--SiftExtraction.domain_size_pooling", 1], f"1_features_{g['name']}")
        sh(["colmap", "rig_configurator", "--database_path", db, "--rig_config_path", W / "rig_config.json"], "2_rig")
        P = pair_list(fixed, wv, n_walk); (W / "pairs.txt").write_text("".join(f"{x} {y}\n" for x, y in P)); print(f"{len(fixed)} fixed images, {n_walk*len(wv)} walk images, {len(P)} pairs", flush=True)
        sh(["colmap", "matches_importer", "--database_path", db, "--match_list_path", W / "pairs.txt", "--match_type", "pairs", "--FeatureMatching.use_gpu", 0,
            "--FeatureMatching.guided_matching", 1, "--SiftMatching.max_ratio", 0.8], "3_matching")
    con = sqlite3.connect(db); const = [f for g in groups + [walk["group"]] if g.get("constant") for f in g["folders"]]
    for g in groups:  # start values from camera_groups.json (also when changed before --resume)
        if not g.get("params"): continue
        for f in g["folders"]:
            cid = con.execute("SELECT camera_id FROM images WHERE name = ?", (f"{f}/{ff}",)).fetchone()[0]
            con.execute("UPDATE cameras SET params = ?, prior_focal_length = 1 WHERE camera_id = ?", (np.array(g["params"], np.float64).tobytes(), cid))
    con.commit()
    ids = sorted({r[1] for r in con.execute("SELECT name, camera_id FROM images") if r[0].split("/")[0] in const}); con.close()
    (W / "constant.txt").write_text("".join(f"{i}\n" for i in ids))
    sp_dir = W / "sparse"; shutil.rmtree(sp_dir, ignore_errors=True); sp_dir.mkdir()
    sh(["colmap", "mapper", "--database_path", db, "--image_path", img, "--output_path", sp_dir, "--Mapper.multiple_models", 0, "--Mapper.ba_refine_sensor_from_rig", 0,
        "--Mapper.constant_camera_list_path", W / "constant.txt", "--Mapper.filter_max_reproj_error", 3.0, "--Mapper.random_seed", 1,
        "--Mapper.abs_pose_min_inlier_ratio", 0.12, "--Mapper.max_reg_trials", 10], "4_mapper")
    path, rec = B.select_largest_sparse_model(sp_dir)
    reg = {im.name for im in rec.images.values() if im.has_pose}; miss = [n for n in fixed if n not in reg]
    nw = len({n.split("/")[1] for n in reg if n not in fixed}); print(f"Walkthrough: {nw}/{n_walk} positions registered; {rec.num_points3D()} points, reprojection error {rec.compute_mean_reprojection_error():.2f} px")
    # gravity: panoramas are levelled -> mean y axis (down) of the views with pitch 0
    down = np.mean([im.cam_from_world().rotation.matrix()[1] for im in rec.images.values() if im.name.split("/")[0] in wv], 0); down /= np.linalg.norm(down)
    x = np.cross(down, [0, 0, 1.0]); x = x if np.linalg.norm(x) > .1 else np.cross(down, [1.0, 0, 0]); x /= np.linalg.norm(x); A = np.stack([x, down, np.cross(x, down)])
    rep = {}
    print(f"\n{'Camera':10}{'Model':16}{'FOV h':>13}{'Points':>8}{'shared with walk':>20}{'Coverage':>11}{'Reproj. median':>16}")
    for n in fixed:
        if n in miss: print(f"{n.split('/')[0]:10}NOT REGISTERED"); continue
        im = next(i for i in rec.images.values() if i.name == n); cam = rec.cameras[im.camera_id]; T = im.cam_from_world(); err, xy, shared = [], [], 0
        for p in im.points2D:
            if not p.has_point3D(): continue
            q = rec.points3D[p.point3D_id]; uv = cam.img_from_cam(T * q.xyz)
            if uv is None: continue
            err.append(np.linalg.norm(np.ravel(uv) - p.xy)); xy.append(p.xy); shared += any(rec.images[e.image_id].name not in fixed for e in q.track.elements)
        occ = np.zeros((6, 8), bool); xy = np.array(xy).reshape(-1, 2); occ[(xy[:, 1] / cam.height * 6).astype(int).clip(0, 5), (xy[:, 0] / cam.width * 8).astype(int).clip(0, 7)] = True
        r = cam.width / 2 / cam.focal_length_x; hf = np.degrees(2 * (r if "FISHEYE" in cam.model.name else np.arctan(r))); med = float(np.median(err)) if err else None
        rep[n.split("/")[0]] = dict(model=cam.model.name, params=[float(v) for v in cam.params], hfov=float(hf), points=len(err), walk_points=shared, coverage=float(occ.mean()), reproj_median=med)
        print(f"{n.split('/')[0]:10}{cam.model.name:16}{hf:12.1f}°{len(err):8d}{shared:20d}{occ.mean()*100:10.0f}%" + (f"{med:13.2f} px" if err else ""))
    cen = lambda im: A @ -(im.cam_from_world().rotation.matrix().T @ im.cam_from_world().translation)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    X = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 3]) @ A.T; col = np.array([p.color for p in rec.points3D.values() if p.track.length() >= 3]) / 255
    lo, hi = np.percentile(X, 2, 0), np.percentile(X, 98, 0); fig, ax = plt.subplots(figsize=(11, 11)); ax.scatter(X[:, 0], X[:, 2], s=.4, c=col, alpha=.5)
    wk = np.array([cen(im) for im in sorted((i for i in rec.images.values() if i.name.startswith(wv[0] + "/")), key=lambda i: i.name)])
    ax.plot(wk[:, 0], wk[:, 2], "-", c="tab:green", lw=1.5, label="walkthrough"); done = set(); size = (hi - lo).max()
    for im in (i for i in rec.images.values() if i.name in fixed):
        f = im.name.split("/")[0]; b = f.split("_")[0]; c = cen(im); z = A @ im.cam_from_world().rotation.matrix()[2]
        if "_" not in f: ax.arrow(c[0], c[2], z[0] * size * .07, z[2] * size * .07, color="red", width=size * .002, zorder=4)
        if b not in done: ax.plot(c[0], c[2], "o", c="blue" if "_" in f else "red", ms=9, zorder=5); ax.annotate(b, (c[0], c[2]), xytext=(8, 8), textcoords="offset points", fontsize=12, weight="bold", zorder=6); done.add(b)
    m = size * .06; ax.set_xlim(lo[0] - m, hi[0] + m); ax.set_ylim(hi[2] + m, lo[2] - m) if False else ax.set_ylim(lo[2] - m, hi[2] + m); ax.set_aspect("equal"); ax.legend(); ax.set_title("Top view (arbitrary scale): blue 360, red other cameras with viewing direction"); fig.savefig(C / "calib_layout.png", dpi=110); plt.close(fig)
    json.dump(dict(cameras=rep, missing=miss, walk_registered=nw, walk_total=n_walk, reproj_mean=rec.compute_mean_reprojection_error()), open(C / "calib_report.json", "w"), indent=1)
    if miss: sys.exit(f"\nNot registered: {miss}. sparse/0 and reference_export.json were NOT written.")
    st = time.strftime("%H%M%S")
    for q in ("sparse", "reference_export.json"):
        if (C / q).exists(): (C / q).rename(C / f"{q}.prev.{st}")
    ims, npt = write_fixed_model(rec, set(fixed), A, C / "sparse/0"); chk = pycolmap.Reconstruction(str(C / "sparse/0"))
    assert chk.num_reg_images() == len(fixed) and chk.num_points3D() == npt, "re-reading the exported model failed"
    for im in ims:
        k = next(i for i in chk.images.values() if i.name == im.name); assert np.allclose(k.cam_from_world().rotation.matrix() @ A, im.cam_from_world().rotation.matrix(), atol=1e-6)
    B.export_reference_json(C / "sparse/0", C / "reference_export.json", B.export_scene_bounds(C / "sparse/0", C / "sparse/scene_meta.json"))
    print(f"Export: {len(ims)} fixed views, {npt} points. Total {time.time()-T0:.0f} s")

if __name__ == "__main__": main()
