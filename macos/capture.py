#!/usr/bin/env python3
"""Check a capture made with mixed cameras and split it into frames, driven by <cap>/capture.json.

  capture.py probe   <cap>   check the clips (resolution, fps, frame count, black frames); writes a draft capture.json
  capture.py extract <cap>   videos/ -> images/<camera>/000001.jpg; 360 clips -> perspective views <camera>_a, _b, ...
                             writes camera_groups.json and (with 360 cameras) rig_config.json for build-colmap-ref-trigs.py
  capture.py walk    <cap>   moving 360 recording (lens "walk") -> walk/walk_a/000001.jpg ...: sharpest frame per time window
  capture.py fps     <cap>   print the frame rate

capture.json:
  fps, start_frame (1 = first frame), n_frames (null = all), max_size (longest image edge, null = original)
  cameras.<name>: lens "normal" | "fisheye" | "360" | "walk"; group (same group = same camera AND same settings
    -> shared intrinsics); hfov_deg (horizontal field of view, start value); model (optional, COLMAP name)
    360: views (number around the horizon), view_fov, pitch (degrees, + = up), yaw0
    walk: moving 360 recording used only for calibration (not a training camera); window (frames per picked frame),
          end_frame (the walk ends here), size, views, view_fov
  360/walk clips may have black bars at the top and bottom (2:1 inside 16:9); they are cropped.
"""
import json, math, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import numpy as np

EXT = {".mp4", ".mov", ".mkv", ".m4v"}
FISHEYE_HFOV_DEFAULT = 130.0

def clips(cap):
    v = sorted(p for p in (cap / "videos").iterdir() if p.suffix.lower() in EXT and not p.name.startswith("."))
    if not v: sys.exit(f"No videos in {cap / 'videos'}")
    if len({p.stem for p in v}) != len(v): sys.exit("Two clips have the same name")
    return v

def probe(p):
    r = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_packets,codec_name,pix_fmt,color_transfer:format=duration:format_tags",
        "-of", "json", str(p)], check=True, capture_output=True, text=True).stdout)
    s = r["streams"][0]
    fps = Fraction(s["avg_frame_rate"]) if s["avg_frame_rate"] != "0/0" else Fraction(0)
    return dict(w=s["width"], h=s["height"], fps=float(fps), base_fps=float(Fraction(s["r_frame_rate"])), n=int(s["nb_read_packets"]),
                codec=s["codec_name"], pix=s.get("pix_fmt"), trc=s.get("color_transfer"), tags=r["format"].get("tags", {}))

def black(p):
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(p), "-map", "0:v:0", "-vf",
                        "scale=320:-2,blackdetect=d=0.01:pix_th=0.06", "-f", "null", "-"], capture_output=True, text=True).stderr
    return [l.split("] ", 1)[-1].strip() for l in e.replace("\r", "\n").splitlines() if "black_start" in l]

def cmd_probe(cap):
    v = clips(cap)
    with ThreadPoolExecutor(4) as ex: info, blk = list(ex.map(probe, v)), list(ex.map(black, v))
    print(f"{'Clip':22}{'Resolution':>12}{'fps':>9}{'Frames':>8}  Codec/Format/Transfer")
    for p, i, b in zip(v, info, blk):
        print(f"{p.name:22}{str(i['w'])+'x'+str(i['h']):>12}{i['fps']:9.3f}{i['n']:8d}  {i['codec']}/{i['pix']}/{i['trc']}"
              + ("  variable frame rate?" if abs(i["fps"] - i["base_fps"]) > 0.01 else ""))
        tag = {k: t for k, t in i["tags"].items() if any(x in k.lower() for x in ("make", "model", "encoder", "timecode"))}
        if tag: print("    Tags:", tag)
        for l in b: print("    BLACK:", l)
    for key, label in (("n", "frame count"), ("fps", "frame rate")):
        if len({round(i[key], 3) for i in info}) > 1: print(f"WARNING: {label} differs between clips")
    f = cap / "capture.json"
    if f.exists(): print(f"{f} exists, left unchanged"); return
    cams = {}
    for p, i in zip(v, info):
        if i["w"] == 2 * i["h"]: cams[p.stem] = dict(lens="360", views=6, view_fov=90, pitch=0, yaw0=0)
        else: cams[p.stem] = dict(lens="normal", group=p.stem)
    json.dump(dict(fps=round(info[0]["fps"], 3), start_frame=1, n_frames=None, max_size=1920, cameras=cams), open(f, "w"), indent=2)
    print(f"Draft {f}: check lens/group/hfov_deg of every camera by hand (only 2:1 clips are recognised as 360)")

def crop_360(name, i):
    """Filter part for 2:1 panoramas with bars (centred in a taller frame)."""
    if i["w"] == 2 * i["h"]: return ""
    if i["h"] > i["w"] // 2:
        print(f"{name}: {i['w']}x{i['h']} -> cropped to the central {i['w']}x{i['w']//2}")
        return f",crop={i['w']}:{i['w']//2}"
    sys.exit(f"{name}: {i['w']}x{i['h']} is not a 2:1 panorama - please export it as equirectangular")

def v360_graph(head, vs):
    fc = f"[0:v:0]{head},split={len(vs)}" + "".join(f"[s{k}]" for k in range(len(vs)))
    for k, w in enumerate(vs):
        fc += (f";[s{k}]v360=e:flat:yaw={w['yaw']}:pitch={w['pitch']}:h_fov={w['fov']}:v_fov={w['fov']}"
               f":w={w['size']}:h={w['size']}:interp=lanczos[o{k}]")
    return fc

def rig_and_group(name, vs):
    f, h = vs[0]["size"] / 2 / math.tan(math.radians(vs[0]["fov"] / 2)), vs[0]["size"] / 2
    R0 = view_rotation(vs[0]["yaw"], vs[0]["pitch"])
    rig = dict(cameras=[dict(image_prefix=vs[0]["name"] + "/", ref_sensor=True)] + [
        dict(image_prefix=w["name"] + "/", cam_from_rig_rotation=quat_wxyz(view_rotation(w["yaw"], w["pitch"]) @ R0.T),
             cam_from_rig_translation=[0.0, 0.0, 0.0]) for w in vs[1:]])
    return rig, dict(name=f"360_{name}", folders=[w["name"] for w in vs], model="PINHOLE", shared=False, params=[f, f, h, h], constant=True)

def cmd_walk(cap):
    cfg = json.load(open(cap / "capture.json")); name = [n for n, c in cfg["cameras"].items() if c["lens"] == "walk"]
    if len(name) != 1: sys.exit("capture.json needs exactly one camera with lens walk")
    name, c = name[0], cfg["cameras"][name[0]]; clip = {p.stem: p for p in clips(cap)}[name]; i = probe(clip); crop = crop_360(name, i)
    out, tmp = cap / "walk", cap / "walk.partial"
    if out.exists(): sys.exit(f"{out} already exists")
    if tmp.exists(): shutil.rmtree(tmp)
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "auto", *(["-t", f"{int(c['end_frame']) / i['fps']:.4f}"] if c.get("end_frame") else []), "-i", str(clip)]
    W, H = 1920, 960
    p = subprocess.Popen(base + ["-map", "0:v:0", "-vf", f"null{crop},scale={W}:{H}:flags=area,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    sharp = []
    while len(b := p.stdout.read(W * H)) == W * H:
        g = np.frombuffer(b, np.uint8).reshape(H, W)[H // 8: H * 3 // 4].astype(np.int16)
        sharp.append(float(np.abs(g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]).mean() + np.abs(g[2:] - 2 * g[1:-1] + g[:-2]).mean()))
    if p.wait() or not sharp: sys.exit("ffmpeg could not read the walkthrough")
    n = int(c.get("window", 37)); pick = [a + int(np.argmax(sharp[a:a + n])) for a in range(0, len(sharp) - n // 2, n)]
    # neighbouring windows: at least a third of a window apart
    pick = [q for k, q in enumerate(pick) if k == 0 or q - pick[k - 1] >= n // 3]
    vs = views_360("walk", dict(c, views=c.get("views", 6)), i["w"], int(c.get("size", 1280)))
    head = "select='" + "+".join(f"eq(n,{q})" for q in pick) + f"'{crop},format=yuv420p"
    cmd = base + ["-filter_complex", v360_graph(head, vs)]
    for k, w in enumerate(vs):
        (tmp / w["name"]).mkdir(parents=True)
        cmd += ["-map", f"[o{k}]", "-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", "2", "-start_number", "1", str(tmp / w["name"] / "%06d.jpg")]
    subprocess.run(cmd, check=True)
    cnt = {w["name"]: len(list((tmp / w["name"]).glob("*.jpg"))) for w in vs}
    if set(cnt.values()) != {len(pick)}: sys.exit(f"Walkthrough incomplete: {cnt}, expected {len(pick)}")
    rig, group = rig_and_group("walk", vs)
    json.dump(dict(rig=rig, group=group, source_frames=[q + 1 for q in pick], sharpness=[round(sharp[q], 2) for q in pick]), open(tmp / "walk.json", "w"), indent=1)
    tmp.rename(out); print(f"{len(sharp)} frames read, {len(pick)} positions x {len(vs)} views ({vs[0]['size']} px) -> {out}")

def view_rotation(yaw, pitch):
    """cam_from_pano of a v360 view (x right, y down, z forward; yaw to the right, pitch up)."""
    y, p = math.radians(yaw), math.radians(pitch)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return (Ry @ Rx).T

def quat_wxyz(R):
    K = np.array([[R[0,0]-R[1,1]-R[2,2], 0, 0, 0], [R[0,1]+R[1,0], R[1,1]-R[0,0]-R[2,2], 0, 0],
                  [R[0,2]+R[2,0], R[1,2]+R[2,1], R[2,2]-R[0,0]-R[1,1], 0],
                  [R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1], R[0,0]+R[1,1]+R[2,2]]]) / 3
    w, V = np.linalg.eigh(K); q = V[[3, 0, 1, 2], np.argmax(w)]
    return (q if q[0] >= 0 else -q).tolist()

def views_360(name, c, pano_w, max_size):
    fov, n = float(c.get("view_fov", 90)), int(c.get("views", 6))
    # same resolution per angle in the image centre as in the panorama
    size = 2 * round(pano_w / math.pi * math.tan(math.radians(fov / 2)) / 2)
    if max_size: size = min(size, max_size)
    out = []
    for k in range(n):
        yaw = (float(c.get("yaw0", 0)) + 360.0 * k / n + 180) % 360 - 180
        out.append(dict(name=f"{name}_{chr(97 + k)}", yaw=yaw, pitch=float(c.get("pitch", 0)), fov=fov, size=size))
    return out

def cmd_extract(cap):
    cfg = json.load(open(cap / "capture.json")); cams = cfg["cameras"]; v = {p.stem: p for p in clips(cap)}
    if set(v) != set(cams): sys.exit(f"capture.json does not match videos/: {sorted(set(v) ^ set(cams))}")
    out, tmp = cap / "images", cap / "images.partial"
    if out.exists(): sys.exit(f"{out} already exists; please rename it first")
    if tmp.exists(): shutil.rmtree(tmp)
    s, n, mx = int(cfg.get("start_frame", 1)), cfg.get("n_frames"), cfg.get("max_size")
    trim = f"trim=start_frame={s-1}" + (f":end_frame={s-1+int(n)}" if n else "") + ",setpts=PTS-STARTPTS"
    groups, rigs, jobs = {}, [], []
    for name, c in cams.items():
        if c["lens"] == "walk": continue
        i, lens = probe(v[name]), c["lens"]
        if abs(i["fps"] - cfg["fps"]) > 0.01: sys.exit(f"{name}: {i['fps']:.3f} fps, capture.json says {cfg['fps']}")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(v[name])]
        jpg = ["-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", "2", "-start_number", "1"]
        if lens == "360":
            crop, vs = crop_360(name, i), views_360(name, c, i["w"], mx)
            fc = v360_graph(trim + crop, vs)
            cmd += ["-filter_complex", fc]
            for k, w in enumerate(vs):
                (tmp / w["name"]).mkdir(parents=True); cmd += ["-map", f"[o{k}]", *jpg, str(tmp / w["name"] / "%06d.jpg")]
            rig, groups[f"360_{name}"] = rig_and_group(name, vs); rigs.append(rig)
        elif lens in ("normal", "fisheye"):
            k = min(1.0, mx / max(i["w"], i["h"])) if mx else 1.0
            W, H = 2 * round(i["w"] * k / 2), 2 * round(i["h"] * k / 2)
            vf = trim + (f",scale={W}:{H}:flags=lanczos" if k < 1 else "")
            (tmp / name).mkdir(parents=True); cmd += ["-map", "0:v:0", "-vf", vf, *jpg, str(tmp / name / "%06d.jpg")]
            hf = c.get("hfov_deg")
            if lens == "fisheye" and not hf:
                hf = FISHEYE_HFOV_DEFAULT; print(f"WARNING {name}: hfov_deg missing, assuming a start value of {hf} degrees")
            model = c.get("model", "OPENCV_FISHEYE" if lens == "fisheye" else "RADIAL")
            f = None if not hf else (W / 2 / math.radians(hf / 2) if lens == "fisheye" else W / 2 / math.tan(math.radians(hf / 2)))
            npar = {"RADIAL": 2, "SIMPLE_RADIAL": 1, "OPENCV": 4, "OPENCV_FISHEYE": 4, "PINHOLE": 0}[model]
            par = None if f is None else ([f] if "RADIAL" in model else [f, f]) + [W / 2, H / 2] + [0.0] * npar
            key = c.get("group", name); g = groups.setdefault(key, dict(name=key, folders=[], model=model, shared=True, params=par, constant=False, size=[W, H]))
            if g["model"] != model or g["size"] != [W, H] or g["params"] != par:
                sys.exit(f"Group {key}: cameras differ in resolution, lens or hfov_deg")
            g["folders"].append(name)
        else: sys.exit(f"{name}: lens must be normal, fisheye or 360")
        jobs.append((name, cmd))
    def go(j):
        r = subprocess.run(j[1], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(f"ffmpeg for {j[0]}: {r.stderr[-800:]}")
        print("done:", j[0], flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(go, jobs))
    count = {d.name: len(list(d.glob("*.jpg"))) for d in sorted(tmp.iterdir()) if d.is_dir()}
    if len(set(count.values())) != 1 or not min(count.values()): sys.exit(f"Unequal frame counts, images/ not published: {count}")
    tmp.rename(out)
    json.dump(dict(groups=list(groups.values())), open(cap / "camera_groups.json", "w"), indent=2)
    rc = cap / "rig_config.json"
    if rigs: json.dump(rigs, open(rc, "w"), indent=2)
    elif rc.exists(): rc.unlink()
    print(f"{len(count)} camera folders x {min(count.values())} frames -> {out}")

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("probe", "extract", "walk", "fps"): sys.exit(__doc__)
    cap = Path(sys.argv[2])
    if sys.argv[1] == "fps": print(json.load(open(cap / "capture.json"))["fps"])
    else: {"probe": cmd_probe, "extract": cmd_extract, "walk": cmd_walk}[sys.argv[1]](cap)
