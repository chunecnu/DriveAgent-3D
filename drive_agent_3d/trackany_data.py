"""nuScenes single-target tracks in the global frame and project-local inference cache."""
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import numpy as np

from .detection_data import APP, detection_index, scan_data, read_cloud
from .object_tracking import transform_xyz
from .public_site import require_gpu_run
from .scene_alignment import rigid_transform

ASSETS = APP / "assets/trackany3d"
BASE = ASSETS / "base.pth"
WEIGHTS = ASSETS / "nuscenes.ckpt"
CONFIG = APP / "vendor/trackany3d/configs/trackany_nuscenes_kitti_all_cfg.yaml"
RUNTIME = APP / ".runtime/trackany3d"
WORKER = Path(__file__).with_name("trackany_worker.py")
CACHE = APP / ".cache/trackany3d"
PYTHON = Path("/home/zcc/anaconda3/envs/litept/bin/python")


def load_scene(root, scene):
    with closing(sqlite3.connect(detection_index(root))) as db:
        rows = db.execute("SELECT token,ts,sample FROM scans WHERE scene=? ORDER BY ts", (scene,)).fetchall()
        if not rows:
            raise ValueError("未找到该场景。")
        frames = []
        for token, ts, sample in rows:
            scans, sensor, ego, _ = scan_data(db, root, token, 1)
            boxes = {}
            for instance, x,y,z,w,l,h,qw,qx,qy,qz in db.execute(
                    "SELECT instance_token,x,y,z,w,l,h,qw,qx,qy,qz FROM boxes WHERE sample=? AND name='car'", (sample,)):
                boxes[instance] = dict(center=[x,y,z], size_wlh=[w,l,h], quaternion=[qw,qx,qy,qz])
            frames.append(dict(token=token, sample_token=sample, timestamp=ts, path=scans[0]["path"],
                               sensor=sensor.tolist(), ego=ego.tolist(), boxes=boxes))
    return frames


def pose(box):
    return rigid_transform({"translation": box["center"], "rotation": box["quaternion"]})


def candidates(frames):
    first = frames[0]
    world = transform_xyz(read_cloud(first["path"])[:, :3], np.asarray(first["ego"]) @ first["sensor"])
    cars = []
    for instance, box in first["boxes"].items():
        transform = pose(box)
        size = np.array(box["size_wlh"])[[1,0,2]]
        local = (world - transform[:3,3]) @ transform[:3,:3]
        points = int(np.all(np.abs(local) <= size/2, axis=1).sum())
        if points:
            observations = [f["boxes"][instance] for f in frames if instance in f["boxes"]]
            displacement = float(np.linalg.norm(np.subtract(observations[-1]["center"], box["center"])[:2]))
            cars.append(dict(instance=instance, points=points, annotated=len(observations), travel=displacement))
    return sorted(cars, key=lambda c: (-c["annotated"], -(c["travel"] >= 5), -c["points"], c["instance"]))


def scan_inputs(frames):
    return [{k:f[k] for k in ("token","path","ego","sensor")} for f in frames]


def cache_file(frames, instance):
    seed = frames[0]["boxes"][instance]
    inputs = scan_inputs(frames)
    signature = hashlib.sha256(json.dumps([instance, seed, inputs],sort_keys=True).encode())
    for path in [BASE, WEIGHTS, CONFIG, WORKER, WORKER.with_name("trackany_ops.py"),
                 *sorted(RUNTIME.rglob("*.py")), *(Path(row["path"]) for row in inputs)]:
        st = path.stat()
        signature.update(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode())
    return CACHE / "predictions" / f"{instance}-{signature.hexdigest()[:20]}.json"


def read_result(path, count):
    result = json.loads(path.read_text())
    if len(result) != count:
        raise ValueError("跟踪结果帧数不匹配")
    for box in result:
        for key,shape in (("center",(3,)),("size",(3,)),("rotation",(3,3))):
            value = np.asarray(box[key])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("跟踪框数值异常")
    return result


def run_tracker(frames, instance):
    target = cache_file(frames, instance)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return read_result(target, len(frames))
    with (APP / ".cache/gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("本机 GPU 正在执行平台任务，请稍后重试。") from exc
        if target.is_file():
            return read_result(target, len(frames))
        require_gpu_run()
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            manifest, output = Path(tmp)/"input.json", Path(tmp)/"boxes.json"
            job = dict(config=str(CONFIG), base=str(BASE), checkpoint=str(WEIGHTS),
                       scans=scan_inputs(frames), seed=frames[0]["boxes"][instance], output=str(output))
            manifest.write_text(json.dumps(job))
            env = dict(os.environ, PYTHONPATH=str(RUNTIME), PYTHONDONTWRITEBYTECODE="1",
                       XDG_CACHE_HOME=str(CACHE), MPLCONFIGDIR=str(CACHE/"mpl"),
                       CUDA_CACHE_PATH=str(CACHE/"cuda"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            proc = subprocess.run([str(PYTHON), "-B", str(WORKER), str(manifest)], cwd=APP, env=env,
                                  capture_output=True, text=True, timeout=600)
            if proc.returncode:
                raise RuntimeError("TrackAny3D 推理失败。\n"+proc.stderr[-2600:])
            result = read_result(output,len(frames))
            output.replace(target)
            return result


def compare_track(frames, instance, predictions):
    rows = []
    for number, (frame, pred) in enumerate(zip(frames, predictions),start=1):
        gt = frame["boxes"].get(instance)
        error = np.linalg.norm(np.subtract(gt["center"], pred["center"])) if gt and number > 1 else None
        rows.append(dict(frame=number, time_s=(frame["timestamp"]-frames[0]["timestamp"])*1e-6,
                         prediction_center_global_m=pred["center"] if number > 1 else None,
                         annotation_center_global_m=gt["center"] if gt else None,
                         center_error_3d_m=float(error) if error is not None else None))
    errors = [r for r in rows if r["center_error_3d_m"] is not None]
    worst = max(errors, key=lambda r:r["center_error_3d_m"]) if errors else None
    return dict(instance=instance, keyframes=len(rows), predicted_frames=len(rows)-1,
                evaluated_frames=len(errors), mean_error_3d_m=float(np.mean([r["center_error_3d_m"] for r in errors])) if errors else None,
                worst_frame=worst["frame"] if worst else None, max_error_3d_m=worst["center_error_3d_m"] if worst else None,
                frames=rows)
