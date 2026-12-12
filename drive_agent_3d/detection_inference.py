"""Cache model predictions separately from nuScenes box annotations."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import bevfusion_paths
from .detection_data import APP, CACHE
from .public_site import require_gpu_run

WORKER = Path(__file__).with_name("centerpoint_worker.py")
ASSETS = APP / "assets/centerpoint"
RUNTIME = APP / ".runtime/centerpoint"
PYTHON = Path("/home/zcc/anaconda3/envs/rtpseg/bin/python")
DETECTORS = ("CenterPoint", "BEVFusion")
BEV_WORKER = Path(__file__).with_name("bevfusion_worker.py")


def detector_input(scans, model):
    if model == "CenterPoint":
        return scans
    if model == "BEVFusion":
        from .bevfusion_data import camera_inputs
        return {"scans": scans, "images": camera_inputs(scans)}
    raise ValueError(f"未知检测模型：{model}")


def prediction_path(scans, model="CenterPoint"):
    payload = detector_input(scans, model)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    folder = CACHE / "predictions"
    paths = [WORKER, ASSETS / "voxel0075.py", ASSETS / "voxel0075.pth"]
    if model == "BEVFusion":
        folder = APP / ".cache/bevfusion/predictions"
        paths = [BEV_WORKER, WORKER, bevfusion_paths.CONFIG, bevfusion_paths.LIDAR_CONFIG, bevfusion_paths.WEIGHT,
                 *(Path(cam["img_path"]) for cam in payload["images"].values())]
    for path in [*paths, *(Path(s["path"]) for s in scans)]:
        stat = path.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return folder / (digest.hexdigest() + ".json")


def run_detector(scans, target, model="CenterPoint"):
    payload = detector_input(scans, model)
    target.parent.mkdir(parents=True, exist_ok=True)
    with (APP / ".cache/gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("GPU 正在运行另一项任务，请稍后重试。") from e
        if target.exists():
            return
        require_gpu_run()
        runtime_path = str(RUNTIME)
        if model == "BEVFusion":
            runtime_path = os.pathsep.join((str(bevfusion_paths.RUNTIME), runtime_path))
        env = dict(os.environ, PYTHONPATH=runtime_path, PYTHONDONTWRITEBYTECODE="1",
                   XDG_CACHE_HOME=str(CACHE / "runtime"), NUMBA_CACHE_DIR=str(CACHE / "numba"),
                   MPLCONFIGDIR=str(CACHE / "mpl"), CUDA_CACHE_PATH=str(CACHE / "cuda"),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            inp, out = Path(tmp) / "scans.json", Path(tmp) / "boxes.json"
            inp.write_text(json.dumps(payload))
            worker = BEV_WORKER if model == "BEVFusion" else WORKER
            proc = subprocess.run([str(PYTHON), "-B", str(worker), str(inp), str(out)],
                                  cwd=APP, env=env, text=True, capture_output=True, timeout=300)
            if proc.returncode:
                raise RuntimeError(f"{model} 推理失败。\n" + proc.stderr[-2200:])
            json.loads(out.read_text())
            out.replace(target)


def ego_predictions(target, sensor):
    boxes = json.loads(target.read_text())
    for i, b in enumerate(boxes, start=1):
        c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
        b["center"] = (sensor[:3,:3] @ b["center"] + sensor[:3,3]).tolist()
        b["rotation"] = (sensor[:3,:3] @ [[c,-s,0],[s,c,0],[0,0,1]]).tolist()
        b["id"] = f"P{i:03d}"
    return boxes
