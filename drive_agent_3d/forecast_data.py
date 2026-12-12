"""nuScenes validation windows, model provenance and pooled occupancy metrics."""
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile

import numpy as np
from .detection_data import APP
from .detection_inference import PYTHON, RUNTIME

CACHE = APP / ".cache/occprophet"
WEIGHTS = APP / "assets/occprophet/foreground_static.pth"
CAM_FIELDS = ("cam_intrinsic", "sensor2lidar_rotation", "sensor2lidar_translation", "data_path")


@lru_cache(maxsize=1)
def _catalog(root, info_time, scene_time):
    with (root / "nuscenes_occ_infos_val.pkl").open("rb") as stream:
        records = pickle.load(stream)["infos"]
    names = {s["token"]: s["name"] for s in json.loads((root / "v1.0-trainval/scene.json").read_text())}
    result = {}
    for record in records:
        fields = ("scene_token", "lidar_token", "timestamp", "token", "prev", "next", "lidar2ego_rotation",
                  "lidar2ego_translation", "ego2global_rotation", "ego2global_translation")
        row = {k: record[k] for k in fields}
        row["cams"] = {name: {k: cam[k] for k in CAM_FIELDS} for name, cam in record["cams"].items()}
        result.setdefault(names[row["scene_token"]], []).append(row)
    return {name: sorted(frames, key=lambda r: r["timestamp"]) for name, frames in result.items()}


def catalog(root):
    return _catalog(root, (root / "nuscenes_occ_infos_val.pkl").stat().st_mtime_ns,
                    (root / "v1.0-trainval/scene.json").stat().st_mtime_ns)


def window(root, scene, anchor):
    rows = catalog(root).get(scene, ())
    if not 3 <= anchor <= len(rows)-4:
        raise ValueError("预测起点需要同场景的两帧历史和四帧未来标注。")
    frames = rows[anchor-3:anchor+4]
    if any(a["next"] != b["token"] for a,b in zip(frames, frames[1:])):
        raise ValueError("所选窗口缺少连续关键帧。")
    return frames


def result_path(root, frames):
    files = [WEIGHTS, Path(__file__), Path(__file__).with_name("forecast_worker.py"),
             Path(__file__).with_name("forecast_ops.py"), Path(__file__).with_name("prepare_forecast_runtime.py")]
    files += [root.joinpath(*Path(c["data_path"]).parts[-3:]) for f in frames[:3] for c in f["cams"].values()]
    files += [root / "nuScenes-Occupancy" / ("scene_" + f["scene_token"]) / "occupancy" / (f["lidar_token"] + ".npy") for f in frames[3:]]
    h = hashlib.sha256(json.dumps(frames, default=lambda x: np.asarray(x).tolist(), sort_keys=True).encode())
    for p in files:
        stat = p.stat()
        h.update(f"{p}:{stat.st_mtime_ns}:{stat.st_size}".encode())
    return CACHE / (frames[2]["lidar_token"] + "-" + h.hexdigest()[:20] + ".npz")


def run(root, frames, target):
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE.parent / "gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError("GPU 正在执行其他任务，请稍后重试。") from err
        if target.is_file():
            return
        from .prepare_forecast_runtime import prepare
        prepare()
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            output = Path(tmp) / "result.npz"
            job = Path(tmp) / "job.json"
            job.write_text(json.dumps(dict(root=str(root), frames=frames, target=str(output)),
                                      default=lambda x: np.asarray(x).tolist()))
            env = dict(os.environ, PYTHONPATH=f"{RUNTIME}:{APP}/.runtime/occprophet", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_CACHE_DIR=str(CACHE/"numba"),
                       MPLCONFIGDIR=str(CACHE/"mpl"), XDG_CACHE_HOME=str(CACHE/"runtime"), CUDA_CACHE_PATH=str(CACHE/"cuda"))
            p = subprocess.run([str(PYTHON), "-B", str(Path(__file__).with_name("forecast_worker.py")), str(job)],
                               env=env, capture_output=True, text=True, cwd=APP, timeout=300)
            if p.returncode:
                raise RuntimeError("OccProphet 推理失败。\n" + p.stderr[-2200:])
            output.replace(target)


def scores(hist):
    union = hist.sum(0) + hist.sum(1) - hist.diagonal()
    values = [float(hist[i,i] / union[i]) if union[i] else None for i in (1,2)]
    return dict(GMO_IoU=values[0], GSO_IoU=values[1], foreground_mIoU=sum(values)/2 if None not in values else None)


def metrics(root, scene, anchor):
    frames = window(root, scene, anchor)
    path = result_path(root, frames)
    if not path.exists():
        raise ValueError("请先在 4D 占用预测页运行该窗口。")
    with np.load(path) as data:
        hist = data["hist"]
    return dict(model="OccProphet", scene=scene, anchor_frame=anchor, voxel_metres=0.2,
                pooled=scores(hist.sum(0)), frames=[
                    dict(frame=anchor+i, seconds=round((f["timestamp"]-frames[2]["timestamp"])/1e6,3), **scores(h))
                    for i,(f,h) in enumerate(zip(frames[3:],hist),1)])
