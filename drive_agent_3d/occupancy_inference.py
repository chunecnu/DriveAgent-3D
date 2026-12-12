"""Project-local OCC prediction cache and isolated GPU worker."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .detection_data import APP
from .detection_inference import PYTHON, RUNTIME
from .public_site import require_gpu_run

CACHE = APP / ".cache/openoccupancy/predictions"
WORKER = Path(__file__).with_name("occupancy_worker.py")
CONFIGS = APP / "vendor/openoccupancy/projects/configs"
MODELS = {
    "LiDAR baseline": ("baselines/LiDAR_128x128x10.py", "lidar-baseline.pth"),
    "LiDAR CONet": ("Cascade-Occupancy-Network/LiDAR_cascade_x4.py", "lidar-based-CONet.pth"),
}


def model_files(root, name):
    cfg, ckpt = MODELS[name]
    return CONFIGS / cfg, root / "openoccupancy_assets/checkpoints" / ckpt


def cache_path(root, name, token, scans):
    signature = hashlib.sha256(json.dumps(scans, sort_keys=True).encode())
    for path in [WORKER, *model_files(root, name), *sorted((APP / ".runtime/openoccupancy/occ_layers").glob("*.py")),
                 *(Path(s["path"]) for s in scans)]:
        stat = path.stat()
        signature.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return CACHE / Path(MODELS[name][1]).stem / f"{token}-{signature.hexdigest()[:20]}.npz"


def run_window(root, name, jobs):
    if not jobs:
        return
    config, checkpoint = model_files(root, name)
    folder = CACHE.parent
    folder.mkdir(parents=True, exist_ok=True)
    with (APP / ".cache/gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("本机 GPU 正在执行其他平台任务，请稍后重试。") from error
        pending = []
        for scans, path in jobs:
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                pending.append(dict(scans=scans, target=str(path)))
        if not pending:
            return
        require_gpu_run()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            manifest = Path(tmp) / "jobs.json"
            manifest.write_text(json.dumps(dict(config=str(config), checkpoint=str(checkpoint), jobs=pending)))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [APP / ".runtime/openoccupancy", RUNTIME])),
                       PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(folder / "runtime"),
                       MPLCONFIGDIR=str(folder / "mpl"), CUDA_CACHE_PATH=str(folder / "cuda"),
                       NUMBA_CACHE_DIR=str(folder / "numba"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            proc = subprocess.run([str(PYTHON), "-B", str(WORKER), str(manifest)], cwd=APP,
                                  env=env, capture_output=True, text=True, timeout=180+120*len(pending))
            if proc.returncode:
                raise RuntimeError(f"{name} 推理失败。\n" + (proc.stderr or proc.stdout)[-3000:])
