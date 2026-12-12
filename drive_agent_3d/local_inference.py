"""Dispatch a selected segmentation model for inference process and publish complete frame predictions."""

import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .validation_predictions import APP_ROOT, ASSETS, read_prediction
from .public_site import require_gpu_run

RUNTIME = APP_ROOT / "vendor/litept"
WORKER = Path(__file__).with_name("rangeproto_worker.py")
DEFAULT_MODEL = "LitePT-S · RangeProto · epoch 140"
PT_BASELINE = "PTv3 · Baseline · epoch 48"
PYTHON = Path("/home/zcc/anaconda3/envs/litept/bin/python")
CACHE = APP_ROOT / ".cache"
WEIGHTS = ASSETS / "checkpoints"

# Each display name identifies one checkpoint and its matching architecture.
CHECKPOINTS = {
    DEFAULT_MODEL: ("nuscenes_litept-s_rangeproto_epoch140.pth", 140),
    "LitePT-S · Baseline · epoch 43": ("nuscenes_litept-s_baseline_epoch043.pth", 43),
    "SPVCNN · Baseline · epoch 57": ("nuscenes_spvcnn_baseline_epoch057.pth", 57),
    "SPVCNN · RangeProto · epoch 61": ("nuscenes_spvcnn_rangeproto_epoch061.pth", 61),
    PT_BASELINE: ("nuscenes_ptv3_baseline_epoch048.pth", 48),
    "PTv3 · RangeProto · epoch 41": ("nuscenes_ptv3_rangeproto_epoch041.pth", 41),
}


def model_files(model):
    filename, epoch = CHECKPOINTS[model]
    config_id = Path(filename).stem.removeprefix("nuscenes_").replace("-", "_")
    config = ASSETS / "configs" / f"{config_id}.py"
    return WEIGHTS / filename, config, epoch


def prediction_directory(scan, model=DEFAULT_MODEL):
    weight, config, epoch = model_files(model)
    signature = hashlib.sha256()
    sources = [scan, weight, config, WORKER]
    sources.extend(sorted(source for source in RUNTIME.rglob("*.py")
                          if "libs" not in source.relative_to(RUNTIME).parts))
    for source in sources:
        stat = source.stat()
        signature.update(f"{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return CACHE / "single_view" / weight.stem / signature.hexdigest()[:24]


def run_prediction(scan, token, directory, size, model=DEFAULT_MODEL):
    weight, config, epoch = model_files(model)
    directory.mkdir(parents=True, exist_ok=True)
    with (CACHE / "gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("工作台正在处理另一帧，请稍后重试。") from error
        target = directory / f"{token}_pred.npy"
        if target.is_file():
            read_prediction(directory, token, size)
            return
        require_gpu_run()
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1")
        with NamedTemporaryFile(dir=directory, suffix=".npy", delete=False) as temporary:
            pending = Path(temporary.name)
        try:
            command = [str(PYTHON), str(WORKER), str(RUNTIME), str(config),
                       str(weight), str(scan), str(pending), str(epoch)]
            if model == PT_BASELINE:
                command.append("--pt-baseline-replay")
            result = subprocess.run(command, cwd=RUNTIME, env=env, capture_output=True,
                                    text=True, timeout=300)
            if result.returncode:
                raise RuntimeError(result.stderr.strip()[-1800:] or f"GPU 进程退出码 {result.returncode}")
            import numpy as np
            pred = np.load(pending, allow_pickle=False)
            if pred.shape != (size,) or pred.dtype != np.uint8 or pred.max() >= 16:
                raise ValueError("推理输出与当前帧不一致")
            pending.replace(target)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("GPU 推理等待超过 5 分钟，请检查显卡后重试。") from error
        finally:
            pending.unlink(missing_ok=True)
