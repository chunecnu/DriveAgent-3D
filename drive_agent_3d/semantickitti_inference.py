"""Run and cache the six SemanticKITTI checkpoints independently of validation archives."""

import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

from .local_inference import CACHE, PYTHON, RUNTIME, WORKER
from .public_site import require_gpu_run
from .semantickitti import PREDICTIONS

ASSETS = PREDICTIONS.parent
GPU_WORKER = Path(__file__).with_name("semantickitti_worker.py")
GPU_MODELS = {
    "LitePT-S · RangeProto · epoch 51": ("litept-s_rangeproto_epoch051", 51),
    "LitePT-S · Baseline · epoch 33": ("litept-s_baseline_epoch033", 33),
    "SPVCNN · Baseline · epoch 8": ("spvcnn_baseline_epoch008", 8),
    "SPVCNN · RangeProto · epoch 15": ("spvcnn_rangeproto_epoch015", 15),
    "PTv3 · Baseline · epoch 20": ("ptv3_baseline_epoch020", 20),
    "PTv3 · RangeProto · epoch 54": ("ptv3_rangeproto_epoch054", 54),
}


def model_files(model):
    slug, epoch = GPU_MODELS[model]
    return (
        ASSETS / "configs" / f"{slug}.py",
        ASSETS / "checkpoints" / f"semkitti_{slug}.pth",
        epoch,
    )


def add_identity(signature, path):
    stat = path.stat()
    signature.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())


def output_paths(folder, numbers, model, *, files=None, revision=None):
    config, weight, epoch = files or model_files(model)
    signature = hashlib.sha256()
    if revision:
        signature.update(f"retest:{revision}:{epoch}\n".encode())
    for path in (GPU_WORKER, WORKER, config, weight, *sorted(RUNTIME.rglob("*.py"))):
        add_identity(signature, path)
    base = CACHE / "semantickitti" / weight.stem / folder.name
    outputs = {}
    for number in numbers:
        scan = folder / "velodyne" / f"{number:06d}.bin"
        frame = signature.copy()
        add_identity(frame, scan)
        outputs[number] = base / f"{scan.stem}_{frame.hexdigest()[:24]}.npy"
    return outputs


def valid_prediction(path, scan):
    if not path.is_file():
        return False
    try:
        pred = np.load(path, allow_pickle=False, mmap_mode="r")
        return (
            pred.dtype == np.uint8
            and pred.ndim == 1
            and pred.size > 0
            and pred.size * 16 == scan.stat().st_size
            and pred.max() < 19
        )
    except (ValueError, OSError, EOFError):
        return False


def missing_frames(folder, outputs):
    return [
        n
        for n, path in outputs.items()
        if not valid_prediction(path, folder / "velodyne" / f"{n:06d}.bin")
    ]


def _run_batch(folder, model, outputs, files=None):
    config, weight, epoch = files or model_files(model)
    command = [
        str(PYTHON),
        "-B",
        str(GPU_WORKER),
        str(RUNTIME),
        str(config),
        str(weight),
        str(epoch),
    ]
    for n in outputs:
        outputs[n].parent.mkdir(parents=True, exist_ok=True)
        scan = folder / "velodyne" / f"{n:06d}.bin"
        command.extend(["--frame", str(scan), str(outputs[n])])
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    try:
        result = subprocess.run(
            command,
            cwd=RUNTIME,
            env=env,
            capture_output=True,
            text=True,
            timeout=180 + 60 * len(outputs),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("推理超时。已完成的帧已缓存，可重试剩余帧。") from exc
    if result.returncode:
        if result.returncode < 0:
            raise RuntimeError(
                f"GPU 进程被信号 {-result.returncode} 终止，已完成帧已缓存。"
            )
        detail = result.stderr.strip().splitlines()
        raise RuntimeError(
            detail[-1] if detail else f"GPU 进程退出码 {result.returncode}"
        )


def run_window(folder, model, outputs, progress=None, *, files=None):
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("GPU 正在处理其他分割请求，请稍后重试。") from exc
        missing = missing_frames(folder, outputs)
        if not missing:
            return
        require_gpu_run()
        # Native sparse-convolution workspaces accumulate across scans. Releasing
        # the worker between batches bounds memory on long playback windows.
        for start in range(0, len(missing), 16):
            batch = {n: outputs[n] for n in missing[start : start + 16]}
            _run_batch(folder, model, batch, files)
            if missing_frames(folder, batch):
                raise RuntimeError("推理结果不完整或与原始扫描点数不符，请重试。")
            if progress:
                progress(len(outputs) - len(missing) + start + len(batch))
