"""Read local Pointcept original-point predictions saved by the 10-view evaluator."""

from pathlib import Path

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
ASSETS = APP_ROOT / "assets/nuscenes"
RUNS = {
    "LitePT-S · RangeProto · epoch 140": "litept_s_rangeproto_epoch140",
    "LitePT-S · Baseline · epoch 43": "litept_s_baseline_epoch043",
    "SPVCNN · Baseline · epoch 57": "spvcnn_baseline_epoch057",
    "SPVCNN · RangeProto · epoch 61": "spvcnn_rangeproto_epoch061",
    "PTv3 · RangeProto · epoch 41": "ptv3_rangeproto_epoch041",
}


def prediction_archive(model):
    return ASSETS / "predictions" / RUNS[model]


def available_frames(directory):
    return {p.name.removesuffix("_pred.npy") for p in directory.glob("*_pred.npy")}


def read_prediction(directory, token, size):
    path = directory / f"{token}_pred.npy"
    pred = np.load(path, allow_pickle=False)
    if (pred.shape != (size,) or pred.dtype.kind not in "iu"
            or pred.min() < 0 or pred.max() >= 16):
        raise ValueError(f"预测点数或类别编码与本帧不符：{path.name}")
    return pred
