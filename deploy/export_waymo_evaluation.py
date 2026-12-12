"""Export only research metrics for the two reference clips on the public website."""
import json
from pathlib import Path

import numpy as np

from drive_agent_3d.segmentation_errors import confusion_matrix, iou_metrics
from drive_agent_3d.waymo_data import NAMES, prediction, scans, waymo_root


def summarize(matrices, zh, en):
    models = {}
    for name, matrix in matrices.items():
        metrics = iou_metrics(matrix, NAMES)
        models[name] = {"miou": metrics["miou_percent"],
                        "per_class": {label: value["iou_percent"] for label, value in metrics["per_class"].items()}}
    return {"zh": zh, "en": en, "models": models}


def main():
    first, second = sorted((waymo_root() / "validation").glob("segment-*"))[:2]
    combined = {name: np.zeros((len(NAMES), len(NAMES)), dtype=np.int64) for name in ("Baseline", "RangeProto")}
    results = {}
    for i, (scene, length) in enumerate(((first, 30), (second, 20)), 1):
        paths = scans(scene)[:length]
        if len(paths) != length:
            raise ValueError("参考帧段不完整。")
        matrices = {name: np.zeros_like(counts) for name, counts in combined.items()}
        for path in paths:
            truth = np.load(path / "segment.npy", mmap_mode="r", allow_pickle=False).reshape(-1)
            for name, matrix in matrices.items():
                matrix += confusion_matrix(truth, prediction(path, name, len(truth)), NAMES)
        for name, matrix in matrices.items():
            combined[name] += matrix
        results[str(i)] = summarize(matrices, f"场景 {i} · 帧 0–{length-1}", f"Scene {i} · scans 0–{length-1}")
    report = {"all": summarize(combined, "两个场景 · 50 帧", "Both scenes · 50 scans"), **results}
    target = Path(__file__).resolve().parents[1] / "assets/public/waymo_evaluation.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
