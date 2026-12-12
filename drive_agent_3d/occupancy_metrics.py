"""Native-grid semantic scene completion evaluation against OpenOccupancy labels."""
from contextlib import closing
from functools import lru_cache
import json
import sqlite3

import numpy as np

from .detection_data import VERSION, detection_index, scan_data
from .nuscenes_classes import NAMES
from .occupancy_data import annotation_rows, prediction_grid
from .occupancy_inference import cache_path

CLASS_COUNT = len(NAMES) + 1


def annotated_cells(xyz, labels, shape):
    # Unlisted cells are free. A listed noise label is ignored (upstream ID 255).
    linear = np.ravel_multi_index(xyz.T, shape)
    truth = labels.astype(np.int64, copy=True)
    truth[truth == 0] = 255
    if np.unique(linear).size != linear.size:
        # Upstream votes per voxel, breaking ties by the smaller remapped class ID.
        pairs, counts = np.unique(linear * 256 + truth, return_counts=True)
        cells, ids = np.divmod(pairs, 256)
        order = np.lexsort((ids, -counts, cells))
        winners = order[np.r_[True, np.diff(cells[order]) != 0]]
        linear, truth = cells[winners], ids[winners]

    return linear, truth


def voxel_confusion(xyz, labels, prediction):
    linear, truth = annotated_cells(xyz, labels, prediction.shape)
    sampled = prediction.ravel()[linear]
    valid = truth != 255
    pairs = truth[valid] * CLASS_COUNT + sampled[valid]
    hist = np.bincount(pairs, minlength=CLASS_COUNT**2).reshape(CLASS_COUNT, CLASS_COUNT)
    # Include false positives in free space. Remove every annotated cell from the free row.
    hist[0] = (np.bincount(prediction.ravel(), minlength=CLASS_COUNT)
               - np.bincount(sampled, minlength=CLASS_COUNT))
    return hist


@lru_cache(maxsize=512)
def frame_histogram(gt, pred, gt_stamp, pred_stamp):
    return voxel_confusion(*annotation_rows(gt), prediction_grid(pred))


def summarize(hist):
    intersection = hist.diagonal()[1:]
    union = (hist.sum(axis=0) + hist.sum(axis=1))[1:] - intersection
    present = union > 0
    scores = np.divide(100.0 * intersection, union, out=np.zeros(len(NAMES)), where=present)
    mean = float(scores[present].mean()) if present.any() else None
    return {
        "official_16_class_miou_percent": mean if present.all() else None,
        "nonempty_union_miou_percent": mean,
        "classes_with_union": int(present.sum()),
        "zero_union_classes": [name for name, used in zip(NAMES, present) if not used],
        "per_class": {name: {"intersection": int(tp), "union": int(u), "iou_percent": float(v) if u else None}
                      for name, tp, u, v in zip(NAMES, intersection, union, scores)},
    }


def evaluation_files(root, scene, model, first_frame, last_frame):
    metadata = json.loads((root / VERSION / "scene.json").read_text())
    token = next((row["token"] for row in metadata if row["name"] == scene), None)
    if token is None:
        raise ValueError("所选场景不存在。")
    folder = root / "nuScenes-Occupancy" / ("scene_" + token) / "occupancy"
    with closing(sqlite3.connect(detection_index(root))) as db:
        tokens = [t for t, in db.execute("SELECT token FROM scans WHERE scene=? ORDER BY ts", (scene,))]
        if last_frame is not None and first_frame is None:
            raise ValueError("请指定起始帧。")
        first = 1 if first_frame is None else first_frame
        last = len(tokens) if first_frame is None else (first if last_frame is None else last_frame)
        if not 1 <= first <= last <= len(tokens):
            raise ValueError(f"帧范围无效，本场景有 {len(tokens)} 帧。")
        files, missing_gt, missing_prediction = [], [], []
        for number in range(first, last + 1):
            t = tokens[number-1]
            gt = folder / (t + ".npy")
            scans = scan_data(db, root, t, 11)[0]
            pred = cache_path(root, model, t, scans)
            if not gt.is_file():
                missing_gt.append(number)
            if not pred.is_file():
                missing_prediction.append(number)
            files.append((gt, pred))
    scope = dict(scene=scene, model=model, first_frame=first, last_frame=last, scene_frame_count=len(tokens))
    if missing_gt or missing_prediction:
        return [], dict(**scope, error="该范围的数据尚未齐备。缺少预测的帧可在 OCC 页运行。",
                    missing_ground_truth=missing_gt, missing_predictions=missing_prediction)
    return files, scope


def occupancy_iou(root, scene, model, first_frame=None, last_frame=None):
    files, scope = evaluation_files(root, scene, model, first_frame, last_frame)
    if "error" in scope:
        return scope
    pooled = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    for gt, pred in files:
        pooled += frame_histogram(gt, pred, gt.stat().st_mtime_ns, pred.stat().st_mtime_ns)
    return {**scope, "evaluated_frames": len(files), **summarize(pooled)}
