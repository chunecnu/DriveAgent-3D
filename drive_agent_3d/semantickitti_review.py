"""Follow a ground-truth instance and measure paired semantic predictions in native point order."""

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import re

import numpy as np

from .semantickitti import MODELS, NAMES, PREDICTIONS, nearest_instance, read_panoptic_scan, read_prediction
from .semantickitti_inference import GPU_MODELS, output_paths

GPU_PREFIX = "GPU 缓存 · "
REVIEW_MODELS = (*MODELS, *(GPU_PREFIX + name for name in GPU_MODELS))
DEFAULT_PAIR = tuple(MODELS)[:2]
LAYER_COLORS = {"context": "#85909a", "target": "#ffd166", "corrected": "#20c997", "regressed": "#ff8b43"}
POINT_RECORD = np.dtype([("index", "<i4"), ("a", "u1"), ("b", "u1")])
UNKNOWN = 255


def scan_signature(points, indices, annotated):
    digest = hashlib.sha256(memoryview(np.ascontiguousarray(points, dtype="<f4")))
    digest.update(bytes([annotated]))
    digest.update(np.asarray(indices, dtype="<i4").tobytes())
    return digest.hexdigest()


def resolve_model(name, selected):
    if name is None or name == selected:
        return selected
    if name in REVIEW_MODELS:
        return name
    short = name.strip().casefold()
    if short in ("baseline", "rangeproto"):
        if short in selected.casefold():
            return selected
        return next(model for model in DEFAULT_PAIR if short in model.casefold())
    tokens = re.findall(r"[a-z]+|\d+", short)
    if tokens:
        matches = [model for model in REVIEW_MODELS
                   if set(tokens).issubset(re.findall(r"[a-z]+|\d+", model.casefold()))]
        if selected in matches:
            return selected
        archived = [model for model in matches if model in MODELS]
        if len(archived) == 1:
            return archived[0]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"未知对比模型 {name}。可选模型为 {'、'.join(REVIEW_MODELS)}。")


def prediction_paths(folder, scans, model):
    if model in MODELS:
        base = PREDICTIONS / MODELS[model]
        return {n: base / f"{folder.name}_{n:06d}_pred.npy" for n in scans}
    if model in REVIEW_MODELS:
        return output_paths(folder, scans, model.removeprefix(GPU_PREFIX))
    raise ValueError(f"未知对比模型 {model}")


@dataclass
class InstanceReview:
    sequence: str
    category: str
    instance_id: int
    anchor: int
    following: int
    models: tuple
    rows: dict
    changes: dict
    peak: int | None
    ties: int
    focus: int
    evidence: dict = field(default_factory=dict, repr=False)
    case_id: str | None = None
    retest: dict | None = None

    def receipt(self):
        result = dict(sequence=self.sequence, category=self.category, instance_id=self.instance_id,
                    source="原始实例标注", first=self.anchor, last=next(reversed(self.rows)),
                    frames=len(self.rows), requested_following=self.following, models=self.models,
                    visible_frames=sum(bool(row["points"]) for row in self.rows.values()),
                    paired_frames=sum(row["delta_pp"] is not None for row in self.rows.values()),
                    peak=self.peak, tied_peak_frames=self.ties, focused=self.rows[self.focus])
        if self.case_id:
            result["case_id"] = self.case_id
        if self.retest:
            result["retest"] = self.retest
        return result


def build_review(folder, all_scans, anchor, category, instance_id, following, models=(), seek_peak=True,
                 require_anchor_instance=False):
    if not 0 <= following <= 999:
        raise ValueError("后续扫描数须在 0–999 之间，另含定位帧。")
    if anchor not in all_scans:
        raise ValueError("定位扫描不在当前序列中。")
    if category not in NAMES[:8]:
        raise ValueError("请选择带原始实例编号的交通参与者类别。")
    if models and (len(models) != 2 or models[0] == models[1]):
        raise ValueError("请选择两个不同的预测模型。")
    offset = all_scans.index(anchor)
    scans = all_scans[offset:offset + following + 1]
    paths = [prediction_paths(folder, scans, model) for model in models]
    class_id = NAMES.index(category)
    rows, changes, gaps, evidence = {}, {}, {}, {}
    for n in scans:
        xyz, truth, ids = read_panoptic_scan(folder, n)
        if instance_id is None:
            instance_id = nearest_instance(xyz, truth, ids, category)["instance_id"]
        indices = np.flatnonzero((truth == class_id) & (ids == instance_id)) if ids is not None else np.empty(0, int)
        count = len(indices)
        if models:
            record = np.empty(count, dtype=POINT_RECORD)
            record["index"] = indices
            record["a"] = record["b"] = UNKNOWN
            evidence[n] = scan_signature(xyz, indices, ids is not None), record
        if n == anchor and require_anchor_instance and not count:
            raise ValueError(f"定位扫描 {anchor:06d} 中没有该类别的标注实例 {instance_id}。")
        row = rows[n] = dict(scan=n, points=count if ids is not None else None, distance_m=None, recall_a=None, recall_b=None,
                             correct_a=None, correct_b=None, corrected=None, regressed=None, delta_pp=None,
                             status="可见" if count else "未见该实例" if ids is not None else "缺少原始标注")
        if not count:
            continue
        xy = xyz[indices, :2].astype(np.float64)
        distances = np.hypot(xy[:, 0], xy[:, 1])
        if np.isfinite(distances).all():
            row["distance_m"] = float(distances.min())
        masks, missing = [], []
        for side, model_paths in zip(("a", "b"), paths):
            path = model_paths[n]
            if not path.is_file():
                missing.append(side.upper())
                continue
            record[side] = read_prediction(path, len(truth))[indices]
            mask = record[side] == class_id
            masks.append(mask)
            row[f"correct_{side}"] = int(mask.sum())
            row[f"recall_{side}"] = 100 * row[f"correct_{side}"] / count
        if missing:
            row["status"] = "缺少 " + "/".join(missing) + " 预测"
        if len(masks) == 2:
            a, b = masks
            corrected = indices[~a & b].astype(np.int32)
            regressed = indices[a & ~b].astype(np.int32)
            changes[n] = corrected, regressed
            delta = Fraction(len(corrected) - len(regressed), count)
            gaps[n] = abs(delta)
            row.update(corrected=len(corrected), regressed=len(regressed), delta_pp=float(100 * delta))
    peak = max(gaps, key=gaps.get) if gaps else None
    ties = sum(gap == gaps[peak] for gap in gaps.values()) if peak is not None else 0
    return InstanceReview(folder.name, category, instance_id, anchor, following, tuple(models),
                          rows, changes, peak, ties,
                          peak if seek_peak and peak is not None else anchor, evidence)


def review_layers(review, scan, truth, instances, size, budget):
    """Always reserve changed points ahead of other object and background points in preview."""
    groups = np.zeros(size, dtype=np.uint8)
    if instances is not None:
        groups[(truth == NAMES.index(review.category)) & (instances == review.instance_id)] = 1
    if scan in review.changes:
        corrected, regressed = review.changes[scan]
        groups[corrected], groups[regressed] = 2, 3
    selected = [np.flatnonzero(groups == i) for i in range(4)]
    left = budget
    for i in (3, 2, 1, 0):
        points = selected[i]
        if len(points) > left:
            selected[i] = points[np.linspace(0, len(points) - 1, left, dtype=int)]
        left -= len(selected[i])
    offset, packets = 0, []
    for name, indices in zip(LAYER_COLORS, selected):
        packets.append(dict(first=offset, count=len(indices), layer=name,
                            diameter=1.3 if name == "context" else 2.4 if name == "target" else 4.3,
                            opacity=0.5 if name == "context" else 1.0))
        offset += len(indices)
    return np.concatenate(selected), packets
