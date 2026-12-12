"""SemanticKITTI error filters shared by the agent, full-resolution counts and renderer."""

import numpy as np

from .semantickitti import NAMES, ZH

ERROR_MODES = {
    "related": "错分点（全部或指定类别）",
    "missed": "漏分点（按真值）",
    "spurious": "误检点（按预测）",
    "pair": "指定错分方向",
}
CLASS_ALIASES = {
    **dict(zip(ZH, NAMES)),
    "植物": "vegetation",
    "车": "car",
    "轿车": "car",
    "小汽车": "car",
    "人": "person",
    "杆状物": "pole",
    "停车场": "parking",
    "建筑物": "building",
    "骑行者": "bicyclist",
    "骑自行车的人": "bicyclist",
}


def class_name(value):
    name = CLASS_ALIASES.get(value.strip(), value.strip().lower())
    if name not in NAMES:
        raise ValueError(f"未知 SemanticKITTI 类别：{value}")
    return name


def pair_filter(mode, categories=(), predicted=None):
    """Rows are GT, columns are predictions. Multiple related classes form a union."""
    ids = [NAMES.index(class_name(c)) for c in categories]
    selected = np.isin(np.arange(len(NAMES)), ids) if ids else np.ones(len(NAMES), bool)
    errors = ~np.eye(len(NAMES), dtype=bool)
    if mode == "pair":
        if len(ids) != 1 or not predicted:
            raise ValueError("请选择一个真值类别和一个预测类别。")
        dest = NAMES.index(class_name(predicted))
        if ids[0] == dest:
            raise ValueError("错分方向的真值与预测类别必须不同。")
        return errors & selected[:, None] & (np.arange(len(NAMES)) == dest)
    if mode == "missed":
        return errors & selected[:, None]
    if mode == "spurious":
        return errors & selected[None, :]
    if mode == "related":
        return errors & (selected[:, None] | selected[None, :])
    raise ValueError("未知误分筛选方式。")


def point_mask(truth, prediction, pairs):
    valid = truth >= 0
    selected = np.zeros(len(truth), bool)
    selected[valid] = pairs[truth[valid], prediction[valid]]
    return selected


def error_report(rows, pairs, frame=None):
    if frame is not None and frame not in rows:
        raise ValueError("帧号不在当前扫描窗口。")
    selected = rows if frame is None else {frame: rows[frame]}
    if any(row[1] is None for row in selected.values()):
        raise ValueError(
            "逐点误分诊断需要所选帧的真值和模型预测，请选择已有预测或运行 GPU 推理。"
        )
    per_frame = {n: int(row[1][pairs].sum()) for n, row in selected.items()}
    matrix = sum(row[1] for row in selected.values())
    counts = np.where(pairs, matrix, 0)
    directions = sorted(zip(*counts.nonzero()), key=lambda ij: -int(counts[ij]))
    return {
        "matched_points": sum(per_frame.values()),
        "all_error_points": int(matrix.sum() - matrix.trace()),
        "valid_points": int(matrix.sum()),
        "per_frame_matched_points": per_frame,
        "pairs": [
            {"truth": NAMES[i], "prediction": NAMES[j], "points": int(counts[i, j])}
            for i, j in directions
        ],
    }
