"""Read the local Pointcept Waymo export in vehicle coordinates (22 training classes)."""
from pathlib import Path
import os

import numpy as np

from .nearest_window import canonical_category, collect_window, nearest_row

DEFAULT_ROOT = "/media/zcc/PHILIPS1/data/datasat/waymo"
NAMES = ("car", "truck", "bus", "other-vehicle", "motorcyclist", "bicyclist", "pedestrian",
         "sign", "traffic-light", "pole", "construction-cone", "bicycle", "motorcycle",
         "building", "vegetation", "tree-trunk", "curb", "road", "lane-marker",
         "other-ground", "walkable", "sidewalk")
ZH = ("汽车", "卡车", "公交车", "其他车辆", "摩托车骑手", "骑车人", "行人", "标志牌", "交通灯", "杆",
      "施工锥", "自行车", "摩托车", "建筑", "植被", "树干", "路缘", "道路", "车道线", "其他地面", "可步行区域", "人行道")
COLORS = ("#64cfff", "#f57b43", "#ff7352", "#d89b6a", "#fb8aa5", "#ee718b", "#fc5566",
          "#ead449", "#e3a041", "#d3ce9b", "#f3793e", "#d764ae", "#b354c2", "#c4b698",
          "#66c75c", "#ac8057", "#a4abba", "#947fb0", "#f6efcb", "#a79095", "#94a987", "#569eaa")
THINGS = set(NAMES[:7]) | {"bicycle", "motorcycle"}
ALIASES = {**dict(zip(ZH, NAMES)), "植物": "vegetation", "建筑物": "building", "person": "pedestrian",
           "小汽车": "car", "人": "pedestrian", "轿车": "car", "车": "car"}


def waymo_root():
    return Path(os.getenv("WAYMO_ROOT") or DEFAULT_ROOT).expanduser()


def class_name(word):
    word = canonical_category(word)
    word = ALIASES.get(word, word).lower().replace("_", "-").replace(" ", "-")
    if word not in NAMES:
        raise ValueError(f"未知 Waymo 类别：{word}")
    return word


def scans(segment):
    return sorted((p for p in segment.iterdir() if p.name.isdecimal() and p.is_dir()), key=lambda p: int(p.name))


def read_frame(path):
    def read(name):
        return np.load(path / (name + ".npy"), allow_pickle=False, mmap_mode="r")
    xyz, pose = read("coord"), read("pose")
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or pose.shape != (4, 4)
            or not np.isfinite(xyz).all() or not np.isfinite(pose).all()):
        raise ValueError(f"{path.name} 点云或位姿无效")
    labels = None
    if (path / "segment.npy").is_file():
        labels = read("segment").reshape(-1)
        if len(labels) != len(xyz) or labels.dtype.kind not in "iu" or labels.min() < -1 or labels.max() >= len(NAMES):
            raise ValueError(f"{path.name} 语义标注与点云不匹配")
    return xyz, labels, pose.astype(np.float64)


def intensity_colors(path, count):
    strength = np.load(path / "strength.npy", allow_pickle=False).reshape(-1)
    if len(strength) != count:
        raise ValueError(f"{path.name} 反射强度与点云不匹配")
    gray = (65 + 180 * np.clip(strength, 0, 1)).astype(np.uint8)
    return np.repeat(gray[:, None], 3, axis=1)


def clusters(xyz, ids, cell_size):
    """Group adjacent occupied XY cells; only clusters with three or more returns are resolvable."""
    if not len(ids):
        return []
    cells, inverse = np.unique(np.floor(xyz[ids, :2] / cell_size).astype(np.int32),
                               axis=0, return_inverse=True)
    remaining = {tuple(cell): i for i, cell in enumerate(cells.tolist())}
    membership = np.empty(len(cells), dtype=np.intp)
    count = 0
    while remaining:
        (x, y), index = remaining.popitem()
        pending = [(x, y)]
        membership[index] = count
        while pending:
            x, y = pending.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    key = (x + dx, y + dy)
                    index = remaining.pop(key, None)
                    if index is not None:
                        membership[index] = count
                        pending.append(key)
        count += 1
    group_ids = membership[inverse.reshape(-1)]
    order = np.argsort(group_ids, kind="stable")
    groups = np.split(ids[order], np.flatnonzero(np.diff(group_ids[order])) + 1)
    return [rows for rows in groups if len(rows) >= 3]


def associate_groups(xyz, pose, groups, time, tracks, next_id, person):
    # Association uses world coordinates; ranking uses the current vehicle frame.
    centers = np.asarray([np.median(xyz[g], axis=0) for g in groups]).reshape(-1, 3)
    centers = (centers @ pose[:3, :3].T + pose[:3, 3])[:, :2]
    pairs = []
    for tid, (prev, velocity, stamp) in list(tracks.items()):
        dt = time - stamp
        if dt > 1.6:
            del tracks[tid]
            continue
        distances = np.linalg.norm(centers - (prev + velocity * dt), axis=1)
        for i in np.flatnonzero(distances <= (1.0 if person else 2.0) + dt * (3 if person else 12)):
            pairs.append((distances[i], tid, int(i)))
    matched, used = {}, set()
    for _, tid, i in sorted(pairs):
        if i not in matched and tid not in used:
            matched[i] = tid
            used.add(tid)
    candidates = []
    for i, center in enumerate(centers):
        tid = matched.get(i)
        if tid is None:
            tid, next_id = next_id, next_id + 1
            velocity = np.zeros(2)
        else:
            prev, speed, stamp = tracks[tid]
            velocity = .25 * speed + .75 * (center - prev) / (time - stamp)
        tracks[tid] = (center, velocity, time)
        candidates.append((f"W{tid:04d}", groups[i]))
    return candidates, next_id


def nearest_window(segment, paths, numbers, category, *, local_numbers=None):
    name = class_name(category)
    if name not in THINGS:
        raise ValueError("该类别是场景背景，无法区分单个目标。")
    class_id = NAMES.index(name)
    person = name in ("pedestrian", "bicyclist", "motorcyclist")
    tracks, next_id = {}, 1

    def observations():
        nonlocal next_id
        previous_scene = None
        for scan_offset, (number, path) in enumerate(zip(numbers, paths, strict=True)):
            if previous_scene != path.parent:
                tracks.clear()
                previous_scene = path.parent
            xyz, labels, pose = read_frame(path)
            if labels is None:
                raise ValueError("当前 Waymo 帧缺少语义标注，无法定位指定类别。")
            groups = clusters(xyz, np.flatnonzero(labels == class_id), .35 if person else .65)
            time = int(path.name) * 1e-6
            candidates, next_id = associate_groups(xyz, pose, groups, time, tracks, next_id, person)
            row = nearest_row(xyz, candidates)
            if local_numbers is not None:
                row.update(scene=path.parent.name, local=local_numbers[scan_offset])
            yield number, row
    plan = collect_window(segment.name, name, observations(), dataset="Waymo",
                          evidence="Estimated IDs from XY semantic clusters and pose-aligned temporal association")
    if local_numbers is not None:
        plan["scene_count"] = len({p.parent for p in paths})
    return plan


# The original experiment outputs are read in place. Set WAYMO_PREDICTIONS_ROOT to relocate them.
RUNS = {
    "Baseline": {"validation": "baseline_litept_4view_20261120_115256_117221", "test": "baseline_test_4view_20261124_184313"},
    "RangeProto": {"validation": "k5_litept_4view_20261123_221753_399216", "test": "k5_epoch49_test_4view_20261124_183944"},
}


def prediction_file(frame, model):
    export = Path(os.getenv("WAYMO_PREDICTIONS_ROOT") or "/home/zcc/ZCC/LitePT_D_SingleFrame/exp/waymo")
    segment = frame.parent
    run = RUNS.get(model, {}).get(segment.parent.name)
    if run is None:
        return None
    return export / run / "result" / f"{segment.name}_{frame.name}_pred.npy"


def available_models(paths):
    return [name for name in RUNS if all(file is not None and file.is_file()
            for file in (prediction_file(path, name) for path in paths))]


def prediction(path, model, count):
    file = prediction_file(path, model)
    if file is None or not file.is_file():
        raise ValueError(f"{model} · {path.name} 缺少逐点预测")
    arr = np.load(file, mmap_mode="r", allow_pickle=False)
    if (arr.shape != (count,) or arr.dtype.kind not in "iu" or arr.min() < 0 or arr.max() >= len(NAMES)):
        raise ValueError(f"{model} · {path.name} 预测类别或点数异常")
    return arr


def error_mask(labels, pred, kind, categories):
    wrong = (labels >= 0) & (pred != labels)
    if not categories:
        return wrong
    ids = [NAMES.index(class_name(name)) for name in categories]
    truth_selected, pred_selected = np.isin(labels, ids), np.isin(pred, ids)
    if kind == "missed":
        return wrong & truth_selected
    if kind == "spurious":
        return wrong & pred_selected
    if kind != "related":
        raise ValueError("未知误分方向")
    return wrong & (truth_selected | pred_selected)
