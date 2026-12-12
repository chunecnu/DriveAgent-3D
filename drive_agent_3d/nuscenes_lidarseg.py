"""Read nuScenes keyframes and their pointwise lidarseg annotations in sensor coordinates."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import ijson
import numpy as np

VERSION = "v1.0-trainval"
DEFAULT_ROOT = "/media/zcc/PHILIPS1/data/datasat/nuscenes"


@dataclass(frozen=True)
class Frame:
    token: str
    timestamp: int
    scan_path: str
    label_path: str
    pose_token: str
    calibration_token: str


def load_index(root: Path):
    tables = root / VERSION

    def table(name):
        with (tables / f"{name}.json").open(encoding="utf-8") as source:
            return json.load(source)

    scenes = {row["token"]: row["name"] for row in table("scene")}
    samples = {row["token"]: scenes[row["scene_token"]] for row in table("sample")}
    names = {row["index"]: row["name"] for row in table("category")}
    labels = {row["sample_data_token"]: row["filename"] for row in table("lidarseg")}
    frames = defaultdict(list)
    with (tables / "sample_data.json").open("rb") as source:
        for row in ijson.items(source, "item"):
            token = row["token"]
            if token in labels and row["is_key_frame"] and row["filename"].startswith("samples/LIDAR_TOP/"):
                scene = samples[row["sample_token"]]
                frames[scene].append(Frame(token, row["timestamp"], row["filename"], labels.pop(token),
                                           row["ego_pose_token"], row["calibrated_sensor_token"]))
    if labels or not frames:
        raise ValueError("lidarseg 元数据与 LIDAR_TOP 关键帧无法完整匹配。")
    for series in frames.values():
        series.sort(key=lambda frame: frame.timestamp)
    return dict(sorted(frames.items())), names


def read_frame(root: Path, frame: Frame, names):
    scan = root / frame.scan_path
    size = scan.stat().st_size
    if size == 0 or size % 20:
        raise ValueError(f"点云文件长度异常：{scan.name}")
    points = np.fromfile(scan, dtype="<f4").reshape(-1, 5)
    labels = np.fromfile(root / frame.label_path, dtype=np.uint8)
    if len(points) != len(labels):
        raise ValueError(f"点云有 {len(points)} 个点，标注有 {len(labels)} 个标签。")
    unknown = set(np.unique(labels)) - names.keys()
    if unknown:
        raise ValueError(f"发现类别表之外的标签：{sorted(unknown)}")
    return points, labels
