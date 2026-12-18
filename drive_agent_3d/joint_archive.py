"""Read a matched nuScenes DetSeg validation archive without running inference."""

from contextlib import closing
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import zlib

import ijson
import numpy as np

from .detection_data import APP, CLASSES
from .nuscenes_classes import NAMES
from .scene_alignment import rigid_transform

MODEL = "LitePT-S DetSeg"
SOURCE = "联合模型预测"
DEFAULT_ARCHIVE = Path("/media/zcc/C/LitePT-DetSeg/exp/detseg/eval_joint_epoch_050")
CACHE = APP / ".cache" / "joint_detseg"
TOKEN = re.compile(r"[0-9a-f]{32}")


def archive_path():
    folder = Path(os.environ.get("LITEPT_DETSEG_ARCHIVE") or DEFAULT_ARCHIVE).expanduser()
    files = (folder / "results_nusc.json", folder / "report.json", folder / "val/submission.json")
    if all(file.is_file() for file in files) and (folder / "lidarseg/val").is_dir():
        return folder.resolve()
    return None


def archive_revision(folder):
    files = (folder / "results_nusc.json", folder / "report.json", folder / "val/submission.json",
             folder / "lidarseg/val")
    stamp = [(p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return sha256(repr(("detseg-v1", folder, stamp)).encode()).hexdigest()[:24]


def archive_report(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "val/submission.json").read_text(encoding="utf-8"))["meta"]
    if (report.get("task") != "joint" or report.get("split") != "val"
            or report.get("tta") is not False or meta.get("use_lidar") is not True
            or any(meta.get(k) for k in ("use_camera", "use_radar", "use_map", "use_external"))):
        raise ValueError("预期单帧纯 LiDAR、无 TTA 的检测分割联合验证归档。")
    return report


def read_only(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def index_detection(folder, revision, report, *, cache=None):
    """Index each sample once. Keep only one frame payload in memory when importing."""
    cache = CACHE if cache is None else cache
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (revision + ".sqlite3")
    if target.is_file():
        return target
    with (cache / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return target
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            path = Path(staging) / target.name
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE predictions (sample TEXT PRIMARY KEY, boxes BLOB NOT NULL) WITHOUT ROWID")
                totals = [0, 0]

                def entries(source):
                    for sample, boxes in ijson.kvitems(source, "results", use_float=True):
                        if not TOKEN.fullmatch(sample) or not isinstance(boxes, list):
                            raise ValueError("检测归档的样本标识或框列表无效。")
                        if any(box.get("sample_token") != sample for box in boxes):
                            raise ValueError("检测框的样本标识和归档索引不一致。")
                        totals[0] += 1
                        totals[1] += len(boxes)
                        yield sample, zlib.compress(json.dumps(boxes, separators=(",", ":")).encode(), level=1)

                with (folder / "results_nusc.json").open("rb") as source:
                    db.executemany("INSERT INTO predictions VALUES (?, ?)", entries(source))
                if totals != [report["samples"], report["detections"]]:
                    raise ValueError("检测归档的帧数或框数与验证报告不一致。")
            os.replace(path, target)
    return target


def joint_scenes(folder, predictions, detection_index, scenes, report):
    """Pair sample_token (boxes) with LIDAR_TOP sample_data_token (point labels)."""
    labels = {
        file.name.removesuffix("_lidarseg.bin")
        for file in (folder / "lidarseg/val").glob("*_lidarseg.bin")
    }
    with closing(read_only(predictions)) as db:
        detected = {row[0] for row in db.execute("SELECT sample FROM predictions")}
    with closing(read_only(detection_index)) as db:
        sample_by_lidar = dict(db.execute("SELECT token, sample FROM scans WHERE scene IS NOT NULL"))
    paired = {
        scene: [f for f in frames if f.token in labels and sample_by_lidar.get(f.token) in detected]
        for scene, frames in scenes.items()
    }
    paired = {scene: frames for scene, frames in paired.items() if frames}
    matched = sum(map(len, paired.values()))
    if matched != report["samples"] or len(labels) != report["lidar_files"]:
        raise ValueError(f"归档与当前 nuScenes 的匹配帧数异常（{matched:,} / {report['samples']:,}）。")
    return paired


def read_labels(folder, lidar_token, count):
    labels = np.fromfile(folder / "lidarseg/val" / f"{lidar_token}_lidarseg.bin", dtype=np.uint8)
    if labels.shape != (count,) or not len(labels) or labels.min() < 1 or labels.max() > len(NAMES):
        raise ValueError(f"联合模型的分割标签与原始帧不匹配（{lidar_token}）。")
    return labels - 1  # Official lidarseg uses ids 1–16. The viewer uses ids 0–15.


def frame_boxes(db, sample, world_from_ego, number, threshold):
    row = db.execute("SELECT boxes FROM predictions WHERE sample=?", (sample,)).fetchone()
    if row is None:
        raise ValueError(f"联合模型检测归档缺少第 {number} 帧。")
    ego_from_world = np.linalg.inv(world_from_ego)
    output = []
    for i, box in enumerate(json.loads(zlib.decompress(row[0])), start=1):
        score = float(box["detection_score"])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("联合模型检测置信度无效。")
        if score < threshold:
            continue
        name = box["detection_name"]
        size = np.asarray(box["size"], dtype=np.float64)
        translation = np.asarray(box["translation"], dtype=np.float64)
        quat = np.asarray(box["rotation"], dtype=np.float64)
        if (name not in CLASSES or size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any()
                or translation.shape != (3,) or not np.isfinite(translation).all()
                or quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-9):
            raise ValueError("联合模型检测框位置、尺寸、旋转或类别无效。")
        pose = ego_from_world @ rigid_transform(box)
        output.append(dict(
            id=f"P{number:02d}-{i:03d}", name=name, score=score,
            center=pose[:3, 3].tolist(), rotation=pose[:3, :3].tolist(),
            size=size[[1, 0, 2]].tolist(), history=[],
        ))
    return output
