"""SemanticKITTI native scan IDs, Pointcept's 0-based training classes, and lidar poses."""

import os
from pathlib import Path

import numpy as np

DEFAULT_ROOT = "/media/zcc/PHILIPS1/data/datasat/SemanticKITTI"
PREDICTIONS = Path(__file__).resolve().parents[1] / "assets/semantickitti/predictions"
MODELS = {
    "LitePT-S · Baseline": "litept_baseline",
    "LitePT-S · RangeProto · epoch 51": "litept_rangeproto",
    "PTv3 · Baseline · epoch 20": "ptv3_baseline",
    "PTv3 · RangeProto · epoch 54": "ptv3_rangeproto",
}
NAMES = (
    "car",
    "bicycle",
    "motorcycle",
    "truck",
    "other-vehicle",
    "person",
    "bicyclist",
    "motorcyclist",
    "road",
    "parking",
    "sidewalk",
    "other-ground",
    "building",
    "fence",
    "vegetation",
    "trunk",
    "terrain",
    "pole",
    "traffic-sign",
)
ZH = (
    "汽车",
    "自行车",
    "摩托车",
    "卡车",
    "其他车辆",
    "行人",
    "骑车人",
    "骑摩托车的人",
    "道路",
    "停车区",
    "人行道",
    "其他地面",
    "建筑",
    "围栏",
    "植被",
    "树干",
    "地形",
    "杆",
    "交通标志",
)
COLORS = (
    "#64cfff",
    "#f15a93",
    "#c952de",
    "#f57b43",
    "#f6b94e",
    "#ff4e58",
    "#ef80a6",
    "#d493ef",
    "#ac7ec9",
    "#e9a9ce",
    "#5caab9",
    "#9a809e",
    "#c4b698",
    "#e1a677",
    "#66c75c",
    "#ac8057",
    "#91a54e",
    "#e2dd84",
    "#f5c323",
)
RAW_GROUPS = (
    (10, 252),
    (11,),
    (15,),
    (18, 258),
    (13, 16, 20, 256, 257, 259),
    (30, 254),
    (31, 253),
    (32, 255),
    (40, 60),
    (44,),
    (48,),
    (49,),
    (50,),
    (51,),
    (70,),
    (71,),
    (72,),
    (80,),
    (81,),
)
LOOKUP = np.full(65536, -1, dtype=np.int8)
for train_id, raw in enumerate(RAW_GROUPS):
    LOOKUP[list(raw)] = train_id


def sequence_root():
    root = Path(os.environ.get("SEMANTICKITTI_ROOT") or DEFAULT_ROOT).expanduser()
    for path in (root / "dataset/sequences", root / "sequences", root):
        if path.is_dir() and any(
            (p / "velodyne").is_dir() for p in path.glob("[0-9][0-9]")
        ):
            return path
    raise ValueError(
        f"在 {root} 找不到 SemanticKITTI 序列，请检查挂载或 SEMANTICKITTI_ROOT。"
    )


def read_panoptic_scan(seq, number):
    """Return sensor-frame returns, training classes and the original instance IDs."""
    stem = f"{number:06d}"
    scan = seq / "velodyne" / (stem + ".bin")
    if not scan.stat().st_size or scan.stat().st_size % 16:
        raise ValueError(f"{scan.name} 点云长度异常")
    points = np.fromfile(scan, dtype="<f4").reshape(-1, 4)
    path = seq / "labels" / (stem + ".label")
    if not path.is_file():
        return points, None, None
    if path.stat().st_size != len(points) * 4:
        raise ValueError(f"{stem} 标注点数与扫描不匹配")
    # Each little-endian uint32 stores the semantic class first and the instance second.
    words = np.fromfile(path, dtype="<u2").reshape(-1, 2)
    return points, LOOKUP[words[:, 0]], words[:, 1]


def read_scan(seq, number):
    points, truth, _ = read_panoptic_scan(seq, number)
    return points, truth


class NearestUnavailable(ValueError):
    """A valid annotated scan has no uniquely assignable nearest return."""


def nearest_instance(points, truth, instances, category):
    """Rank annotated objects by their nearest horizontal return in the native scan."""
    class_id = NAMES.index(category)
    label = ZH[class_id]
    if class_id >= 8:
        raise ValueError(f"{label}是场景背景类，没有可用于单个目标定位的实例编号。")
    if instances is None or truth is None:
        raise ValueError("该扫描缺少原始实例标注。")
    rows = np.flatnonzero(truth == class_id)
    if not len(rows):
        raise NearestUnavailable(f"该扫描没有标注为{label}的点。")
    ids = instances[rows]
    assigned = ids != 0
    if not np.any(assigned):
        raise NearestUnavailable(f"该扫描的{label}点都没有实例编号，无法区分单个目标。")
    xy = points[rows, :2].astype(np.float64)
    distance = np.hypot(xy[:, 0], xy[:, 1])
    if not np.isfinite(distance).all():
        raise ValueError(f"该扫描的{label}点含无效坐标，无法可靠判断距离。")
    nearest = distance[assigned].min()
    if np.any(~assigned & (distance <= nearest)):
        raise NearestUnavailable(f"最近处有未分配实例编号的{label}点，无法确定它属于哪个目标。")
    # Resolve equal-distance returns deterministically, independent of point order.
    tied = np.unique(ids[assigned & (distance == nearest)])
    instance_id = int(tied[0])
    return {
        "category": category,
        "instance_id": instance_id,
        "points": int(np.count_nonzero(ids == instance_id)),
        "class_points": len(rows),
        "min_horizontal_distance_m": float(nearest),
        "tied_instances": len(tied),
    }


def prediction(model, seq, number, size):
    path = PREDICTIONS / MODELS[model] / f"{seq}_{number:06d}_pred.npy"
    if not path.is_file():
        raise ValueError(f"{model} 缺少 {seq}/{number:06d} 的预测。")
    return read_prediction(path, size)


def read_prediction(path, size):
    values = np.load(path, allow_pickle=False)
    if (
        values.shape != (size,)
        or values.dtype.kind not in "ui"
        or values.min() < 0
        or values.max() >= len(NAMES)
    ):
        raise ValueError(f"{path.name} 的类别或点数不匹配")
    return values.astype(np.int8)


def trajectory(seq, numbers):
    if len(numbers) == 1:
        return [np.eye(4)], [0.0]

    def homogeneous(row):
        return np.vstack((row.reshape(3, 4), [0.0, 0.0, 0.0, 1.0]))

    calib = dict(
        line.split(":", 1)
        for line in (seq / "calib.txt").read_text().splitlines()
        if ":" in line
    )
    tr = homogeneous(np.fromstring(calib["Tr"], sep=" "))
    poses = np.loadtxt(seq / "poses.txt", ndmin=2)
    times = np.loadtxt(seq / "times.txt", ndmin=1)[numbers]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("扫描时间戳异常")
    world = [homogeneous(poses[n]) @ tr for n in numbers]
    return [np.linalg.solve(world[0], pose) for pose in world], (
        times - times[0]
    ).tolist()


def metrics(truth, pred):
    valid = truth >= 0
    return np.bincount(
        truth[valid].astype(np.int32) * 19 + pred[valid], minlength=361
    ).reshape(19, 19)


def ious(matrix):
    union = matrix.sum(1) + matrix.sum(0) - matrix.diagonal()
    return np.divide(
        matrix.diagonal() * 100.0, union, out=np.full(19, np.nan), where=union > 0
    )
