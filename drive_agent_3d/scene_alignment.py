"""Rigid alignment of nuScenes keyframes, using float64 for global coordinates."""

import json

import ijson
import numpy as np

from .nuscenes_lidarseg import VERSION


def rigid_transform(record):
    q = np.asarray(record["rotation"], dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    result = np.eye(4)
    result[:3, :3] = [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]
    result[:3, 3] = record["translation"]
    return result


def load_calibrations(root):
    with (root / VERSION / "calibrated_sensor.json").open(encoding="utf-8") as src:
        return {row["token"]: rigid_transform(row) for row in json.load(src)}


def load_global_transforms(root, scenes):
    frames = [f for series in scenes.values() for f in series]
    wanted = {frame.pose_token for frame in frames}
    tables = root / VERSION
    calibrations = load_calibrations(root)
    with (tables / "ego_pose.json").open("rb") as src:
        poses = {row["token"]: rigid_transform(row)
                 for row in ijson.items(src, "item", use_float=True) if row["token"] in wanted}
    return {f.token: poses[f.pose_token] @ calibrations[f.calibration_token] for f in frames}


def align_points(points, lidar_to_global, reference_to_global):
    relative = np.linalg.solve(reference_to_global, lidar_to_global)
    return (points[:, :3] @ relative[:3, :3].T + relative[:3, 3]).astype(np.float32)
