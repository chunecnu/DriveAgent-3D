"""Resolve calibrated six-camera inputs for a nuScenes LiDAR keyframe."""

from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3

import numpy as np

from .detection_data import detection_index
from .fusion_cameras import camera_index


# The order used by the MMDetection3D nuScenes converter.
CHANNELS = (
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)


@lru_cache(maxsize=2)
def _keyframes(index):
    # The shared scan index is keyed by token, whereas the inference API takes
    # file paths. Build this lookup once per metadata version, not once per scan.
    with closing(sqlite3.connect(index)) as db:
        return {
            path: (sample, pose, cal)
            for path, sample, pose, cal in db.execute(
                "SELECT file,sample,pose,cal FROM scans WHERE scene IS NOT NULL"
            )
        }


def camera_inputs(scans):
    lidar_file = Path(scans[0]["path"]).absolute()
    root = lidar_file.parents[2]
    index = detection_index(root)
    frame = _keyframes(index).get(lidar_file.relative_to(root).as_posix())
    if frame is None:
        raise ValueError(f"在 nuScenes 索引中找不到关键帧 {lidar_file.name}")
    sample, pose, cal = frame
    with closing(sqlite3.connect(index)) as db:
        transforms = {
            token: np.frombuffer(blob, "<f8").reshape(4, 4)
            for token, blob in db.execute(
                "SELECT token,mat FROM transforms WHERE token IN (?,?)", (pose, cal)
            )
        }
        world_from_lidar = transforms[pose] @ transforms[cal]

    images = {}
    with closing(sqlite3.connect(camera_index(root))) as db:
        rows = db.execute(
            """SELECT channel,file,p.mat,c.mat,c.intrinsic
               FROM cameras s JOIN poses p ON s.pose=p.token
               JOIN calibrations c ON s.cal=c.token WHERE sample=?""", (sample,)
        )
        for channel, path, ego, sensor, intrinsics in rows:
            world_from_camera = (
                np.frombuffer(ego, "<f8").reshape(4, 4)
                @ np.frombuffer(sensor, "<f8").reshape(4, 4)
            )
            images[channel] = {
                "img_path": str(root / path),
                "cam2img": np.frombuffer(intrinsics, "<f8").reshape(3, 3).tolist(),
                "lidar2cam": np.linalg.solve(world_from_camera, world_from_lidar).tolist(),
            }
    missing = [c for c in CHANNELS if c not in images or not Path(images[c]["img_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"BEVFusion 缺少相机原图或标定（{lidar_file.name}）：{', '.join(missing)}")
    return {channel: images[channel] for channel in CHANNELS}
