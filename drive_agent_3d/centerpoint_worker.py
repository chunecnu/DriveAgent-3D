"""Isolated CUDA inference with the nuScenes CenterPoint voxel0075 checkpoint."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes
from mmdet3d.utils import register_all_modules


def load_sweeps(scans):
    clouds = []
    for i, scan in enumerate(scans):
        points = np.fromfile(scan["path"], dtype="<f4").reshape(-1, 5)
        if not len(points):
            raise ValueError("Empty LiDAR file: " + scan["path"])
        if i:
            points = points[(np.abs(points[:, 0]) >= 1) | (np.abs(points[:, 1]) >= 1)]
            tf = np.array(scan["transform"])
            points[:, :3] = points[:, :3] @ tf[:3, :3].T + tf[:3, 3]
        points[:, 4] = scan["lag"]
        clouds.append(points)
    if len(scans) == 1:  # Official pad_empty_sweeps policy at scene start.
        pts = clouds[0]
        clouds.extend([pts[(np.abs(pts[:, 0]) >= 1) | (np.abs(pts[:, 1]) >= 1)]] * 9)
    return np.concatenate(clouds)


def detect(scans):
    folder = Path(__file__).resolve().parents[1] / "assets/centerpoint"
    cfg = Config.fromfile(str(folder / "voxel0075.py"))
    register_all_modules()
    init_default_scope("mmdet3d")
    model = MODELS.build(cfg.model)
    weights = torch.load(str(folder / "voxel0075.pth"), map_location="cpu")
    model.load_state_dict(weights["state_dict"], strict=True)
    model.cuda().eval()
    pts = load_sweeps(scans)
    bounds = cfg.model.data_preprocessor.voxel_layer.point_cloud_range
    keep = np.all((pts[:, :3] >= bounds[:3]) & (pts[:, :3] < bounds[3:]), axis=1)
    data = dict(inputs=dict(points=[torch.from_numpy(pts[keep])]),
                data_samples=[Det3DDataSample(metainfo={"box_type_3d": LiDARInstance3DBoxes})])
    with torch.inference_mode():
        pred = model.test_step(data)[0].pred_instances_3d
    boxes = pred.bboxes_3d
    out = []
    for center, dims, yaw, score, label in zip(boxes.gravity_center.tolist(), boxes.dims.tolist(),
                                                boxes.yaw.tolist(), pred.scores_3d.tolist(), pred.labels_3d.tolist()):
        out.append(dict(name=cfg.class_names[label], center=center, size=dims, yaw=yaw, score=score))
    return sorted(out, key=lambda o: -o["score"])


if __name__ == "__main__":
    scans = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(detect(scans), allow_nan=False))
