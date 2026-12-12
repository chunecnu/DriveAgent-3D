"""Run the OpenMMLab BEVFusion nuScenes checkpoint in its CUDA environment."""

import json
from pathlib import Path
import sys

import torch
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints
from mmdet3d.utils import register_all_modules

from bevfusion_paths import CONFIG, WEIGHT
from centerpoint_worker import load_sweeps


def load_detector():
    register_all_modules()
    init_default_scope("mmdet3d")
    cfg = Config.fromfile(str(CONFIG))
    # The full detector weights include Swin. Disable its training-only download.
    cfg.model.img_backbone.init_cfg = None
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(WEIGHT), map_location="cpu", strict=True)
    model.cuda().eval()
    # The platform has already resolved the exact historical scans and poses.
    # All image decoding, calibrated augmentations, range filtering and packing
    # use the transforms belonging to this checkpoint.
    point_loaders = {"LoadPointsFromFile", "LoadPointsFromMultiSweeps"}
    pipeline = Compose([step for step in cfg.test_pipeline if step.type not in point_loaders])
    return model, pipeline, cfg.class_names


def detect(frame, model, pipeline, classes):
    scans = frame["scans"]
    sample = pipeline({
        "images": frame["images"],
        "points": LiDARPoints(load_sweeps(scans), points_dim=5),
        "num_pts_feats": 5,
        "lidar_path": scans[0]["path"],
        "box_type_3d": LiDARInstance3DBoxes,
    })
    with torch.inference_mode():
        pred = model.test_step(pseudo_collate([sample]))[0].pred_instances_3d
    boxes = pred.bboxes_3d
    results = [
        dict(name=classes[label], center=center, size=dims, yaw=yaw, score=score)
        for center, dims, yaw, score, label in zip(
            boxes.gravity_center.tolist(), boxes.dims.tolist(), boxes.yaw.tolist(),
            pred.scores_3d.tolist(), pred.labels_3d.tolist()
        )
    ]
    return sorted(results, key=lambda box: -box["score"])


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    boxes = detect(request, *load_detector())
    Path(sys.argv[2]).write_text(json.dumps(boxes, allow_nan=False))
