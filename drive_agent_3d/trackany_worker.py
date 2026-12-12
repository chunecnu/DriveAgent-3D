"""Isolated CUDA TrackAny3D inference. Only the initial target box is passed to the model."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from addict import Dict
import numpy as np
from pyquaternion import Quaternion
import torch
import yaml

from datasets.utils.bounding_box import BoundingBox
from datasets.utils.point_cloud import PointCloud
from models.TrackAny.model import TrackAny
from tasks.trackany_task import TrackAny as TrackingTask


@torch.inference_mode()
def run(job):
    config = Dict(yaml.safe_load(Path(job["config"]).read_text()))
    config.model_cfg.base_checkpoint = job["base"]
    model = TrackAny(config.model_cfg, None)
    state = torch.load(job["checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    # The published checkpoint also contains a transformer branch absent from the released
    # inference network. Require every tensor in the executable model, including buffers.
    weights = {key.removeprefix("model."): value for key, value in state.items()
               if not key.startswith("model.transformer.")}
    model.load_state_dict(weights, strict=True)
    model.cuda().eval()
    runner = SimpleNamespace(model=model, cfg=config, device=torch.device("cuda"))
    seed = job["seed"]
    box = BoundingBox(seed["center"], seed["size_wlh"], Quaternion(seed["quaternion"]))
    frames = []
    for i, scan in enumerate(job["scans"]):
        pc = PointCloud(np.fromfile(scan["path"], dtype="<f4").reshape(-1, 5)[:, :3].T.copy())
        for pose in (scan["sensor"], scan["ego"]):
            matrix = np.asarray(pose)
            pc.rotate(matrix[:3, :3])
            pc.translate(matrix[:3, 3])
        frames.append({"pcd": pc, "bbox": box if i == 0 else None})
    boxes, _ = TrackingTask.forward_on_tracklet(runner, frames)
    results = [dict(center=b.center.tolist(), rotation=b.rotation_matrix.tolist(),
                    size=b.wlh[[1, 0, 2]].tolist()) for b in boxes]
    Path(job["output"]).write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
