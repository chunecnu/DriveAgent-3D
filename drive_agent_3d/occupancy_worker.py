"""LiDAR-only OpenOccupancy inference. Input jobs contain scans, never annotations."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from mmcv.ops import Voxelization
from occ_layers.coordinate_transform import coarse_to_fine_coordinates
from occ_layers.fpn3d import FPN3D
from occ_layers.occ_head import OccHead
from occ_layers.resnet3d import CustomResNet3D
from occ_layers.sparse_lidar_enc import SparseLiDAREnc8x


def load_model(config, checkpoint):
    cfg = runpy.run_path(config)["model"]
    model = nn.Module()
    for name, module in [("pts_voxel_layer", Voxelization), ("pts_middle_encoder", SparseLiDAREnc8x),
                         ("occ_encoder_backbone", CustomResNet3D), ("occ_encoder_neck", FPN3D),
                         ("pts_bbox_head", OccHead)]:
        params = dict(cfg[name])
        params.pop("type", None)
        if name == "occ_encoder_neck":
            params["with_cp"] = False  # activation checkpointing is for backward only
        setattr(model, name, module(**params))
    state = torch.load(checkpoint, map_location="cpu")["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def load_points(scans):
    clouds = []
    for scan in scans:
        raw = np.fromfile(scan["path"], dtype="<f4").reshape(-1, 5)
        points = raw[:, [0, 1, 2, 4]].copy()
        pose = np.asarray(scan["transform"])
        points[:, :3] = points[:, :3] @ pose[:3, :3].T + pose[:3, 3]
        points[:, 3] = scan["lag"]
        clouds.append(points)
    return torch.from_numpy(np.concatenate(clouds)).cuda()


def classify(head, coarse):
    logits = coarse["occ"][0]
    shape = tuple(head.final_occ_size)
    result = torch.zeros(shape, dtype=torch.uint8, device=logits.device)
    if not head.sample_from_voxel:
        # Same trilinear logits and first-class tie breaking as evaluation_semantic,
        # one channel at a time to avoid a 17-channel full-resolution allocation.
        best = torch.full(shape, -float("inf"), device=logits.device)
        for label in range(logits.shape[1]):
            score = F.interpolate(logits[:, label:label+1], size=shape, mode="trilinear",
                                  align_corners=False)[0, 0]
            result[score > best] = label
            torch.maximum(best, score, out=best)
        return result
    foreground = torch.nonzero(logits[0].argmax(0) != head.empty_idx).T.contiguous()
    if not foreground.numel():
        return result
    coordinates = coarse_to_fine_coordinates(foreground, head.cascade_ratio)
    features = coarse["out_voxel_feats"][0].permute(0, 1, 4, 3, 2)
    # GroupNorm in the pointwise refinement MLP operates independently per row.
    scale = logits.new_tensor(shape) - 1
    for xyz in coordinates.split(32768, dim=1):
        grid = (xyz.T.float() / scale - .5) * 2
        sampled = F.grid_sample(features, grid.reshape(1, -1, 1, 1, 3),
                                mode="bilinear", padding_mode="zeros", align_corners=False)
        scores = head.fine_mlp(sampled[0, :, :, 0, 0].T.contiguous())
        result[xyz[0], xyz[1], xyz[2]] = scores.argmax(1).byte()
    return result


@torch.inference_mode()
def predict(model, scans):
    torch.manual_seed(0)
    voxels, coords, counts = model.pts_voxel_layer(load_points(scans))
    if len(coords) == 0:
        raise ValueError("输入点云在模型范围内为空")
    features = voxels.sum(1) / counts.to(voxels.dtype).view(-1, 1)
    x = model.pts_middle_encoder(features.contiguous(), F.pad(coords, (1, 0)), 1)["x"]
    pyramid = model.occ_encoder_neck(model.occ_encoder_backbone(x))
    coarse = model.pts_bbox_head.forward_coarse_voxel(pyramid)
    return classify(model.pts_bbox_head, coarse).cpu().numpy()


if __name__ == "__main__":
    manifest = json.loads(Path(sys.argv[1]).read_text())
    model = load_model(manifest["config"], manifest["checkpoint"])
    for job in manifest["jobs"]:
        grid = predict(model, job["scans"])
        target = Path(job["target"])
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, grid=grid)
        temp.replace(target)
        print(target.name, int(np.count_nonzero(grid)), flush=True)
