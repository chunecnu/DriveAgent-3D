"""Isolated OccProphet forward and evaluation using the official nuScenes pipelines."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
import torch.nn.functional as F
from pyquaternion import Quaternion
from mmdet3d.models.necks.second_fpn import SECONDFPN
from forecast_layers.resnet import CustomResNet
from forecast_layers.ViewTransformerLSSVoxel import ViewTransformerLiftSplatShootVoxel
from forecast_layers.unet_trans import UNetPredictor
from forecast_layers.occ_head import OccHead
from forecast_layers.occprophet import OccProphet
from forecast_layers.loading_bevdet import LoadMultiViewImageFromFiles_BEVDet
from forecast_layers.loading_occupancy import LoadOccupancy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = next((ROOT / "vendor/occprophet/projects/configs/occprophet").glob("*fine-GMO+fine-GSO*.py"))
CHECKPOINT = ROOT / "assets/occprophet/foreground_static.pth"


class ForecastModel(OccProphet):
    """Only instantiate branches needed for occupancy logits; flow has separate weights."""
    def __init__(self, cfg):
        torch.nn.Module.__init__(self)
        layers = {"img_backbone": CustomResNet, "img_neck": SECONDFPN,
                  "img_view_transformer": ViewTransformerLiftSplatShootVoxel,
                  "occ_predictor": UNetPredictor, "pts_bbox_head": OccHead}
        for name, layer in layers.items():
            args = dict(cfg[name])
            args.pop("type")
            setattr(self, name, layer(**args))
        self.with_img_neck = True
        self.time_receptive_field = cfg["time_receptive_field"]
        self.n_future_frames_plus = cfg["n_future_frames_plus"]
        self.multiscale_output = getattr(self.occ_predictor, "multiscale_output", False)
        self.record_time = False
        bounds = np.array(cfg["point_cloud_range"]).reshape(2, 3)
        self.spatial_extent3d = bounds[1] - bounds[0]
        (self.ego_center_shift_proportion_x, self.ego_center_shift_proportion_y,
         self.ego_center_shift_proportion_z) = -bounds[0] / self.spatial_extent3d

    def forward(self, images, motion):
        features, _, _ = self.extract_img_feat(images, None)
        features = self.unpack_dbatch_and_dtime(features, 1, self.time_receptive_field)
        warped = self.cumulative_warp_occ(features, motion)
        poses = self.mat2pose_vec(motion)
        past = torch.cat([torch.zeros_like(poses[:, :1]), poses[:, :-1]], dim=1)
        past = past[..., None, None, None].expand(-1, -1, -1, *warped.shape[-3:])
        _, forecast = self.forward_encoder(torch.cat([warped, past], dim=2), "occ_predictor")
        blocks = forecast if isinstance(forecast, list) else [forecast]
        blocks = [x.reshape(self.n_future_frames_plus, -1, *x.shape[-3:]) for x in blocks]
        return self.pts_bbox_head(blocks)["output_voxels"][0][-4:]


def matrix(frame, field):
    transform = Quaternion(frame[field + "_rotation"]).transformation_matrix
    transform[:3, 3] = frame[field + "_translation"]
    return transform


@torch.inference_mode()
def infer(cfg, root, history):
    model = ForecastModel(cfg["model"])
    weights = torch.load(CHECKPOINT, map_location="cpu")["state_dict"]
    occupancy_weights = {k: v for k, v in weights.items() if not k.startswith(("flow_head.", "flow_predictor."))}
    model.load_state_dict(occupancy_weights, strict=True)
    model.cuda().eval()
    pipeline = LoadMultiViewImageFromFiles_BEVDet(data_config=cfg["data_config"], data_root=str(root), test_mode=True)
    rows, poses = [], []
    for frame in history:
        transforms = {}
        for name, cam in frame["cams"].items():
            calibration = np.eye(4)
            calibration[:3, :3] = cam["sensor2lidar_rotation"]
            calibration[:3, 3] = cam["sensor2lidar_translation"]
            transforms[name] = np.linalg.inv(calibration)
        rows.append(dict(curr=frame, lidar2cam_dic=transforms))
        poses.append(matrix(frame, "ego2global") @ matrix(frame, "lidar2ego"))
    images = pipeline.get_seq_inputs(dict(input_dict=rows, sequence_length=3))
    motion = np.stack([np.linalg.solve(poses[i+1], poses[i]) for i in range(2)] + [np.eye(4)])
    logits = model([x.unsqueeze(0).cuda() for x in images], torch.tensor(motion).float().unsqueeze(0).cuda())
    if not torch.isfinite(logits).all():
        raise ValueError("模型输出含非有限值")
    return [F.interpolate(x[None].float(), size=cfg["occ_size"], mode="trilinear",
                          align_corners=False)[0].argmax(0).byte().cpu().numpy() for x in logits]


def evaluate(root, frames, pred):
    loader = LoadOccupancy(occ_path=str(root / "nuScenes-Occupancy"), num_classes=3, use_fine_occ=True)
    def inverse(frame, field):
        return -np.array(frame[field + "_translation"]), Quaternion(frame[field + "_rotation"]).inverse
    truths, histograms = [], []
    for frame, grid in zip(frames[3:], pred):
        # The official rasterizer references the anchor pose without reading its labels.
        pair = [frames[2], frame]
        gt = loader.get_seq_occ(dict(input_dict=[frame], sequence_length=1, time_receptive_field=2,
                                     egopose_list=[inverse(f, "ego2global") for f in reversed(pair)],
                                     ego2lidar_list=[inverse(f, "lidar2ego") for f in reversed(pair)]))[0].numpy()
        truths.append(gt)
        histograms.append(np.bincount((3 * gt + grid).ravel(), minlength=9).reshape(3, 3))
    return truths, histograms


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    frames = job["frames"]
    predictions = infer(runpy.run_path(str(CONFIG)), Path(job["root"]), frames[:3])
    truth, hist = evaluate(Path(job["root"]), frames, predictions)
    np.savez_compressed(job["target"], pred=predictions, truth=truth, hist=hist)
