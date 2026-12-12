"""Read the platform's own trusted LitePT-S checkpoint in the isolated training runtime."""

import hashlib
import json
from pathlib import Path

import torch


def read_gates(state):
    """Use buffers committed in the checkpoint. No fitted statistics from validation."""
    raw = {key.removeprefix("module."): value for key, value in state.items()}
    epoch = int(raw["scene_gate.calibration_epoch"])
    anchors = raw["memory.basis.anchors"]
    support = raw["scene_gate.scene_support"]
    reliability = raw["scene_gate.reliability"]
    mass = raw["memory.support_mass"]
    weight = (
        mass
        / (mass + raw["memory.kappa"])
        * raw["memory.conditional_valid"].float()
        * reliability
    )
    minimum = int(raw["scene_gate.min_scenes"])
    if (
        epoch != 51
        or reliability.shape != (19, len(anchors))
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("Unexpected calibration state.")
    return [
        dict(
            anchor_m=float(distance),
            supporting_scenes=int(support[5, j]),
            required_scenes=minimum,
            scene_reliability=float(reliability[5, j]),
            residual_weight=float(weight[5, j]),
            calibration_epoch=epoch,
        )
        for j, distance in enumerate(anchors)
    ]


if __name__ == "__main__":
    weight = (
        Path(__file__).resolve().parents[2]
        / "assets/semantickitti/checkpoints/semkitti_litept-s_rangeproto_epoch051.pth"
    )
    with weight.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        stream.seek(0)
        # As in rangeproto_worker, this fixed project asset contains training objects.
        ckpt = torch.load(stream, map_location="cpu", weights_only=False)
    if ckpt["epoch"] != 51:
        raise ValueError("Wrong weight epoch")
    print(
        json.dumps(
            dict(weight=digest, rows=read_gates(ckpt["state_dict"])), allow_nan=False
        )
    )
