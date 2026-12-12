"""One-shot GPU worker, executed with the original Pointcept Python environment."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch


def load_model(repo, config, weight, epoch, num_classes, pt_baseline_replay=False):
    sys.path.insert(0, str(repo))
    from pointcept.datasets import rcp  # noqa: F401 - Registers SensorRangePreservation.
    from pointcept.datasets.transform import Compose
    from pointcept.models import build_model
    from pointcept.utils.config import Config
    from pointcept.utils.env import set_seed
    from pointcept.utils.spconv_backend import configure_spconv_indice_backend
    from portable_k5.evidence_model import register_pointcept

    if not torch.cuda.is_available():
        raise RuntimeError("litept 环境无法访问 CUDA")
    register_pointcept()
    set_seed(42)
    cfg = Config.fromfile(str(config))
    configure_spconv_indice_backend(cfg.get("spconv_indice_backend", "auto"))
    model = build_model(cfg.model)
    checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != epoch or cfg.model.num_classes != num_classes:
        raise ValueError("权重轮次或类别数量不符合模型配置")
    state = {k.removeprefix("module."): v for k, v in checkpoint["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    if pt_baseline_replay:
        # The official checkpoint uses the upstream v1.5 attention and block forwards.
        from types import MethodType
        from ptv3_baseline import attention_forward, block_forward
        forwards = {"Block": block_forward, "SerializedAttention": attention_forward}
        for layer in model.modules():
            forward = forwards.get(type(layer).__name__)
            if forward is not None:
                layer.forward = MethodType(forward, layer)
    return model.cuda().eval(), Compose(cfg.data.val.transform)

def predict_frame(model, transform, scan, num_classes, columns, strength_scale):
    points = np.fromfile(scan, dtype="<f4").reshape(-1, columns)
    # The archived val transform also copies labels for evaluation. Supply a
    # placeholder to that transform and pass only geometric features to the model.
    frame = transform({
        "coord": points[:, :3], "strength": points[:, 3:4] / strength_scale,
        "segment": np.full(len(points), -1, dtype=np.int64),
    })
    inputs = {k: frame[k].cuda() for k in ("coord", "grid_coord", "offset", "feat")}
    inverse = frame["inverse"].long()
    if inverse.shape != (len(points),) or inverse.min() < 0 or inverse.max() >= len(frame["feat"]):
        raise ValueError("原始点序映射异常")
    with torch.inference_mode():
        logits = model(inputs)["seg_logits"]
        if logits.shape != (len(frame["feat"]), num_classes):
            raise ValueError("分割输出形状异常")
        return logits.argmax(1).cpu()[inverse].numpy().astype(np.uint8)


def predict(repo, config, weight, scan, epoch, pt_baseline_replay):
    model, transform = load_model(repo, config, weight, epoch, 16, pt_baseline_replay)
    return predict_frame(model, transform, scan, 16, 5, 255)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "config", "weight", "scan", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("epoch", type=int)
    parser.add_argument("--pt-baseline-replay", action="store_true")
    args = parser.parse_args()
    labels = predict(args.repo, args.config, args.weight, args.scan, args.epoch, args.pt_baseline_replay)
    with args.output.open("wb") as output:
        np.save(output, labels, allow_pickle=False)
