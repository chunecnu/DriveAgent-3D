"""Isolated local one-view diagnostic pass. Never augment/modify production prediction files."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rangeproto_worker import load_model


@torch.inference_mode()
def extract(model, transform, points, truth, scale):
    # Do not put ground truth into the model. It is used to select statistics after forward.
    item = transform(
        dict(
            coord=points[:, :3].copy(),
            strength=points[:, 3:4] / scale,
            segment=np.full(len(points), -1, dtype=np.int64),
        )
    )
    feed = {key: item[key].cuda() for key in ("coord", "grid_coord", "offset", "feat")}
    inv = item["inverse"].long().cuda()
    capture = []
    hook = model.seg_head.register_forward_pre_hook(
        lambda module, x: capture.append(x[0].detach())
    )
    try:
        logits = model(feed)["seg_logits"].float()
    finally:
        hook.remove()
    if (
        len(capture) != 1
        or inv.shape != (len(truth),)
        or inv.min() < 0
        or inv.max() >= len(logits)
        or len(capture[0]) != len(logits)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Unexpected classification head layout")
    feat = F.normalize(capture[0].float(), dim=-1)
    p = logits.softmax(1)[inv]
    prob, labels = p.topk(2, dim=1)
    y = torch.from_numpy(truth.astype(np.int64)).cuda()
    rows = torch.arange(len(truth), device="cuda")

    def cpu(t):
        return t.cpu().numpy()

    out = dict(
        top2=cpu(labels).astype(np.uint8),
        prob=cpu(prob),
        true_prob=cpu(p[rows, y.clamp_min(0)].masked_fill(y < 0, float("nan"))),
        entropy=cpu(-(p * p.clamp_min(1.0e-30).log()).sum(1)),
        features=cpu(feat.half()),
        inverse=cpu(inv.int()),
    )
    if hasattr(model, "memory") and hasattr(model, "utility"):
        mem = model.memory
        delta, rho = mem.supported_residuals()
        rho = rho * model.scene_gate.reliability
        values = []
        distance = torch.from_numpy(np.linalg.norm(points[:, :3], axis=1)).cuda()
        for subset in rows.split(8192):
            c = y[subset].clamp_min(0)
            z = feat[inv[subset]]
            r = distance[subset]
            g = mem.global_prototype[c]
            direction = mem.global_mean[c] + torch.einsum(
                "nk,nkd,nk->nd", mem.basis(r), delta[c], rho[c]
            )
            proto = torch.where(
                (direction.norm(dim=-1) > 1.0e-6)[:, None],
                F.normalize(direction, dim=-1),
                g,
            )
            sim = torch.stack(
                ((z * g).sum(1), (z * proto).sum(1), model.utility.weights(c, r)), 1
            )
            sim[(y[subset] < 0) | ~mem.global_valid[c]] = float("nan")
            values.append(cpu(sim))
        out.update(
            similarity=np.concatenate(values),
            anchors=cpu(mem.basis.anchors),
            support=cpu(mem.support_mass),
            reliability=cpu(model.scene_gate.reliability),
            allocation=cpu(model.utility.q),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("repo", "config", "weight", "scan", "truth", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("epoch", type=int)
    parser.add_argument("classes", type=int, choices=(16, 19))
    parser.add_argument("--upstream", action="store_true")
    opt = parser.parse_args()
    model, transform = load_model(
        opt.repo, opt.config, opt.weight, opt.epoch, opt.classes, opt.upstream
    )
    from pointcept.utils.env import set_seed

    set_seed(42)
    points = np.fromfile(opt.scan, dtype="<f4").reshape(
        -1, 5 if opt.classes == 16 else 4
    )
    truth = np.load(opt.truth, allow_pickle=False)
    values = extract(
        model, transform, points, truth, 255.0 if opt.classes == 16 else 1.0
    )
    np.savez_compressed(opt.output, **values)
