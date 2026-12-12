"""Local GPU pass, restricted to RangeProto. Keep diagnostic evidence for true pedestrians only."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rangeproto_worker import load_model


@torch.inference_mode()
def measure(model, transform, points, rows, cls):
    # The network receives no GT or instance information.
    item = transform(
        dict(
            coord=points[:, :3].copy(),
            strength=points[:, 3:4].copy(),
            segment=np.full(len(points), -1, dtype=np.int64),
        )
    )
    inputs = {k: item[k].cuda() for k in ("coord", "grid_coord", "offset", "feat")}
    output = model(inputs, return_point=True)
    inv = item["inverse"].long()[rows].cuda()
    if inv.min() < 0 or inv.max() >= len(output["seg_logits"]):
        raise ValueError("Invalid inverse projection")
    z = F.normalize(output["point"]["feat"][inv].float(), dim=-1)
    logits = output["seg_logits"][inv].float()
    if not torch.isfinite(logits).all() or not torch.isfinite(z).all():
        raise ValueError("Invalid diagnostic features")
    prob = logits.softmax(dim=1)
    conf, pred = prob.max(dim=1)
    mem = model.memory
    if not bool(mem.global_valid.all()):
        raise ValueError("Some prototypes are not available")
    delta, rho = mem.supported_residuals()
    rho = rho * model.scene_gate.reliability
    dist = (
        torch.from_numpy(np.linalg.norm(points[rows, :3].astype(float), axis=1))
        .float()
        .cuda()
    )
    # Same range basis, residuals, reliability and fallback as prototype_losses.
    g = mem.global_prototype
    sims = []
    for x, r in zip(z.split(2048), dist.split(2048)):
        mean = mem.global_mean[None] + torch.einsum(
            "nk,ckd,ck->ncd", mem.basis(r), delta, rho
        )
        p = torch.where(
            (mean.norm(dim=-1) > 1e-6)[..., None],
            F.normalize(mean, dim=-1, eps=1e-8),
            g[None],
        )
        sims.append(torch.einsum("nd,ncd->nc", x, p))
    sim = torch.cat(sims)
    bg_sim, bg = sim[:, 8:].max(dim=1)
    competitor = sim.clone()
    competitor[:, cls] = -torch.inf
    max_sim, other = competitor.max(dim=1)
    values = dict(
        pred=pred.byte(),
        conf=conf,
        true_prob=prob[:, cls],
        global_sim=z @ g[cls],
        person_sim=sim[:, cls],
        bg_sim=bg_sim,
        bg=(bg + 8).byte(),
        other=other.byte(),
        margin=sim[:, cls] - max_sim,
        predicted_sim=sim.gather(1, pred[:, None]).flatten(),
        features=z.half(),
    )
    return {key: v.cpu().numpy() for key, v in values.items()}


def main():
    parser = argparse.ArgumentParser()
    for name in ("runtime", "config", "weight", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    info = json.loads(args.manifest.read_text())
    model, transform = load_model(args.runtime, args.config, args.weight, 51, 19)
    from pointcept.utils.env import set_seed

    start = time.monotonic()
    lookup = np.array(info["lookup"], dtype="i1")
    cls = info["cls"]
    data = []
    for i, (n, scan, label, path, expected) in enumerate(info["scans"], 1):
        points = np.fromfile(scan, dtype="<f4").reshape(-1, 4)
        words = np.fromfile(label, dtype="<u2").reshape(-1, 2)
        gt = lookup[words[:, 0]]
        archive = np.load(path, allow_pickle=False)
        h = hashlib.sha256()
        for a, dtype in (
            (points[:, :3], "<f4"),
            (gt, "i1"),
            (words[:, 1], "<u2"),
            (archive, "u1"),
        ):
            h.update(np.ascontiguousarray(a, dtype=dtype))
        if h.hexdigest() != expected:
            raise ValueError("Data changed after indexing")
        rows = np.flatnonzero(gt == cls)
        if not len(rows):
            raise ValueError("Missing expected pedestrian points")
        set_seed(42)
        out = measure(model, transform, points, rows, cls)
        out.update(
            n=np.full(len(rows), n, dtype="<i4"),
            row=rows.astype("<i4"),
            instance=words[rows, 1],
            archive=archive[rows].astype("u1"),
            distance=np.linalg.norm(points[rows, :3].astype(float), axis=1),
        )
        data.append(out)
        if i % 200 == 0 or i == len(info["scans"]) or i == 1:
            print(
                f"{i}/{len(info['scans'])} scans, {time.monotonic() - start:.1f}s",
                flush=True,
            )
    arrays = {key: np.concatenate([d[key] for d in data]) for key in data[0]}
    with args.output.open("wb") as f:
        np.savez(f, key=np.array(info["key"]), **arrays)
    print("Pedestrian points", len(arrays["n"]))


if __name__ == "__main__":
    main()
