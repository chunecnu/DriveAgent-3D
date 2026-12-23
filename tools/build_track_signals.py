"""Prediction-only QA: track boxes vs multi-sweep semantic predictions and prior tracks.

Run from the repo root with PYTHONPATH=. python tools/build_track_signals.py DETSEG_ROOT
Uses no annotations or matched-ID fields. Published data are frame level counts only.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from build_joint_review import items, rotation, dump
from drive_agent_3d.nuscenes_classes import NAMES


def build(root, output):
    src = root / "exp/temporal/v2/nuscenes/train/nu10_e50_4090/val_050"
    stamps = {}
    with (src / "frames.jsonl").open("rb") as file:
        for line in file:
            r = json.loads(line)
            stamps[round(r["stamp"] * 1e6)] = (r["token"], r["lidar_token"], np.asarray(r["pose"]))
    timeline = json.loads(gzip.decompress(Path("docs/archive/nuscenes/frames.dap").read_bytes()))
    files = {int(p.name.split("__")[-1].split(".")[0]): p for p in (root / "data/nuscenes/raw/samples/LIDAR_TOP").glob("*.bin")}
    predictions = dict(items(src / "tracking_nusc.json"))
    if len(stamps) != len(predictions) or len(predictions) != len(timeline):
        raise ValueError("different frame sets")
    out, prev, last = [], {}, None
    for scene, n, t, points, _ in timeline:
        stamp = round(t * 1e6)
        token, lidar, pose = stamps[stamp]
        xyz = np.fromfile(files[stamp], np.float32).reshape(-1, 5)[:, :3]
        labels = np.fromfile(src / "lidarseg/val" / (lidar + "_lidarseg.bin"), np.uint8).astype(int) - 1
        if len(xyz) != points or len(labels) != points or min(labels) < 0 or max(labels) >= len(NAMES):
            raise ValueError("point alignment")
        world = xyz @ pose[:3, :3].T + pose[:3, 3]
        order = np.argsort(world[:, 0])
        xs = world[order, 0]
        counts = {}
        if not last or scene != last[0] or n != last[1] + 1 or not 0 < t - last[2] <= 0.8:
            prev = {}
        current = {}
        for b in predictions.pop(token):
            c = NAMES.index(b["tracking_name"])
            s = counts.setdefault(c, [0] * 6)
            s[0] += 1
            uid = b["tracking_id"]
            center = np.asarray(b["translation"])
            current[uid] = (center, np.asarray(b["velocity"][:2]), c)
            if uid in prev:
                p, velocity, pc = prev[uid]
                s[3] += 1
                s[4] += int(np.linalg.norm(center[:2] - p[:2] - velocity * (t - last[2])) > 2)
                s[5] += int(pc != c)
            w, length, h = b["size"]
            half = np.asarray([length, w, h]) / 2
            radius = np.linalg.norm(half)
            l, r = np.searchsorted(xs, [center[0] - radius, center[0] + radius])
            ix = order[l:r]
            inside = ix[(np.abs((world[ix] - center) @ rotation(b)) <= half).all(axis=1)]
            if len(inside) >= 5:
                s[1] += 1
                s[2] += int(2 * np.sum(labels[inside] == c) <= len(inside))
        out.append(counts)
        prev, last = current, (scene, n, t)
    dump(output, out)
    print(len(out), np.sum([v for row in out for v in row.values()], axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/archive/nuscenes/track-signals.dap"))
    args = p.parse_args()
    build(args.root, args.out)
