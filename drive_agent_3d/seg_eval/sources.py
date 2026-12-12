"""Read the same validation exports used by the three workbenches. Paths never come from GPT."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import semantickitti as sk
from .. import validation_predictions as nu
from .. import waymo_data as wm
from ..nuscenes_classes import NAMES, RAW_TO_TRAIN
from ..nuscenes_lidarseg import DEFAULT_ROOT, VERSION

TAXONOMY = {"nuscenes": NAMES, "semantickitti": sk.NAMES, "waymo": wm.NAMES}
MODELS = {
    "nuscenes": tuple(nu.RUNS),
    "semantickitti": tuple(sk.MODELS),
    "waymo": tuple(wm.RUNS),
}
PROTOCOL = {
    "nuscenes": "lidarseg / archive 10-view",
    "semantickitti": "08 / archive",
    "waymo": "validation / archive 4-view",
}
EVIDENCE = {
    "nuscenes": "annotated box + unique semantic point",
    "semantickitti": "native instance ID",
    "waymo": "estimated XY cluster + pose association (not GT IDs)",
}
DEFAULTS = {
    d: (
        next(m for m in ms if "Baseline" in m),
        next(m for m in ms if "RangeProto" in m),
    )
    for d, ms in MODELS.items()
}


@dataclass(frozen=True)
class Scan:
    scene: str
    n: int
    time: float
    token: str
    path: Path
    label: Path

    @property
    def root(self):
        return (
            self.path.parents[2]
            if self.scene.startswith("scene-")
            else self.path.parent.parent
        )


def nu_root():
    return Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT).expanduser()


@lru_cache(maxsize=4)
def nu_index(root):
    from ..detection_data import detection_index

    return detection_index(root)


def nu_db(root):
    return sqlite3.connect(nu_index(root).resolve().as_uri() + "?mode=ro", uri=True)


def inventory(dataset):
    if dataset == "nuscenes":
        root = nu_root()
        labels = {
            r["sample_data_token"]: r["filename"]
            for r in json.loads((root / VERSION / "lidarseg.json").read_text())
        }
        # Include every frame of any scene covered by a registered validation export.
        tokens = set().union(
            *(nu.available_frames(nu.prediction_archive(m)) for m in nu.RUNS)
        )
        with closing(nu_db(root)) as db:
            frames = db.execute(
                "SELECT scene,token,ts,file FROM scans WHERE scene IS NOT NULL ORDER BY scene,ts"
            ).fetchall()
        cohort = {s for s, t, _, _ in frames if t in tokens}
        result = {}
        for s, t, ts, file in frames:
            if s in cohort:
                series = result.setdefault(s, [])
                series.append(
                    Scan(
                        s,
                        len(series) + 1,
                        ts * 1.0e-6,
                        t,
                        root / file,
                        root / labels[t],
                    )
                )
        return result
    if dataset == "semantickitti":
        folder = sk.sequence_root() / "08"
        times = np.loadtxt(folder / "times.txt", ndmin=1)
        return {
            "08": [
                Scan(
                    "08",
                    int(p.stem),
                    float(times[int(p.stem)]),
                    p.stem,
                    p,
                    folder / "labels" / (p.stem + ".label"),
                )
                for p in sorted((folder / "velodyne").glob("*.bin"))
            ]
        }
    if dataset == "waymo":
        return {
            s.name: [
                Scan(
                    s.name,
                    i,
                    int(p.name) * 1.0e-6,
                    p.name,
                    p / "coord.npy",
                    p / "segment.npy",
                )
                for i, p in enumerate(wm.scans(s))
            ]
            for s in sorted((wm.waymo_root() / "validation").glob("segment-*"))
        }
    raise ValueError("Unknown dataset")


def prediction_path(dataset, frame, model):
    if model not in MODELS[dataset]:
        raise ValueError("Unknown model")
    if dataset == "nuscenes":
        return nu.prediction_archive(model) / (frame.token + "_pred.npy")
    if dataset == "semantickitti":
        return (
            sk.PREDICTIONS / sk.MODELS[model] / f"{frame.scene}_{frame.n:06d}_pred.npy"
        )
    return wm.prediction_file(frame.path.parent, model)


def read_truth(dataset, frame):
    if dataset == "nuscenes":
        from ..detection_data import read_cloud

        xyz = read_cloud(frame.path)[:, :3]
        gt = RAW_TO_TRAIN[np.fromfile(frame.label, dtype=np.uint8)]
        extra = None
    elif dataset == "semantickitti":
        points, gt, extra = sk.read_panoptic_scan(frame.root, frame.n)
        xyz = points[:, :3]
    else:
        xyz, gt, extra = wm.read_frame(frame.path.parent)
    if gt is None or len(xyz) != len(gt):
        raise ValueError("Missing or inconsistent labels")
    return xyz, gt, extra


def read_pair(dataset, frame, models):
    xyz, gt, extra = read_truth(dataset, frame)
    preds = [
        np.load(prediction_path(dataset, frame, m), allow_pickle=False) for m in models
    ]
    for p in preds:
        if (
            p.shape != gt.shape
            or p.dtype.kind not in "iu"
            or p.min() < 0
            or p.max() >= len(TAXONOMY[dataset])
        ):
            raise ValueError("Prediction count or class does not match source")
    return xyz, gt, *preds, extra


def identity(xyz, gt, a, b):
    """Point order and aligned predictions are part of the replay identity."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(xyz, dtype="<f4"))
    for labels in (gt, a, b):
        h.update(np.ascontiguousarray(labels, dtype="i1"))
    return h.hexdigest()
