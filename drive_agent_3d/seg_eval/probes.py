"""Local feature and uncertainty evidence, always labeled as separate single-view inference."""

import fcntl
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import local_inference as local
from ..public_site import public_site, require_gpu_run
from .evidence import aligned
from .index import CACHE
from .metrics import ratio


@lru_cache(maxsize=64)
def _digest(file, stamp):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(file):
    stat = file.stat()
    return _digest(file, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def files(dataset, model):
    if dataset == "nuscenes":
        return local.model_files(model)
    if dataset == "semantickitti":
        from ..semantickitti_inference import model_files

        if model == "LitePT-S · Baseline":
            model += " · epoch 33"
        cfg, w, e = model_files(model)
        return w, cfg, e
    raise ValueError("No local one-view diagnostic weights for this dataset.")


def probe(study, scene, n, side="b", *, compute=False):
    if public_site():
        raise PermissionError("Features are local only.")
    if side not in ("a", "b"):
        raise ValueError("Unknown model side.")
    model = study.meta["models"][0 if side == "a" else 1]
    weight, config, epoch = files(study.dataset, model)
    frame, xyz, gt, *_ = aligned(study, scene, n)
    worker = Path(__file__).with_name("probe_worker.py")
    code = [local.WORKER, worker, *sorted(local.RUNTIME.rglob("*.py"))]
    hashes = [digest(weight), digest(config)]
    key = hashlib.sha256(
        "".join(
            hashes
            + [digest(x) for x in code]
            + [digest(frame.path), digest(frame.label)]
        ).encode()
    ).hexdigest()
    folder = CACHE / "feature_probes"
    path = folder / (key + ".npz")
    if not path.exists():
        if not compute:
            raise ValueError("No single-view probe yet. Run locally first.")
        require_gpu_run()
        local.CACHE.mkdir(exist_ok=True, parents=True)
        folder.mkdir(exist_ok=True, parents=True)
        with (
            (local.CACHE / "gpu.lock").open("a") as lock,
            TemporaryDirectory(dir=folder) as td,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            label = Path(td) / "gt.npy"
            output = Path(td) / "result.npz"
            np.save(label, gt, allow_pickle=False)
            cmd = [
                local.PYTHON,
                "-B",
                "-W",
                "ignore::FutureWarning",
                worker,
                local.RUNTIME,
                config,
                weight,
                frame.path,
                label,
                output,
                str(epoch),
                str(len(study.names)),
            ]
            if model == local.PT_BASELINE:
                cmd.append("--upstream")
            r = subprocess.run(
                cmd,
                cwd=local.RUNTIME,
                capture_output=True,
                text=True,
                timeout=300,
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
            )
            if r.returncode:
                raise RuntimeError(r.stderr[-1100:])
            if hashes != [digest(weight), digest(config)]:
                raise ValueError("Weights changed while probing.")
            os.replace(output, path)
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if len(data["prob"]) != len(gt) or data["top2"].shape != (len(gt), 2):
        raise ValueError("Unaligned feature cache.")
    return data, dict(
        model=model,
        protocol="local single-view / seed 42",
        revision=key,
        weight_sha256=hashes[0],
        config_sha256=hashes[1],
    )


def calibration(conf, correct):
    """Top-label ECE, equal-width probability bins with 1.0 in the final bin."""
    if len(conf) == 0:
        return None, []
    if not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 1)):
        raise ValueError("Invalid probabilities.")
    group = np.minimum((conf * 10).astype(int), 9)
    rows = []
    total = 0.0
    for i in np.unique(group):
        mask = group == i
        c, a = float(np.mean(conf[mask])), float(np.mean(correct[mask]))
        n = int(mask.sum())
        total += n * abs(a - c)
        rows.append(
            dict(lower=int(i) * 10, count=n, confidence=c * 100, accuracy=a * 100)
        )
    return 100 * total / len(conf), rows


def describe(data, gt, *, category_id=None, threshold=0.95, selection=None):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold outside [0,1].")
    mask = gt >= 0 if category_id is None else gt == category_id
    if selection is not None:
        mask &= selection
    truth = gt[mask]
    pred = data["top2"][mask]
    prob = data["prob"][mask]
    good = pred[:, 0] == truth
    high = prob[:, 0] >= threshold
    ece, table = calibration(prob[:, 0], good)

    def mean(x):
        good_values = x[np.isfinite(x)]
        return float(good_values.mean()) if len(good_values) else None

    result = dict(
        points=len(truth),
        threshold=threshold,
        high_confidence=int(high.sum()),
        confident_errors=int((high & ~good).sum()),
        wrong=int((~good).sum()),
        ece_pp=ece,
        calibration=table,
        mean_entropy_nats=mean(data["entropy"][mask]),
        mean_true_prob=mean(data["true_prob"][mask]),
        mean_margin=mean(prob[:, 0] - prob[:, 1]),
        top2_recall=ratio(np.any(pred == truth[:, None], 1).sum(), len(truth)),
    )
    if "similarity" in data:
        sim = data["similarity"][mask]
        result["similarity_columns"] = [
            "global_cosine",
            "range_cosine",
            "utility_weight",
        ]
        result["supported_points"] = int(np.isfinite(sim[:, 0]).sum())
        result["prototypes"] = {
            key: [mean(x) for x in rows.T]
            for key, rows in [
                ("all", sim),
                ("correct", sim[good]),
                ("wrong", sim[~good]),
            ]
        }
        if category_id is not None:
            result["anchors"] = [
                dict(
                    distance=float(d),
                    support_mass=float(data["support"][category_id, i]),
                    reliability=float(data["reliability"][category_id, i]),
                    allocation=float(data["allocation"][category_id, i]),
                )
                for i, d in enumerate(data["anchors"])
            ]
    return result


def feature_colors(data):
    """Single-frame PCA over unique voxel features. Project to raw rows using the inverse map."""
    z = data["features"].astype(float)
    z -= z.mean(0)
    _, v = np.linalg.eigh(z.T @ z)
    axes = v[:, -3:][:, ::-1]
    axes *= np.sign(axes[np.argmax(abs(axes), axis=0), np.arange(3)])
    scores = z @ axes
    low, high = np.quantile(scores, [0.02, 0.98], axis=0)
    colors = (
        255 * np.clip((scores - low) / np.maximum(high - low, 1.0e-10), 0, 1)
    ).astype(np.uint8)
    return colors[data["inverse"]]
