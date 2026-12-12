"""Independent single-view evidence for the SemanticKITTI person class. Workstation only."""

import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import local_inference as local
from ..public_site import public_site, require_gpu_run
from .metrics import ratio
from .probes import calibration, digest, files
from .single_index import DS, MODEL, PERSON, SEQUENCE, NAMES, single, sk, unpack

WORKER = Path(__file__).with_name("person_probe_worker.py")


def fingerprint(s):
    if public_site():
        raise PermissionError("Feature data requires workstation access.")
    if s.model != MODEL:
        raise ValueError("Only LitePT-S RangeProto epoch 51 supports this diagnostic.")
    weight, config, _ = files(DS, MODEL)
    sources = [
        weight,
        config,
        local.WORKER,
        WORKER,
        *sorted(local.RUNTIME.rglob("*.py")),
    ]
    return hashlib.sha256(
        (s.meta["revision"] + "".join(digest(p) for p in sources)).encode()
    ).hexdigest()


def target(key):
    return local.CACHE / "segmentation_eval" / ("person-" + key + ".npz")


def gate_info(weight, *, refresh=False):
    require_gpu_run()
    reader = Path(__file__).with_name("gate_snapshot.py")
    key = digest(weight)
    location = (
        local.CACHE
        / "segmentation_eval"
        / ("person-gates-" + key + "-" + digest(reader)[:12] + ".json")
    )
    if not location.is_file():
        if not refresh:
            return []
        output = subprocess.check_output(
            [local.PYTHON, "-B", reader],
            timeout=60,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            ),
        )
        if json.loads(output)["weight"] != key:
            raise ValueError("Inconsistent RangeProto checkpoint")
        with TemporaryDirectory(dir=location.parent) as directory:
            tmp = Path(directory) / "gates.json"
            tmp.write_bytes(output)
            os.replace(tmp, location)
    data = json.loads(location.read_bytes())
    if data["weight"] != key:
        raise ValueError("Stale prototype weights")
    return data["rows"]


def build():
    require_gpu_run()
    with single() as s:
        key = fingerprint(s)
        file = target(key)
        gate_info(files(DS, MODEL)[0], refresh=True)
        if file.exists():
            return file
        weight, config, _ = files(DS, MODEL)
        folder = sk.sequence_root() / SEQUENCE
        scans = []
        count = 0
        for n, buf, sig in s.db.execute(
            "SELECT n,hist,signature FROM scans WHERE status='ok' ORDER BY n"
        ):
            points = int(unpack(buf)[:, PERSON].sum())
            if points:
                count += points
                scans.append(
                    [
                        n,
                        str(folder / "velodyne" / f"{n:06d}.bin"),
                        str(folder / "labels" / f"{n:06d}.label"),
                        str(
                            sk.PREDICTIONS
                            / sk.MODELS[MODEL]
                            / f"{SEQUENCE}_{n:06d}_pred.npy"
                        ),
                        sig,
                    ]
                )
        if not scans:
            raise ValueError("No labeled pedestrians.")
        print("Planned", len(scans), "scans", count, "points", flush=True)
        with (
            (local.CACHE / "gpu.lock").open("a") as lock,
            TemporaryDirectory(dir=file.parent) as tmp,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = Path(tmp) / "manifest.json"
            out = Path(tmp) / "evidence.npz"

            def run(chunk):
                manifest.write_text(
                    json.dumps(
                        dict(
                            lookup=sk.LOOKUP.tolist(), cls=PERSON, key=key, scans=chunk
                        )
                    )
                )
                subprocess.run(
                    [
                        local.PYTHON,
                        "-B",
                        "-W",
                        "ignore::FutureWarning",
                        WORKER,
                        local.RUNTIME,
                        config,
                        weight,
                        manifest,
                        out,
                    ],
                    check=True,
                    timeout=1800,
                    cwd=local.RUNTIME,
                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
                )

            # Atomic chunks keep verified work if a local GPU job is interrupted.
            parts = []
            for offset in range(0, len(scans), 400):
                chunk = scans[offset : offset + 400]
                part = file.with_suffix(f".part-{offset}.npz")
                if not part.exists():
                    run(chunk)
                    os.replace(out, part)
                with np.load(part, allow_pickle=False) as data:
                    if data["key"].item() != key or not np.array_equal(
                        np.unique(data["n"]), [r[0] for r in chunk]
                    ):
                        raise ValueError("Invalid diagnostic chunk")
                    parts.append({k: data[k] for k in data.files if k != "key"})
                print(f"{offset + len(chunk)}/{len(scans)} saved", flush=True)
            np.savez(
                out,
                key=np.array(key),
                **{k: np.concatenate([d[k] for d in parts]) for k in parts[0]},
            )
            with np.load(out, allow_pickle=False) as data:
                if (
                    len(data["n"]) != count
                    or data["key"].item() != key
                    or fingerprint(s) != key
                ):
                    raise ValueError("Stale probe output")
            os.replace(out, file)
            for offset in range(0, len(scans), 400):
                file.with_suffix(f".part-{offset}.npz").unlink(missing_ok=True)
    return file


def summarize(data, take, cutoff):
    """Statistics on true person returns. Classifier predictions and nearest prototypes are distinct."""
    if not 0 < cutoff <= 1 or not np.any(take):
        raise ValueError(
            "Choose a valid confidence threshold and a selection containing pedestrians."
        )
    pred = data["pred"][take]
    archive = data["archive"][take]
    conf = data["conf"][take]
    correct = pred == PERSON
    high = conf >= cutoff
    failed = ~correct
    ece, cal = calibration(conf, correct)
    head = dict(
        points=len(pred),
        misses=int(failed.sum()),
        recall=ratio(correct.sum(), len(pred)),
        high_confidence=int(high.sum()),
        confident_errors=int((high & failed).sum()),
        confident_share=ratio((high & failed).sum(), failed.sum()),
        ece_pp=ece,
        archive_agreement=ratio(np.count_nonzero(pred == archive), len(pred)),
        same_misses=int((failed & (archive != PERSON)).sum()),
    )
    columns = (
        "true_prob",
        "person_sim",
        "global_sim",
        "bg_sim",
        "margin",
        "predicted_sim",
    )
    values = {k: data[k][take] for k in columns}
    if any(not np.isfinite(x).all() for x in (*values.values(), conf)):
        raise ValueError("Invalid diagnostic numbers.")
    features = data["features"][take].astype(np.float32)
    distance = data["distance"][take]
    nearest_bg = data["bg"][take]
    nearest_other = data["other"][take]
    scans = data["n"][take]
    summaries = []

    def append(group, mask):
        if not mask.any():
            return
        # Mean resultant length of unit vectors, *not* a network probability.
        v = features[mask]
        center = v.mean(axis=0, dtype=np.float64)
        row = dict(
            group=group,
            points=len(v),
            misses=int(failed[mask].sum()),
            confident_errors=int((high[mask] & failed[mask]).sum()),
            centroid_norm=float(np.linalg.norm(center)),
            mean_confidence=float(conf[mask].mean(dtype=np.float64)),
            **{k: float(x[mask].mean(dtype=np.float64)) for k, x in values.items()},
            dominant_background=NAMES[int(np.bincount(nearest_bg[mask]).argmax())],
            prototype_wins=ratio(
                np.count_nonzero(values["margin"][mask] > 0), mask.sum()
            ),
            rival_matches_prediction=ratio(
                np.count_nonzero((nearest_other[mask] == pred[mask]) & failed[mask]),
                failed[mask].sum(),
            ),
        )
        summaries.append(row)

    append("all", np.ones(len(pred), bool))
    append("correct", correct)
    append("wrong", failed)
    append("high_confidence_errors", failed & high)
    from .metrics import EDGES, bins

    band = np.searchsorted(EDGES, distance, side="right")
    for i, label in enumerate(bins(EDGES)):
        append(label + " m", band == i)
    for target in np.unique(pred[failed]):
        append("FN → " + NAMES[target], pred == target)
    counts = np.bincount(pred[high & failed], minlength=len(NAMES))
    wrong = [
        dict(wrong=NAMES[j], points=int(counts[j]))
        for j in np.argsort(-counts)
        if counts[j]
    ]
    scan_counts = np.bincount(scans[high & failed])
    top = [
        dict(frame=int(n), confident_errors=int(scan_counts[n]))
        for n in np.argsort(-scan_counts, kind="stable")
        if scan_counts[n]
    ][:10]
    return dict(
        probe=[head],
        feature_groups=summaries,
        confidence_bins=cal,
        confident_destinations=wrong,
        confident_scans=top,
    )


def diagnose(s, lo, hi, uid=None, cutoff=0.95):
    key = fingerprint(s)
    path = target(key)
    if not path.exists():
        raise ValueError(
            "Local single-view pedestrian diagnostic cache missing or outdated."
        )
    with np.load(path, allow_pickle=False) as data:
        if data["key"].item() != key:
            raise ValueError("Stale probe file")
        scan = data["n"]
        take = (scan >= lo) & (scan <= hi)
        if uid is not None:
            take &= data["instance"] == int(uid)
        panels = summarize(data, take, cutoff)
        gates = gate_info(files(DS, MODEL)[0])
        if gates:
            panels["person_gates"] = gates
        panels["probe"][0]["max_cosine_shift"] = float(
            np.abs(data["person_sim"][take] - data["global_sim"][take]).max()
        )
    return dict(
        protocol="single-view · seed 42",
        probe_id=key,
        confidence_cutoff=cutoff,
        instance=uid,
    ), panels


if __name__ == "__main__":
    print(build().name)
