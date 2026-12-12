"""Immutable native-point case sets and a batched retest against an aligned prediction archive."""

import hashlib
import json
import os
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..public_site import public_site
from .evidence import aligned, locate
from .metrics import ratio
from .sources import (
    MODELS,
    PROTOCOL,
    TAXONOMY,
    prediction_path,
    read_truth,
)
from .study import require_access

SUITES = Path(__file__).resolve().parents[2] / "cases" / "segmentation"


def _digest(xyz, gt):
    h = hashlib.sha256(np.ascontiguousarray(xyz, dtype="<f4"))
    h.update(np.ascontiguousarray(gt, dtype="i1"))
    return h.hexdigest()


def freeze(study, cases):
    """Freeze both decisions. A point enters only once per scene and scan, even for overlapping clips."""
    if not cases:
        raise ValueError("No selected cases.")
    payload = {}
    rows = []
    seen = set()
    for i, c in enumerate(cases):
        for n in range(c["first"], c["last"] + 1):
            key = (c["scene"], n, c["category"], c["instance"])
            if key in seen:
                continue
            seen.add(key)
            idx = study.point_indices(*key)
            if not len(idx):
                continue
            frame, xyz, gt, a, b, _ = aligned(study, c["scene"], n)
            if not np.all(gt[idx] == study.names.index(c["category"])):
                raise ValueError("GT mismatch")
            tag = str(len(rows))
            payload[tag] = np.column_stack((idx, a[idx], b[idx])).astype("<i4")
            rows.append(
                dict(
                    scene=frame.scene,
                    n=n,
                    token=frame.token,
                    stamp=frame.time,
                    case=i,
                    category=c["category"],
                    instance=c["instance"],
                    gt_sha256=_digest(xyz, gt),
                )
            )
    if not rows:
        raise ValueError("No valid instance points.")
    meta = dict(version=1, run=study.meta, records=rows)
    buf = BytesIO()
    np.savez_compressed(
        buf,
        metadata=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), np.uint8),
        **payload,
    )
    return buf.getvalue()


def save_suite(blob):
    if public_site():
        raise PermissionError("Private case sets are local only.")
    SUITES.mkdir(exist_ok=True, parents=True)
    target = SUITES / (hashlib.sha256(blob).hexdigest() + ".npz")
    with NamedTemporaryFile(dir=SUITES, delete=False) as temp:
        temp.write(blob)
    os.replace(temp.name, target)
    return target.stem


def load_suite(uid):
    if public_site() or not re.fullmatch("[a-f0-9]{64}", uid):
        raise PermissionError("Invalid local suite.")
    blob = (SUITES / (uid + ".npz")).read_bytes()
    if hashlib.sha256(blob).hexdigest() != uid:
        raise ValueError("Changed suite.")
    return blob


def retest(
    snapshot, candidate, reference="b", *, pred_root=None, expected_dataset=None
):
    """Candidate files are native-order class IDs. A custom export is local and explicitly unverified."""
    if pred_root is not None and public_site():
        raise PermissionError("Custom archives are local only.")
    if reference not in ("a", "b"):
        raise ValueError("Expected a or b")
    totals = Counter()
    destinations = Counter()
    digest = hashlib.sha256()
    rows = []
    with np.load(BytesIO(snapshot), allow_pickle=False) as f:
        meta = json.loads(f["metadata"].tobytes())
        run = meta["run"]
        dataset = run["dataset"]
        require_access(dataset)
        if expected_dataset and dataset != expected_dataset:
            raise ValueError("Wrong dataset for this suite.")
        names = TAXONOMY[dataset]
        if (
            meta["version"] != 1
            or tuple(run["names"]) != names
            or run["protocol"] != PROTOCOL[dataset]
        ):
            raise ValueError("Incompatible case format or taxonomy")
        if pred_root is None and candidate not in MODELS[dataset]:
            raise ValueError("Unknown candidate")
        for i, r in enumerate(meta["records"]):
            frame = locate(dataset, r["scene"], r["n"], r["stamp"], r["token"])
            xyz, gt, _ = read_truth(dataset, frame)
            if _digest(xyz, gt) != r["gt_sha256"]:
                raise ValueError("Native point order or labels changed.")
            path = prediction_path(
                dataset, frame, candidate if pred_root is None else run["models"][0]
            )
            if pred_root is not None:
                path = Path(pred_root) / path.name
            result = {k: v for k, v in r.items() if k not in ("gt_sha256", "token")}
            if not path.is_file():
                rows.append(dict(result, status="missing"))
                continue
            pred = np.load(path, allow_pickle=False)
            if (
                pred.shape != gt.shape
                or pred.dtype.kind not in "ui"
                or pred.min() < 0
                or pred.max() >= len(names)
            ):
                raise ValueError("Unaligned candidate labels.")
            digest.update(frame.token.encode())
            digest.update(pred.astype("i1").tobytes())
            data = f[str(i)]
            idx = data[:, 0]
            if not np.all(gt[idx] == names.index(r["category"])):
                raise ValueError("Invalid point index.")
            old = data[:, 1 if reference == "a" else 2] == gt[idx]
            new = pred[idx] == gt[idx]
            stats = dict(
                points=len(idx),
                previous_missed=int((~old).sum()),
                fixed=int((~old & new).sum()),
                still_missed=int((~old & ~new).sum()),
                new=int((old & ~new).sum()),
            )
            totals.update(stats)
            destinations.update(names[k] for k in pred[idx][old & ~new])
            rows.append(dict(result, status="ok", **stats))
    return dict(
        dataset=dataset,
        reference=run["models"][0 if reference == "a" else 1],
        candidate=candidate,
        source_revision=run["revision"],
        candidate_digest=digest.hexdigest(),
        protocol=run["protocol"]
        if pred_root is None
        else "external / protocol unverified",
        case_count=len({r["case"] for r in rows}),
        evaluated=sum(r["status"] == "ok" for r in rows),
        requested=len(rows),
        repair_percent=ratio(totals["fixed"], totals["previous_missed"]),
        new_destinations=dict(destinations),
        totals=dict(totals),
        observations=rows,
    )
