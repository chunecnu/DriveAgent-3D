"""Build and atomically publish a paired evaluation. Only the local CLI writes indexes."""

import argparse
import hashlib
import json
import os
import sqlite3
import time
import zlib
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .instances import Objects
from .metrics import EDGES, bins, evaluate, sparse_counts
from .sources import (
    DEFAULTS,
    EVIDENCE,
    MODELS,
    PROTOCOL,
    TAXONOMY,
    identity,
    inventory,
    nu_db,
    nu_root,
    prediction_path,
    read_pair,
)

CACHE = Path(__file__).resolve().parents[2] / ".cache/segmentation_eval"
VERSION = 1
SCHEMA = """
CREATE TABLE meta(data TEXT);
CREATE TABLE frames(scene TEXT, n INTEGER, stamp REAL, token TEXT, points INTEGER, signature TEXT, status TEXT, hist BLOB,
 PRIMARY KEY(scene,n));
CREATE TABLE scenes(scene TEXT PRIMARY KEY, total INTEGER, paired INTEGER, hist BLOB);
CREATE TABLE objects(scene TEXT, n INTEGER, cls INTEGER, id TEXT, points INTEGER, a INTEGER, b INTEGER,
 fixed INTEGER, added INTEGER, distance REAL, x REAL, y REAL, ambiguous INTEGER, major_a INTEGER, major_b INTEGER,
 dest INTEGER, indices BLOB, PRIMARY KEY(scene,cls,id,n));
"""


def path_for(dataset, models):
    if (
        len(models) != 2
        or models[0] == models[1]
        or any(m not in MODELS[dataset] for m in models)
    ):
        raise ValueError(
            "Select two different registered checkpoints of the same dataset."
        )
    digest = hashlib.sha256(json.dumps(list(models)).encode()).hexdigest()[:18]
    return CACHE / f"{dataset}-{digest}.sqlite"


def unpack(buf):
    return np.frombuffer(zlib.decompress(buf), dtype="<i4").reshape(-1, 2)


def pack(hist):
    return zlib.compress(hist.astype("<i4", copy=False).tobytes(), 1)


def build(
    dataset, models, *, edges=EDGES, scenes=None, destination=None, progress=print
):
    from ..public_site import require_gpu_run

    require_gpu_run()  # No compute jobs or global cache writes from the anonymous server.
    bins(edges)
    default_path = path_for(dataset, models)
    output = destination or default_path
    if scenes is not None and output == default_path:
        raise ValueError("A partial cohort cannot replace a validation index.")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = inventory(dataset)
    names = TAXONOMY[dataset]
    k = len(names)
    cohort = list(dict.fromkeys(scenes if scenes is not None else source))
    if not cohort or not all(s in source for s in cohort):
        raise ValueError("No matching validation scenes.")
    size = sum(len(source[s]) for s in cohort)
    total = np.zeros((len(edges) + 1, k, k, k), dtype="<i8")
    started = time.monotonic()
    visited = paired = objects = 0
    revision = hashlib.sha256(json.dumps(
        [VERSION, dataset, list(models), names, list(edges), "unique-major-v1"]
    ).encode())
    with NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False) as f:
        temp = Path(f.name)
    try:
        with (
            closing(sqlite3.connect(temp)) as db,
            (
                closing(nu_db(nu_root())) if dataset == "nuscenes" else nullcontext()
            ) as geo,
        ):
            db.executescript(SCHEMA)
            for scene in cohort:
                group = Objects(dataset, geo)
                available = 0
                pooled = np.zeros(total.size, dtype=np.int64)
                for frame in source[scene]:
                    missing = [
                        which
                        for which, path in zip(
                            ("GT", "A", "B"),
                            (
                                frame.label,
                                *(prediction_path(dataset, frame, m) for m in models),
                            ),
                        )
                        if not path.is_file()
                    ]
                    visited += 1
                    key = (scene, frame.n, frame.time, frame.token)
                    if missing:
                        revision.update(json.dumps((*key, missing)).encode())
                        db.execute(
                            "INSERT INTO frames VALUES(?,?,?,?,?,?,?,?)",
                            (*key, 0, "", ",".join(missing), None),
                        )
                        continue
                    xyz, gt, a, b, extra = read_pair(dataset, frame, models)
                    hist = sparse_counts(xyz, gt, a, b, k, edges)
                    pooled[hist[:, 0]] += hist[:, 1]
                    signature = identity(xyz, gt, a, b)
                    revision.update(json.dumps((*key, signature)).encode())
                    db.execute(
                        "INSERT INTO frames VALUES(?,?,?,?,?,?,?,?)",
                        (*key, len(gt), signature, "ok", pack(hist)),
                    )
                    rows = list(group.measure(frame, xyz, gt, a, b, extra))
                    # Point predictions alone do not identify instance ownership
                    # or geometry. Include both the identity and source indices.
                    for row in rows:
                        revision.update(json.dumps(row[:-1], default=lambda x: x.item()).encode())
                        revision.update(hashlib.sha256(row[-1]).digest())
                    db.executemany(
                        "INSERT INTO objects VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        rows,
                    )
                    objects += len(rows)
                    paired += 1
                    available += 1
                    if visited % 250 == 0:
                        progress(
                            f"{dataset} {visited}/{size} paired={paired} object_frames={objects} {time.monotonic() - started:.1f}s"
                        )
                total += pooled.reshape(total.shape)
                nz = np.flatnonzero(pooled)
                if pooled.max(initial=0) > np.iinfo(np.int32).max:
                    raise OverflowError("Scene too large for this histogram format")
                db.execute(
                    "INSERT INTO scenes VALUES(?,?,?,?)",
                    (
                        scene,
                        len(source[scene]),
                        available,
                        pack(np.column_stack((nz, pooled[nz]))),
                    ),
                )
                db.commit()
            if not paired:
                raise ValueError("No paired scans. Existing index left unchanged.")
            db.execute("CREATE INDEX instances ON objects(cls,scene,id,n)")
            db.execute("CREATE INDEX by_frame ON objects(scene,n)")
            meta = dict(
                version=VERSION,
                dominance="unique",
                dataset=dataset,
                models=list(models),
                protocol=PROTOCOL[dataset],
                names=names,
                instance_source=EVIDENCE[dataset],
                edges=edges,
                scenes=len(cohort),
                total=size,
                paired=paired,
                object_frames=objects,
                revision=revision.hexdigest(),
                created=datetime.now(timezone.utc).isoformat(),
            )
            db.execute("INSERT INTO meta VALUES(?)", (json.dumps(meta),))
            db.commit()
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    stats = evaluate(total.sum(axis=0), names)
    progress(
        f"{dataset} {paired}/{size} mIoU {stats['a']['miou']} -> {stats['b']['miou']} "
        f"fixed {stats['corrected']} new {stats['new']} objects {objects} in {time.monotonic() - started:.1f}s"
    )
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(MODELS))
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--edges", nargs="+", type=float, default=EDGES)
    args = parser.parse_args()
    a, b = DEFAULTS[args.dataset]
    build(args.dataset, (args.a or a, args.b or b), edges=args.edges)
