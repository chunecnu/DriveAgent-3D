"""Independent SemanticKITTI evidence. No second checkpoint, paired index or display sampling."""

import hashlib
import json
import os
import sqlite3
import time
import zlib
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .. import semantickitti as sk
from ..public_site import require_gpu_run
from .evidence import boundary_mask
from .instances import Objects
from .metrics import EDGES, bins
from .sources import inventory, prediction_path, read_truth, Scan

DS = "semantickitti"
SEQUENCE = "08"
MODEL = "LitePT-S · RangeProto · epoch 51"
NAMES = sk.NAMES
K = len(NAMES)
PERSON = NAMES.index("person")
RADIUS = 0.2
VERSION = 1
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "segmentation_eval"
SCHEMA = """
CREATE TABLE meta (data TEXT);
CREATE TABLE scans (n INTEGER PRIMARY KEY, stamp REAL, token TEXT, status TEXT,
                    signature TEXT, hist BLOB, edge BLOB);
CREATE TABLE instances (cls INTEGER,id TEXT,n INTEGER,stamp REAL,points INTEGER,
                        x REAL,y REAL,d REAL,hits INTEGER,pred BLOB,
                        PRIMARY KEY(cls,id,n)) WITHOUT ROWID;
CREATE INDEX by_scan ON instances(cls,n);
"""


def path_for(model):
    if model not in sk.MODELS:
        raise ValueError("Unknown SemanticKITTI archive.")
    return CACHE / ("single-08-" + sk.MODELS[model] + ".sqlite")


def digest(xyz, gt, ids, pred):
    h = hashlib.sha256()
    for item, kind in ((xyz, "<f4"), (gt, "i1"), (ids, "<u2"), (pred, "u1")):
        h.update(np.ascontiguousarray(item, dtype=kind))
    return h.hexdigest()


def read(frame, model):
    xyz, gt, ids = read_truth(DS, frame)
    pred = sk.prediction(model, SEQUENCE, frame.n, len(gt))
    if (
        ids is None
        or not np.isfinite(xyz).all()
        or not len(gt)
        or gt.min() < -1
        or gt.max() >= K
    ):
        raise ValueError("Invalid scan or annotations.")
    return xyz, gt, ids, pred


def histogram(xyz, gt, pred):
    # 3D range in the native sensor frame. Bins [low, high) plus an open final band.
    keep = gt >= 0
    ranges = np.linalg.norm(xyz[keep].astype(np.float64), axis=1)
    code = np.searchsorted(EDGES, ranges, side="right") * K + gt[keep]
    code = code * K + pred[keep]
    return np.bincount(code, minlength=(len(EDGES) + 1) * K * K).reshape(-1, K, K)


def pack(a):
    return zlib.compress(a.astype("<i4", copy=False).tobytes(), 1)


def unpack(buf):
    return np.frombuffer(zlib.decompress(buf), dtype="<i4").reshape(-1, K, K)


def instance_rows(groups, frame, xyz, gt, ids, pred):
    for uid, k, idx, center, _ in groups.groups(frame, xyz, gt, ids):
        x, y = map(float, center[:2])
        counts = np.bincount(pred[idx], minlength=K).astype("<i4")
        yield (
            k,
            uid,
            frame.n,
            frame.time,
            len(idx),
            x,
            y,
            float(np.hypot(x, y)),
            int(counts[k]),
            counts.tobytes(),
        )


def build(model=MODEL, progress=print):
    require_gpu_run()
    path = path_for(model)
    frames = inventory(DS)[SEQUENCE]
    if not frames:
        raise ValueError("No SemanticKITTI scans.")
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as temp:
        tmp = Path(temp.name)
    revision = hashlib.sha256(
        json.dumps([VERSION, model, NAMES, EDGES, RADIUS]).encode()
    )
    groups = Objects(DS)
    ready = total = 0
    start = time.monotonic()
    try:
        with closing(sqlite3.connect(tmp)) as db:
            db.executescript(SCHEMA)
            for i, f in enumerate(frames, 1):
                revision.update(f"{f.n}|{f.time}|".encode())
                if not (f.label.is_file() and prediction_path(DS, f, model).is_file()):
                    db.execute(
                        "INSERT INTO scans VALUES(?,?,?,'missing',NULL,NULL,NULL)",
                        (f.n, f.time, f.token),
                    )
                    revision.update(b"missing")
                    continue
                xyz, gt, ids, pred = read(f, model)
                signature = digest(xyz, gt, ids, pred)
                revision.update(signature.encode())
                counts = histogram(xyz, gt, pred)
                # Cache the exact nearby-other-class mask counts only for the pedestrian study.
                edge = (
                    boundary_mask(xyz, gt, PERSON, RADIUS)
                    if np.any(gt == PERSON)
                    else np.zeros(len(gt), bool)
                )
                boundary = np.bincount(pred[edge], minlength=K).astype("<i4")
                db.execute(
                    "INSERT INTO scans VALUES(?,?,?,'ok',?,?,?)",
                    (f.n, f.time, f.token, signature, pack(counts), boundary.tobytes()),
                )
                db.executemany(
                    "INSERT INTO instances VALUES(?,?,?,?,?,?,?,?,?,?)",
                    instance_rows(groups, f, xyz, gt, ids, pred),
                )
                ready += 1
                total += int(counts.sum())
                if i % 400 == 0 or i == len(frames):
                    db.commit()
                    progress(
                        f"{i}/{len(frames)} | {ready} ready | {time.monotonic() - start:.1f}s"
                    )
            if not ready:
                raise ValueError("No valid predictions.")
            meta = dict(
                dataset=DS,
                model=model,
                sequence=SEQUENCE,
                names=NAMES,
                edges=EDGES,
                radius=RADIUS,
                version=VERSION,
                total=len(frames),
                ready=ready,
                points=total,
                revision=revision.hexdigest(),
                protocol="SemanticKITTI 08 · archive",
            )
            db.execute("INSERT INTO meta VALUES(?)", (json.dumps(meta),))
            db.commit()
        os.replace(tmp, path)
        return meta
    finally:
        tmp.unlink(missing_ok=True)


class Single:
    def __init__(self, db, model):
        self.db = db
        self.meta = json.loads(db.execute("SELECT data FROM meta").fetchone()[0])
        if (
            self.meta["model"] != model
            or self.meta["version"] != VERSION
            or tuple(self.meta["names"]) != NAMES
            or tuple(self.meta["edges"]) != EDGES
            or self.meta["radius"] != RADIUS
            or self.meta["sequence"] != SEQUENCE
            or self.meta["dataset"] != DS
        ):
            raise ValueError("Stale single model index.")
        self.model = model
        self.ranges = bins(EDGES)
        self.lo, self.hi = db.execute("SELECT min(n),max(n) FROM scans").fetchone()

    def aligned(self, n):
        row = self.db.execute(
            "SELECT * FROM scans WHERE n=? AND status='ok'", (n,)
        ).fetchone()
        if not row:
            raise ValueError("Scan has no archived prediction or annotation.")
        root = sk.sequence_root() / SEQUENCE
        token = f"{n:06d}"
        frame = Scan(
            SEQUENCE,
            n,
            row["stamp"],
            token,
            root / "velodyne" / (token + ".bin"),
            root / "labels" / (token + ".label"),
        )
        data = read(frame, self.model)
        if digest(*data) != row["signature"]:
            raise ValueError("Single model snapshot changed. Rebuild the index.")
        return frame, *data


@contextmanager
def single(model=MODEL):
    path = path_for(model)
    if not path.is_file():
        raise ValueError("No independent snapshot for this checkpoint.")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        yield Single(db, model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(sk.MODELS), default=MODEL)
    args = parser.parse_args()
    print(build(args.model))
