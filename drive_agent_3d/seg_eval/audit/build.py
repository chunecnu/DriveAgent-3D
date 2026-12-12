"""Build local, versioned indexes under the project cache. Bounded read-ahead, atomic publication."""

import argparse
import ctypes
import hashlib
import json
import os
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ...public_site import require_gpu_run
from ..instances import Objects
from ..sources import EVIDENCE, MODELS, TAXONOMY, inventory, nu_db, nu_root, read_truth, sk
from ..metrics import EDGES
from .catalog import (
    CACHE,
    VERSION,
    THINGS,
    GROUPS,
    manifest,
    prediction,
    validate,
    hash_arrays,
    frame_digest,
    blob,
    grid_indices,
    fp_cells,
    path_for,
    order_digest,
)

SCHEMA = """
CREATE TABLE meta(data TEXT);
CREATE TABLE frames(scene TEXT,n INT,stamp REAL,token TEXT,status TEXT,points INT,signature TEXT,ego BLOB,world BLOB,PRIMARY KEY(scene,n)) WITHOUT ROWID;
CREATE TABLE metrics(model TEXT,scene TEXT,n INT,status TEXT,pred_hash TEXT,hist BLOB,area BLOB,fp BLOB,PRIMARY KEY(model,scene,n)) WITHOUT ROWID;
CREATE TABLE objects(scene TEXT,n INT,cls INT,id TEXT,x REAL,y REAL,z REAL,size INT,ix BLOB,hist BLOB,PRIMARY KEY(scene,cls,id,n)) WITHOUT ROWID;
"""


@lru_cache(None)
def geometry():
    src = Path(__file__).with_name("geometry.cpp")
    lib = CACHE / ("geometry-" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    CACHE.mkdir(parents=True, exist_ok=True)
    if not lib.is_file():
        with NamedTemporaryFile(dir=CACHE, suffix=".so") as f:
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", f.name],
                check=True,
                env=dict(os.environ, TMPDIR=str(CACHE)),
            )
            import shutil

            tmp = lib.with_suffix(f".{os.getpid()}.tmp")
            shutil.copyfile(f.name, tmp)
            os.replace(tmp, lib)
    g = ctypes.CDLL(str(lib))
    g.edge.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    g.patch.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 4
    return g


def spatial(x, gt, predictions, k, ego, world, things):
    xyz = np.ascontiguousarray(x, dtype=np.float64)
    gt = np.ascontiguousarray(gt, dtype="i1")
    g = geometry()
    q = np.zeros(len(gt), np.int8)
    for p in predictions:
        q |= p != gt
    edge = np.zeros_like(q)
    if g.edge(len(gt), xyz.ctypes.data, gt.ctypes.data, q.ctypes.data, edge.ctypes.data):
        raise MemoryError("Failed to compute 3D boundaries")
    vehicle = xyz @ ego[:3, :3].T + ego[:3, 3]
    pos = grid_indices(xyz, world)
    good = gt >= 0
    a, b, z = vehicle[good].T
    groups = [
        np.searchsorted(EDGES, np.linalg.norm(xyz[good], axis=1), side="right"),
        7 + np.where(abs(a) >= abs(b), np.where(a >= 0, 0, 2), np.where(b >= 0, 1, 3)),
        11 + np.searchsorted([-1, 0, 2], z, side="right"),
    ]
    codes = [(group * k + gt[good]) * k for group in groups]
    edge = edge.astype(bool) & good
    for p in predictions:
        h = np.zeros((len(GROUPS), k, k), np.int32)
        valid = p[good]
        for lo, hi, c in zip([0, 7, 11], [7, 11, 15], codes):
            h[lo:hi] = np.bincount(c + valid - lo * k * k, minlength=(hi - lo) * k * k).reshape(
                -1, k, k
            )
        ix = edge & (p != gt)
        h[-1] = np.bincount(gt[ix].astype(int) * k + p[ix], minlength=k * k).reshape(k, k)
        area = np.zeros((k, 4), dtype=np.int32)
        if g.patch(len(gt), k, xyz.ctypes.data, gt.ctypes.data, p.ctypes.data, area.ctypes.data):
            raise MemoryError("Failed to compute spatial footprints")
        yield blob(h), blob(area), blob(fp_cells(pos, gt, p, things))


def reason(e):
    if isinstance(e, FileNotFoundError):
        return "missing"
    if str(e) in (
        "point_order_mismatch",
        "unmapped_label",
        "invalid_prediction",
        "invalid_truth",
        "invalid_xyz",
        "point_count_or_type",
    ):
        return str(e)
    return "invalid_data"


def load(ds, frame, models, spec):
    try:
        xyz, t, extra = read_truth(ds, frame)
        validate(xyz, t, len(TAXONOMY[ds]))
    except (OSError, KeyError, IndexError, EOFError, ValueError) as e:
        return reason(e), None, None, {}
    ps = {}
    for m in models:
        try:
            ps[m] = prediction(ds, frame, m, xyz, spec)
        except (OSError, KeyError, IndexError, EOFError, ValueError) as e:
            ps[m] = reason(e)
    return xyz, t, extra, ps


def transforms(ds, f, extra, db, trajectory):
    sensor = np.eye(4)
    if ds == "nuscenes":
        from ...detection_data import scan_data

        _, sensor, pose, _ = scan_data(db, f.root, f.token, 1)
        world = pose @ sensor
    elif ds == "semantickitti":
        world = trajectory[f.n]
    else:
        world = extra
    return sensor, world


def export_order(ds, path):
    require_gpu_run()
    with Path(path).open("x") as out:
        out.write('{"dataset":' + json.dumps(ds) + ',"model":"CHANGE-ME","order":{')
        count = 0
        for seq in inventory(ds).values():
            for f in seq:
                xyz, _, _ = read_truth(ds, f)
                out.write(
                    ("," if count else "")
                    + json.dumps(f.scene + "/" + f.token)
                    + ':"'
                    + order_digest(xyz)
                    + '"\n'
                )
                count += 1
        out.write("}}")


def build(ds, folder=None, limit=None, workers=3, target=None, models=None):
    require_gpu_run()
    spec = manifest(ds, folder) if folder else None
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Use a positive scan limit.")
    if (limit is not None or models is not None) and target is None:
        raise ValueError("A partial build needs an isolated target")
    models = tuple(models or ([spec["model"]] if spec else MODELS[ds]))
    target = target or path_for(ds, folder)
    CACHE.mkdir(parents=True, exist_ok=True)
    times = time.monotonic()
    source = inventory(ds)
    names = TAXONOMY[ds]
    k = len(names)
    things = np.asarray([name in THINGS[ds] for name in names])
    frames = [f for seq in source.values() for f in seq][:limit]
    if not frames:
        raise ValueError("No validation scans")
    rev = hashlib.sha256(json.dumps([ds, models, names, VERSION]).encode())
    counts = {m: 0 for m in models}
    with NamedTemporaryFile(dir=target.parent, suffix=".partial", delete=False) as temp:
        path = Path(temp.name)
    try:
        with (
            closing(sqlite3.connect(path)) as db,
            closing(nu_db(nu_root())) if ds == "nuscenes" else nullcontext() as geo,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            db.executescript(SCHEMA)
            last = None
            trajectory = {}

            def submit(f):
                return pool.submit(load, ds, f, models, spec)

            pending = {i: submit(f) for i, f in enumerate(frames[: workers * 2])}
            for i, f in enumerate(frames):
                if f.scene != last:
                    groups = Objects(ds, geo)
                    if ds == "semantickitti":
                        numbers = [q.n for q in source[f.scene]]
                        trajectory = dict(zip(numbers, sk.trajectory(f.root, numbers)[0]))
                    last = f.scene
                xyz, gt, extra, ps = pending.pop(i).result()
                j = i + workers * 2
                if j < len(frames):
                    pending[j] = submit(frames[j])
                key = (f.scene, f.n)
                status = "ok" if gt is not None else "truth_" + xyz
                sig = ""
                ego_buf = world_buf = None
                if gt is not None:
                    sig = frame_digest(xyz, gt, extra)
                    ego, world = transforms(ds, f, extra, geo, trajectory)
                    ego_buf, world_buf = (np.asarray(a, dtype="<f8").tobytes() for a in (ego, world))
                    rev.update(ego_buf + world_buf)
                db.execute(
                    "INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        *key,
                        f.time,
                        f.token,
                        status,
                        0 if gt is None else len(gt),
                        sig,
                        ego_buf,
                        world_buf,
                    ),
                )
                rev.update(json.dumps([*key, f.time, f.token, status, sig]).encode())
                ok = [p for p in ps.values() if isinstance(p, np.ndarray)]
                results = iter(spatial(xyz, gt, ok, k, ego, world, things)) if ok else iter(())
                for model in models:
                    p = ps.get(model, status)
                    if isinstance(p, str):
                        row = (p, "", None, None, None)
                    else:
                        row = ("ok", hash_arrays(p), *next(results))
                        counts[model] += 1
                    rev.update(json.dumps(row[:2]).encode())
                    for payload in row[2:]:
                        if payload is not None:
                            rev.update(hashlib.sha256(payload).digest())
                    db.execute("INSERT INTO metrics VALUES(?,?,?,?,?,?,?,?)", (model, *key, *row))
                if ok:
                    for uid, c, source_ix, center, _ in groups.groups(f, xyz, gt, extra):
                        ix = np.sort(source_ix).astype("<i4")
                        hist = np.zeros((len(models), k), np.int32)
                        for a, p in enumerate(ps.values()):
                            if not isinstance(p, str):
                                hist[a] = np.bincount(p[ix], minlength=k)
                        ix[1:] = np.diff(ix)
                        obj = (*key, int(c), str(uid), *map(float, center[:3]), len(ix))
                        # nuScenes box assignments and Waymo clusters can change
                        # even if all point predictions and GT labels stay fixed.
                        rev.update(json.dumps(obj).encode())
                        rev.update(hash_arrays(ix, hist).encode())
                        db.execute(
                            "INSERT INTO objects VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (*obj, blob(ix), blob(hist)),
                        )
                if i % 200 == 199 or i == len(frames) - 1:
                    db.commit()
                    print(
                        ds, i + 1, len(frames), round(time.monotonic() - times, 2), counts, flush=True
                    )
            if not any(counts.values()):
                raise ValueError("No valid predictions. Index not replaced.")
            db.execute("CREATE INDEX scan_objects ON objects(scene,n)")
            meta = dict(
                version=VERSION,
                models=models,
                names=names,
                dataset=ds,
                revision=rev.hexdigest(),
                folder=folder,
                ready=counts,
                total=len(frames),
                evidence=EVIDENCE[ds],
            )
            db.execute("INSERT INTO meta VALUES(?)", (json.dumps(meta),))
            db.commit()
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=list(MODELS))
    p.add_argument("--archive")
    p.add_argument("--order-template")
    args = p.parse_args()
    if args.order_template:
        export_order(args.dataset, args.order_template)
    else:
        build(args.dataset, args.archive)
