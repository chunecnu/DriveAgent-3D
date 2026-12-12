"""Join nuScenes keyframe cameras to LiDAR samples, accounting for each capture pose."""

from contextlib import closing
import fcntl
import hashlib
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import ijson
import numpy as np
import streamlit as st
from streamlit import runtime

from .detection_data import APP, VERSION
from .qa_data import CAMERAS, jpeg
from .scene_alignment import rigid_transform


def camera_index(root):
    tables = root / VERSION
    sources = [
        tables / f"{name}.json"
        for name in ("sample_data", "ego_pose", "calibrated_sensor")
    ]
    signature = hashlib.sha256(str(root.resolve()).encode())
    for path in sources:
        stat = path.stat()
        signature.update(f"{stat.st_size}/{stat.st_mtime_ns}".encode())
    cache = APP / ".cache/fusion"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"cameras-v1-{signature.hexdigest()[:20]}.sqlite"
    if target.is_file():
        return target

    def records(path):
        with path.open("rb") as stream:
            yield from ijson.items(stream, "item", use_float=True)

    with (cache / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return target
        with TemporaryDirectory(dir=cache) as work:
            pending = Path(work) / "sensors.sqlite"
            with closing(sqlite3.connect(pending)) as db:
                db.executescript("""
                    CREATE TABLE cameras(sample, channel, file, pose, cal, width, height, ts, PRIMARY KEY(sample,channel));
                    CREATE TABLE poses(token PRIMARY KEY, mat BLOB);
                    CREATE TABLE calibrations(token PRIMARY KEY, mat BLOB, intrinsic BLOB);
                """)
                pose_tokens = set()

                def cameras():
                    for row in records(sources[0]):
                        if not row["is_key_frame"]:
                            continue
                        name = row["filename"].split("/")[1]
                        if name in CAMERAS:
                            pose_tokens.add(row["ego_pose_token"])
                            yield (
                                row["sample_token"],
                                name,
                                row["filename"],
                                row["ego_pose_token"],
                                row["calibrated_sensor_token"],
                                row["width"],
                                row["height"],
                                row["timestamp"],
                            )

                db.executemany(
                    "INSERT INTO cameras VALUES (?,?,?,?,?,?,?,?)", cameras()
                )
                db.executemany(
                    "INSERT INTO poses VALUES (?,?)",
                    (
                        (r["token"], rigid_transform(r).astype("<f8").tobytes())
                        for r in records(sources[1])
                        if r["token"] in pose_tokens
                    ),
                )
                db.executemany(
                    "INSERT INTO calibrations VALUES (?,?,?)",
                    (
                        (
                            r["token"],
                            rigid_transform(r).astype("<f8").tobytes(),
                            np.asarray(r["camera_intrinsic"], dtype="<f8").tobytes(),
                        )
                        for r in records(sources[2])
                        if r["camera_intrinsic"]
                    ),
                )
                db.commit()
            os.replace(pending, target)
    return target


def projection_matrix(world_from_reference, world_from_ego, ego_from_camera, intrinsic):
    reference_to_camera = np.linalg.solve(
        world_from_ego @ ego_from_camera, world_from_reference
    )
    return intrinsic @ reference_to_camera[:3]


@st.cache_data(show_spinner=False, max_entries=360)
def _thumbnail(path, mtime):
    return jpeg(path, width=640)


def camera_packets(db, root, sample, world_from_reference):
    rows = db.execute(
        """SELECT channel,file,width,height,p.mat,c.mat,c.intrinsic,ts
                         FROM cameras s JOIN poses p ON s.pose=p.token
                         JOIN calibrations c ON s.cal=c.token WHERE sample=?""",
        (sample,),
    )
    available = {}
    for channel, file, width, height, pose, cal, intrinsic, ts in rows:
        path = root / file
        try:
            data = _thumbnail(path, path.stat().st_mtime_ns)
        except (OSError, ValueError):
            continue
        url = runtime.get_instance().media_file_mgr.add(
            data, "image/jpeg", f"fusion-{sample}-{channel}"
        )
        projection = projection_matrix(
            world_from_reference,
            np.frombuffer(pose, "<f8").reshape(4, 4),
            np.frombuffer(cal, "<f8").reshape(4, 4),
            np.frombuffer(intrinsic, "<f8").reshape(3, 3),
        )
        available[channel] = dict(
            url=url,
            width=width,
            height=height,
            projection=projection.tolist(),
            timestamp=ts,
        )
    return [
        dict(channel=key, name=name, **available.get(key, {}))
        for key, name in CAMERAS.items()
    ]
