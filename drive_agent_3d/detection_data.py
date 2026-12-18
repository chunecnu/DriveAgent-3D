"""Read nuScenes boxes and time-aligned LiDAR sweeps independently of lidarseg."""
import fcntl
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile

import ijson
import numpy as np

from .scene_alignment import rigid_transform

APP = Path(__file__).resolve().parents[1]
CACHE = APP / ".cache/centerpoint"
VERSION = "v1.0-trainval"
CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
           "motorcycle", "bicycle", "pedestrian", "traffic_cone")
CATEGORY = {"vehicle." + n: n for n in ("car", "truck", "trailer", "motorcycle", "bicycle")}
CATEGORY.update({"vehicle.construction": "construction_vehicle", "vehicle.bus.bendy": "bus",
                 "vehicle.bus.rigid": "bus", "movable_object.barrier": "barrier",
                 "movable_object.trafficcone": "traffic_cone"})
CATEGORY.update({"human.pedestrian." + n: "pedestrian" for n in ("adult", "child", "construction_worker", "police_officer")})


def detection_index(root):
    tables = root / VERSION
    def rows(name):
        with (tables / (name + ".json")).open("rb") as source:
            yield from ijson.items(source, "item", use_float=True)
    h = hashlib.sha256(str(root.resolve()).encode())
    for name in ("category", "scene", "sample", "instance", "sample_data", "sample_annotation",
                 "ego_pose", "calibrated_sensor"):
        stat = (tables / (name + ".json")).stat()
        h.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"metadata-v2-{h.hexdigest()[:20]}.sqlite"
    with (CACHE / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return path
        scene_names = {r["token"]: r["name"] for r in rows("scene")}
        samples = {r["token"]: scene_names[r["scene_token"]] for r in rows("sample")}
        categories = {r["token"]: CATEGORY.get(r["name"]) for r in rows("category")}
        instances = {r["token"]: categories[r["category_token"]] for r in rows("instance")}
        poses = set()
        def scans():
            for r in rows("sample_data"):
                if r["filename"].startswith(("samples/LIDAR_TOP/", "sweeps/LIDAR_TOP/")):
                    poses.add(r["ego_pose_token"])
                    yield (r["token"], r["prev"], r["timestamp"], r["filename"], r["ego_pose_token"],
                           r["calibrated_sensor_token"], r["sample_token"],
                           samples[r["sample_token"]] if r["is_key_frame"] else None)
        def boxes():
            for r in rows("sample_annotation"):
                name = instances[r["instance_token"]]
                if name:
                    yield (r["sample_token"], r["token"], r["instance_token"], name, *r["translation"], *r["size"], *r["rotation"])
        fd, tmp = tempfile.mkstemp(dir=CACHE)
        os.close(fd)
        try:
            db = sqlite3.connect(tmp)
            try:
                db.executescript("""
                    PRAGMA journal_mode=OFF;
                    CREATE TABLE scans(token TEXT PRIMARY KEY, prev, ts INTEGER, file, pose, cal, sample, scene);
                    CREATE TABLE transforms(token TEXT PRIMARY KEY, mat BLOB);
                    CREATE TABLE boxes(sample, id, instance_token, name, x,y,z,w,l,h,qw,qx,qy,qz);
                """)
                db.executemany("INSERT INTO scans VALUES(?,?,?,?,?,?,?,?)", scans())
                for table in ("calibrated_sensor", "ego_pose"):
                    db.executemany("INSERT INTO transforms VALUES(?,?)",
                                   ((r["token"], rigid_transform(r).astype("<f8").tobytes()) for r in rows(table)
                                    if table == "calibrated_sensor" or r["token"] in poses))
                db.executemany("INSERT INTO boxes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", boxes())
                db.executescript("CREATE INDEX scene_frames ON scans(scene,ts); CREATE INDEX box_sample ON boxes(sample);")
                db.commit()
            finally:
                db.close()
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return path


def scan_data(db, root, token, scan_limit):
    def get_scan(t):
        r = db.execute("SELECT prev,ts,file,pose,cal,sample FROM scans WHERE token=?", (t,)).fetchone()
        if r is None:
            raise ValueError("雷达历史帧索引缺失")
        return r
    def matrix(t):
        blob, = db.execute("SELECT mat FROM transforms WHERE token=?", (t,)).fetchone()
        return np.frombuffer(blob, dtype="<f8").reshape(4, 4)
    prev, ts, file, pose, cal, sample = get_scan(token)
    ego, sensor = matrix(pose), matrix(cal)
    ref = ego @ sensor
    scans = [{"path": str(root / file), "lag": 0., "transform": np.eye(4).tolist()}]
    while prev and len(scans) < scan_limit:
        prev, old_ts, file, p, c, _ = get_scan(prev)
        scans.append({"path": str(root / file), "lag": (ts-old_ts)*1.e-6,
                      "transform": np.linalg.solve(ref, matrix(p) @ matrix(c)).tolist()})
    return scans, sensor, ego, sample


def frame_data(db, root, token, scan_limit=10):
    scans, sensor, ego, sample = scan_data(db, root, token, scan_limit)
    return scans, sensor, ego_annotations(db, sample, ego)


def ego_annotations(db, sample, world_from_ego):
    annotations = []
    ego_from_world = np.linalg.inv(world_from_ego)
    for row in db.execute("SELECT * FROM boxes WHERE sample=? ORDER BY id", (sample,)):
        _, identifier, instance_token, name, x,y,z,w,l,h,*quat = row
        obj = rigid_transform({"rotation": quat, "translation": [x,y,z]})
        obj = ego_from_world @ obj
        annotations.append({"id": identifier, "instance_token": instance_token, "name": name, "center": obj[:3,3].tolist(),
                            "rotation": obj[:3,:3].tolist(), "size": [l,w,h]})
    return annotations


def read_cloud(path):
    if Path(path).stat().st_size % 20:
        raise ValueError("LiDAR 点云文件长度异常")
    points = np.fromfile(path, dtype="<f4").reshape(-1, 5)
    if not len(points):
        raise ValueError("LiDAR 点云为空")
    return points
