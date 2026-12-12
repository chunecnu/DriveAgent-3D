"""Instance-level paired semantic recall on nuScenes keyframes."""
from collections import defaultdict
from contextlib import closing
from fractions import Fraction
from math import hypot, isfinite
import sqlite3

import numpy as np
import streamlit as st

from .detection_data import detection_index, frame_data
from .local_inference import CHECKPOINTS, prediction_directory
from .nuscenes_classes import NAMES, RAW_TO_TRAIN
from .nuscenes_lidarseg import read_frame
from .object_tracking import transform_xyz
from .validation_predictions import RUNS, prediction_archive, read_prediction

CATEGORIES = ("pedestrian", "bicycle")
ARCHIVE = "验证集 10 视图"
LIVE = "本机单视图"


def assigned_points(xyz, truth, boxes):
    rows = np.flatnonzero(np.isin(truth, [NAMES.index(c) for c in CATEGORIES]))
    pts = xyz[rows]
    owners = np.zeros(len(pts), dtype=int)
    hits = {}
    for box in boxes:
        local = (pts - box["center"]) @ np.asarray(box["rotation"])
        inside = np.flatnonzero(np.all(np.abs(local) <= np.asarray(box["size"])/2, axis=1))
        owners[inside] += 1
        if box["name"] in CATEGORIES:
            hits[box["instance_token"]] = inside[truth[rows[inside]] == NAMES.index(box["name"])]
    return {token: (rows[ix[owners[ix] == 1]], int((owners[ix] > 1).sum())) for token, ix in hits.items()}


def measure(xyz, truth, a, b, boxes):
    assigned = assigned_points(xyz, truth, boxes)
    result = []
    for box in boxes:
        token = box["instance_token"]
        if token not in assigned:
            continue
        rows, ambiguous = assigned[token]
        x,y = box["center"][:2]
        target = NAMES.index(box["name"])
        good_a, good_b = a[rows] == target, b[rows] == target
        result.append(dict(instance=token, category=box["name"], forward=x, distance=hypot(x,y),
                           valid=len(rows), ambiguous=ambiguous, a=int(good_a.sum()), b=int(good_b.sum()),
                           added=int((good_a & ~good_b).sum())))
    return result


def rank_cases(observations, categories, radius, minimum):
    groups = defaultdict(list)
    eligible = set()
    for (scene, frame), boxes in sorted(observations.items()):
        for row in boxes:
            if row["category"] not in categories or row["forward"] <= 0 or row["distance"] > radius or not row["valid"]:
                continue
            eligible.add((scene,row["instance"]))
            if row["a"] > row["b"]:
                groups[scene,row["instance"]].append(dict(row, frame=frame))
    cases = []
    for (scene, instance), rows in groups.items():
        runs = []
        for row in rows:
            if not runs or runs[-1][-1]["frame"] + 1 != row["frame"]:
                runs.append([])
            runs[-1].append(row)
        for run in runs:
            if len(run) < minimum:
                continue
            drops = [Fraction(r["a"]-r["b"],r["valid"]) for r in run]
            worst = run[drops.index(max(drops))]
            cases.append(dict(scene=scene, instance=instance, category=worst["category"], first=run[0]["frame"],
                              last=run[-1]["frame"], worst=worst["frame"], mean_pp=float(100*sum(drops)/len(run)),
                              peak_pp=float(100*max(drops)), frames=run))
    cases.sort(key=lambda c: (-c["mean_pp"],-c["peak_pp"],c["scene"],c["first"],c["instance"]))
    return cases, len(eligible)


def directories(root, record, models, protocol):
    if protocol == ARCHIVE:
        return tuple(prediction_archive(m) for m in models)
    return tuple(prediction_directory(root / record.scan_path,m) for m in models)


def read_geometry(root, index, record):
    with closing(sqlite3.connect(index)) as db:
        _, sensor, boxes = frame_data(db, root, record.token)
        blob, = db.execute("SELECT mat FROM transforms WHERE token=?", (record.pose_token,)).fetchone()
    return sensor, boxes, np.frombuffer(blob,"<f8").reshape(4,4)


def load_cloud(root, index, record):
    points, raw = read_frame(root, record, dict.fromkeys(range(len(RAW_TO_TRAIN))))
    sensor, boxes, pose = read_geometry(root,index,record)
    return transform_xyz(points[:,:3],sensor), RAW_TO_TRAIN[raw], boxes, pose


@st.cache_data(max_entries=1600, show_spinner=False)
def frame_rows(root,index,record,dirs,stamps):
    xyz,truth,boxes,_ = load_cloud(root,index,record)
    a,b = [read_prediction(d,record.token,len(truth)) for d in dirs]
    return measure(xyz,truth,a,b,boxes)


def scan_cases(root, scenes, selected, reference, candidate, protocol, categories, radius, minimum):
    options = RUNS if protocol == ARCHIVE else CHECKPOINTS
    if protocol not in (ARCHIVE,LIVE) or reference not in options or candidate not in options or reference == candidate:
        raise ValueError("请选择同一推理协议下的两个不同模型。")
    if not selected or any(s not in scenes for s in selected):
        raise ValueError("请选择有效的 nuScenes 场景。")
    if not categories or not set(categories)<=set(CATEGORIES) or not isfinite(radius) or radius<=0 or minimum<3:
        raise ValueError("请选择行人或自行车、正的距离和至少三个连续关键帧。")
    observations,missing = {},[]
    index = detection_index(root)
    for scene in dict.fromkeys(selected):
        for n,rec in enumerate(scenes[scene],1):
            dirs = directories(root,rec,(reference,candidate),protocol)
            paths = [d/f"{rec.token}_pred.npy" for d in dirs]
            absent = [m for m,p in zip((reference,candidate),paths) if not p.is_file()]
            if absent:
                missing.append(dict(scene=scene,frame=n,models=absent))
                continue
            stats = [p.stat() for p in [*paths,root/rec.scan_path,root/rec.label_path]]
            observations[scene,n] = frame_rows(root,index,rec,dirs,tuple((s.st_size,s.st_mtime_ns) for s in stats))
    cases,instances = rank_cases(observations,categories,radius,minimum)
    return dict(cases=cases,ready=len(observations),missing=missing,instances=instances,total=len(observations)+len(missing))
