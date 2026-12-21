"""Shared sequence geometry and rendering for detection and semantic replay."""
from contextlib import closing
import sqlite3
import subprocess

import numpy as np
import streamlit as st

from .public_site import public_site

from .i18n import ui_choice

from .detection_data import frame_data
from .detection_inference import DETECTORS, ego_predictions, prediction_path, run_detector
from .scene_playlist import playback_times, relative_poses, scene_slices
from .object_tracking import associate_window, transform_xyz

UNIT = np.array([[x,y,z] for z in (-.5,.5) for y in (-.5,.5) for x in (-.5,.5)])
EDGES = [(i, i ^ bit) for i in range(8) for bit in (1,2,4) if i < i ^ bit]

def select_detection_model():
    """Keep one detector selection across the detection and fusion workspaces."""
    state = st.session_state
    active = state.get("active_detector", DETECTORS[0])
    if active not in DETECTORS:
        active = DETECTORS[0]
    if state.get("detect_model") != active:
        state["detect_model"] = active

    def remember_choice():
        state["active_detector"] = state["detect_model"]
        previous = st.query_params.get("detectors", "").split(",")
        if any(m in DETECTORS for m in previous):
            models = [state["detect_model"]]
            if len(previous) > 1:
                models.extend(m for m in previous if m in DETECTORS and m not in models)
            st.query_params["detectors"] = ",".join(models)

    model = ui_choice(st.sidebar.selectbox, "检测模型", DETECTORS, key="detect_model", on_change=remember_choice)
    state["active_detector"] = model
    if st.query_params.get("detector") != model:
        st.query_params["detector"] = model
    return model


def annotation_tracks(records, poses):
    """Associate by dataset instance identity. History contains only observed centres."""
    ids, paths, last_seen = {}, {}, {}
    result = []
    for i, ((scans, sensor, boxes), pose) in enumerate(zip(records, poses, strict=True)):
        observations = []
        for box in boxes:
            instance = box["instance_token"]
            display_id = ids.setdefault(instance, f"G{len(ids) + 1:03d}")
            if last_seen.get(instance) != i - 1 or instance not in paths:
                paths[instance] = []
            paths[instance].append(transform_xyz(box["center"], pose))
            last_seen[instance] = i
            observations.append(dict(box, id=display_id, annotation_token=box["id"],
                                     history=np.asarray(paths[instance])))
        result.append((scans, sensor, observations))
    return result


@st.cache_data(show_spinner=False, max_entries=8)
def window_geometry(index, root, tokens, scenes=(), logs=(), *, scan_limit=10):
    with closing(sqlite3.connect(index)) as db:
        records = [frame_data(db, root, token, scan_limit) for token in tokens]
        rows = [db.execute("SELECT s.ts,t.mat FROM scans s JOIN transforms t ON t.token=s.pose "
                           "WHERE s.token=?", (token,)).fetchone() for token in tokens]
    poses = [np.frombuffer(blob, dtype="<f8").reshape(4, 4) for _, blob in rows]
    relative = relative_poses(poses, logs or [""] * len(tokens))
    timestamps = playback_times([r[0] for r in rows], scenes)
    observations = []
    offset = 0
    for section in scene_slices(scenes, len(tokens)):
        segment = annotation_tracks(records[section], relative[section])
        offset = number_segment([r[2] for r in segment], offset)
        observations.extend(segment)
    return observations, relative, timestamps


def number_segment(frames, offset):
    last = offset
    for boxes in frames:
        for box in boxes:
            prefix, number = box["id"][0], int(box["id"][1:]) + offset
            box["id"] = f"{prefix}{number:03d}"
            last = max(last, number)
    return last


@st.cache_data(show_spinner=False, max_entries=6)
def window_predictions(files, sensors, poses, timestamps, scenes=()):
    boxes = [ego_predictions(path, sensor) if path else [] for path, sensor in zip(files, sensors)]
    tracks = []
    offset = 0
    for section in scene_slices(scenes, len(files)):
        segment = associate_window(boxes[section], timestamps[section], poses[section])
        offset = number_segment(segment, offset)
        tracks.extend(segment)
    return tracks


def render_batch_detection(frames, model="CenterPoint"):
    targets = {}
    errors = []
    for number, (scans, _, _) in frames.items():
        try:
            targets[number] = prediction_path(scans, model)
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"第 {number} 帧：{error}")
    if errors:
        st.error("部分帧的检测输入不可用。 " + "；".join(errors))
    missing = [number for number, path in targets.items() if not path.exists()]
    ready_count = len(targets) - len(missing)
    st.write(f"{model} · 第 {min(frames)}–{max(frames)} 帧 · 已完成检测 {ready_count} / {len(frames)} 帧")
    if missing and not public_site() and st.button(f"检测剩余 {len(missing)} 帧", type="primary", key=f"batch_detect_{model}"):
        progress = st.progress(ready_count / len(frames))
        for number in missing:
            progress.progress(ready_count / len(frames), text=f"{model} 正在检测第 {number} 帧…")
            try:
                run_detector(frames[number][0], targets[number], model)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                st.error(f"第 {number} 帧检测中断，已完成帧可继续查看。{error}")
                break
            ready_count += 1
        else:
            st.rerun()
        progress.progress(ready_count / len(frames), text=f"已完成 {ready_count} / {len(frames)} 帧")
    return targets
