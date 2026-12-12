"""Shared nuScenes scan selection and pose-aligned display geometry."""
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import streamlit as st

from .i18n import ui_choice

from .detection_data import detection_index, read_cloud, scan_data

OFFLINE = "离线增密（可含后续扫描）"
HISTORY = "仅当前与历史扫描"
SINGLE = "完整单次扫描"
DEFAULT = "任务默认显示"


def render_cloud_controls(panel=st.sidebar):
    choices = (DEFAULT, SINGLE, HISTORY, OFFLINE)
    current = st.session_state.get("lidar_display_preference", DEFAULT)
    mode = ui_choice(panel.selectbox, "点云显示", choices, index=choices.index(current),
                                key="lidar_display_choice",
                                help="完整单次保留当前扫描全部点。历史与离线模式最多叠加 10 次扫描，按自车位姿对齐。离线模式在场景起点可补后续扫描。")
    st.session_state["lidar_display_preference"] = mode


def selected_mode():
    return st.session_state.get("lidar_display_preference", DEFAULT)


def box_mode():
    return OFFLINE if selected_mode() == DEFAULT else selected_mode()


def display_scans(index, root, token, scans, mode):
    scans = scans[:10]
    if mode == SINGLE:
        return scans[:1]
    if mode == HISTORY or len(scans) >= 10:
        return scans
    # Walk back from the next keyframe to obtain genuine following sweeps.
    # Keep them in a separate display manifest, with negative lag.
    with closing(sqlite3.connect(index)) as db:
        scene, ts = db.execute("SELECT scene,ts FROM scans WHERE token=?", (token,)).fetchone()
        nxt = db.execute("SELECT token,ts FROM scans WHERE scene=? AND ts>? ORDER BY ts LIMIT 1",
                         (scene, ts)).fetchone()
        if not nxt:
            return scans
        _, sensor, ego, _ = scan_data(db, root, token, 1)
        following, next_sensor, next_ego, _ = scan_data(db, root, nxt[0], 24)
    delta = (nxt[1] - ts) * 1e-6
    to_current = np.linalg.solve(ego @ sensor, next_ego @ next_sensor)
    extra = [dict(path=s["path"], lag=s["lag"]-delta,
                  transform=(to_current @ s["transform"]).tolist())
             for s in reversed(following) if s["lag"] < delta - 1e-6]
    return [*scans, *extra[:10-len(scans)]]


@st.cache_data(show_spinner=False, max_entries=6)
def _align(files, sensor):
    clouds, boundaries = [], []
    for path, _mtime, _size, matrix in files:
        pose = sensor @ np.asarray(matrix)
        xyz = read_cloud(path)[:, :3]
        clouds.append((xyz @ pose[:3,:3].T + pose[:3,3]).astype(np.float32))
        boundaries.append(len(xyz))
    return np.concatenate(clouds), boundaries


def _files(index, root, token, scans, mode):
    if scans is None:
        with closing(sqlite3.connect(index)) as db:
            scans = scan_data(db, root, token, 1 if mode == SINGLE else 10)[0]
    files, lags, missing = [], [], 0
    for i, scan in enumerate(display_scans(index, root, token, scans, mode)):
        try:
            stat = Path(scan["path"]).stat()
        except FileNotFoundError:
            if i == 0:
                raise
            missing += 1
            continue
        files.append((scan["path"], stat.st_mtime_ns, stat.st_size, scan["transform"]))
        lags.append(scan["lag"])
    return files, lags, missing


def _note(sizes, lags, missing):
    earlier = sum(t > 0 for t in lags)
    later = sum(t < 0 for t in lags)
    note = f"完整显示 {sum(sizes):,} 点 · 当前 {sizes[0]:,} 点 · 历史 {earlier} 次 · 后续 {later} 次"
    if later:
        note += "（后续扫描仅供离线观察）"
    if len(lags) > 1:
        note += f" · 跨度 {max(lags)-min(lags):.2f} s"
    if missing:
        note += f" · 缺少 {missing} 个扫描文件"
    return note


def inspect_cloud(index, root, token, scans, sensor, mode):
    files, lags, missing = _files(index, root, token, scans, mode)
    points, sizes = _align(files, sensor)
    return points, sizes[0], _note(sizes, lags, missing)


def semantic_background(fig, panel, root, token):
    mode = selected_mode()
    if mode == DEFAULT:
        return fig
    points, current, note = inspect_cloud(detection_index(root), root, token, None, np.eye(4), mode)
    extra = points[current:]
    if len(extra):
        fig.add_scatter3d(x=extra[:, 0], y=extra[:, 1], z=extra[:, 2], mode="markers",
                          name="其他扫描回波", marker=dict(size=1.4, color="#8499a3", opacity=.30),
                          hoverinfo="skip")
        fig.data = (fig.data[-1], *fig.data[:-1])
    panel.caption(note + (" · 灰色为其他扫描的实测回波" if len(extra) else ""))
    return fig


@st.cache_data(show_spinner=False, max_entries=64)
def _pack_returns(files, pose, skip_current):
    # Send XYZ separately from semantic labels and voxel grids.
    points, sizes = _align(files, pose)
    if skip_current:
        points = points[sizes[0]:]
    if not len(points):
        return b"", [0., 0., 0.], .01, sizes
    origin = (points.min(axis=0) + points.max(axis=0)) * .5
    offset = points - origin
    step = max(.01, float(np.abs(offset).max()) / 32766)
    return np.rint(offset / step).astype("<i2").tobytes(), origin.tolist(), step, sizes


def attach_returns(frame, root, token, pose, *, scans=None, skip_current=False):
    mode = selected_mode()
    if mode == DEFAULT:
        return
    from streamlit import runtime
    files, lags, missing = _files(detection_index(root), root, token, scans, mode)
    binary, origin, step, sizes = _pack_returns(files, pose, skip_current)
    url = None
    if binary:
        coordinates = f"lidar-returns-{token}-{np.asarray(pose).tobytes().hex()}"
        url = runtime.get_instance().media_file_mgr.add(binary, "application/octet-stream", coordinates)
    frame["returns"] = dict(url=url, origin=origin, step=step, count=len(binary)//6,
                            current=0 if skip_current else sizes[0], note=_note(sizes, lags, missing))



def box_returns(points, current_count, boxes):
    """Count measured returns per oriented box, deduplicating overlaps for display."""
    inside = np.zeros(len(points), dtype=bool)
    counts = {}
    if not boxes:
        return inside, counts
    order = np.argsort(points[:, 0])
    xs = points[order, 0]
    for box in boxes:
        center = np.asarray(box["center"])
        half = np.asarray(box["size"]) / 2
        rotation = np.asarray(box["rotation"])
        # The x extent of the rotated cuboid bounds the exact 3D test.
        extent = np.abs(rotation[0]) @ half + 1e-5
        start, stop = np.searchsorted(xs, [center[0]-extent, center[0]+extent])
        candidates = order[start:stop]
        local = (points[candidates] - center) @ rotation
        hits = candidates[np.all(np.abs(local) <= half + 1e-6, axis=1)]
        inside[hits] = True
        counts[box["id"]] = (int(np.count_nonzero(hits < current_count)), len(hits))
    return inside, counts


def return_caption(counts, boxes):
    return "　·　".join(f"{b['name']} 框内 {counts[b['id']][1]:,} 点（当前 {counts[b['id']][0]:,}）" for b in boxes)
