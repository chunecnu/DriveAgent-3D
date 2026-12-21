"""nuScenes occupancy: annotated and predicted voxels in the same LiDAR lattice."""
from base64 import b64encode
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import streamlit as st

from .public_site import public_site

from .i18n import ui_choice, dataframe

from .workspace_layout import scene_toolbar, workspace_panels

from .box_cloud import attach_returns

from .general_chat import render_general_chat
from .detection_data import VERSION, detection_index, scan_data
from .nuscenes_classes import COLORS, NAMES
from .nuscenes_lidarseg import DEFAULT_ROOT
from .object_tracking import transform_xyz
from .occupancy_data import SHAPE, occupied_cells
from .occupancy_errors import read_error_cells
from .occupancy_inference import MODELS, cache_path, run_window
from .replay_view import cloud_packet, replay, rgb

LOWER = np.array([-51.2, -51.2, -5.0])
PALETTE = rgb(COLORS)
GT = "原始标注"


@st.cache_data(show_spinner=False)
def scene_tokens(metadata, mtime):
    return {r["name"]: r["token"] for r in json.loads(metadata.read_text())}


@st.cache_data(show_spinner=False, max_entries=12)
def scene_records(index, root, scene):
    with closing(sqlite3.connect(index)) as db:
        rows = db.execute("SELECT token,ts FROM scans WHERE scene=? ORDER BY ts", (scene,)).fetchall()
        return [(token, ts, *scan_data(db, root, token, 11)[:3]) for token, ts in rows]


def coarsen(xyz, labels, factor):
    """A preview block takes the most frequent occupied class, ties use lowest ID."""
    if factor == 1 or len(labels) == 0:
        return xyz, labels
    shape = tuple((s + factor - 1) // factor for s in SHAPE)
    block = np.ravel_multi_index(tuple((xyz // factor).T), shape)
    pairs, counts = np.unique(block * 17 + labels, return_counts=True)
    cells, classes = np.divmod(pairs, 17)
    order = np.lexsort((classes, -counts, cells))
    first = order[np.r_[True, np.diff(cells[order]) != 0]]
    return np.column_stack(np.unravel_index(cells[first], shape)), classes[first]


def exposed_faces(cells, factor):
    # Add an empty border so boundary voxels keep their exterior faces.
    shape = (np.array(SHAPE) + factor - 1) // factor
    filled = np.zeros(shape + 2, dtype=bool)
    xyz = (cells + 1).T
    filled[tuple(xyz)] = True
    faces = np.zeros(len(cells), dtype=np.uint8)
    for axis in range(3):
        for face, delta in enumerate((1, -1), start=axis*2):
            neighbor = list(xyz)
            neighbor[axis] = neighbor[axis] + delta
            faces |= (~filled[tuple(neighbor)]).astype(np.uint8) << face
    return faces


@st.cache_data(show_spinner=False, max_entries=96)
def voxel_packet(path, mtime, annotation, pose, factor, limit, selected, muted=False):
    xyz, labels = occupied_cells(path, annotation)
    if selected:
        keep = np.isin(labels, selected)
        xyz, labels = xyz[keep], labels[keep]
    native = len(labels)
    while True:
        cells, classes = coarsen(xyz, labels, factor)
        if len(classes) <= limit:
            break
        factor *= 2
    colors = np.broadcast_to([90, 105, 120], (len(cells), 3)) if muted else PALETTE[classes.astype(int)-1]
    return cube_packet(cells, colors, pose, factor), native, len(classes), .2 * factor


def cube_packet(cells, colors, pose, factor):
    edge = .2 * factor
    positions = transform_xyz(LOWER + (cells + .5) * edge, pose)
    packet = cloud_packet(positions, colors)
    packet.update(faces=b64encode(exposed_faces(cells, factor).tobytes()).decode(), voxelEdge=edge, voxelRotation=pose[:3, :3].T.ravel().tolist())
    return packet


ERROR_COLOR = "#ff478a"


@st.cache_data(show_spinner=False, max_entries=12)
def error_packet(gt, prediction, gt_stamp, prediction_stamp, source, dest, pose):
    cells = read_error_cells(gt, prediction, source, dest)
    colors = np.broadcast_to(rgb([ERROR_COLOR])[0], (len(cells), 3))
    return cube_packet(cells, colors, pose, 1), len(cells)


def occupancy_tools(stats, model):
    from agents import Agent, function_tool
    from . import APP_NAME

    @function_tool
    def get_occupancy_window() -> dict:
        """Get raw occupied voxel counts and preview counts for each frame after the active category filter."""
        return {"frames": stats}

    return Agent(name=APP_NAME, model=model, tools=[get_occupancy_window],
                 instructions="窗口内当前筛选的逐帧统计用 get_occupancy_window。全帧逐类统计用 query_scene_counts。")


def render_occupancy():
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    st.header("OCC 占用预测")
    sources = [GT, *MODELS]
    requested = {"baseline": "LiDAR baseline", "conet": "LiDAR CONet"}.get(st.query_params.get("model"), GT)
    scene_field, source_field, mode_field, cursor_field = scene_toolbar([1, 1, 1, 1.2])
    source = ui_choice(source_field.selectbox, "占用来源", sources, index=sources.index(requested), key="occ_source")
    context = {"来源": source}
    try:
        metadata = root / VERSION / "scene.json"
        scenes = scene_tokens(metadata, metadata.stat().st_mtime_ns)
        scene = ui_choice(scene_field.selectbox, "驾驶场景", sorted(scenes), key="occ_scene")
        records = scene_records(detection_index(root), root, scene)
        sequence = ui_choice(mode_field.selectbox, "展示方式", ["单帧", "连续多帧"],
                                    index=int(st.query_params.get("view") == "sequence"), key="occ_mode") == "连续多帧"
        first_field, count_field = cursor_field.columns(2, gap="small") if sequence else (cursor_field, None)
        first = ui_choice(first_field.selectbox, "起始关键帧" if sequence else "关键帧",
                                    range(1, len(records)+1), key=f"occ_start_{scene}")
        remaining = len(records) - first + 1
        count = 1
        if sequence and remaining >= 2:
            count = ui_choice(count_field.selectbox, "连续关键帧数", range(2, remaining+1), index=min(remaining, 5)-2,
                                         key=f"occ_length_{scene}_{first}")
        elif sequence:
            st.sidebar.caption("已到场景末帧。")
        window = records[first-1:first-1+count]
        numbers = list(range(first, first+count))
        categories = ui_choice(st.sidebar.multiselect, "占用类别", NAMES, key="occ_classes", placeholder="全部 16 类")
        selected = tuple(sorted(NAMES.index(c)+1 for c in categories))
        factor = ui_choice(st.sidebar.selectbox, "显示体素边长", (1, 2, 4), index=1,
                                      format_func=lambda n: f"{n*.2:.1f} m", key="occ_detail")
        context.update(scene=scene, first_frame=first, last_frame=numbers[-1],
                       classes=categories or list(NAMES), native_voxel_size_m=0.2)
        if not sequence:
            context["frame"] = first
        annotation = source == GT
        st.caption(f"OpenOccupancy v0.1 · {scene} · 第 {first}–{numbers[-1]} 帧 · {source} · "
                   "原始网格 512 × 512 × 40 · 分辨率 0.2 m")
        if annotation:
            directory = root / "nuScenes-Occupancy" / ("scene_" + scenes[scene]) / "occupancy"
            paths = [directory / (r[0]+".npy") for r in window]
        else:
            paths = [cache_path(root, source, r[0], r[2]) for r in window]
            missing = [(r[2], p) for r, p in zip(window, paths) if not p.is_file()]
            if missing:
                st.write(f"本窗口已有 {count-len(missing)} / {count} 帧预测。")
                if public_site() or not st.button(f"运行 {source} · {len(missing)} 帧", type="primary"):
                    render_general_chat({**context, "窗口预测": "尚未齐备"})
                    return
                with st.spinner(f"正在用本机 GPU 运行 {source}…"):
                    run_window(root, source, missing)
                st.rerun()
        focus = st.session_state.get("occ_error_focus")
        if focus and (sequence or (focus["scene"], focus["model"], focus["frame"]) != (scene, source, first)):
            st.session_state.pop("occ_error_focus")
            focus = None
        only_errors = False
        if focus:
            st.write(f"**{focus['source']} → {focus['dest']}**　·　误分 **{focus['count']:,}** / "
                     f"真值 **{focus['total']:,}** 个体素　·　**{focus['percent']:.2f}%**")
            context["voxel_error"] = focus
            with st.container(horizontal=True):
                only_errors = st.toggle("只看误分体素", key="occ_errors_only")
                if st.button("退出误分高亮"):
                    st.session_state.pop("occ_error_focus")
                    st.rerun()
        reference = window[0][4]
        frames, stats = [], []
        for n, record, path in zip(numbers, window, paths):
            _, _, _, sensor, ego = record
            relative = np.linalg.solve(reference, ego)
            packet, native, drawn, edge = voxel_packet(path, path.stat().st_mtime_ns, annotation,
                                      relative @ sensor, factor, 2_000_000 // count, selected, muted=bool(focus))
            layers = [] if only_errors else [packet]
            if focus:
                gt = root / "nuScenes-Occupancy" / ("scene_" + scenes[scene]) / "occupancy" / (record[0]+".npy")
                overlay, hits = error_packet(gt, path, gt.stat().st_mtime_ns, path.stat().st_mtime_ns,
                                             focus["source"], focus["dest"], relative @ sensor)
                if hits != focus["count"] or [gt.stat().st_mtime_ns, path.stat().st_mtime_ns] != focus["file_stamps"]:
                    st.session_state.pop("occ_error_focus", None)
                    raise ValueError("预测或标注已更新，请重新查询 OCC 误分。")
                layers.append(overlay)
            frames.append(dict(clouds=layers, boxes=[], ego=relative[:3, 3].tolist(),
                               forward=relative[:3, 0].tolist(), up=relative[:3, 2].tolist()))
            if not only_errors:
                attach_returns(frames[-1], root, record[0], relative @ sensor, scans=record[2])
            stats.append({"帧": n, "所选类别占用体素": native, "显示体素": drawn, "显示边长 (m)": edge})
        times = [(r[1] - window[0][1]) * 1e-6 for r in window]
        plot, assistant = workspace_panels()
        with plot:
            legend = None
            if focus:
                legend = [(f"{focus['source']} → {focus['dest']} · 0.2 m", ERROR_COLOR)]
                if not only_errors:
                    legend.append(("预测背景", "#5a6978"))
            replay(frames, times, numbers, f"occ_replay_{scene}_{first}_{count}", mode="OCC", legend=legend)
        with assistant:
            render_general_chat(context, analysis=stats, agent_factory=occupancy_tools)
        if focus:
            st.caption("粉色为原始 0.2 m 网格中的误分体素，改变背景体素边长不影响高亮。")
            return
        edges = sorted({round(row["显示边长 (m)"], 1) for row in stats})
        st.caption("显示边长 " + " / ".join(map(str, edges)) + " m · 体素层显示非空类别 · 首帧自车坐标系")
        with st.expander("逐帧体素数"):
            dataframe(stats, hide_index=True, width="stretch")
    except (OSError, KeyError, ValueError, RuntimeError, sqlite3.Error, subprocess.TimeoutExpired) as error:
        st.error(f"OCC 加载失败：{error}")
        render_general_chat(context)
