"""Streamlit workspace for nuScenes 3D object detection."""
from contextlib import closing
from hashlib import sha256
import math
import os
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .public_site import chat_enabled, public_site
from .i18n import ui_choice, dataframe

from .workspace_layout import scene_plot, scene_toolbar, workspace_panels

from . import APP_NAME
from .box_cloud import DEFAULT, attach_returns, box_mode, box_returns, inspect_cloud, return_caption, selected_mode
from .chat_layout import show_messages, show_tool_log
from .detection_comparison import DetectionComparison, MODEL_COLORS
from .detection_comparison_view import select_detectors, load_comparison_predictions, comparison_controls
from .detection_agent import DetectionQuery, build_detection_agent
from .detection_data import CLASSES, detection_index, read_cloud
from .tracking_view import render_batch_detection, EDGES, UNIT, window_geometry, window_predictions
from .scene_playlist import choose_clips, describe_playlist, frame_addresses, playlist_key, scene_logs
from .replay_prompt import replay_question
from .replay_view import box_packet, cloud_packet, replay
from .object_tracking import transform_box, transform_xyz
from .detection_inference import ego_predictions, prediction_path, run_detector
from .frame_chat import frame_chat, complete_chat_turn
from .general_chat import render_general_chat
from .nuscenes_lidarseg import DEFAULT_ROOT

LAYER_NAMES = {"prediction": "预测框", "annotation": "标注框", **{m: m + " 预测框" for m in MODEL_COLORS}}
COLORS = {"prediction": "#e36e18", "annotation": "#168780", **MODEL_COLORS}


def draw_boxes(fig, objects, name, color, width):
    if not objects:
        return
    vertices = []
    for box in objects:
        corners = (UNIT * box["size"]) @ np.asarray(box["rotation"]).T + box["center"]
        for i,j in EDGES:
            vertices.extend((corners[i], corners[j], [np.nan]*3))
    xyz = np.asarray(vertices)
    fig.add_scatter3d(name=name, mode="lines", x=xyz[:,0], y=xyz[:,1], z=xyz[:,2],
                      line=dict(color=color, width=width), hoverinfo="skip")


def detection_plot(points, layers, focus, token, *, current_count=None, inside=None):
    fig = go.Figure()
    if current_count is None:
        current_count = len(points)
    if inside is None:
        inside = np.zeros(len(points), dtype=bool)
    for cloud, mask, name, color, size, opacity in (
            (points[:current_count], inside[:current_count], "当前帧点云", "#8098a4", 1.7, .85),
            (points[current_count:], inside[current_count:], "对齐扫描", "#8495a3", 1.3, .38)):
        for part, label, tint, diameter, alpha in (
                (cloud[~mask], name, color, size, opacity),
                (cloud[mask], name + " · 框内回波", "#13acb0" if name == "当前帧点云" else "#cf9955", 3, .95)):
            if len(part):
                fig.add_scatter3d(x=part[:,0], y=part[:,1], z=part[:,2], name=label,
                                  mode="markers", marker=dict(color=tint, size=diameter, opacity=alpha),
                                  hoverinfo="skip")
    ego = np.zeros(3)
    fig.add_scatter3d(x=[ego[0]], y=[ego[1]], z=[ego[2]], name="自车", mode="markers",
                      marker=dict(size=5,color="#202936"), hovertemplate="自车中心<extra></extra>")
    selected_ids = {focus} if isinstance(focus, str) else set(focus or ())
    targets = []
    for layer, objects in layers.items():
        draw_boxes(fig, [o for o in objects if o["id"] not in selected_ids], LAYER_NAMES[layer], COLORS[layer], 3)
        targets.extend(o for o in objects if o["id"] in selected_ids)
    center = np.zeros(3)
    radius = 55
    z_radius = 8
    if targets:
        by_class = {}
        for target in targets:
            by_class.setdefault(target["name"], []).append(target)
        for category, boxes in by_class.items():
            draw_boxes(fig, boxes, "选中 · " + category, "#eb397f", 7)
        if len(targets) == 1:
            center = np.array(targets[0]["center"])
            radius = max(9, 1.8 * max(targets[0]["size"]))
            z_radius = radius / 2
        else:
            corners = np.concatenate([(UNIT * o["size"]) @ np.asarray(o["rotation"]).T + o["center"]
                                      for o in targets])
            center = (corners.min(axis=0) + corners.max(axis=0)) / 2
            span = np.ptp(corners, axis=0)
            radius = max(9, max(span[:2]) * .65)
            z_radius = max(5, span[2] * .65)
            if len(targets) <= 8:
                positions = np.array([o["center"] for o in targets])
                fig.add_scatter3d(x=positions[:,0], y=positions[:,1], z=positions[:,2],
                                  mode="text", text=[o["name"] for o in targets], textposition="top center",
                                  textfont=dict(color="#df528d",size=12), showlegend=False, hoverinfo="skip")
    axes = {axis+"axis": dict(title=label, range=[center[i]-r,center[i]+r])
            for i,(axis,label,r) in enumerate([("x","前方 x (m)",radius),("y","左侧 y (m)",radius),
                                                ("z","高度 z (m)",z_radius)])}
    fig.update_layout(height=550, margin=dict(l=0,r=0,t=0,b=0), uirevision=f"{token}:{focus}",
                      legend=dict(orientation="h"), scene=dict(**axes,aspectmode="data",
                      camera=dict(eye=dict(x=-1.15,y=-1.1,z=1.25))))
    return fig


def choose_detection_frames(scene, timestamps, sequence, cursor_field):
    total = len(timestamps)
    numbers = list(range(1, total + 1))
    if not sequence or total < 2:
        if sequence:
            st.sidebar.caption("此场景只有一个关键帧。")
        requested = st.query_params.get("frame", "1") if st.query_params.get("scene") == scene else "1"
        default_index = numbers.index(int(requested)) if requested.isdecimal() and len(requested) < 6 and int(requested) in numbers else 0
        number = ui_choice(cursor_field.selectbox, "检测关键帧", numbers, index=default_index, key=f"detect_frame_{scene}")
        return [number], number

    first_field, count_field = cursor_field.columns(2, gap="small")
    count = ui_choice(count_field.selectbox, "连续关键帧数", numbers[1:], index=min(5, total) - 2, key=f"detect_count_{scene}")
    start = ui_choice(first_field.selectbox, "检测起始帧", numbers[:total-count+1], key=f"detect_start_{scene}_{count}")
    window = numbers[start-1:start-1+count]
    window_key = f"detect_cursor_{scene}_{start}_{count}"
    number = st.sidebar.select_slider("分析关键帧", options=window, key=window_key)
    return window, number


@st.cache_data(show_spinner=False, max_entries=4)
def detection_clouds(paths, transforms):
    packets = []
    for (path, _mtime), transform in zip(paths, transforms):
        xyz = read_cloud(path)[:, :3]
        stride = max(1, math.ceil(len(xyz) * len(paths) / 350_000))
        points = transform_xyz(xyz[::stride], transform)
        intensity = np.clip((points[:, 2] + 2) / 5, 0, 1)[:, None]
        colors = np.array([128, 155, 173]) + intensity * [83, 67, 53]
        packets.append(cloud_packet(points, colors))
    return packets


def detection_replay(scene, window, records, poses, times, tracks, display, categories, threshold, index, focus, addresses, root, tokens, query_scope, highlight_command, *, models=(), differences=None, focus_ids=()):
    transforms = [pose @ r[1] for pose, r in zip(poses, records)]
    paths = [Path(r[0][0]["path"]) for r in records]
    preview = selected_mode() == DEFAULT
    clouds = detection_clouds([(str(p), p.stat().st_mtime_ns) for p in paths], transforms) if preview else []
    frames = []
    for k, (record, pose) in enumerate(zip(records, poses)):
        boxes = []
        highlighted = (differences or {}).get(k, ())
        for source, objects in (("prediction", tracks[k]), ("annotation", record[2])):
            visible = display != ("仅标注框" if source == "prediction" else "仅预测框")
            for obj in objects:
                if (not visible and obj["id"] not in highlighted) or (categories and obj["name"] not in categories):
                    continue
                if source == "prediction" and obj["score"] < threshold:
                    continue
                packet = box_packet(transform_box(obj, pose), source=source)
                if obj.get("detector"):
                    packet.update(detector=obj["detector"], color=MODEL_COLORS[obj["detector"]])
                if obj["id"] in highlighted:
                    packet["difference"] = True
                boxes.append(packet)
        frames.append(dict(clouds=[clouds[k]] if preview else [], boxes=boxes, ego=pose[:3, 3].tolist(), forward=pose[:3, 0].tolist(), up=pose[:3, 2].tolist()))
        attach_returns(frames[-1], root, tokens[k], transforms[k], scans=record[0])
    if addresses:
        for frame, (name, local) in zip(frames, addresses):
            frame.update(scene=name, local=local)
    key = f"detect_replay_{scene}_{window[0]}_{len(window)}"
    def select_analysis_frame():
        cursor = st.session_state.get(key)
        if isinstance(cursor, dict):
            cursor = cursor.get("index")
        if isinstance(cursor, int) and 0 <= cursor < len(window):
            st.session_state[f"detect_cursor_{scene}_{window[0]}_{len(window)}"] = window[cursor]
    replay(frames, times, window, key, index=index, focus=focus, on_change=select_analysis_frame,
           query_scope=query_scope, highlight_command=highlight_command, focus_ids=focus_ids,
           seek_token=st.session_state.get("detection_comparison_seek_revision") if models else None,
           legend=[(m, MODEL_COLORS[m]) for m in models] + ([("高亮差异", "#ff4fa0")] if differences else []))


def render_detection():
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    st.header("3D 目标检测")
    models = select_detectors()
    if not models:
        st.info("请在侧栏选择检测模型，同时选择两个即可对比。")
        render_general_chat()
        return
    model, multiple = models[0], len(models) > 1
    try:
        with st.spinner("正在读取 nuScenes 检测索引…"):
            path = detection_index(root)
        with closing(sqlite3.connect(path)) as db:
            lengths = dict(db.execute("SELECT scene,COUNT(*) FROM scans WHERE scene IS NOT NULL GROUP BY scene ORDER BY scene"))
            scenes = list(lengths)
            scene_field, scope_field, cursor_field = scene_toolbar([1, 1, 1.15])
            requested = st.query_params.get("scene", "scene-0003")
            scene = ui_choice(scene_field.selectbox, "检测场景", scenes, index=scenes.index(requested) if requested in scenes else 0, key="detect_scene")
            scope = ui_choice(scope_field.selectbox, "检测范围", ("单帧", "连续多帧", "多场景连播"), key="detect_scope")
            addresses, namespaces, logs = [], (), ()
            if scope == "多场景连播":
                cursor_field.caption("在侧栏选择场景和各自的起止帧")
                clips = choose_clips(scene, lengths, "detect_playlist")
                addresses = frame_addresses(clips)
                rows = []
                for clip in clips:
                    rows.extend(db.execute("SELECT token,ts FROM scans WHERE scene=? ORDER BY ts LIMIT ? OFFSET ?",
                                           (clip.name, len(clip), clip.first-1)))
                scene = playlist_key(clips)
                log_table = scene_logs(root)
                namespaces = tuple(name for name, _ in addresses)
                logs = tuple(log_table[name] for name in namespaces)
            else:
                rows = db.execute("SELECT token,ts FROM scans WHERE scene=? ORDER BY ts", (scene,)).fetchall()
        tokens, timestamps = zip(*rows)
        seek = st.session_state.pop("detect_comparison_seek", None)
        if seek and seek[1] == scene:
            span, _, pos = seek
            st.session_state[f"detect_cursor_{scene}_{span[0]}_{len(span)}"] = span[pos]
        if addresses:
            describe_playlist(clips, timestamps, log_table)
            window = list(range(1, len(rows)+1))
            number = st.sidebar.select_slider("分析关键帧", options=window,
                        format_func=lambda n: f"{addresses[n-1][0]} · 第 {addresses[n-1][1]} 帧",
                        key=f"detect_cursor_{scene}_1_{len(window)}") if len(window)>1 else 1
        else:
            window, number = choose_detection_frames(scene, timestamps, scope == "连续多帧", cursor_field)
        token = tokens[number-1]
        active_scene, local_number = addresses[number-1] if addresses else (scene, number)
        records, poses, times = window_geometry(path, root, tuple(tokens[n-1] for n in window), namespaces, logs)
        frames = dict(zip(window, records))
        index = number - window[0]
        scans, sensor, gt = frames[number]
    except (OSError,ValueError,sqlite3.Error,KeyError) as error:
        st.error(f"检测数据读取失败：{error}")
        render_general_chat()
        return
    modality = "LiDAR + 六路相机" if model == "BEVFusion" else "LiDAR"
    model_title = " / ".join(models) if multiple else f"{model} · {modality}"
    st.caption(f"{model_title} · nuScenes 10 类 · {active_scene} · 第 {local_number} / {lengths[active_scene]} 帧 · "
               f"当前扫描 1 帧 + 历史扫描 {len(scans)-1} 帧")
    predicted = None
    files = (None,) * len(window)
    tracks = [[] for _ in window]
    batch = len(window) > 1
    comparison = None
    if multiple:
        paths, by_model = load_comparison_predictions(models, frames, poses, times, namespaces)
        files = [next((paths[m][i] for m in models if paths[m][i]), None) for i in range(len(window))]
        tracks = [[b for m in models for b in by_model[m][i] or ()] for i in range(len(window))]
        predicted = tracks[index] if files[index] else None
    else:
        try:
            targets = render_batch_detection(frames, model) if batch else {}
            target = targets.get(number) if batch else prediction_path(scans, model)
            if not batch and not public_site() and not target.exists() and st.button(f"运行 {model} 检测", type="primary"):
                with st.spinner(f"正在用 {model} 生成 3D 预测框…"):
                    run_detector(scans, target, model)
                st.rerun()
            if batch:
                files = tuple(targets[n] if n in targets and targets[n].is_file() else None for n in window)
                tracks = window_predictions(files, [r[1] for r in records], poses, times, namespaces)
                predicted = tracks[index] if files[index] else None
            elif target.exists():
                predicted = ego_predictions(target, sensor)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            st.error(f"无法生成检测结果：{error}")
    readiness_note = st.empty()
    if predicted is None:
        readiness_note.caption("当前帧没有检测归档，显示人工标注。" if public_site() else "当前可浏览人工标注。运行检测后可叠加预测框并查询置信度。")
    ready = predicted is not None or (batch and any(files))
    modes = ["叠加对比","仅预测框","仅标注框"] if ready else ["仅标注框"]
    display = st.sidebar.radio("检测图层",modes,key=f"detect_layers_{ready}")
    threshold = st.sidebar.slider("最低预测置信度",0.1,1.0,0.3,0.05,disabled=display=="仅标注框")
    categories = ui_choice(st.sidebar.multiselect, "检测类别",CLASSES,placeholder="全部 10 类",key="detect_classes")
    def visible(box):
        return not categories or box["name"] in categories
    differences = {}
    if multiple:
        radius = st.sidebar.select_slider("同类框匹配半径 (m)", options=[0.5, 1., 2., 4.], value=2.)
        coverage = tuple((m, tuple(f.stat().st_mtime_ns if f else None for f in paths[m])) for m in models)
        scope = sha256(repr((root, tuple(tokens[n-1] for n in window), coverage, display, threshold,
                             sorted(categories), radius)).encode()).hexdigest()
        annotations = [[b for b in r[2] if visible(b)] for r in records]
        predictions = {m: [None if boxes is None else [b for b in boxes if visible(b) and b["score"] >= threshold]
                           for boxes in by_model[m]] for m in models}
        comparison = DetectionComparison(addresses or [(scene, n) for n in window], annotations, predictions, radius)
        differences = comparison_controls(comparison, index, scope)
    def displayed_layers(annotations, predictions, pos):
        result = {}
        marked = differences.get(pos, ())
        if multiple:
            for m in models:
                if by_model[m][pos] is not None:
                    items = [b for b in by_model[m][pos] if visible(b) and b["score"] >= threshold
                             and (display != "仅标注框" or b["id"] in marked)]
                    if display != "仅标注框" or items:
                        result[m] = items
        elif display != "仅标注框" and predictions is not None:
            result["prediction"] = [o for o in predictions if visible(o) and o["score"] >= threshold]
        truth = [b for b in annotations if visible(b) and (display != "仅预测框" or b["id"] in marked)]
        if display != "仅预测框" or truth:
            result["annotation"] = truth
        return result
    layers = displayed_layers(gt, predicted, index)
    context = {"scene":active_scene,"frame":local_number,"detector":models if multiple else model,"score_threshold":threshold,
               "classes":categories or list(CLASSES),"prediction_ready":predicted is not None}
    if batch:
        context["tracking_window"] = [window[0], window[-1]]
    key = f"detection:{model}:{root}:{token}:{display}:{threshold}:{','.join(sorted(categories))}"
    if batch:
        key += f":tracks:{window[0]}:{window[-1]}"
    if multiple:
        key += ":" + scope
    state = frame_chat(key)
    ids = {o["id"]:o for boxes in layers.values() for o in boxes}
    select_key = f"detect_objects_{key}"
    chosen = []
    if batch:
        if not multiple:
            scope = sha256(repr((model, root, tuple(tokens[n-1] for n in window), display, threshold,
                                 sorted(categories), tuple(f.stat().st_mtime_ns if f else None for f in files))).encode()).hexdigest()
        select_key = "detect_objects_track_" + scope
        bookmark = st.session_state.get("detection_bookmark", {})
        if bookmark.get("scope") == scope:
            chosen = bookmark.get("ids", [bookmark["id"]] if bookmark.get("id") else [])
        st.session_state[select_key] = chosen
    elif state["pending"] is not None:
        st.session_state[select_key] = [state["pending"]] if state["pending"] in ids else []
    state["pending"] = None
    route = st.session_state.pop("navigation_box", None)
    if route and route["workspace"] == "detection" and route["scene"] == active_scene and route["frame"] == local_number:
        routed = [i for i, b in ids.items() if b.get("annotation_token") == route["annotation"]]
        if routed:
            chosen = routed
            st.session_state[select_key] = routed
            if batch:
                st.session_state["detection_bookmark"] = dict(scope=scope, ids=routed)
    summary = "　·　".join(f"{LAYER_NAMES[k]} {len(v)} 个" for k,v in layers.items())
    st.write(summary)
    plot,assistant = workspace_panels()
    choices = list(dict.fromkeys([*ids, *chosen]))
    def selection_changed():
        st.session_state["detection_bookmark"] = {"scope": scope, "ids": st.session_state[select_key]}

    def target_label(k):
        if k not in ids:
            return f"{k} · 本帧未出现"
        return f"{k} · {ids[k]['name']} · {math.hypot(*ids[k]['center'][:2]):.1f} m"

    selected_ids = ui_choice(plot.multiselect, "定位目标", choices, key=select_key, format_func=target_label,
                                    placeholder="全景 · 可多选目标", on_change=selection_changed if batch else None)
    focus = selected_ids[0] if len(selected_ids) == 1 else ""
    context["selected_ids"] = selected_ids
    if focus in ids:
        obj = ids[focus]
        if obj.get("instance_token"):
            context["instance"] = obj["instance_token"]
        x, y, z = obj["center"]
        score = f" · 置信度 {obj['score']:.2f}" if "score" in obj else ""
        plot.caption(f"{obj.get('detector') or ('预测框' if 'score' in obj else '标注框')} · {obj['name']}{score} · "
                     f"自车坐标 ({x:.1f}, {y:.1f}, {z:.1f}) m")
    if batch:
        with plot:
            highlight = bookmark if bookmark.get("scope") == scope and bookmark.get("revision") else None
            detection_replay(scene, window, records, poses, times, tracks, display, categories, threshold, index, focus, addresses, root, [tokens[n-1] for n in window], scope, highlight,
                             models=models if multiple else (), differences=differences, focus_ids=selected_ids)
    detail = not batch or plot.toggle("查看所选帧完整点云", key="detect_full_detail")
    if detail:
        mode = box_mode()
        try:
            points, current_count, cloud_note = inspect_cloud(path, root, token, scans, sensor, mode)
            boxes = [ids[k] for k in selected_ids if k in ids] if selected_ids else list(ids.values())
            inside, counts = box_returns(points, current_count, boxes)
            plot.caption(cloud_note)
            if boxes and selected_ids:
                plot.caption(return_caption(counts, boxes))
            selected = sorted(differences.get(index, set()) | set(selected_ids))
            figure = detection_plot(points, layers, selected, token, current_count=current_count, inside=inside)
            scene_plot(plot, figure, detail=batch, key="detection_cloud",
                              config={"scrollZoom":True,"displaylogo":False})
        except (OSError, ValueError, sqlite3.Error) as error:
            plot.error(f"点云读取失败：{error}")
    elif batch and selected_mode() == DEFAULT:
        plot.caption("回放使用关键帧预览。暂停并打开完整点云可检查当前分析帧的全部回波。")
    with assistant:
        st.subheader(APP_NAME)
        if len(window) > 1:
            st.caption(f"{active_scene} · 分析第 {local_number} 帧 · 回放提问以发送时画面中的帧为准。")
        show_messages(state["messages"])
        enabled = chat_enabled()
        if not enabled:
            st.caption("配置项目 API 密钥后可使用自然语言定位。")
        if batch:
            event = replay_question(scope, len(window), enabled,
                                    "比较两个模型的行人漏检并高亮差异" if multiple else None, show_frame=multiple)
            prompt = event["text"] if event else None
        else:
            prompt = st.chat_input("高亮自车前方最近的车辆", key="prompt_"+key, disabled=not enabled)
        if prompt:
            query_context = context.copy()
            query_layers = layers
            if batch:
                pos = event["index"]
                playback_scene, playback_frame = addresses[pos] if addresses else (scene, window[pos])
                query_layers = displayed_layers(records[pos][2], tracks[pos] if files[pos] else None, pos)
                query_context.update(scene=playback_scene, frame=playback_frame, prediction_ready=bool(files[pos]),
                                     camera=event["mode"], frame_source="发送问题时的回放关键帧")
                query_context.pop("instance", None)
                for box in query_layers.get("annotation", []):
                    if box["id"] == focus:
                        query_context["instance"] = box["instance_token"]
            query = DetectionQuery(query_context, query_layers, comparison=comparison, position=pos if batch else index)
            complete_chat_turn(state,prompt,query,build_detection_agent)
            state["events"].extend(query.events)
            if query.difference:
                diff = query.difference
                st.session_state["detect_difference_pending"] = dict(scope=scope, **diff)
                if batch and len(diff["positions"]) == 1:
                    st.session_state["detect_comparison_seek"] = (tuple(window), scene, diff["positions"][0])
                    st.session_state["detection_comparison_seek_revision"] = event["id"]
            if batch:
                st.session_state["replay_reply_ack"] = event["id"]
                if query.focus is not None:
                    st.session_state["detection_bookmark"] = dict(scope=scope, id=query.focus, index=pos, revision=event["id"])
            else:
                state["pending"] = query.focus
            st.rerun()
        show_tool_log(state["events"])
    with st.expander("检测框明细"):
        rows = [{"编号":o["id"],"来源":model if k == "prediction" else LAYER_NAMES[k],"类别":o["name"],"置信度":o.get("score"),
                 "水平距离 (m)":math.hypot(*o["center"][:2]),"前向 x (m)":o["center"][0],
                 "左向 y (m)":o["center"][1],"高度 z (m)":o["center"][2],
                 "长 (m)":o["size"][0],"宽 (m)":o["size"][1],"高 (m)":o["size"][2]}
                for k,objects in layers.items() for o in objects]
        if rows:
            dataframe(rows,width="stretch",hide_index=True)
        else:
            st.caption("当前筛选条件下没有检测框。")
