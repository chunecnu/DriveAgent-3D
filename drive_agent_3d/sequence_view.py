"""Pose-aligned nuScenes sequence viewer with cumulative playback in the browser."""

from contextlib import closing
from hashlib import sha256
import sqlite3

import numpy as np
import streamlit as st

from .public_site import chat_enabled
from .i18n import ui_choice, dataframe

from .workspace_layout import scene_metadata, workspace_panels

from .box_cloud import attach_returns

from . import APP_NAME
from .general_chat import render_general_chat
from .frame_chat import frame_chat
from .sequence_agent import SequenceAnalysis
from .semantic_filter import GRAY, HIGHLIGHT, SemanticFilter, SOURCE_LABEL, class_distribution, filter_caption, selected_numbers, selection_controls, show_background_control
from .chat_layout import show_messages, show_tool_log

from .local_inference import prediction_directory, run_prediction
from .nuscenes_classes import COLORS, NAMES, RAW_TO_TRAIN
from .nuscenes_lidarseg import read_frame
from .segmentation_diagnosis import ERROR_COLORS, activate, diagnosis_controls, diagnostic_rows, error_masks
from .segmentation_errors import confusion_matrix
from .scene_playlist import (describe_playlist, frame_addresses, playback_times, playlist_key,
                             relative_poses, scene_logs)
from .scene_alignment import align_points, load_global_transforms, load_calibrations
from .validation_predictions import read_prediction
from .detection_data import detection_index, frame_data
from .replay_prompt import replay_question
from .object_tracking import transform_box
from .replay_view import publish_layers, replay_point_limit, scan_layer
from .replay_view import box_packet, cloud_packet, replay as render_replay, rgb, semantic_rgb
from .tracking_view import render_batch_detection, window_geometry, window_predictions

HISTORY_PREVIEW_POINTS = 200_000


@st.cache_resource(show_spinner="首次读取关键帧位姿与雷达标定…")
def global_transforms(root, _all_scenes):
    return load_global_transforms(root, _all_scenes)


def annotation_boxes(root, token):
    with closing(sqlite3.connect(detection_index(root))) as db:
        return frame_data(db, root, token)[2]


def sample_selection(rows, size, budget, background):
    """Reserve context at the display cap while retaining small selections at full resolution."""
    rest = np.empty(0, dtype=np.intp)
    if background != "hidden":
        mask = np.ones(size, dtype=bool)
        mask[rows] = False
        rest = np.flatnonzero(mask)
    reserve = min(len(rest), max(1, budget // 4))
    hits = min(len(rows), max(1, budget - reserve))
    context = min(len(rest), budget - hits)

    def sample(indices, count):
        return indices if count == len(indices) else indices[np.linspace(0, len(indices)-1, count, dtype=np.intp)]

    return sample(rest, context), sample(rows, hits)


def semantic_replay_frames(clouds, colors, numbers, mode, origins, focus=None, static_masks=None, overlays=None, selected_masks=None, background="gray", base_mode=None, pack=cloud_packet):
    frames = []
    for i, (xyz, values, number) in enumerate(zip(clouds, colors, numbers)):
        mask = static_masks[i] if static_masks is not None else np.ones(len(xyz), dtype=bool)
        if selected_masks is not None and selected_masks[i] is not None:
            selected = selected_masks[i]
            context = ~selected
            packets = []
            if context.any():
                tint = (semantic_rgb(values[context], mode) if background == "semantic" else
                        np.broadcast_to(rgb([GRAY])[0], (int(context.sum()), 3)))
                packets.append(dict(pack(xyz[context], tint, mask[context]), diameter=1.35, opacity=.58, layer="context"))
            tint = rgb(HIGHLIGHT)[values[selected].astype(int)]
            packets.append(dict(pack(xyz[selected], tint, mask[selected]), diameter=3.4, foreground=True, layer="target"))
        else:
            tint = (semantic_rgb(values, base_mode or mode) if focus is None
                    else np.broadcast_to(np.array([91, 107, 119], dtype=np.uint8), xyz.shape))
            packets = [pack(xyz, tint, mask)]
        if focus is not None and number == focus[0] and len(focus[1]):
            points = focus[1]
            highlight = pack(points, np.broadcast_to([255, 102, 61], points.shape))
            packets.append(dict(highlight, diameter=3.5))
        frames.append(dict(clouds=packets, boxes=overlays[i] if overlays else [], ego=list(origins[i])))
    return frames


def segmentation_track_overlay(root, frames, numbers, scenes=(), logs=(), *, layers_panel=None):
    if layers_panel is None:
        layers_panel = st.sidebar.container(key="seg_layers_tracking")
    source = layers_panel.radio("跟踪轨迹来源", ["原始标注", "模型预测", "标注与预测", "关闭"])
    if source == "关闭":
        return None
    try:
        records, poses, times = window_geometry(detection_index(root), root, tuple(f.token for f in frames), scenes, logs)
        overlays = [[] for _ in frames]
        if source in ("原始标注", "标注与预测"):
            for out, (_, _, boxes), pose in zip(overlays, records, poses):
                out.extend(box_packet(transform_box(box, pose), source="annotation") for box in boxes)
        if source in ("模型预测", "标注与预测"):
            threshold = layers_panel.slider("跟踪框最低置信度", .1, 1., .3, .05)
            targets = render_batch_detection(dict(zip(numbers, records)))
            files = tuple(targets[n] if n in targets and targets[n].is_file() else None for n in numbers)
            tracks = window_predictions(files, [r[1] for r in records], poses, times, scenes)
            for out, boxes, pose in zip(overlays, tracks, poses):
                out.extend(box_packet(transform_box(box, pose), source="prediction")
                           for box in boxes if box["score"] >= threshold)
        return overlays
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        st.warning(f"跟踪图层读取失败：{error}")
        return None


def render_sequence(root, all_scenes, raw_names, scene, start, model, archive_dir, live, commands, clips=None, count_field=None, models_panel=None):
    scenes, logs = (), ()
    if clips:
        addresses = frame_addresses(clips)
        frames = [all_scenes[name][n-1] for name, n in addresses]
        count = len(frames)
        scenes = tuple(name for name, _ in addresses)
        log_table = scene_logs(root)
        logs = tuple(log_table[name] for name in scenes)
        describe_playlist(clips, [f.timestamp for f in frames], log_table)
        scene = playlist_key(clips)
    else:
        series = all_scenes[scene]
        remaining = len(series) - start + 1
        if remaining < 2:
            st.info("已到场景末帧。请选择更早的关键帧作为拼接起点。")
            render_general_chat()
            return
        count = ui_choice((count_field if count_field is not None else st.sidebar.container(key="seg_scene_count")).selectbox, "连续关键帧数", list(range(2, remaining + 1)),
                                     index=min(5, remaining) - 2)
        frames = series[start - 1:start - 1 + count]
    directories = []
    if live:
        directories = [prediction_directory(root / f.scan_path, model) for f in frames]
    elif archive_dir is not None:
        directories = [archive_dir] * count
    missing = [i for i, directory in enumerate(directories)
               if not (directory / f"{frames[i].token}_pred.npy").is_file()]
    if live and missing and models_panel is None:
        models_panel = st.sidebar.container(key="seg_models")
    if live and missing and models_panel.button(f"运行缺少的 {len(missing)} 帧分割"):
        for i in missing:
            f = frames[i]
            with st.spinner(f"正在计算第 {start+i} 帧…"):
                scan = root / f.scan_path
                run_prediction(scan, f.token, directories[i], scan.stat().st_size // 20, model)
        st.rerun()
    modes = ["语义真值", "原始反射强度"]
    if directories and not missing:
        modes.insert(1, "模型预测")
    ready = bool(directories) and not missing
    protocol = "GPU 单视图" if live else "验证集 10 视图" if archive_dir else "标注"
    state = frame_chat(f"sequence:{root}:{scene}:{start}:{count}:{model}:{protocol}")
    batch_filter = st.session_state.pop("semantic_batch_filter", None)
    if batch_filter is not None:
        state.pop("nearest_window", None)
        state.pop("diagnosis", None)
        state["class_filter"] = batch_filter
        state["filter_source_pending"] = batch_filter["source"]
        state.pop("comparison", None)
    mode_key = "color_" + state["context_key"]
    source = state.pop("filter_source_pending", None)
    if source and SOURCE_LABEL[source] in modes:
        st.session_state[mode_key] = SOURCE_LABEL[source]
    spec = state.get("class_filter")
    targets = selected_numbers(spec, range(start, start + count))
    selection_missing = not directories or any(n - start in missing for n in targets)
    if spec and spec["source"] == "prediction" and selection_missing:
        state.pop("class_filter")
    def reset_selection():
        state.pop("nearest_window", None)
        state.pop("class_filter", None)
        state.pop("diagnosis", None)
    layers_panel = st.sidebar.container(key="seg_layers")
    mode = layers_panel.radio("拼接着色", modes, key=mode_key, on_change=reset_selection)
    semantic = SemanticFilter({}, state.get("class_filter"))
    if live:
        semantic.load_prediction = lambda n, size: commands.labels(frames[n-start], size)
    replay = layers_panel.radio("点云回放", ("静态累积，动态逐帧", "全部点累积"))
    point_limit = replay_point_limit(layers_panel, "nusc_replay_density")
    static_masks = [] if replay == "静态累积，动态逐帧" else None
    numbers = list(range(start, start + count))
    overlays = segmentation_track_overlay(root, frames, numbers, scenes, logs, layers_panel=layers_panel)
    transforms = global_transforms(root, all_scenes)
    calibrations = load_calibrations(root)
    ego_poses = [transforms[f.token] @ np.linalg.inv(calibrations[f.calibration_token]) for f in frames]
    relative = relative_poses(ego_poses, logs or [""] * count)
    lidar_poses = [pose @ calibrations[f.calibration_token] for pose, f in zip(relative, frames)]
    origins = relative[:, :3, 3]
    clouds, colors = [], []
    selected_masks = [] if semantic.selection else None
    background = (semantic.selection or {}).get("background", "gray")
    matrices = {}
    total = 0
    history_packets = {}
    selection_counts = {}
    for i, frame in enumerate(frames):
        points, raw = read_frame(root, frame, raw_names)
        total += len(points)
        truth = RAW_TO_TRAIN[raw]
        pred = None
        if directories and i not in missing:
            pred = read_prediction(directories[i], frame.token, len(points))
            if ready:
                matrices[start + i] = confusion_matrix(truth, pred)
        calibration = calibrations[frame.calibration_token]
        ego_xyz = (points[:, :3] @ calibration[:3,:3].T + calibration[:3,3]).astype(np.float32)
        semantic.frames[start+i] = (ego_xyz, truth, pred)
        if semantic.applies_to(start + i):
            values = pred if semantic.selection["source"] == "prediction" else truth
        elif mode == "语义真值":
            values = truth
        elif mode == "模型预测":
            values = pred
        else:
            values = points[:, 3]
        # Sample only for rendering, using identical indices for coordinates and labels.
        take = min(len(points), point_limit) if point_limit else len(points)
        # History is an independently bounded context layer. The active scan never shares its budget.
        history_labels = pred if mode == "模型预测" else truth
        static = ((history_labels >= 10) | (history_labels == 0) | (history_labels == 7))
        previous = np.flatnonzero(static) if static_masks is not None else np.arange(len(points))
        history_take = min(len(previous), HISTORY_PREVIEW_POINTS // count)
        if history_take:
            previous = previous[np.linspace(0, len(previous)-1, history_take, dtype=np.intp)]
            historical = points[previous, 3] if mode == "原始反射强度" else history_labels[previous]
            coordinates = align_points(points[previous], lidar_poses[i], np.eye(4))
            history_packets[start+i] = cloud_packet(coordinates, semantic_rgb(historical, mode))
        if semantic.applies_to(start + i):
            selected = semantic.indices(start+i)
            selection_counts[start+i] = len(selected)
            rest, hits = sample_selection(selected, len(points), take, background)
            indices = np.concatenate((rest, hits))
            selected_masks.append(np.arange(len(indices)) >= len(rest))
        else:
            if selected_masks is not None:
                selected_masks.append(None)
            indices = np.linspace(0, len(points)-1, take, dtype=np.int64)
        clouds.append(align_points(points[indices], lidar_poses[i], np.eye(4)))
        colors.append(values[indices])
        if static_masks is not None:
            labels = (values if semantic.applies_to(start+i) else pred if mode == "模型预测" else truth)[indices]
            static_masks.append((labels >= 10) | (labels == 0) | (labels == 7))
    times = playback_times([f.timestamp for f in frames], scenes)
    title = f"多场景连播 · {count} 帧" if clips else f"{scene} · 第 {start}–{start+count-1} 帧"
    metadata = [("回放窗口", title), ("时长", f"{times[-1]:.2f} s"),
                    ("原始点数", f"{total:,}"),
                ("分割依据", model or "语义真值")]
    if directories:
        metadata.append(("预测就绪", f"{count-len(missing)} / {count} 帧"))
    metadata_slot = st.container()
    focus = None
    plot_panel, chat_panel = workspace_panels()
    context = {"scene": scene, "first_frame": start, "last_frame": numbers[-1],
               "model": model, "protocol": protocol, "prediction_ready": ready,
               "ready_frames": count-len(missing) if directories else 0, "window_frames": count}
    if clips:
        context["scene"] = "多场景连播"
        context["播放序号与场景内帧号"] = {n: f"{name} 第 {local} 帧" for n, (name, local) in zip(numbers, addresses)}
    else:
        addresses = [(scene, n) for n in numbers]
    frame_lookup = dict(zip(numbers, addresses))
    scope = sha256(repr((state["context_key"], [f.token for f in frames], mode, ready,
                         state.get("diagnosis_revision"), semantic.selection)).encode()).hexdigest()[:24]
    context["distance_label_source"] = "prediction" if mode == "模型预测" else "truth"

    def boxes_for(number):
        return annotation_boxes(root, frames[number-start].token)

    viewer = plot_panel.container()
    if state.get("diagnosis") and ready:
        context["active_diagnosis"] = state["diagnosis"]["focus"]
        context["active_diagnosis_frames"] = [r["playback_frame"] for r in diagnostic_rows(state["diagnosis"])]
    with chat_panel:
        analysis = SequenceAnalysis(context, matrices, semantic=semantic, boxes_for=boxes_for, addresses=frame_lookup, commands=commands)
        from .nuscenes_nearest import nuscenes_action
        analysis.nearest_action = nuscenes_action(state, scene, semantic, boxes_for)
        render_sequence_chat(state, analysis, scope, numbers)
    distribution_source = (semantic.selection or {}).get("source", "prediction" if ready and mode == "模型预测" else "truth")
    class_distribution(chat_panel, state, semantic, numbers, distribution_source)
    nearest = state.get("nearest_window")
    if nearest and plot_panel.button("清除高亮", key="nusc_nearest_clear"):
        state.pop("nearest_window")
        st.rerun()
    if semantic.selection:
        plot_panel.write(filter_caption(semantic.selection))
        show_background_control(plot_panel, state)
        if plot_panel.button("恢复全部点云" if background == "hidden" else "清除高亮"):
            state.pop("class_filter", None)
            st.rerun()
    elif ready:
        result = state.get("comparison")
        if result and result["highlight"]:
            hit = result["highlight"]
            number = hit["frame"]
            idx = number - start
            target = frames[idx]
            points, raw = read_frame(root, target, raw_names)
            pred = read_prediction(directories[idx], target.token, len(points))
            mask = (RAW_TO_TRAIN[raw] == hit["truth_id"]) & (pred == hit["prediction_id"])
            if int(mask.sum()) != hit["points"]:
                raise ValueError("预测文件已变化，请重新查询。")
            xyz = align_points(points[mask], lidar_poses[idx], np.eye(4))
            pair = f"{result['truth_class']} → {result['predicted_class']}"
            focus = (number, xyz, pair)
            plot_panel.write(f"第 {number} 帧 · {pair} · 高亮 {len(xyz):,} 点")
            if plot_panel.button("退出高亮"):
                state["comparison"] = None
                st.rerun()
    display_mode = SOURCE_LABEL[semantic.selection["source"]] if semantic.selection else mode
    payload = semantic_replay_frames(clouds, colors, numbers, display_mode, origins, focus, static_masks,
                                     None if semantic.selection else overlays, selected_masks, background, base_mode=mode, pack=scan_layer)
    scoped = targets[0] if semantic.selection and targets else None
    for i, (frame_payload, pose, frame, lidar_pose) in enumerate(zip(payload, relative, frames, lidar_poses)):
        if scoped is not None:
            frame_payload["scopedSelection"] = semantic.applies_to(numbers[i])
            if frame_payload["scopedSelection"]:
                frame_payload["inspection"] = dict(kind="selection", points=selection_counts[numbers[i]],
                                                   label="、".join(semantic.selection["categories"]))
            if not frame_payload["scopedSelection"] and overlays:
                frame_payload["boxes"] = overlays[i]
        if nearest:
            from .nearest_window import inspection
            n = numbers[i]
            hit = nearest["rows"][n]
            xyz = semantic.frames[n][0]
            rest, hits = sample_selection(hit["indices"], len(xyz), min(point_limit or len(xyz), len(xyz)), "gray")
            indices = np.concatenate((rest, hits))
            coords = align_points(xyz[indices], pose, np.eye(4))
            shade = np.full((len(coords), 3), [133, 144, 154], dtype=np.uint8)
            if len(hits):
                shade[len(rest):] = rgb([nearest["colors"][hit["instance_id"]]])[0]
            from .replay_view import streamed_scan
            groups = [dict(first=0, count=len(rest), layer="context", diameter=1.3, opacity=.55),
                      dict(first=len(rest), count=len(hits), layer="target", diameter=3.4, opacity=1)]
            frame_payload.update(clouds=[], boxes=[], inspection=inspection(nearest, n),
                                 semanticScan=streamed_scan(coords, shade, groups, len(xyz), f"nusc-nearest-{frame.token}"))
        elif background != "hidden" or (scoped is not None and not semantic.applies_to(numbers[i])):
            attach_returns(frame_payload, root, frame.token, lidar_pose, skip_current=True)
        frame_payload["forward"] = pose[:3, 0].tolist()
        frame_payload["up"] = pose[:3, 2].tolist()
    if clips:
        for frame_payload, (name, local) in zip(payload, addresses):
            frame_payload.update(scene=name, local=local)
    diagnosis = state.get("diagnosis") if ready else None
    target = focus[0] if focus else scoped
    seek_token = (focus[2], focus[0]) if focus else (("selection", targets, semantic.selection) if scoped is not None else None)
    if diagnosis:
        rows = diagnostic_rows(diagnosis)
        target = diagnosis.get("seek_frame", diagnosis["focus"]["playback_frame"])
        for hit in rows:
            idx = hit["playback_frame"] - start
            xyz, truth, prediction = semantic.frames[numbers[idx]]
            masks = error_masks(truth, prediction, hit["category"]) if hit["category"] else {}
            remaining = np.ones(len(xyz), dtype=bool)
            for mask in masks.values():
                remaining &= ~mask
            indices = np.flatnonzero(remaining)
            if point_limit:
                indices, hits = sample_selection(np.flatnonzero(~remaining), len(xyz), min(point_limit, len(xyz)), "gray")
                masks = {label: hits[mask[hits]] for label, mask in masks.items()}
            coords = align_points(xyz[indices], relative[idx], np.eye(4))
            gray = np.broadcast_to(rgb([GRAY])[0], coords.shape)
            packets = [dict(scan_layer(coords, gray), diameter=1.35, opacity=.54, layer="context")]
            for title, mask in masks.items():
                coords = align_points(xyz[mask], relative[idx], np.eye(4))
                tint = np.broadcast_to(rgb([ERROR_COLORS[title]])[0], coords.shape)
                packets.append(dict(scan_layer(coords, tint), diameter=3.8, foreground=True,
                                    layer="fn" if title == "漏分" else "fp"))
            item = payload[idx]
            item.update(clouds=packets, scopedSelection=True, inspection=dict(kind="errors", **hit))
        seek_token = ("diagnosis", state["diagnosis_revision"])
    if focus:
        n = focus[0]
        xyz, truth, predicted = semantic.frames[n]
        hit = state["comparison"]["highlight"]
        mask = (truth == hit["truth_id"]) & (predicted == hit["prediction_id"])
        rest, keep = sample_selection(np.flatnonzero(mask), len(xyz), min(point_limit or len(xyz), len(xyz)), "gray")
        pose = relative[n-start]
        payload[n-start].update(scopedSelection=True, clouds=[
            dict(scan_layer(align_points(xyz[rest], pose, np.eye(4)), [91, 107, 119]), layer="context"),
            dict(scan_layer(align_points(xyz[keep], pose, np.eye(4)), [255, 102, 61]), diameter=3.5, layer="target")])
    drawn = 0
    for n, item, frame in zip(numbers, payload, frames):
        if "semanticScan" not in item:
            item["semanticScan"] = publish_layers(item["clouds"], len(semantic.frames[n][0]), f"nusc-semantic-{frame.token}")
        drawn += item["semanticScan"]["count"]
        item["clouds"] = [history_packets[n]] if n in history_packets else []
        item["accumulateHistory"] = not item.get("scopedSelection") and not item.get("inspection")
    metadata[2] = ("原始点数 / 显示点数", f"{total:,} / {drawn:,}")
    with metadata_slot:
        scene_metadata(metadata)
    index = numbers.index(target) if target is not None else 0
    initial_index = index if target is not None else state.get("last_query_index", index)
    legend = None
    if semantic.selection:
        legend = [(c, HIGHLIGHT[NAMES.index(c)]) for c in semantic.selection["categories"]]
        if background == "gray":
            legend.append(("背景点", GRAY))
        elif background == "semantic":
            legend.extend((c, tint) for c, tint in zip(NAMES, COLORS) if c not in semantic.selection["categories"])
    if diagnosis:
        legend = list(ERROR_COLORS.items()) + [("背景点", GRAY)]
    if nearest:
        legend = [(f"#{identity}", color) for identity, color in nearest["colors"].items()] + [("背景", "#85909a")]
    with viewer:
        render_replay(payload, times, numbers, f"semantic_replay_{scene}_{start}_{count}", index=index, mode=display_mode,
                      legend=legend, query_scope=scope, initial_index=initial_index,
                      seek_token=seek_token)
    selection_controls(plot_panel, state, semantic, numbers)
    if ready:
        diagnosis_controls(plot_panel, state, matrices, frame_lookup)
    elif directories:
        plot_panel.caption("窗口内各帧预测就绪后，可定位最差帧并高亮漏分与误检。")


def render_sequence_chat(state, analysis, scope, numbers):
    from .frame_chat import complete_chat_turn
    from .sequence_agent import build_sequence_agent

    st.subheader(APP_NAME)
    show_messages(state["messages"])
    if not chat_enabled():
        st.caption("可直接输入类别分割指令。其他问答需配置 GPT。")
    if "last_query_index" in state:
        scene, local = analysis.addresses[numbers[state["last_query_index"]]]
        st.caption(f"上次提问画面 · {scene} · 第 {local} 帧")
    event = replay_question(scope, len(numbers), True, "输入指令或问题…")
    if event:
        number = numbers[event["index"]]
        scene, local = analysis.addresses[number]
        analysis.context.update(scene=scene, frame=local, playback_frame=number, view_mode=event["mode"],
                                last_selection_frame=state.get("last_selection_frame"))
        state["last_query_index"] = event["index"]
        complete_chat_turn(state, event["text"], analysis, build_sequence_agent)
        st.session_state["replay_reply_ack"] = event["id"]
        measurements = [e["result"] for e in analysis.events if e["tool"] == "measure_semantic_distance"]
        if measurements:
            state["messages"][-1]["semantic_distances"] = measurements
        state["events"].extend(analysis.events)
        if analysis.semantic.changed or analysis.diagnosis or analysis.result is not None:
            state.pop("nearest_window", None)
        if analysis.semantic.changed:
            selection = analysis.semantic.selection or {}
            state["last_selection_frame"] = selection.get("frame_number", number) if selection else None
            state["class_filter"] = analysis.semantic.selection
            state.pop("comparison", None)
            if analysis.semantic.selection:
                state["filter_source_pending"] = analysis.semantic.selection["source"]
        if analysis.diagnosis:
            activate(state, analysis.diagnosis)
        elif analysis.semantic.changed or analysis.result is not None:
            state.pop("diagnosis", None)
        if analysis.result is not None and not analysis.diagnosis:
            state["comparison"] = analysis.result
            if analysis.result.get("highlight"):
                state.pop("class_filter", None)
        st.rerun()
    result = state.get("comparison")
    if result and result["frames"]:
        with st.expander(f"逐帧比例 · {result['truth_class']} → {result['predicted_class']}"):
            st.caption("分母为该帧真值类别点数。分母为零的帧不参与排名。")
            dataframe([{"帧号": row["frame"], "误分点": row["misclassified"],
                           "真值类点数": row["truth_points"], "比例 (%)": row["percent"]}
                          for row in result["frames"]], hide_index=True, width="stretch")
    show_tool_log(state["events"])
