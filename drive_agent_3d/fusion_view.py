"""Synchronized nuScenes camera, semantic LiDAR and 3D detection workspace."""

from contextlib import closing, nullcontext
from dataclasses import dataclass
from html import escape
import os
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import streamlit as st

from .i18n import ui_choice
from agents import function_tool

from . import APP_NAME
from .box_cloud import attach_returns
from .chat_layout import show_messages, show_tool_log
from .detection_agent import DetectionQuery, build_detection_agent
from .detection_data import detection_index
from .detection_inference import prediction_path, run_detector
from .frame_chat import complete_chat_turn, conversation
from .fusion_cameras import camera_index, camera_packets
from .general_chat import render_general_chat
from .public_site import api_notice, public_site, chat_enabled
from .lidarseg_view import index_for
from .local_inference import CHECKPOINTS, prediction_directory, run_prediction
from .nuscenes_classes import NAMES, RAW_TO_TRAIN
from .nuscenes_lidarseg import DEFAULT_ROOT, read_frame
from .object_tracking import transform_box, transform_xyz
from .replay_prompt import replay_question
from .replay_view import (
    SEMANTIC_PALETTE,
    box_packet,
    cloud_packet, scan_layer, publish_layers, replay_point_limit,
    replay,
    rgb,
    semantic_rgb,
)
from .segmentation_errors import confusion_matrix, iou_metrics
from .semantic_filter import (
    GRAY,
    HIGHLIGHT,
    SemanticFilter,
    filter_caption,
    filter_tool,
)
from .sequence_view import sample_selection
from .tracking_view import select_detection_model, window_geometry, window_predictions
from .validation_predictions import RUNS, prediction_archive, read_prediction
from .workspace_layout import workspace_panels

TRUTH, ARCHIVE, GPU = "原始标注", "验证集预测", "本机 GPU 推理"


@dataclass(kw_only=True)
class FusionQuery(DetectionQuery):
    semantic: SemanticFilter


def build_fusion_agent(query, model):
    agent = build_detection_agent(query, model)

    @function_tool
    def inspect_segmentation(whole_window: bool = False) -> dict:
        """Get full-resolution semantic class counts and predicted mIoU for the visible scan or selected window."""
        numbers = (
            list(query.semantic.frames) if whole_window else [query.context["frame"]]
        )
        counts = np.zeros(len(NAMES), dtype=np.int64)
        matrices = []
        prediction_source = query.context["segmentation_source"] != TRUTH
        missing = []
        for number in numbers:
            _, truth, pred = query.semantic.frames[number]
            labels = pred if prediction_source else truth
            if labels is None:
                missing.append(number)
                continue
            counts += np.bincount(labels[labels >= 0], minlength=len(NAMES))
            if pred is not None:
                matrices.append(confusion_matrix(truth, pred))
        result = dict(
            source=query.context["segmentation_source"],
            frames=numbers,
            missing_frames=missing,
            point_counts=dict(zip(NAMES, counts.tolist())),
        )
        if matrices and not missing:
            result.update(iou_metrics(sum(matrices)))
        return result

    @function_tool
    async def set_fusion_layers(
        semantic: bool | None = None,
        annotations: bool | None = None,
        predictions: bool | None = None,
    ) -> dict:
        """Show or hide semantic colouring, annotated cuboids or the selected detector's cuboids."""
        changes = {
            key: value
            for key, value in dict(
                semantic=semantic, annotations=annotations, predictions=predictions
            ).items()
            if value is not None
        }
        st.session_state.setdefault("fusion_pending_layers", {}).update(changes)
        return {
            "layer_settings": changes,
            "prediction_ready": query.context["prediction_ready"],
        }

    agent.tools.extend(
        [
            filter_tool(query.semantic, query.context["frame"]),
            inspect_segmentation,
            set_fusion_layers,
        ]
    )
    agent.instructions += (
        " 这是联合感知页，按发送提问瞬间的回放帧回答，在本页执行操作。要求高亮检测对象时用 query_boxes；"
        "要求分割某类点时用 isolate_semantic_points，支持当前帧或整段回放，保留灰色背景。"
        "当前分割来源为预测时使用 prediction；缺帧须说明。切换图层用 set_fusion_layers。"
        "点数与检测框数分别报告。"
        "用户问当前帧原始标注框总数时，annotation_box_count 是该帧读取到的全部标注框数。"
        "指定其他帧或要原始标注按类别统计时，用 query_scene_counts 的 detection_truth。"
        "这两种查询都可在标注图层关闭时完成。"
    )
    return agent


def prepare_predictions(frames, numbers, root, records, source, model, detect, detector):
    directories = {}
    if source == ARCHIVE:
        directories = dict.fromkeys(numbers, prediction_archive(model))
    elif source == GPU:
        for number, frame in zip(numbers, frames):
            directories[number] = prediction_directory(root / frame.scan_path, model)
    segmentation = {
        n: directories[n]
        for n, f in zip(numbers, frames)
        if n in directories and (directories[n] / f"{f.token}_pred.npy").is_file()
    }
    if directories:
        st.sidebar.caption(f"逐点预测　{len(segmentation)} / {len(frames)} 帧")
        missing = [(n, f) for n, f in zip(numbers, frames) if n not in segmentation]
        if source == ARCHIVE and missing:
            st.sidebar.caption("缺少归档的帧显示反射强度。可切换到本机 GPU 推理。")
        if (
            source == GPU
            and missing
            and st.sidebar.button(f"分割剩余 {len(missing)} 帧", key="fusion_run_seg")
        ):
            bar = st.sidebar.progress(0.0)
            for i, (n, f) in enumerate(missing):
                bar.progress(i / len(missing), text=f"正在分割第 {n} 帧")
                scan = root / f.scan_path
                try:
                    run_prediction(
                        scan, f.token, directories[n], scan.stat().st_size // 20, model
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    bar.empty()
                    st.sidebar.error(f"第 {n} 帧分割中断：{exc}")
                    break
                segmentation[n] = directories[n]
            else:
                st.rerun()
    targets = {}
    if detect:
        unavailable = []
        for n, record in zip(numbers, records):
            try:
                targets[n] = prediction_path(record[0], detector)
            except (OSError, ValueError) as exc:
                unavailable.append((n, str(exc)))
        missing = [n for n, target in targets.items() if not target.is_file()]
        st.sidebar.caption(
            f"{detector}　{len(targets) - len(missing)} / {len(numbers)} 帧"
        )
        if unavailable:
            st.sidebar.warning(
                "检测输入或权重缺失，涉及第 "
                + "、".join(str(n) for n, _ in unavailable)
                + f" 帧。{unavailable[0][1]}"
            )
        if missing and st.sidebar.button(
            f"检测剩余 {len(missing)} 帧", key="fusion_run_detect"
        ):
            bar = st.sidebar.progress(0.0)
            for i, n in enumerate(missing):
                bar.progress(i / len(missing), text=f"正在检测第 {n} 帧")
                try:
                    run_detector(records[n - numbers[0]][0], targets[n], detector)
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    bar.empty()
                    st.sidebar.error(f"第 {n} 帧检测中断：{exc}")
                    break
            else:
                st.rerun()
    return segmentation, tuple(
        targets.get(n) if n in targets and targets[n].is_file() else None
        for n in numbers
    )


def semantic_cloud(
    points, truth, pred, pose, intensity, view, number, colour, source, budget, pack=cloud_packet
):
    labels = truth if source == TRUTH else pred
    count = len(points)
    if colour and view.applies_to(number):
        selection = view.selection
        labels = truth if selection["source"] == "truth" else pred
        if labels is not None:
            context, hits = sample_selection(
                view.indices(number), count, budget, selection["background"]
            )
            if selection["background"] == "semantic":
                background = semantic_rgb(labels[context], TRUTH)
            else:
                background = np.broadcast_to(rgb([GRAY])[0], (len(context), 3))
            return [
                dict(
                    pack(transform_xyz(points[context], pose), background),
                    diameter=1.35,
                    opacity=0.55,
                ),
                dict(
                    pack(
                        transform_xyz(points[hits], pose), rgb(HIGHLIGHT)[labels[hits]]
                    ),
                    diameter=3.5,
                ),
            ]
    indices = np.linspace(0, count - 1, min(budget, count), dtype=int)
    if colour and labels is not None:
        tint = semantic_rgb(labels[indices], TRUTH)
    else:
        brightness = np.clip(72 + intensity[indices] * 0.72, 72, 255).astype(np.uint8)
        tint = np.repeat(brightness[:, None], 3, axis=1)
    return [pack(transform_xyz(points[indices], pose), tint)]


def render_fusion():
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    try:
        scenes, names = index_for(root)
        det_index = detection_index(root)
        cam_index = None
        if not public_site():
            with st.spinner("正在准备环视相机标定…"):
                cam_index = camera_index(root)
        scene = ui_choice(st.sidebar.selectbox,
            "驾驶场景",
            list(scenes),
            index=list(scenes).index("scene-0003") if "scene-0003" in scenes else 0,
            key="fusion_scene",
        )
        series = scenes[scene]
        left, right = st.sidebar.columns(2)
        start = ui_choice(left.selectbox,
            "起始帧", range(1, len(series) + 1), key=f"fusion_start_{scene}"
        )
        maximum = len(series) - start + 1
        count = right.number_input(
            "连续帧数",
            1,
            maximum,
            min(maximum, 5),
            key=f"fusion_count_{scene}_{maximum}",
        )
        frames = series[start - 1 : start - 1 + count]
        numbers = list(range(start, start + count))
        tokens = tuple(f.token for f in frames)
        records, poses, times = window_geometry(det_index, root, tokens)
        with closing(sqlite3.connect(det_index)) as db:
            samples = dict(
                db.execute("SELECT token,sample FROM scans WHERE scene=?", (scene,))
            )
            (world_blob,) = db.execute(
                "SELECT mat FROM transforms WHERE token=?", (frames[0].pose_token,)
            ).fetchone()
        world = np.frombuffer(world_blob, dtype="<f8").reshape(4, 4)

        for key, value in st.session_state.pop("fusion_pending_layers", {}).items():
            st.session_state["fusion_" + key] = value
        st.sidebar.subheader("感知图层")
        colour = st.sidebar.toggle("语义着色", True, key="fusion_semantic")
        source = ui_choice(st.sidebar.selectbox,
            "语义来源", [TRUTH, ARCHIVE, GPU], index=1, key="fusion_source"
        )
        model = None
        if source != TRUTH:
            model = ui_choice(st.sidebar.selectbox,
                "分割模型",
                list(RUNS if source == ARCHIVE else CHECKPOINTS),
                key=f"fusion_model_{source}",
            )
        annotated = st.sidebar.checkbox(
            "原始标注框", value=False, key="fusion_annotations"
        )
        detector = select_detection_model()
        detect = st.sidebar.checkbox(
            "模型预测框", value=True, key="fusion_predictions"
        )
        threshold = st.sidebar.slider(
            "最低检测置信度",
            0.05,
            1.0,
            0.30,
            0.05,
            disabled=not detect,
            key="fusion_score",
        )
        directories, files = prepare_predictions(
            frames, numbers, root, records, source, model, detect, detector
        )
        tracks = (
            window_predictions(files, [r[1] for r in records], poses, times)
            if any(files)
            else [[] for _ in frames]
        )
        window = f"{scene}_{start}_{count}"
        state = st.session_state.setdefault("fusion_view_state", {})
        if state.get("window") != window:
            state.clear()
            state["window"] = window
        if state.get("source") != (source, model):
            state.pop("selection", None)
            state["source"] = source, model
        if state.get("detector") != detector:
            if not state.get("focus", "").startswith("G"):
                state.pop("focus", None)
            state["detector"] = detector
        semantic = SemanticFilter({}, selection=state.get("selection"))
        if semantic.selection and st.sidebar.button(
            "清除语义高亮", key="fusion_clear_semantic"
        ):
            state.pop("selection", None)
            semantic.selection = None
        point_limit = replay_point_limit(st.sidebar, "nusc_fusion_density")
        packets, visible_layers = [], []
        with (closing(sqlite3.connect(cam_index)) if cam_index is not None else nullcontext()) as db:
            for i, (f, n, record, pose) in enumerate(
                zip(frames, numbers, records, poses, strict=True)
            ):
                scan, raw = read_frame(root, f, names)
                points = transform_xyz(scan[:, :3], record[1])
                truth = RAW_TO_TRAIN[raw]
                pred = (
                    read_prediction(directories[n], f.token, len(points))
                    if n in directories
                    else None
                )
                semantic.frames[n] = points, truth, pred
                layers = {}
                if annotated:
                    layers["annotation"] = record[2]
                if detect and files[i]:
                    layers["prediction"] = [
                        b for b in tracks[i] if b["score"] >= threshold
                    ]
                visible_layers.append(layers)
                boxes = []
                for layer, objects in layers.items():
                    for obj in objects:
                        box = box_packet(transform_box(obj, pose), source=layer)
                        box.pop("trail", None)
                        box["color"] = "#62d4bf" if layer == "annotation" else "#ffa45e"
                        boxes.append(box)
                budget = min(len(scan), point_limit or len(scan))
                clouds = semantic_cloud(
                    points,
                    truth,
                    pred,
                    pose,
                    scan[:, 3],
                    semantic,
                    n,
                    colour,
                    source,
                    budget, pack=scan_layer,
                )
                mini_clouds = []
                for layer in clouds:
                    step = max(1, (len(layer["points"]) + 2399) // 2400)
                    mini_clouds.append(cloud_packet(layer["points"][::step], layer["colors"][::step]))
                packet = dict(
                    ego=pose[:3, 3].tolist(),
                    forward=pose[:3, 0].tolist(),
                    up=pose[:3, 2].tolist(),
                    clouds=[],
                    miniClouds=mini_clouds,
                    semanticScan=publish_layers(clouds, len(scan), f"nusc-fusion-{f.token}"),
                    boxes=boxes,
                    cameras=camera_packets(db, root, samples[f.token], world) if db is not None else [],
                    timestamp=f.timestamp,
                    pointCount=len(scan),
                    detector=detector,
                    semanticSource=(
                        source
                        if colour and (source == TRUTH or pred is not None)
                        else "反射强度"
                    ),
                    detectionMissing=detect and files[i] is None,
                )
                attach_returns(
                    packet,
                    root,
                    f.token,
                    pose @ record[1],
                    scans=record[0],
                    skip_current=True,
                )
                packets.append(packet)
    except (
        ValueError,
        OSError,
        RuntimeError,
        sqlite3.Error,
        subprocess.TimeoutExpired,
    ) as exc:
        st.error(f"联合感知数据读取失败：{exc}")
        render_general_chat()
        return

    st.html(
        f'<header class="fusion-heading"><h2>{escape(scene)}</h2><span>nuScenes · 第 {start}–{numbers[-1]} 帧 / 共 {len(series)} 帧</span></header>'
    )
    with st.container(key="fusion_workbench"):
        visual, chat = workspace_panels()
    focus = state.get("focus", "")
    if not any(b["id"] == focus for p in packets for b in p["boxes"]):
        focus = state["focus"] = ""
    scope = (
        f"fusion:{window}:{source}:{model}:{detector}:{annotated}:{detect}:{threshold}:{colour}"
    )
    with visual:
        replay(
            packets,
            times,
            numbers,
            f"fusion_player_{window}",
            mode="fusion",
            query_scope=scope,
            index=state.get("index", 0),
            focus=focus,
            seek_token=state.get("seek"),
            legend=list(zip(("忽略", *NAMES), SEMANTIC_PALETTE)) if colour else [],
        )
        if semantic.selection and colour:
            st.caption(filter_caption(semantic.selection))
    with chat:
        st.subheader(APP_NAME)
        st.caption(f"{scene} · {detector}")
        messages = conversation()
        with st.container(key="fusion_conversation"):
            show_messages(messages)
        enabled = chat_enabled()
        if not enabled:
            st.caption(api_notice("配置项目 API 密钥后可使用对话。"))
        event = replay_question(
            scope, count, enabled, "询问画面，或高亮前方最近的车…", show_frame=True
        )
        if event:
            i = event["index"]
            context = dict(
                scene=scene,
                frame=numbers[i],
                window=[start, numbers[-1]],
                view=event["mode"],
                prediction_ready=bool(files[i]),
                annotation_box_count=len(records[i][2]),
                detector=detector,
                score_threshold=threshold,
                segmentation_source=source,
                segmentation_model=model,
                semantic_colouring=colour,
                segmentation_ready=numbers[i] in directories,
            )
            selected = event.get("selection", focus)
            for objects in visible_layers[i].values():
                for obj in objects:
                    if obj["id"] == selected:
                        context["selected_ids"] = [selected]
                        if obj.get("instance_token"):
                            context["instance"] = obj["instance_token"]
            query = FusionQuery(context, visible_layers[i], semantic=semantic)
            complete_chat_turn(
                {"messages": messages}, event["text"], query, build_fusion_agent
            )
            if query.focus is not None:
                state["focus"] = query.focus
            if semantic.changed:
                state["selection"] = semantic.selection
                if semantic.selection:
                    st.session_state.setdefault("fusion_pending_layers", {})[
                        "semantic"
                    ] = True
            if query.focus is not None or semantic.changed:
                target_frame = (
                    (semantic.selection or {}).get("frame_number")
                    if semantic.changed
                    else None
                )
                state.update(
                    index=numbers.index(target_frame) if target_frame in numbers else i,
                    seek=event["id"],
                )
            state["events"] = query.events
            st.session_state["replay_reply_ack"] = event["id"]
            st.rerun()
        show_tool_log(state.get("events", []))
