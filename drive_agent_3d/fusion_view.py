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

from .i18n import language, tr, ui_choice
from agents import function_tool

from . import APP_NAME, joint_archive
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
from .scene_stream import ALL, CUSTOM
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
SEPARATE_MODELS = "独立分割与检测模型"
JOINT_ROUTE = "litept-detseg"
SINGLE_SCENE = "单场景"
PLAYBACK_ROUTES = {SINGLE_SCENE: "single", CUSTOM: "selected", ALL: "all"}
JOINT_BOX_STYLES = {
    "car": ("汽车", "#79b8ff"),
    "truck": ("卡车", "#e9c36f"),
    "bus": ("公交车", "#be9df4"),
    "trailer": ("挂车", "#8ed5a1"),
    "construction_vehicle": ("工程车辆", "#aebdcc"),
    "pedestrian": ("行人", "#ff8b86"),
    "motorcycle": ("摩托车", "#e689cb"),
    "bicycle": ("自行车", "#57d4cf"),
    "traffic_cone": ("交通锥", "#ee9c61"),
    "barrier": ("护栏", "#c4d17a"),
}
JOINT_GT_TINT = "#b7cbd0"
REPORT_CASES = {
    "typical.png": "典型案例",
    "detection_errors.png": "检测失效帧",
    "segmentation_errors.png": "分割失效帧",
}


@st.cache_resource(show_spinner=False, max_entries=3)
def indexed_joint_archive(folder, revision, det_index, _scenes):
    report = joint_archive.archive_report(folder)
    predictions = joint_archive.index_detection(folder, revision, report)
    scenes = joint_archive.joint_scenes(folder, predictions, det_index, _scenes, report)
    return report, predictions, scenes


@st.cache_data(show_spinner=False, max_entries=48)
def archived_joint_lidar(root, frame, folder, revision, _names):
    scan, raw = read_frame(root, frame, _names)
    return scan, raw, joint_archive.read_labels(folder, frame.token, len(scan))


def report_examples(scenes, report):
    positions = {f.token: (scene, number) for scene, frames in scenes.items()
                 for number, f in enumerate(frames, 1)}
    return {REPORT_CASES[row["file"]]: positions[row["lidar_token"]]
            for row in report.get("cases", [])
            if row.get("file") in REPORT_CASES and row.get("lidar_token") in positions}


def fusion_window(scenes, joint=False, examples=None):
    suffix = "_detseg" if joint else ""
    scene_key = "fusion_scene" + suffix
    default_scene = "scene-0003" if "scene-0003" in scenes else next(iter(scenes))
    default_scene, default_frame = (examples or {}).get("典型案例", (default_scene, 1))
    if examples:
        def apply_example():
            choice = st.session_state.fusion_report_case
            if choice in examples:
                target_scene, target_frame = examples[choice]
                st.session_state[scene_key] = target_scene
                st.session_state[f"fusion_start_{target_scene}{suffix}"] = target_frame
            st.session_state.fusion_report_case = "手动选择场景与帧"

        ui_choice(st.sidebar.selectbox, "报告示例", ["手动选择场景与帧", *examples],
                  key="fusion_report_case", on_change=apply_example)

    scene = ui_choice(st.sidebar.selectbox, "驾驶场景", list(scenes),
                      index=list(scenes).index(default_scene), key=scene_key)
    series = scenes[scene]
    left, right = st.sidebar.columns(2)
    start = ui_choice(left.selectbox, "起始帧", range(1, len(series) + 1),
                      index=default_frame - 1 if scene == default_scene else 0,
                      key=f"fusion_start_{scene}{suffix}")
    maximum = len(series) - start + 1
    count = right.number_input("连续帧数", 1, maximum, min(maximum, 12 if joint else 5),
                               key=f"fusion_count_{scene}_{maximum}{suffix}")
    return scene, series, start, count


def fusion_layers():
    for key, value in st.session_state.pop("fusion_pending_layers", {}).items():
        st.session_state["fusion_" + key] = value
    st.sidebar.subheader("感知图层")
    colour = st.sidebar.toggle("语义着色", True, key="fusion_semantic")
    annotated = st.sidebar.checkbox("原始标注框", value=False, key="fusion_annotations")
    detect = st.sidebar.checkbox("模型预测框", value=True, key="fusion_predictions")
    threshold = st.sidebar.slider(
        "最低检测置信度", 0.05, 1.0, 0.30, 0.05, disabled=not detect, key="fusion_score"
    )
    return colour, annotated, detect, threshold


def joint_summary(report):
    st.caption(
        f"{joint_archive.MODEL} · nuScenes val · {report['samples']:,} "
        + tr("关键帧") + f" · {tr('单帧 LiDAR')} · {tr('无 TTA')}"
    )
    st.html(
        '<div class="joint-metrics">'
        + "　·　".join(f'{name} <strong>{report[name]:.2%}</strong>' for name in ("mIoU", "mAP", "NDS"))
        + "</div>"
    )


def joint_detection_classes():
    return frozenset(ui_choice(
        st.sidebar.multiselect, "检测类别", list(JOINT_BOX_STYLES),
        format_func=lambda name: name.replace("_", " ") if language() == "en" else JOINT_BOX_STYLES[name][0],
        placeholder=tr("全部检测类别"), help=tr("清空选择时显示全部类别。筛选适用于预测框和人工标注框。"),
        key="fusion_detection_classes",
    ))


def filter_detection_classes(layers, selected):
    if not selected:
        return layers
    return {layer: [obj for obj in objects if obj["name"] in selected]
            for layer, objects in layers.items()}


def joint_box_legend(selected, annotated, detect):
    legend = [
        dict(name=name, label=label, color=tint)
        for name, (label, tint) in JOINT_BOX_STYLES.items()
        if detect and (not selected or name in selected)
    ]
    if annotated:
        legend.append(dict(name="Ground truth", label="人工标注框", color=JOINT_GT_TINT, dashed=True))
    return legend


def fusion_box(obj, layer, *, joint, pose=None):
    display = transform_box(obj, pose) if pose is not None else obj
    packet = box_packet({"history": [], **display}, source=layer)
    packet.pop("trail", None)
    if joint:
        label, tint = JOINT_BOX_STYLES[packet["name"]]
        packet["label"] = label
        if layer == "prediction":
            packet.update(score=obj["score"], color=tint)
        else:
            packet.update(color=JOINT_GT_TINT, dashed=True)
    else:
        packet["color"] = "#62d4bf" if layer == "annotation" else "#ffa45e"
    return packet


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
    if "连播序号" in query.context:
        agent.instructions += (
            "正在跨场景连播。按用户发送问题时的场景和场景内帧号回答。"
            "本页的整段语义统计和高亮只覆盖提问所在场景，检测框查询只覆盖当前帧。"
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
            st.sidebar.caption("缺少归档的帧显示反射强度。" if public_site() else "缺少归档的帧显示反射强度。可切换到本机 GPU 推理。")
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
        if missing and not public_site() and st.sidebar.button(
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
        folder = joint_archive.archive_path()
        wants_joint = st.query_params.get("fusion_model") == JOINT_ROUTE
        joint = folder is not None and ui_choice(
            st.sidebar.selectbox, "感知模型配置", [SEPARATE_MODELS, joint_archive.MODEL],
            index=int(wants_joint), key="fusion_pipeline",
        ) == joint_archive.MODEL
        report = joint_db = revision = None
        examples = None
        if joint:
            if not wants_joint:
                st.query_params["fusion_model"] = JOINT_ROUTE
            revision = joint_archive.archive_revision(folder)
            with st.spinner("正在核对联合模型的检测与分割归档…"):
                report, joint_db, scenes = indexed_joint_archive(folder, revision, det_index, scenes)
            examples = report_examples(scenes, report)
            modes = list(PLAYBACK_ROUTES)
            requested = st.query_params.get("fusion_playback", "single")
            routes = list(PLAYBACK_ROUTES.values())
            mode = ui_choice(
                st.sidebar.selectbox, "播放范围", modes,
                index=routes.index(requested) if requested in routes else 0,
                key="fusion_playback_mode",
            )
            route = PLAYBACK_ROUTES[mode]
            if route != requested:
                st.query_params["fusion_playback"] = route
            if mode != SINGLE_SCENE:
                from .fusion_playlist import render_joint_playlist

                render_joint_playlist(root, folder, revision, names, scenes, det_index,
                                      joint_db, report, mode, examples)
                return
        elif wants_joint and folder is not None:
            del st.query_params["fusion_model"]

        cam_index = None
        if not joint and not public_site():
            with st.spinner("正在准备环视相机标定…"):
                cam_index = camera_index(root)
        scene, series, start, count = fusion_window(scenes, joint, examples)
        frames = series[start - 1 : start - 1 + count]
        numbers = list(range(start, start + count))
        tokens = tuple(f.token for f in frames)
        records, poses, times = window_geometry(det_index, root, tokens, scan_limit=1 if joint else 10)
        with closing(sqlite3.connect(det_index)) as db:
            samples = dict(
                db.execute("SELECT token,sample FROM scans WHERE scene=?", (scene,))
            )
            (world_blob,) = db.execute(
                "SELECT mat FROM transforms WHERE token=?", (frames[0].pose_token,)
            ).fetchone()
        world = np.frombuffer(world_blob, dtype="<f8").reshape(4, 4)

        if joint:
            source, model = joint_archive.SOURCE, joint_archive.MODEL
            detector = joint_archive.MODEL
        else:
            source = ui_choice(st.sidebar.selectbox,
                "语义来源", [TRUTH, ARCHIVE] if public_site() else [TRUTH, ARCHIVE, GPU], index=1, key="fusion_source"
            )
            model = None
            if source != TRUTH:
                model = ui_choice(st.sidebar.selectbox,
                    "分割模型",
                    list(RUNS if source == ARCHIVE else CHECKPOINTS),
                    key=f"fusion_model_{source}",
                )
            detector = select_detection_model()
        colour, annotated, detect, threshold = fusion_layers()
        if joint:
            # The validated archive contains both outputs. Keep the raw prediction
            # boxes frame-local; an identifier here refers only to a displayed box.
            directories, files = {}, ()
            if detect:
                with closing(joint_archive.read_only(joint_db)) as db:
                    tracks = [
                        joint_archive.frame_boxes(db, samples[f.token], world @ pose, n, threshold)
                        for f, pose, n in zip(frames, poses, numbers, strict=True)
                    ]
            else:
                tracks = [[] for _ in frames]
        else:
            directories, files = prepare_predictions(
                frames, numbers, root, records, source, model, detect, detector
            )
            tracks = (
                window_predictions(files, [r[1] for r in records], poses, times)
                if any(files)
                else [[] for _ in frames]
            )
        window = f"{scene}_{start}_{count}"
        if joint:
            window += f"_{revision}"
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
        selected_classes = joint_detection_classes() if joint else frozenset()
        point_limit = replay_point_limit(st.sidebar, "nusc_fusion_density")
        packets, visible_layers = [], []
        with (closing(sqlite3.connect(cam_index)) if cam_index is not None else nullcontext()) as db:
            for i, (f, n, record, pose) in enumerate(
                zip(frames, numbers, records, poses, strict=True)
            ):
                if joint:
                    scan, raw, pred = archived_joint_lidar(root, f, folder, revision, names)
                else:
                    scan, raw = read_frame(root, f, names)
                    pred = (
                        read_prediction(directories[n], f.token, len(scan))
                        if n in directories
                        else None
                    )
                points = transform_xyz(scan[:, :3], record[1])
                truth = RAW_TO_TRAIN[raw]
                semantic.frames[n] = points, truth, pred
                layers = {}
                if annotated:
                    layers["annotation"] = record[2]
                if detect and (joint or files[i]):
                    layers["prediction"] = [
                        b for b in tracks[i] if b["score"] >= threshold
                    ]
                layers = filter_detection_classes(layers, selected_classes)
                visible_layers.append(layers)
                boxes = [
                    fusion_box(obj, layer, joint=joint, pose=pose)
                    for layer, objects in layers.items() for obj in objects
                ]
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
                    showBoxScores=joint,
                    semanticSource=(
                        source
                        if colour and (source == TRUTH or pred is not None)
                        else "反射强度"
                    ),
                    detectionMissing=detect and not joint and files[i] is None,
                )
                if joint and i == 0:
                    packet["boxLegend"] = joint_box_legend(selected_classes, annotated, detect)
                if not joint:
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
        KeyError,
        sqlite3.Error,
        subprocess.TimeoutExpired,
    ) as exc:
        st.error(f"联合感知数据读取失败：{exc}")
        render_general_chat()
        return

    st.html(
        f'<header class="fusion-heading"><h2>{escape(scene)}</h2><span>nuScenes · 第 {start}–{numbers[-1]} 帧 / 共 {len(series)} 帧</span></header>'
    )
    if joint:
        joint_summary(report)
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
                prediction_ready=joint or bool(files[i]),
                annotation_box_count=len(records[i][2]),
                detector=detector,
                score_threshold=threshold,
                segmentation_source=source,
                segmentation_model=model,
                semantic_colouring=colour,
                segmentation_ready=joint or numbers[i] in directories,
            )
            if joint:
                context.update(
                    {"数据源": "nuScenes", "归档轮次": report["checkpoint_epoch"],
                     "归档验证帧数": report["samples"], "单帧LiDAR": True, "TTA": False,
                     "可见检测类别": sorted(selected_classes or JOINT_BOX_STYLES)}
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
