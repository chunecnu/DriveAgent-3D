"""Stream matched nuScenes DetSeg frames across independent recordings."""

from collections.abc import Mapping
from contextlib import closing
from functools import cache
from hashlib import sha256
from html import escape
import sqlite3

import numpy as np
import streamlit as st

from . import APP_NAME, joint_archive
from .chat_layout import show_messages, show_tool_log
from .detection_data import ego_annotations, scan_data
from .frame_chat import complete_chat_turn, conversation
from .fusion_view import (
    JOINT_BOX_STYLES,
    FusionQuery,
    archived_joint_lidar,
    build_fusion_agent,
    filter_detection_classes,
    fusion_box,
    fusion_layers,
    joint_box_legend,
    joint_detection_classes,
    joint_summary,
    semantic_cloud,
)
from .i18n import language, tr, ui_choice
from .nuscenes_classes import NAMES, RAW_TO_TRAIN
from .object_tracking import transform_xyz
from .public_site import api_notice, chat_enabled
from .replay_prompt import replay_question
from .replay_view import SEMANTIC_PALETTE, merge_scan_layers, replay_point_limit, scan_layer
from .scene_playlist import pick_scenes
from .scene_stream import ALL, Timeline, encode_display_points, player
from .semantic_filter import SemanticFilter, filter_caption
from .workspace_layout import scene_metadata, workspace_panels


class SceneSemanticFrames(Mapping):
    """Read at most the question's scene, on demand from semantic tools."""

    def __init__(self, length, read):
        self.numbers = range(1, length + 1)
        self.read = cache(read)

    def __getitem__(self, number):
        if number not in self.numbers:
            raise KeyError(number)
        return self.read(number)

    def __iter__(self):
        return iter(self.numbers)

    def __len__(self):
        return len(self.numbers)


def render_joint_playlist(root, folder, revision, names, scenes, det_index, joint_db, report, mode, examples):
    en = language() == "en"
    scene_names = list(scenes)
    example_scene = examples.get("典型案例", (scene_names[0], 1))[0]
    first_example = scene_names.index(example_scene)
    with st.sidebar.container(key="fusion_playlist"):
        selected = scene_names if mode == ALL else pick_scenes(
            scene_names, "fusion_playlist_scenes", en, default=scene_names[first_example:first_example + 3],
        )
        if not selected:
            return
        timeline = Timeline.build(scenes, selected, waymo=False)
        first = ui_choice(st.selectbox, "起播场景", selected, key="fusion_playlist_first")
        first_frame = ui_choice(
            st.selectbox, "场景内起播帧", range(1, len(scenes[first]) + 1),
            key="fusion_playlist_frame_" + first,
        )
    initial = timeline.position(first, first_frame)
    colour, annotated, detect, threshold = fusion_layers()
    categories = joint_detection_classes()
    limit = replay_point_limit(st.sidebar, "nusc_fusion_density")

    scope = "joint-" + sha256(repr((folder, revision, root, timeline.scenes)).encode()).hexdigest()[:24]
    state = st.session_state.setdefault("fusion_playlist_state", {})
    if state.get("scope") != scope:
        state.clear()
        state["scope"] = scope

    if state.get("selection") and st.sidebar.button("清除语义高亮", key="fusion_playlist_clear"):
        state.pop("selection")
        state.pop("selection_scene", None)

    source = joint_archive.SOURCE
    layer_revision = sha256(repr((
        colour, annotated, detect, threshold, limit, sorted(categories),
        state.get("selection_scene"), state.get("selection"),
    )).encode()).hexdigest()[:24]
    selection = state.get("selection")
    selection_scene = state.get("selection_scene")
    identity = np.eye(4)
    legend = list(zip(("忽略", *NAMES), SEMANTIC_PALETTE)) if colour else []
    metadata = dict(
        detector=joint_archive.MODEL,
        semanticSource=source if colour else "反射强度",
        boxLegend=joint_box_legend(categories, annotated, detect),
        hasBoxes=annotated or detect,
    )

    def frame_geometry(frame, need_gt):
        with closing(joint_archive.read_only(det_index)) as db:
            _, sensor, ego, sample = scan_data(db, root, frame.token, 1)
            gt = ego_annotations(db, sample, ego) if need_gt else []
        return sensor, ego, sample, gt

    def read_semantics(frame, sensor):
        scan, raw, pred = archived_joint_lidar(root, frame, folder, revision, names)
        return (transform_xyz(scan[:, :3], sensor), RAW_TO_TRAIN[raw], pred), scan[:, 3]

    def visible_boxes(sample, ego, number, gt):
        layers = {}
        if annotated:
            layers["annotation"] = gt
        if detect:
            with closing(joint_archive.read_only(joint_db)) as db:
                layers["prediction"] = joint_archive.frame_boxes(db, sample, ego, number, threshold)
        return filter_detection_classes(layers, categories)

    def packet(scene, native):
        frame = scenes[scene][native - 1]
        sensor, ego, sample, gt = frame_geometry(frame, annotated)
        (xyz, truth, pred), intensity = read_semantics(frame, sensor)
        boxes = visible_boxes(sample, ego, timeline.position(scene, native) + 1, gt)
        semantic = SemanticFilter(
            {native: (xyz, truth, pred)}, selection=selection if scene == selection_scene else None,
        )
        clouds = semantic_cloud(
            xyz, truth, pred, identity, intensity, semantic, native, colour, source,
            min(len(xyz), limit or len(xyz)), pack=scan_layer,
        )
        positions, tint, groups = merge_scan_layers(clouds)
        return dict(
            **encode_display_points(positions, tint, groups, len(xyz)),
            fusionFrame=dict(
                boxes=[fusion_box(obj, layer, joint=True)
                       for layer, objects in boxes.items() for obj in objects],
                pointCount=len(xyz),
            ),
        )

    duration = int(round(timeline.duration_s))
    label = f"{duration // 3600}:{duration // 60 % 60:02d}:{duration % 60:02d}" if duration >= 3600 else (
        f"{duration // 60}:{duration % 60:02d}"
    )
    st.html(f'<header class="fusion-heading"><h2>{escape(tr(mode))}</h2></header>')
    scene_metadata([
        (tr("场景"), str(len(timeline.scenes))),
        (tr("关键帧"), f"{len(timeline):,}"),
        (tr("时长"), label),
    ])
    joint_summary(report)
    with st.container(key="fusion_workbench"):
        visual, chat = workspace_panels()
    with visual:
        player(
            "nuscenes", timeline, packet, scope, initial, legend,
            fusion_meta=metadata, layer_revision=layer_revision,
            focus=state.get("focus", ""), seek=state.get("seek"),
        )
        if selection and colour:
            st.caption(f"{selection_scene} · {filter_caption(selection)}")
    with chat:
        st.subheader(APP_NAME)
        messages = conversation()
        with st.container(key="fusion_conversation"):
            show_messages(messages)
        enabled = chat_enabled()
        if not enabled:
            st.caption(api_notice("配置项目 API 密钥后可使用对话。"))
        event = replay_question(
            scope, len(timeline), enabled, "询问画面，或高亮前方最近的车…", show_frame=True,
        )
        if event:
            index = event["index"]
            scene, number = timeline.address(index)
            series = scenes[scene]
            context = {
                "数据源": "nuScenes", "scene": scene, "frame": number,
                "场景内帧号": number, "连播序号": index + 1, "window": [1, len(series)],
                "view": event["mode"], "prediction_ready": True,
                "detector": joint_archive.MODEL, "score_threshold": threshold,
                "segmentation_source": source, "segmentation_model": joint_archive.MODEL,
                "semantic_colouring": colour, "segmentation_ready": True,
                "可见检测类别": sorted(categories or JOINT_BOX_STYLES),
            }
            try:
                sensor, ego, sample, gt = frame_geometry(series[number - 1], need_gt=True)
                context["annotation_box_count"] = len(gt)
                layers = visible_boxes(sample, ego, index + 1, gt)
            except (OSError, KeyError, ValueError, sqlite3.Error):
                messages.extend([
                    {"role": "user", "content": event["text"], "page": context},
                    {"role": "assistant", "content": (
                        "The selected frame could not be read." if en else "提问时选中的帧无法读取。"
                    )},
                ])
            else:
                selected_id = event.get("selection")
                for objects in layers.values():
                    for obj in objects:
                        if obj["id"] == selected_id:
                            context["selected_ids"] = [selected_id]
                            if obj.get("instance_token"):
                                context["instance"] = obj["instance_token"]

                def read(native):
                    frame = series[native - 1]
                    calibration = sensor if native == number else frame_geometry(frame, need_gt=False)[0]
                    return read_semantics(frame, calibration)[0]

                semantic = SemanticFilter(
                    SceneSemanticFrames(len(series), read),
                    selection=selection if scene == selection_scene else None,
                )
                query = FusionQuery(context, layers, semantic=semantic)
                complete_chat_turn({"messages": messages}, event["text"], query, build_fusion_agent)
                if query.focus is not None:
                    state["focus"] = query.focus
                if semantic.changed:
                    state.update(selection=semantic.selection, selection_scene=scene)
                    if semantic.selection:
                        st.session_state.setdefault("fusion_pending_layers", {})["semantic"] = True
                if query.focus is not None or semantic.changed:
                    target = (semantic.selection or {}).get("frame_number") if semantic.changed else None
                    state["seek"] = {
                        "index": timeline.position(scene, target or number), "revision": event["id"],
                    }
                state["events"] = query.events
            st.session_state["replay_reply_ack"] = event["id"]
            st.rerun()
        show_tool_log(state.get("events", []))
