"""Long semantic playlists. Keep only addresses on the server between batch requests."""

from base64 import b64encode
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import sqlite3

import numpy as np
import streamlit as st

from . import waymo_data as wm, nuscenes_classes as nu
from .general_chat import render_general_chat
from .i18n import language, ui_choice, tr
from .nuscenes_lidarseg import read_frame
from .replay_view import _player, quantize_cloud, rgb, semantic_rgb, replay_point_limit
from .scene_playlist import pick_scenes, scene_title
from .seg_eval.study import require_access
from .spatial_query import ego_coordinates
from .validation_predictions import read_prediction
from .vehicle_view import camera_command
from .workspace_layout import workspace_panels, divider, scene_metadata

ALL = "全部场景连播"
CUSTOM = "自选场景连播"
BATCH = 4


def view_mode(field, key):
    """Keep the original per-scene clip editor and its agent commands available."""
    options = ["单帧", "连续多帧", ALL, CUSTOM, "多场景连播"]
    extra = (
        {ALL: "All scenes", CUSTOM: "Selected scenes", "多场景连播": "Multi-scene clips"}
        if language() == "en"
        else {}
    )
    return ui_choice(
        field.selectbox,
        "展示方式",
        options,
        format_func=lambda name: extra.get(name, name),
        key=key,
    )


@dataclass(frozen=True)
class Timeline:
    scenes: tuple
    offsets: tuple
    start: int
    delays: str
    duration_s: float

    @classmethod
    def build(cls, files, selected, waymo):
        # Use the acquisition clock inside recordings. Each cut takes one nominal step.
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate scenes")
        offsets = [0]
        deltas = []
        for name in selected:
            paths = files[name]
            if not paths:
                raise ValueError("Empty recording")
            previous = None
            for frame in paths:
                stamp = int(frame.name) if waymo else frame.timestamp
                delta = stamp - previous if previous is not None else 500000
                if delta <= 0 or delta > 4294967295:
                    raise ValueError("Invalid sensor timestamp")
                deltas.append(delta)
                previous = stamp
            offsets.append(len(deltas))
        if not deltas:
            raise ValueError("Empty playlist")
        deltas[0] = 0
        return cls(
            tuple(selected),
            tuple(offsets),
            0 if waymo else 1,
            b64encode(np.asarray(deltas, dtype="<u4").tobytes()).decode("ascii"),
            sum(deltas) / 1_000_000,
        )

    def __len__(self):
        return self.offsets[-1]

    def address(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("Playback position out of range")
        i = bisect_right(self.offsets, index) - 1
        return self.scenes[i], index - self.offsets[i] + self.start

    def position(self, name, native):
        i = self.scenes.index(name)
        index = self.offsets[i] + native - self.start
        if index < self.offsets[i] or index >= self.offsets[i + 1]:
            raise IndexError("Invalid scene-local scan")
        return index

    def manifest(self):
        return dict(
            scenes=[scene_title(name) for name in self.scenes],
            offsets=self.offsets,
            first=self.start,
            delays=self.delays,
        )


@st.cache_resource(show_spinner=False, ttl=180, max_entries=5)
def waymo_index(split_dir, names):
    # No arrays, packet bytes or access tokens in the shared cache.
    files = {name: tuple(wm.scans(split_dir / name)) for name in names}
    files = {name: paths for name, paths in files.items() if paths}
    paths = [p for seq in files.values() for p in seq]
    return (
        files,
        bool(paths) and all((p / "segment.npy").is_file() for p in paths),
        wm.available_models(paths),
    )


def encode(xyz, tint, mask, limit):
    """Keep every highlighted point; any optional preview cap applies to context first."""
    raw = len(xyz)
    groups = []
    if mask is not None:
        bg, fg = np.flatnonzero(~mask), np.flatnonzero(mask)
        if limit and raw > limit:
            bg = bg[np.linspace(0, len(bg), max(0, limit - len(fg)), endpoint=False, dtype=int)]
        order = np.concatenate((bg, fg))
        xyz = xyz[order]
        tint = tint[order]
        tint[: len(bg)] = [130, 144, 153]
        groups = [
            dict(first=0, count=len(bg), opacity=0.5, diameter=1.35, layer="context"),
            dict(first=len(bg), count=len(fg), diameter=3.5, layer="target"),
        ]
    else:
        if limit and raw > limit:
            idx = np.linspace(0, raw, limit, endpoint=False, dtype=int)
            xyz, tint = xyz[idx], tint[idx]
        groups = [dict(first=0, count=len(xyz), diameter=1.65)]
    return encode_display_points(xyz, tint, groups, raw)


def encode_display_points(xyz, colors, groups, raw_count):
    """Pack one scan and its matched colors for the client buffer window."""
    packed, origin, step = quantize_cloud(xyz)
    binary = packed.tobytes() + np.ascontiguousarray(colors, dtype=np.uint8).tobytes()
    return dict(
        origin=origin.tolist(),
        step=step,
        count=len(xyz),
        rawCount=raw_count,
        groups=groups,
        bytes=b64encode(binary).decode("ascii"),
    )


def request_range(event, key, initial, count):
    """Only accept positions in this server-selected playlist. Clients cannot supply paths."""
    if isinstance(event, dict) and event.get("scope") == key:
        start = event.get("start")
        if type(start) is int and 0 <= start < count:
            return range(start, min(start + BATCH, count))
    return range(initial, min(initial + BATCH, count))


@st.fragment
def player(
    ds, timeline, source, scope, initial, legend, *,
    fusion_meta=None, layer_revision=None, focus="", seek=None,
):
    # The normal, paired and shared sites all transport data inside the active
    # WebSocket. A new batch cannot be fetched after revocation.
    require_access(ds)
    key = "scene_stream_" + scope
    event = st.session_state.get(key)
    indices = request_range(event, scope, initial, len(timeline))
    batch = []
    for i in indices:
        name, n = timeline.address(i)
        try:
            packet = source(name, n)
        except (OSError, KeyError, IndexError, ValueError, sqlite3.Error):
            packet = dict(unavailable=True)
        batch.append(dict(i=i, **packet))
    with st.container(key="drive_scene_resize", gap=None):
        with st.container(key="drive_replay_surface", height=400, border=False):
            _player(
                key=key,
                default=None,
                dataset=ds,
                stream=dict(scope=scope, batch=batch, layerRevision=layer_revision, **timeline.manifest()),
                fusion=bool(fusion_meta),
                fusionMeta=fusion_meta,
                seekToken=seek,
                index=initial,
                queryScope=scope,
                legend=legend,
                cameraCommand=camera_command(),
                questionAck=st.session_state.get("replay_reply_ack"),
                focus=focus,
                focusIds=[],
                sync=False,
            )
        divider("scene")


def render_stream(
    ds,
    mode,
    names,
    scene_field,
    cursor_field,
    *,
    split_dir=None,
    scenes=None,
    root=None,
    raw_names=None,
    archive=None,
    model=None,
    live=False,
):
    require_access(ds)
    en = language() == "en"
    t = lambda zh, eng: eng if en else zh
    waymo = ds == "waymo"
    prefix = (
        "waymo_stream_" + split_dir.name if waymo else "nu_stream_" + str(live) + "_" + str(model)
    )
    selected = list(names) if mode == ALL else pick_scenes(list(names), prefix + "_pick", en)
    if not selected:
        return
    panel = st.sidebar.container(key="seg_layers_waymo" if waymo else "seg_layers_stream")
    if waymo:
        with st.spinner(t("读取场景目录…", "Indexing scenes…")):
            files, tagged, models = waymo_index(split_dir, tuple(selected))
        selected = [n for n in selected if n in files]
        if not selected:
            st.info(t("没有有效扫描帧。", "No scans available."))
            return
        sources = (["原始标注"] if tagged else []) + ["原始反射强度", *models]
        classes, palette = wm.NAMES, wm.COLORS
    else:
        files = scenes
        classes, palette = nu.NAMES, nu.COLORS
        sources = (["模型预测", "误分点"] if archive else []) + ["语义真值", "原始反射强度"]
        if live:
            sources += ["模型预测", "误分点"]
            panel.caption(
                t(
                    "长序列只读取已完成的预测。缺少预测的帧会标明并跳过。",
                    "Long playback uses cached predictions. Missing scans are marked and skipped.",
                )
            )
    timeline = Timeline.build(files, selected, waymo)
    first = scene_field.selectbox(
        t("起播场景", "Start scene"), selected, key=prefix + "_first", format_func=scene_title
    )
    native = cursor_field.number_input(
        t("场景内起播帧", "First native frame"),
        min_value=timeline.start,
        max_value=timeline.start + len(files[first]) - 1,
        step=1,
        key=prefix + "_start_" + first,
    )
    initial = timeline.position(first, native)
    source = ui_choice(panel.selectbox, "点云着色", sources, key=prefix + "_source")
    intensity = source == "原始反射强度"
    marked = (
        panel.multiselect(t("高亮类别", "Highlight classes"), classes, key=prefix + "_focus")
        if not intensity
        else []
    )
    ids = [classes.index(c) for c in marked]
    limit = replay_point_limit(panel, prefix + "_density")
    colors = rgb(["#8997a3", *palette])
    legend = [] if intensity else list(zip(classes, palette))
    if source == "误分点":
        legend = [(t("误分", "Errors"), "#e89a69"), (t("背景", "Context"), "#829099")]

    def packet(name, n):
        f = files[name][n - timeline.start]
        if waymo:
            xyz, truth, _ = wm.read_frame(f)
            labels = wm.prediction(f, source, len(xyz)) if source in models else truth
            if not intensity and labels is None:
                raise FileNotFoundError("Missing semantic labels")
            tint = wm.intensity_colors(f, len(xyz)) if intensity else colors[labels.astype(int) + 1]
        else:
            points, raw = read_frame(root, f, raw_names)
            xyz = ego_coordinates(root, f, points).astype(np.float32)
            truth = nu.RAW_TO_TRAIN[raw]
            labels = truth
            if source in ("模型预测", "误分点"):
                directory = archive
                if live:
                    from .local_inference import prediction_directory

                    directory = prediction_directory(root / f.scan_path, model)
                labels = read_prediction(directory, f.token, len(points))
            tint = semantic_rgb(points[:, 3] if intensity else labels, source)
        mask = np.isin(labels, ids) if ids else None
        if source == "误分点":
            mask = (truth >= 0) & (truth != labels)
            if ids:
                mask &= np.isin(truth, ids)
            tint[mask] = [232, 154, 105]
        return encode(xyz, tint, mask, limit)

    scope = sha256(
        repr((prefix, selected, timeline.offsets, source, marked, limit)).encode()
    ).hexdigest()[:24]
    scene_metadata(
        [
            (t("场景", "Scenes"), str(len(selected))),
            (t("连播序号", "Positions"), f"1–{len(timeline):,}"),
            (t("坐标系", "Coordinates"), t("当前帧自车", "Frame-local ego")),
            (t("来源", "Source"), tr(source)),
        ]
    )
    visual, chat = workspace_panels()
    with visual:
        player(ds, timeline, packet, scope, initial, legend)
        st.caption(
            t(
                "拖动时间轴或用播放栏切换场景。跨场景直接切换，各场景保留原始帧号。",
                "Scrub or jump to a scene. Recordings use separate coordinates and keep their native scan IDs.",
            )
        )
    with chat:

        def frame_context(position):
            name, n = timeline.address(position - 1)
            return {"提问时场景": name, "场景内帧号": n}

        render_general_chat(
            {
                "数据源": "Waymo" if waymo else "nuScenes",
                "页面": "语义分割",
                "场景数": len(selected),
                "总帧数": len(timeline),
                "着色": source,
                "分割模型": model or source,
                "高亮类别": marked,
            },
            replay_scope=scope,
            numbers=range(1, len(timeline) + 1),
            frame_context=frame_context,
        )
    if waymo:
        from .waymo_device import view_state

        st.session_state["_waymo_last_view"] = view_state(st.session_state)
