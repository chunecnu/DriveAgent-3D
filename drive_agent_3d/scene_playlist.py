"""Select scene clips and map recording coordinates and time to a playback timeline."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json

import numpy as np
import streamlit as st

from .i18n import ui_choice

from .nuscenes_lidarseg import VERSION


@dataclass(frozen=True)
class Clip:
    name: str
    first: int
    last: int

    def __len__(self):
        return self.last - self.first + 1


def choose_clips(first_scene, lengths, key, sidebar=None):
    sidebar = st.sidebar if sidebar is None else sidebar
    choices = list(lengths)
    index = choices.index(first_scene)
    others = ui_choice(sidebar.multiselect, "后续场景（按选择顺序）", [s for s in choices if s != first_scene],
                                    default=choices[index+1:index+2], key=f"{key}_next_{first_scene}")
    clips = []
    with sidebar.expander("各场景帧范围"):
        for scene in [first_scene, *others]:
            total = lengths[scene]
            first, last = (1, 1) if total == 1 else st.slider(
                scene, 1, total, (1, total), key=f"{key}_range_{scene}")
            clips.append(Clip(scene, first, last))
    return clips


def playlist_key(clips):
    return sha256(repr(clips).encode()).hexdigest()[:20]


def frame_addresses(clips):
    return [(c.name, n) for c in clips for n in range(c.first, c.last + 1)]


@st.cache_data(show_spinner=False)
def scene_logs(root):
    rows = json.loads((root / VERSION / "scene.json").read_text())
    return {row["name"]: row["log_token"] for row in rows}


def relative_poses(poses, logs):
    """Use the first selected ego pose for each independent recording."""
    refs = {}
    return np.stack([np.linalg.solve(refs.setdefault(log, pose), pose)
                     for log, pose in zip(logs, poses, strict=True)])


def scene_slices(names, length):
    if not names:
        yield slice(0, length)
        return
    start = 0
    for _, group in groupby(names):
        end = start + sum(1 for _ in group)
        yield slice(start, end)
        start = end


def playback_times(timestamps, names):
    times = [0.]
    for i in range(1, len(timestamps)):
        delta = (timestamps[i] - timestamps[i-1]) * 1e-6
        times.append(times[-1] + (.5 if names and names[i] != names[i-1] else delta))
    return times


def describe_playlist(clips, timestamps, logs):
    boundaries = []
    offset = 0
    for previous, current in zip(clips, clips[1:]):
        offset += len(previous)
        if logs[previous.name] == logs[current.name]:
            delta = (timestamps[offset] - timestamps[offset-1]) / 1e6
            boundary = f"同一日志，采集时间差 {delta:+.1f} 秒"
        else:
            boundary = "不同采集日志，切换局部坐标系"
        boundaries.append(f"{previous.name} → {current.name}（{boundary}）")
    st.caption(" · ".join(f"{clip.name} 第 {clip.first}–{clip.last} 帧" for clip in clips))
    if boundaries:
        with st.expander("场景边界与采集时间"):
            st.write("；".join(boundaries))


def scene_title(name):
    return name.removeprefix("segment-").removesuffix("_with_camera_labels")


def pick_scenes(names, key, en, default=None):
    """An ordered subset with one-action selection of contiguous scene blocks."""
    t = lambda zh, eng: eng if en else zh
    default = [n for n in (default if default is not None else names[:2]) if n in names]
    if key in st.session_state and any(n not in names for n in st.session_state[key]):
        st.session_state[key] = [n for n in st.session_state[key] if n in names]
    def take_range(extend):
        i = names.index(st.session_state[key+"_from"])
        j = names.index(st.session_state[key+"_to"])
        runs = names[min(i,j):max(i,j)+1]
        initial = st.session_state.get(key, []) if extend else []
        st.session_state[key] = list(dict.fromkeys([*initial,*runs]))

    with st.container(horizontal=True, vertical_alignment="bottom"):
        selected = st.multiselect(
            t("自选场景 · 按选择顺序播放", "Scenes in playback order"), names,
            format_func=scene_title, default=default, key=key,
            placeholder=t("输入场景名或批量选择", "Search or select a range"),
        )
        with st.popover(t("批量选择", "Select range"), icon=":material/playlist_add:"):
            st.selectbox(t("起始场景", "First scene"), names, format_func=scene_title, key=key+"_from")
            st.selectbox(t("结束场景", "Last scene"), names, format_func=scene_title,
                         index=min(4,len(names)-1), key=key+"_to")
            with st.container(horizontal=True):
                st.button(t("替换选区", "Replace"), key=key+"_replace", on_click=take_range, args=(False,))
                st.button(t("追加并去重", "Append unique"), key=key+"_append", on_click=take_range, args=(True,))
    if not selected:
        st.info(t("请选择至少一个场景。", "Select at least one scene."))
    return selected
