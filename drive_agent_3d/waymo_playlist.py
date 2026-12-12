"""Build an ordered Waymo replay from independently recorded, zero-based scene clips."""
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import streamlit as st

from .i18n import ui_choice
from .scene_playlist import Clip
from .waymo_data import scans

MAX_FRAMES = 1000


def scene_label(name):
    return name.removeprefix("segment-").removesuffix("_with_camera_labels")


@dataclass(frozen=True)
class Scan:
    number: int          # Native scan in one scene, one-based playback position in a playlist.
    local: int
    path: Path

    @property
    def scene(self):
        return self.path.parent.name


class Window:
    def __init__(self, clips, files, count, playlist):
        self.playlist = playlist
        self.frames = []
        for clip in clips:
            take = min(len(clip), count - len(self.frames), MAX_FRAMES - len(self.frames))
            if take <= 0:
                break
            for local in range(clip.first, clip.first + take):
                number = len(self.frames) + 1 if playlist else local
                self.frames.append(Scan(number, local, files[clip.name][local]))
        self.by_number = {frame.number: frame for frame in self.frames}
        self.numbers = list(self.by_number)
        self.scenes = list(dict.fromkeys(frame.scene for frame in self.frames))

    def select(self, frame=None, scene=None):
        """With a scene, address its native scan; otherwise use the visible timeline."""
        if scene is None:
            if frame is None:
                return self.numbers
            if frame in self.by_number:
                return [frame]
        else:
            for index, name in enumerate(self.scenes, 1):
                if str(scene) in (name, scene_label(name), str(index)):
                    hits = [f.number for f in self.frames if f.scene == name and (frame is None or f.local == frame)]
                    if hits:
                        return hits
                    break
        raise ValueError("指定的场景或帧不在当前回放范围内。")

    def ranges(self, numbers):
        rows = []
        for name, group in groupby((self.by_number[n] for n in numbers), key=lambda f: f.scene):
            frames = list(group)
            rows.append(dict(scene=name, scan_first=frames[0].local, scan_last=frames[-1].local,
                             playback_first=frames[0].number, playback_last=frames[-1].number))
        return rows

    def snapshot(self, number):
        frame = self.by_number[number]
        return {"提问时场景": frame.scene, "场景内帧号": frame.local}


def _frame_count(column, available, playlist, en):
    key = "waymo_playlist_count" if playlist else "waymo_count"
    limit = min(available, MAX_FRAMES)
    pref = key + "_requested"
    fallback = limit if playlist else 5
    desired = st.session_state.get(pref, fallback)
    count = max(1, min(desired, limit))
    if st.session_state.get(key) != count:
        st.session_state[key] = count

    def commit():
        value = st.session_state.get(key)
        if value is not None:
            st.session_state[pref] = int(value)

    label = f"Frame count (max {limit})" if en else f"帧数（最多 {limit}）"
    column.number_input(label, value=None, step=1, key=key, on_change=commit)
    if pref in st.session_state and desired != count:
        hint = (" Choose multi-scene playback to include another scene." if en else " 可切换到「多场景连播」继续选择。") if not playlist and desired > limit else ""
        st.caption((f"Requested {desired} frames. Using {count} from the selected range." if en else
                    f"输入了 {desired} 帧，当前范围实际播放 {count} 帧。") + hint)
    return count


def choose_window(split_dir, segments, first_scene, mode, frame_ui, en):
    playlist = mode == "多场景连播"
    first_files = scans(split_dir / first_scene)
    if not first_files:
        st.info("No scans in this scene." if en else "当前场景没有可用扫描帧。")
        return None
    files = {first_scene: first_files}
    if playlist:
        choices = [s for s in segments if s != first_scene]
        pos = segments.index(first_scene)
        following = ui_choice(st.multiselect, "后续场景（按选择顺序）", choices,
                              default=segments[pos + 1:pos + 2] or choices[:1], format_func=scene_label,
                              key=f"waymo_following_{split_dir.name}_{first_scene}")
        for name in following:
            files[name] = scans(split_dir / name)
        clips = []
        with st.expander("Frame range per scene" if en else "各场景帧范围"):
            for i, (scene, paths) in enumerate(files.items(), 1):
                label = f"{i} · {scene_label(scene)}"
                if not paths:
                    st.warning(label + (" · No scans" if en else " · 没有可用帧"))
                    continue
                first = last = 0
                if len(paths) > 1:
                    first, last = st.slider(label, 0, len(paths) - 1, (0, len(paths) - 1),
                                            key=f"waymo_range_{split_dir.name}_{scene}")
                else:
                    st.caption(f"{label} · 0")
                clips.append(Clip(scene, first, last))
        available = sum(map(len, clips))
        count = _frame_count(frame_ui, available, True, en)
        if count < available:
            st.caption(f"Selected {len(clips)} scenes and {available} scans. Playing the first {count} in order."
                       if en else f"所选 {len(clips)} 个场景共 {available} 帧，本次按顺序播放前 {count} 帧。")
    else:
        single = mode == "单帧"
        start_ui, count_ui = (frame_ui, None) if single else frame_ui.columns(2)
        start = start_ui.selectbox("帧号" if single else "起始帧", range(len(first_files)),
                                   key=f"waymo_start_{split_dir.name}_{first_scene}")
        clips = [Clip(first_scene, start, len(first_files) - 1)]
        count = 1 if single else _frame_count(count_ui, len(clips[0]), False, en)
    return Window(clips, files, count, playlist)
