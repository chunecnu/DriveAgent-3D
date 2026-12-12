"""Isolate labelled original points in a frame or a pose-aligned replay window."""
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import streamlit as st

from .i18n import ui_choice, dataframe
from agents import function_tool

from .nuscenes_classes import NAMES
from .spatial_query import Direction

CHINESE = ("路障", "自行车", "公交车", "小汽车", "工程车", "摩托车", "行人", "交通锥",
           "挂车", "卡车", "可行驶路面", "其他平地", "人行道", "地形", "人造物", "植被")
ALIASES = {**dict(zip(CHINESE, NAMES)), "车": "car", "轿车": "car", "汽车": "car", "单车": "bicycle",
           "人": "pedestrian", "货车": "truck", "大巴": "bus", "植物": "vegetation"}
SOURCE_LABEL = {"prediction": "模型预测", "truth": "语义真值"}
BACKGROUND = {"gray": "灰色背景", "semantic": "原类别色", "hidden": "隐藏背景"}
GRAY = "#87939e"
# Brighter variants of the training palette keep small classes legible on a dark BEV.
HIGHLIGHT = ("#a5bacb", "#ff487e", "#ff6740", "#ffa928", "#ffb66e", "#ff5481",
             "#508aff", "#73a6ab", "#ffb33d", "#ff7854", "#22e3cf", "#ff55aa",
             "#cc78fe", "#98cf79", "#f2c58d", "#52e55b")
GUIDE = ("用户要求分割出来、提取、只看一类或多类时，直接调用 isolate_semantic_points 改变当前点云。"
         "分割出来、提取、高亮都默认保留灰色场景背景。仅明确要求只看目标或隐藏背景时用 hidden；"
         "其余点按原类别着色用 semantic。用户指定几帧、整段或区间时一次调用 scope=window，区间用 first_frame、last_frame。仅改变背景时用 refine 和空类别列表，保留目标。"
         "车、汽车、小汽车、轿车都用 car，自行车=bicycle，行人=pedestrian，植物和植被=vegetation。多个类别一次传入。"
         "模型预测已就绪时默认用预测；本机 GPU 推理模式会自动补算缺失预测。显式指定真值或预测时按要求。以本轮窗口和工具结果为准。"
         "按实际来源、类别及命中点数回答；零命中也是筛选结果。不要叫用户手动勾选类别。")


def selected_numbers(spec, available):
    if not spec:
        return []
    if "frame_number" in spec:
        return [spec["frame_number"]]
    return spec.get("frame_numbers", list(available))


@dataclass
class SemanticFilter:
    # Frame number -> (ego XYZ in metres, truth labels, optional prediction labels).
    frames: dict
    selection: dict | None = None
    changed: bool = False

    load_prediction: Callable | None = None

    def applies_to(self, frame):
        return self.selection is not None and self.selection.get("frame_number") in (None, frame) and (
            "frame_numbers" not in self.selection or frame in self.selection["frame_numbers"])

    def indices(self, frame):
        if not self.applies_to(frame):
            return np.empty(0, dtype=np.intp)
        xyz, truth, pred = self.frames[frame]
        spec = self.selection
        labels = pred if spec["source"] == "prediction" else truth
        mask = np.isin(labels, [NAMES.index(c) for c in spec["categories"]])
        x, y = xyz[:, 0], xyz[:, 1]
        if spec["direction"] != "all":
            for side in spec["direction"].split("_"):
                if side == "front": mask &= x > 0
                elif side == "back": mask &= x < 0
                elif side == "left": mask &= y > 0
                elif side == "right": mask &= y < 0
        if spec["radius_m"] is not None:
            mask &= np.hypot(x, y) <= spec["radius_m"]
        return np.flatnonzero(mask)

    def apply(self, categories, action, source, direction, radius_m, background=None, frame_number=None, whole_window=False,
              frame_numbers=None):
        if action == "clear":
            self.selection, self.changed = None, True
            return {"display": "全部点"}
        old = self.selection or {}
        editing = action != "replace"
        if editing and not old:
            return {"error": "尚无已提取的类别，请用 replace 指定类别。"}
        if frame_number is not None and frame_number not in self.frames:
            return {"error": "指定帧不在当前回放窗口中。"}
        if frame_numbers is not None:
            frame_numbers = sorted(set(frame_numbers))
            if frame_number is not None or not frame_numbers or any(n not in self.frames for n in frame_numbers):
                return {"error": "指定帧范围不在当前回放窗口中。"}
        if editing and frame_number is None and frame_numbers is None and not whole_window:
            frame_number = old.get("frame_number")
            frame_numbers = old.get("frame_numbers")
        names = [ALIASES.get(c.strip(), c.strip().lower()) for c in categories]
        if any(c not in NAMES for c in names) or (not names and action == "replace"):
            return {"error": "请指定有效语义类别。", "classes": NAMES}
        if radius_m is not None and (not np.isfinite(radius_m) or radius_m < 0):
            return {"error": "半径必须为非负有限数。"}
        numbers = [frame_number] if frame_number is not None else frame_numbers or list(self.frames)
        missing = [n for n in numbers if self.frames[n][2] is None]
        if source == "auto":
            source = old["source"] if editing else ("prediction" if not missing or self.load_prediction else "truth")
        if source == "prediction" and missing:
            if not self.load_prediction:
                return {"error": "当前窗口缺少逐点预测。", "prediction_ready": False}
            for n in missing:
                xyz, truth, _ = self.frames[n]
                try:
                    pred = self.load_prediction(n, len(xyz))
                except (RuntimeError, ValueError, OSError) as error:
                    return {"error": f"第 {n} 帧分割失败：{error}"}
                self.frames[n] = (xyz, truth, pred)
        chosen = set(names)
        if action == "add":
            chosen.update(old["categories"])
        elif action == "remove":
            chosen = set(old["categories"]) - chosen
        elif action == "refine":
            chosen = set(old["categories"]).intersection(chosen) if names else set(old["categories"])
        spec = dict(categories=[c for c in NAMES if c in chosen], source=source,
                    background=background or (old.get("background", "gray") if editing else "gray"),
                    direction=direction or (old["direction"] if editing else "all"),
                    radius_m=old["radius_m"] if editing and radius_m is None else radius_m)
        if frame_number is not None:
            spec["frame_number"] = frame_number
        elif frame_numbers is not None and set(frame_numbers) != set(self.frames):
            spec["frame_numbers"] = frame_numbers
        self.selection, self.changed = spec, True
        counts = np.zeros(len(NAMES), dtype=int)
        by_frame = {}
        for n in numbers:
            _, truth, pred = self.frames[n]
            labels = pred if source == "prediction" else truth
            hits = self.indices(n)
            by_frame[n] = len(hits)
            counts += np.bincount(labels[hits], minlength=len(NAMES))
        return {**spec, "frames": len(numbers), "by_frame": by_frame, "points": int(counts.sum()),
                "by_class": {c:int(counts[NAMES.index(c)]) for c in spec["categories"]}}


def filter_tool(view, current_frame=None):
    last_request = None
    requested_frames = set()

    @function_tool
    async def isolate_semantic_points(categories: list[str], action: Literal["replace","add","remove","refine","clear"]="replace",
                                source: Literal["auto","prediction","truth"]="auto", direction: Direction | None=None,
                                radius_m: float | None=None, background: Literal["gray","semantic","hidden"] | None=None,
                                scope: Literal["current","window"] | None=None, frame_number: int | None=None,
                                first_frame: int | None=None, last_frame: int | None=None) -> dict:
        """Highlight requested classes within the displayed scene. Default to gray context. Use hidden only on explicit request.
        One list combines classes. For a follow-up modify the current selection. clear with [] restores all points.
        Use scope=current for the visible frame, window for the entire sequence. frame_number overrides current.
        Direction is relative to each frame's ego pose. Omit direction and radius on edits to retain them.
        """
        nonlocal last_request
        if first_frame is not None or last_frame is not None:
            last_request = None
            requested_frames.clear()
            low = min(view.frames) if first_frame is None else first_frame
            high = max(view.frames) if last_frame is None else last_frame
            if frame_number is not None or not min(view.frames) <= low <= high <= max(view.frames):
                return {"error": "请指定当前窗口内的一段连续帧。"}
            return view.apply(categories, action, source, direction, radius_m, background, frame_numbers=range(low, high + 1))
        if scope is None and action == "replace" and current_frame is not None:
            scope = "current"
        if scope == "current" and frame_number is None:
            frame_number = current_frame if current_frame is not None else next(iter(view.frames))
        signature = (tuple(sorted(ALIASES.get(c, c) for c in categories)), source, direction, radius_m, background)
        if action == "replace" and frame_number is not None and signature == last_request and requested_frames:
            numbers = requested_frames | {frame_number}
            result = view.apply(categories, action, source, direction, radius_m, background, frame_numbers=numbers)
        else:
            result = view.apply(categories, action, source, direction, radius_m, background, frame_number, scope == "window")
        if "error" not in result:
            if action == "replace" and frame_number is not None:
                if last_request != signature:
                    requested_frames.clear()
                last_request = signature
                requested_frames.add(frame_number)
            else:
                last_request = None
                requested_frames.clear()
        return result
    return isolate_semantic_points


def filter_caption(spec):
    classes = "、".join(f"{CHINESE[NAMES.index(c)]} ({c})" for c in spec["categories"]) or "未选择类别"
    label = "仅显示" if spec.get("background") == "hidden" else "高亮"
    when = f"第 {spec['frame_number']} 帧 · " if "frame_number" in spec else ""
    if spec.get("frame_numbers"):
        numbers = spec["frame_numbers"]
        span = (f"{numbers[0]}–{numbers[-1]}" if len(numbers) == numbers[-1] - numbers[0] + 1
                else "、".join(map(str, numbers)))
        when = f"第 {span} 帧 · "
    return f"{when}{label} {classes} · {SOURCE_LABEL[spec['source']]}"

def show_background_control(panel, state):
    """Keep the control and agent edits on the same per-window selection."""
    spec = state["class_filter"]
    key = "semantic_background_" + state["context_key"]
    st.session_state[key] = spec.get("background", "gray")

    def change():
        spec["background"] = st.session_state[key]

    panel.radio("其余点显示", list(BACKGROUND), format_func=BACKGROUND.get,
                key=key, horizontal=True, on_change=change)


def selection_controls(panel, state, view, numbers):
    spec = view.selection or {}
    with panel.expander("类别与范围", icon=":material/tune:"):
        with st.form("edit_semantic_" + state["context_key"], border=False):
            categories = ui_choice(st.multiselect, "高亮类别", NAMES, default=spec.get("categories", []),
                                        format_func=lambda c: f"{CHINESE[NAMES.index(c)]} · {c}",
                                        placeholder="选择一个或多个类别")
            bounds = (numbers[0], numbers[-1])
            if len(numbers) > 1:
                selected = selected_numbers(spec, numbers) or numbers
                bounds = st.slider("作用帧范围", numbers[0], numbers[-1], (min(selected), max(selected)))
            options = ["auto", "truth"]
            if view.load_prediction or any(pred is not None for _, _, pred in view.frames.values()):
                options.append("prediction")
            source = ui_choice(st.selectbox, "分割依据", options,
                                  format_func=lambda k: SOURCE_LABEL.get(k, "自动选择"))
            background = st.radio("背景样式", list(BACKGROUND),
                                  index=list(BACKGROUND).index(spec.get("background", "gray")),
                                  format_func=BACKGROUND.get, horizontal=True)
            submit = st.form_submit_button("应用高亮", type="primary")
        if submit:
            result = view.apply(categories, "replace", source, None, None, background,
                                frame_numbers=range(bounds[0], bounds[1] + 1))
            if "error" in result:
                st.info(result["error"])
                return
            state.pop("nearest_window", None)
            state["class_filter"] = view.selection
            state["filter_source_pending"] = view.selection["source"]
            for key in ("diagnosis", "comparison", "spatial_selection"):
                state.pop(key, None)
            state["pending"] = None
            st.rerun()


def class_distribution(panel, state, view, numbers, source):
    """Class counts use the original observations. Selecting a row reuses the chat's point mask."""
    index = 2 if source == "prediction" else 1
    counts = np.zeros(len(NAMES), dtype=np.int64)
    for number in numbers:
        labels = view.frames[number][index]
        if labels is None:
            return
        counts += np.bincount(labels[labels >= 0], minlength=len(NAMES))
    order = np.argsort(-counts, kind="stable")
    # Clear a stale table selection when a chat command replaces the highlighted class or range.
    previous = state.get("distribution_selection")
    current = state.get("class_filter") or {}
    if previous and (previous != (current.get("source"), current.get("categories"))
                     or current.get("frame_number") or current.get("frame_numbers")):
        state.pop("distribution_selection")
        state["distribution_revision"] = state.get("distribution_revision", 0) + 1
    key = f"classes_{state['context_key']}_{source}_{state.get('distribution_revision', 0)}"
    with panel.container(key="class_distribution", gap="small"):
        st.markdown("#### 类别分布")
        where = f"第 {numbers[0]} 帧" if len(numbers) == 1 else f"所选 {len(numbers)} 帧"
        st.caption(f"{SOURCE_LABEL[source]} · {where} · 点击一行高亮该类")
        def select_row():
            rows = st.session_state[key].selection.rows
            if not rows:
                if state.pop("distribution_selection", None):
                    state.pop("class_filter", None)
                return
            category = NAMES[order[rows[0]]]
            view.apply([category], "replace", source, None, None, "gray", whole_window=True)
            state.pop("nearest_window", None)
            state["class_filter"] = view.selection
            state["filter_source_pending"] = source
            state["distribution_selection"] = (source, [category])
            state["pending"] = None
            for field in ("diagnosis", "spatial_selection", "comparison"):
                state.pop(field, None)
        total = max(int(counts.sum()), 1)
        dataframe({"类别": [CHINESE[i] for i in order], "点数": counts[order],
                      "占比": 100 * counts[order] / total},
                     column_config={"类别": st.column_config.TextColumn(width=76),
                                    "点数": st.column_config.NumberColumn(width=65),
                                    "占比": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                         width=92, format="%.1f%%")},
                     height=235, width="stretch", hide_index=True, key=key,
                     on_select=select_row, selection_mode="single-row")
