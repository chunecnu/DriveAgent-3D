"""Presentation translations. Dataset keys, row identities and tool arguments stay canonical."""
from functools import lru_cache
import re

import streamlit as st

from .model_labels import model_label

_COMMON = {
    "比较两个模型在当前范围的 mIoU":"Compare model mIoU in this window",
    "哪些类别的 IoU 提升最多？":"Which classes gained the most IoU?",
    "首帧车辆":"Initial vehicle", "轨迹图层":"Track layers",
    "标出这帧离我最近的三辆车":"Highlight the three nearest cars in this scan",
    "已选车辆":"Selected", "其他目标":"Nearby", "定位车辆":"Locate car", "仅看目标":"Isolate",
    "手册":"Guide", "切换对话面板":"Toggle chat", "切换外观":"Switch appearance",
    "场景与帧段":"Scene and frame range", "切换图层":"Change layers", "对话":"Chat",
    "帧详情":"Frame details", "对话记录":"Conversation history", "撰写问题":"Compose question",
    "选择对话模型":"Choose chat model", "退出详情":"Back to chat", "显示场景设置":"Show scene settings",
    "点云视图":"Point cloud", "联合视图":"Sensor view", "检测视图":"Detection view", "占用视图":"Occupancy view",
    "轨迹视图":"Trajectory view", "三维视图":"3D view",
    "数据源":"Dataset", "感知任务":"Perception task", "图层":"Layers", "模型":"Models", "分析":"Inspect",
    "案例":"Cases", "设置":"Settings", "操作手册":"User guide", "操作手册 ↗":"Guide ↗", "关闭":"Off", "关闭面板":"Close panel",
    "工作台工具":"Workspace tools", "界面语言":"Language", "外观":"Appearance", "浅灰":"Light gray", "石墨":"Graphite",
    "联合感知":"Sensor fusion", "语义分割":"Segmentation", "分割评测":"Segmentation evaluation", "3D 目标检测":"3D detection",
    "3D 单目标跟踪":"Object tracking", "OCC 占用预测":"3D occupancy", "4D 占用预测":"4D occupancy",
    "场景问答":"Scene Q&A", "工作区布局":"Workspace layout", "布局":"Layout",
    "并排":"Side by side", "上下":"Stacked", "专注视图":"Scene only", "插入示例指令":"Example prompts",
    "数据与模型设置":"Data and models", "工具执行日志":"Tool activity",
    "刷新模型列表":"Refresh model list", "对话模型（OpenAI API）":"Chat model (OpenAI API)",
    "这几帧两个模型的 mIoU 各是多少？":"Compare the mIoU of both models across these frames.", "把所选帧的 RangeProto 行人漏分点高亮出来":"Highlight RangeProto pedestrian false negatives across the selected frames.", "Waymo 点云语义分割":"Waymo point cloud segmentation", "数据划分":"Dataset split", "时间戳 (µs)":"Timestamp (µs)", "三维视角":"Camera", "数据集":"Dataset",
    "显示":"Display", "模型设置":"Model settings", "调整视图与对话宽度":"Resize scene and chat",
    "调整相机与点云宽度":"Resize cameras and point cloud", "调整视图区高度":"Resize scene",
    "调整当前帧详情高度":"Resize frame details", "调整聊天记录高度":"Resize chat history",
    "↕ 拖动调整高度":"↕ Resize", "缩小视图高度":"Reduce view height", "增大视图高度":"Increase view height",
    "点云显示":"Point cloud display", "任务默认显示":"Task default", "坐标系":"Coordinates",
    "直接提问，或让我查询场景数据":"Ask about this scene…", "输入指令或问题…":"Enter a command or question…",
    "高亮所选帧的植被":"Highlight vegetation in the selected frames", "所选帧有哪些类别，各有多少点？":"Which classes are present and how many points belong to each?",
    "把植被分割出来":"Segment the vegetation", "把整段回放的行人和汽车高亮":"Highlight pedestrians and cars throughout this replay",
    "把行人和汽车高亮":"Highlight pedestrians and cars", "高亮前方最近的车":"Highlight the nearest car ahead",
    "切到第三人称":"Switch to third person", "当前场景有哪些占用类别？":"Which occupancy classes occur in this scene?",
    "查询当前帧的 OCC mIoU":"Calculate OCC mIoU for the current frame", "比较各预测时刻的 IoU":"Compare IoU at each forecast horizon",
    "跳到跟踪误差最大的一帧":"Jump to the frame with the largest tracking error", "查看前后两帧":"Show two frames on either side",
    "把最近的车和行人高亮":"Highlight the nearest car and pedestrian", "前方有几辆车？":"How many cars are ahead?",
    "高亮当前帧前方最近的车":"Highlight the nearest car ahead in this frame", "在这段回放中高亮行人的分割点":"Highlight pedestrian points in this replay",
    "同时显示标注框和预测框":"Overlay ground-truth and predicted boxes", "类别分布":"Class distribution",
    "标注实例":"Annotated instance", "框内命中点":"Selected points in box", "框中心三维距离 (m)":"3D center distance (m)", "框中心水平距离 (m)":"Horizontal center distance (m)",
}
@lru_cache(maxsize=1)
def catalogue():
    from . import i18n_seg, i18n_tasks
    # Translate full task-specific descriptions before generic counters such as “第 n 帧”.
    split = next(i for i, (p, _) in enumerate(i18n_tasks.PATTERNS) if p == r"第 (\d+)–(\d+) 帧")
    return {
        "strings": {**i18n_seg.STRINGS, **i18n_tasks.STRINGS, **_COMMON},
        "patterns": [*i18n_tasks.PATTERNS[:split], *i18n_seg.PATTERNS, *i18n_tasks.PATTERNS[split:]],
    }


def language():
    return st.session_state.get("ui_language", "zh")


@lru_cache(maxsize=1)
def _phrases():
    keys = sorted((k for k in catalogue()["strings"] if len(k) > 1 and re.search("[一-鿿]", k)), key=len, reverse=True)
    return re.compile("|".join(map(re.escape, keys)))


def tr(text, lang=None):
    if (lang or language()) != "en" or not isinstance(text, str):
        return text
    return _english(text)


@lru_cache(maxsize=4096)
def _english(text):
    if not re.search("[一-鿿]", text):
        return text
    strings = catalogue()["strings"]
    if text in strings:
        return strings[text]
    for pattern, replacement in catalogue()["patterns"]:
        text = re.sub(pattern, replacement, text)
    return _phrases().sub(lambda match: strings[match[0]], text)


def dataframe(data, **kwargs):
    """Translate display headers without changing column keys or selected row indices."""
    if language() == "en":
        if isinstance(data, list) and data and isinstance(data[0], dict):
            keys = data[0].keys()
            data = [{k: tr(v) if isinstance(v, str) else v for k, v in row.items()} for row in data]
        elif isinstance(data, dict):
            keys = data.keys()
            data = {k: [tr(v) for v in col] if isinstance(col, (tuple, list)) else col for k, col in data.items()}
        else:
            keys = getattr(data, "columns", ())
        config = dict(kwargs.get("column_config") or {})
        for key in keys:
            label = tr(key)
            if label != key:
                if key not in config:
                    config[key] = label
                elif isinstance(config[key], dict) and not config[key].get("label"):
                    config[key] = {**config[key], "label": label}
        kwargs["column_config"] = config
    return st.dataframe(data, **kwargs)


def ui_choice(widget, label, options, *, format_func=str, key=None, **kwargs):
    """Localize native searchable option labels while returning the original option objects."""
    lang = language()
    # Streamlit serializes a selectbox value using its formatted label. Resend
    # the canonical selection once when the wire label changes with the locale.
    if key is None:
        key = f"workbench_choice_{widget.__name__}_{label}"
    kwargs.setdefault("placeholder", "请选择…" if lang == "zh" else "Select…")
    kwargs["placeholder"] = tr(kwargs["placeholder"], lang)
    previous = st.session_state.setdefault("_choice_languages", {})
    if previous.get(key, lang) != lang and key in st.session_state:
        st.session_state[key] = st.session_state[key]
    previous[key] = lang

    def display(value):
        rendered = format_func(value)
        return model_label(tr(rendered, lang)) if isinstance(rendered, str) else rendered

    return widget(label, options, format_func=display, key=key, **kwargs)
