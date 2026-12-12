"""Language shortcuts and scene-level execution for the nuScenes semantic workspace."""
from dataclasses import dataclass
import re
from pathlib import Path
from time import monotonic
from typing import Literal

from agents import function_tool
import numpy as np
import streamlit as st

from .i18n import ui_choice, dataframe, tr

from .local_inference import prediction_directory, run_prediction
from .nuscenes_classes import NAMES, RAW_TO_TRAIN
from .semantic_filter import ALIASES, CHINESE, SOURCE_LABEL, selected_numbers
from .validation_predictions import read_prediction


def class_names(words, aliases=ALIASES):
    return list(dict.fromkeys(aliases.get(word.strip(), word.strip().lower()) for word in words))


def scene_number(text):
    if text.isdecimal():
        return int(text)
    digits = "零一二三四五六七八九"
    text = text.replace("两", "二")
    if "十" in text:
        tens, units = text.split("十")
        return (digits.index(tens) if tens else 1) * 10 + (digits.index(units) if units else 0)
    return digits.index(text)


def normalize_shortcut(prompt, *, vocabulary=NAMES):
    """Map explicit English class actions onto the same local command and scope parser."""
    text = prompt.strip().lower().rstrip(".!")
    match = re.fullmatch(r"(?:please\s+)?(?:segment|highlight|isolate|extract)\s+(?:the\s+)?(.+)", text)
    if not match:
        return prompt
    words = match[1]
    scope = ""
    scopes = (
        (r"\s+(?:throughout|in|across|for) (?:this|the|the whole|the entire) (?:replay|window|clip)$", "整段回放"),
        (r"\s+(?:in|for) (?:the )?(?:current|selected|this) frame$", "当前帧"),
        (r"\s+(?:in|across|for) (?:the )?(?:whole|entire|current) scene$", "整个场景"),
        (r"\s+(?:in|across|for) (\d+) consecutive scenes(?: starting (?:at|from) (scene-\d{4}))?$", "batch"),
        (r"\s+(?:in|across|for) (?:the )?first (\d+) frames$", "first"),
        (r"\s+(?:in|across|for) frames (\d+)\s*(?:to|through|[-–])\s*(\d+)$", "range"),
    )
    for pattern, kind in scopes:
        found = re.search(pattern, words)
        if not found:
            continue
        words = words[:found.start()]
        if kind == "batch":
            start = f"从{found[2]}开始" if found[2] else ""
            scope = f"{start}连续{found[1]}个场景"
        elif kind == "first":
            scope = f"前{found[1]}帧"
        elif kind == "range":
            scope = f"第{found[1]}到第{found[2]}帧"
        else:
            scope = kind
        break
    errors = re.fullmatch(r"(?:false negatives and false positives|false positives and false negatives) for (.+)", words)
    if errors:
        words = errors[1]
    classes = []
    for word in re.split(r",\s*(?:and\s+)?|\s+and\s+", words):
        name = word.strip().removesuffix(" points").replace(" ", "_")
        if name not in vocabulary and name.replace("_", "-") in vocabulary:
            name = name.replace("_", "-")
        if name not in vocabulary:
            name = "bus" if name == "buses" else name.removesuffix("s")
        if name not in vocabulary:
            return prompt
        classes.append(name)
    if errors:
        return scope + "高亮" + classes[0] + "的漏分和误检" if len(classes) == 1 else prompt
    return scope + "高亮" + "和".join(classes)


def parse_command(prompt, *, vocabulary=NAMES, aliases=ALIASES):
    """Only consume complete, unambiguous imperatives. Leave compound requests to GPT."""
    text = re.sub(r"\s+", "", normalize_shortcut(prompt, vocabulary=vocabulary)).lower().strip("。！!，,")
    text = re.sub(r"^(?:请|麻烦)?(?:帮我|给我)?", "", text)
    action = r"(?:分割|高亮|提取)"
    batch = re.match(
        r"(?:把|将)?(?:从(?P<start>scene-\d{4}|当前场景)(?:开始|起)[，,]?)?连续(?:给我)?"
        rf"(?P<action>{action}(?:出来|出)?)?"
        r"(?P<count>\d+|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])个?场景[的里中，,]*", text)
    start, count = None, None
    if batch:
        start = batch["start"] if batch["start"] != "当前场景" else None
        count = scene_number(batch["count"])
        text = ("分割" if batch["action"] else "") + text[batch.end():]
    elif any(phrase in text for phrase in ("整个场景", "当前场景", "这个场景")):
        text = re.sub(r"(?:整个场景|当前场景|这个场景)(?:里|中)?的?", "", text, count=1)
        count = 1
    whole = False
    for phrase in ("这段回放", "整段回放", "所选场景", "所有选中场景", "所有选中帧", "所选帧", "整段", "整个窗口"):
        if phrase in text:
            text = text.replace(phrase, "", 1)
            whole = True
            break
    text = re.sub(r"(?:当前帧|这一帧|这帧)(?:里|中)?的?", "", text)
    obj = r"(?:把|将)?(?:里|中)?的?(?:所有|全部)?"
    match = re.fullmatch(obj + r"(.+?)(?:给我)?" + action + r"(?:出来|一下|显示)?", text)
    if not match:
        match = re.fullmatch(action + r"(?:出|显示)?" + obj + r"(.+)", text)
    if not match:
        return None
    categories = class_names(re.split(r"和|以及|、|还有|及|与|，|,", match[1]), aliases)
    if not categories or any(c not in vocabulary for c in categories):
        return None
    return categories, whole, start, count


@dataclass
class SceneSegmentation:
    root: Path
    scenes: dict
    choices: tuple
    model: str | None
    archive: Path | None
    live: bool

    @property
    def source(self):
        return "prediction" if self.live or self.archive is not None else "truth"

    def labels(self, frame, size):
        scan = self.root / frame.scan_path
        directory = self.archive
        if self.live:
            directory = prediction_directory(scan, self.model)
            if not (directory / f"{frame.token}_pred.npy").is_file():
                run_prediction(scan, frame.token, directory, size, self.model)
        return read_prediction(directory, frame.token, size)

    def batch(self, categories, first_scene, count, source="auto"):
        categories = class_names(categories)
        if not categories or any(c not in NAMES for c in categories):
            return {"error": "请指定 16 类词表中的目标类别。"}
        if first_scene not in self.choices or count < 1:
            return {"error": "请指定当前数据源中的起始场景和正整数场景数。"}
        start = self.choices.index(first_scene)
        names = self.choices[start:start+count]
        if len(names) != count:
            return {"error": f"从 {first_scene} 到当前数据源末尾只有 {len(names)} 个场景。"}
        if source == "auto":
            source = self.source
        if source == "prediction" and self.source == "truth":
            return {"error": "当前是原始标注模式。请在本机 GPU 推理或验证集预测中选择模型。"}
        total = sum(len(self.scenes[name]) for name in names)
        progress = st.progress(0, text="正在准备连续场景分割…")
        done = 0
        last_update = 0.0
        rows = []
        try:
            for name in names:
                counts = np.zeros(len(NAMES), dtype=np.int64)
                for frame_no, frame in enumerate(self.scenes[name], 1):
                    now = monotonic()
                    if frame_no == 1 or now - last_update >= 0.2:
                        progress.progress(done / total, text=f"{name} · 第 {frame_no} 帧 · 已处理 {done}/{total}")
                        last_update = now
                    size, extra = divmod((self.root / frame.scan_path).stat().st_size, 20)
                    if extra or size == 0:
                        raise ValueError("点云文件长度异常")
                    if source == "prediction":
                        labels = self.labels(frame, size)
                    else:
                        raw = np.fromfile(self.root / frame.label_path, dtype=np.uint8)
                        if raw.size != size or raw.max() >= len(RAW_TO_TRAIN):
                            raise ValueError("原始标注与点云不匹配")
                        labels = RAW_TO_TRAIN[raw]
                    counts += np.bincount(labels[labels >= 0], minlength=len(NAMES))
                    done += 1
                rows.append({"场景": name, "帧数": len(self.scenes[name]),
                             **{c: int(counts[NAMES.index(c)]) for c in categories}})
        except (OSError, IndexError, ValueError, RuntimeError) as error:
            return {"error": f"{name} 第 {frame_no} 帧处理失败（已完成 {done}/{total} 帧）：{error}"}
        finally:
            progress.empty()
        matched = sum(any(row[c] for c in categories) for row in rows)
        report = dict(rows=rows, frames=done, matched_scenes=matched, points=sum(row[c] for row in rows for c in categories),
                      source=source, model=self.model, categories=categories,
                      scope=st.session_state.get("seg_scope"))
        st.session_state["semantic_batch"] = report
        st.session_state["semantic_batch_open"] = 0
        return {"scenes": count, "matched_scenes": matched, "first_scene": names[0], "last_scene": names[-1], "frames": done,
                "points": report["points"], "categories": categories, "source": source,
                "model": self.model, "per_scene": rows[:10], "complete_table_in_view": True}


def batch_tool(commands, current_scene):
    @function_tool
    async def segment_consecutive_scenes(categories: list[str], count: int, first_scene: str | None = None,
                                         source: Literal["auto","prediction","truth"] = "auto") -> dict:
        """Segment every keyframe of N consecutive available scenes and open the highlighted replay.
        Start with the visible scene unless a starting scene is specified. 植被、植物 = vegetation.
        """
        return commands.batch(categories, first_scene or current_scene, count, source)
    return segment_consecutive_scenes


_NUM = r"(?:\d+|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
_WINDOW = re.compile(
    rf"(?:第\s*(?P<first>{_NUM})\s*帧?\s*[-–—~至到]\s*第?\s*(?P<last>{_NUM})\s*帧"
    rf"|(?P<kind>前|这|所选的?|连续)\s*(?P<count>{_NUM})\s*(?:个)?(?:关键)?帧"
    rf"|(?<![第\d一二两三四五六七八九十])(?P<bare>{_NUM})\s*(?:个)?(?:关键)?帧"
    rf"|(?P<whole>这段回放|整段回放|这个窗口|整个窗口|全部帧|所有帧|每一帧|每帧|逐帧|整段))"
    r"(?:里面|之中|里|中|内)?的?")


def request_window(prompt, numbers, current, selected=()):
    match = _WINDOW.search(prompt)
    if not match:
        return prompt, None, None
    first, last = min(numbers), max(numbers)
    if match["first"]:
        low, high = scene_number(match["first"]), scene_number(match["last"])
    elif match["count"] or match["bare"]:
        count = scene_number(match["count"] or match["bare"])
        if count < 1:
            return prompt, None, "帧数必须大于零。"
        if match["bare"]:
            low = first if count == len(numbers) else current
        elif match["kind"] == "连续":
            low = current
        elif (match["kind"] in ("这", "所选", "所选的") and len(selected) == count
              and list(selected) == list(range(selected[0], selected[0] + count))):
            low = selected[0]
        elif match["kind"] == "前" or count == len(numbers):
            low = first
        else:
            return prompt, None, f"当前窗口有 {len(numbers)} 帧。请指定起止帧，例如“第 {first} 到 {min(last, first+count-1)} 帧”。"
        high = low + count - 1
    else:
        low, high = first, last
    if not first <= low <= high <= last:
        return prompt, None, f"当前回放范围是第 {first}–{last} 帧，请调整起止帧或扩大回放窗口。"
    cleaned = (prompt[:match.start()] + prompt[match.end():]).strip(" ，,。")
    return cleaned, list(range(low, high + 1)), None


def error_request(prompt, analysis, numbers, lang="zh"):
    """Recognize a display action only. Leave comparisons, questions and compound actions to GPT."""
    if numbers is None or not all(word in prompt for word in ("漏分", "误检", "高亮")):
        return None
    residual = re.sub(r"请|帮我|给我|把|将|的|和|与|、|分别|都|同时|点|漏分|误检|高亮|显示|出来|一下|[，,。！!\s]", "", prompt)
    category = ALIASES.get(residual, residual.lower()) if residual else None
    if category and category not in NAMES:
        return None
    previous = analysis.context.get("active_diagnosis") or {}
    selected = (analysis.semantic.selection or {}).get("categories", [])
    category = category or previous.get("category") or (selected[0] if len(selected) == 1 else None)
    if category is None:
        return tr("要高亮哪个类别的漏分和误检？例如“把这五帧里植被的漏分和误检分别高亮”。", lang)
    from .segmentation_diagnosis import apply_diagnosis

    result = apply_diagnosis(analysis, analysis.matrices, analysis.addresses, category, scope="window",
                             first_frame=numbers[0], last_frame=numbers[-1])
    if "error" in result:
        return tr(result["error"], lang)
    rows = result["display_frames"]
    if lang == "en":
        return (f"Highlighted {category} errors in {len(rows)} frames. "
                f"False negatives: {sum(r['fn'] for r in rows):,} points (orange). "
                f"False positives: {sum(r['fp'] for r in rows):,} points (pink). "
                "Select a frame card to inspect its points or play the frames in sequence.")
    return (f"已逐帧高亮{CHINESE[NAMES.index(category)]}的漏分点（橙色）和误检点（粉色），共 {len(rows)} 帧。"
            f"所选帧合计漏分 {sum(r['fn'] for r in rows):,} 点，误检 {sum(r['fp'] for r in rows):,} 点。"
            "点击帧卡可以查看该帧的点，播放时会按帧切换。")


def direct_reply(prompt, analysis, *, lang="zh"):
    prompt = normalize_shortcut(prompt)
    numbers = None
    error = None
    if getattr(analysis, "addresses", None):
        prior = analysis.context.get("active_diagnosis_frames") or selected_numbers(analysis.semantic.selection, analysis.addresses)
        prompt, numbers, error = request_window(prompt, analysis.addresses,
                                                analysis.context.get("playback_frame", min(analysis.addresses)), prior)
        if error and ("分割" in prompt or "高亮" in prompt) and not any(x in prompt for x in ("场景", "？", "?")):
            return tr(error, lang)
        diagnosis = error_request(prompt, analysis, numbers, lang)
        if diagnosis is not None:
            return diagnosis
    command = parse_command(prompt)
    if command is None and numbers and re.fullmatch(r"(?:请|再|帮我|给我|连续|一下|[，,\s])*(?:分割|提取|高亮)(?:一下|出来)?[。！!]?", prompt):
        categories = (analysis.semantic.selection or {}).get("categories")
        if not categories:
            return tr("需要分割哪些类别？例如“把这五帧的植被和行人分割出来”。", lang)
        command = (categories, False, None, None)
    if command is None:
        return None
    categories, whole, start, count = command
    context = analysis.context
    scene = context["scene"]
    if count is not None:
        result = analysis.commands.batch(categories, start or scene, count)
        if "error" in result:
            return tr(result["error"], lang)
        where = f"{result['first_scene']} 至 {result['last_scene']}，共 {count} 个场景、{result['frames']} 帧"
        if lang == "en":
            where = f"{result['first_scene']} through {result['last_scene']} · {count} scenes · {result['frames']} frames"
    else:
        current = context.get("playback_frame", context["frame"])
        with st.spinner("正在获取逐点分割结果…"):
            result = analysis.semantic.apply(categories, "replace", "auto", None, None,
                                             frame_number=None if whole or numbers else current, whole_window=whole,
                                             frame_numbers=numbers)
        if "error" in result:
            return tr(result["error"], lang)
        where = (f"回放第 {numbers[0]}–{numbers[-1]} 帧，共 {len(numbers)} 帧" if numbers else
                 f"所选回放的 {result['frames']} 帧" if whole else f"{scene} 第 {context['frame']} 帧")
        if lang == "en":
            where = (f"Replay frames {numbers[0]}–{numbers[-1]} ({len(numbers)} frames)" if numbers else
                     f"Selected replay ({result['frames']} frames)" if whole else f"{scene} · Frame {current}")
    if lang == "en":
        source = analysis.commands.model if result["source"] == "prediction" else "Ground truth"
        return (f"{where}. {source}: {result['points']:,} points for {', '.join(categories)}. "
                "Matching points are highlighted by class. Other points appear in gray.")
    names = "、".join(CHINESE[NAMES.index(c)] for c in categories)
    origin = analysis.commands.model if result["source"] == "prediction" else SOURCE_LABEL["truth"]
    return f"{where}。{origin}的分割结果共包含 {result['points']:,} 个{names}点，视图中按类别高亮，其余点显示为灰色。"


def restore_batch_page():
    """Apply navigation before Streamlit constructs the sidebar widgets."""
    report = st.session_state.get("semantic_batch")
    offset = st.session_state.pop("semantic_batch_open", None)
    if report is None or offset is None:
        return
    names = [row["场景"] for row in report["rows"][offset:offset+2]]
    st.session_state["seg_scene"] = names[0]
    st.session_state["seg_view"] = "多场景连播"
    st.session_state[f"seg_playlist_next_{names[0]}"] = names[1:]
    for row in report["rows"][offset:offset+2]:
        st.session_state[f"seg_playlist_range_{row['场景']}"] = (1, row["帧数"])
    st.session_state["semantic_batch_filter"] = dict(categories=report["categories"], source=report["source"],
                                                     direction="all", radius_m=None, background="gray")


def batch_summary(report):
    rows = report["rows"]
    with st.expander(f"连续场景分割 · {len(rows)} 个场景 · {report['frames']} 帧 · {report['points']:,} 个目标点"):
        source = SOURCE_LABEL[report["source"]]
        if report["source"] == "prediction":
            source += " · " + report["model"]
        st.caption(f"{source} · {report['matched_scenes']} / {len(rows)} 个场景含所选类别")
        dataframe(rows, hide_index=True, width="stretch")
        pages = list(range(0, len(rows), 2))
        def label(i):
            return "、".join(row["场景"] for row in rows[i:i+2])
        offset = ui_choice(st.selectbox, "回放场景", pages, format_func=label)
        if st.button("打开这组高亮回放"):
            st.session_state["semantic_batch_open"] = offset
            st.rerun()
