"""Rank observed frames using full-resolution valid points and locate both error directions."""
from fractions import Fraction
from typing import Literal

import numpy as np
import streamlit as st

from .i18n import ui_choice, dataframe
from agents import function_tool

from .nuscenes_classes import NAMES
from .semantic_filter import ALIASES, CHINESE

ERROR_COLORS = {"漏分": "#ffae37", "误检": "#ec579e"}
GUIDE = ("分割最差帧、某类漏分和误检的联合诊断调用 diagnose_segmentation。指定类别按该类 IoU 排，"
         "未指定按帧 mIoU 排，再展示目标帧内 IoU 最低类别的漏分与误检。当前帧用 playback_frame 或 frame，"
         "要求多帧分别高亮用 scope=window 一次提交，可用 first_frame 和 last_frame 限定区间。"
         "只有问最差帧才用 scope=worst。多帧以 display_frames 为准，切帧会保留每帧结果。回复引用 focus 的 scene、frame、score_percent、category、fn 和 fp，橙色为漏分点，粉色为误检点。")


def diagnose(matrices, addresses, category=None, frame_number=None):
    name = ALIASES.get(category, category)
    if name is not None and name not in NAMES:
        return {"error": "请选择有效的语义类别。"}
    if frame_number is not None and frame_number not in matrices:
        return {"error": "指定帧没有可用预测或超出当前窗口。"}
    rows = []
    for number, matrix in matrices.items():
        if frame_number is not None and frame_number != number:
            continue
        correct = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - correct
        scores = {c: Fraction(int(correct[i]), int(union[i])) for i, c in enumerate(NAMES) if union[i]}
        if not scores or (name is not None and name not in scores):
            continue
        target = name or min(scores, key=scores.get)
        score = scores[name] if name else sum(scores.values()) / len(scores)
        i = NAMES.index(target)
        scene, frame = addresses[number]
        rows.append((score, dict(scene=scene, frame=frame, playback_frame=number, category=target,
                                 score_percent=round(100 * float(score), 4),
                                 class_iou_percent=round(100 * float(scores[target]), 4),
                                 classes_in_mean=len(scores), tp=int(correct[i]),
                                 fn=int(matrix[i].sum()-correct[i]), fp=int(matrix[:,i].sum()-correct[i]))))
    if not rows:
        return {"error": "所选范围内没有该指标可评估的点（并集为零）。"}
    rows.sort(key=lambda entry: (entry[0], entry[1]["playback_frame"]))
    lowest, focus = rows[0]
    matrix = matrices[focus["playback_frame"]]
    i = NAMES.index(focus["category"])

    def breakdown(counts):
        return {NAMES[j]: int(counts[j]) for j in sorted(range(len(counts)), key=lambda j: -int(counts[j]))
                if j != i and counts[j]}
    return dict(requested_category=name, metric="类别 IoU" if name else "帧 mIoU", focus=focus, ranking=[r for _, r in rows],
                ties=[r["playback_frame"] for score,r in rows if score == lowest],
                total_frames=len(matrices) if frame_number is None else 1,
                missed_as=breakdown(matrix[i]), false_from=breakdown(matrix[:,i]))


def error_masks(truth, pred, category):
    if category is None:
        return {label: np.zeros(len(truth), dtype=bool) for label in ERROR_COLORS}
    i = NAMES.index(category)
    return {"漏分": (truth == i) & (pred != i), "误检": (truth >= 0) & (truth != i) & (pred == i)}


def display_diagnosis(matrices, addresses, category, numbers):
    """Keep a chronological result for every requested frame, including an empty class union."""
    numbers = sorted(set(numbers))
    if not numbers or any(n not in matrices for n in numbers):
        return {"error": "选择范围内有帧缺少预测或超出回放窗口。"}
    name = ALIASES.get(category, category)
    if name is not None and name not in NAMES:
        return {"error": "请选择有效的语义类别。"}
    report = diagnose({n: matrices[n] for n in numbers}, addresses, name)
    rows = {row["playback_frame"]: row for row in report.get("ranking", [])}
    displayed = []
    for n in numbers:
        scene, local = addresses[n]
        displayed.append(rows.get(n, dict(scene=scene, frame=local, playback_frame=n, category=name,
                                          score_percent=None, class_iou_percent=None,
                                          classes_in_mean=0, tp=0, fn=0, fp=0)))
    if not rows:
        report = dict(requested_category=name, metric="类别 IoU" if name else "帧 mIoU",
                      focus=displayed[0], ranking=[], ties=[], total_frames=len(numbers),
                      missed_as={}, false_from={})
    return dict(report, display_frames=displayed, seek_frame=numbers[0])


def apply_diagnosis(view, matrices, addresses, category=None, frame_number=None, scope="worst",
                    first_frame=None, last_frame=None):
    if not matrices:
        return {"error": "所选帧缺少模型预测，无法计算误分。"}
    ranged = scope == "window" or first_frame is not None or last_frame is not None
    if ranged:
        if frame_number is not None:
            return {"error": "请在单帧和连续范围中选择一种。"}
        low = min(matrices) if first_frame is None else first_frame
        high = max(matrices) if last_frame is None else last_frame
        if not min(matrices) <= low <= high <= max(matrices):
            return {"error": "指定范围超出当前回放窗口。"}
        report = display_diagnosis(matrices, addresses, category, range(low, high + 1))
    elif frame_number is not None:
        # GPT may issue several single-frame tool calls during the same turn.
        # The analysis object is new each turn, so unrelated later turns stay independent.
        previous = view.diagnosis or {}
        numbers = {frame_number}
        if previous.get("requested_category") == ALIASES.get(category, category):
            numbers.update(row["playback_frame"] for row in previous.get("display_frames", []))
        report = display_diagnosis(matrices, addresses, category, numbers)
    else:
        report = diagnose(matrices, addresses, category)
    if "focus" in report:
        view.diagnosis = report
    return report


def diagnosis_tool(view, matrices, addresses):
    @function_tool
    async def diagnose_segmentation(category: str | None = None, frame_number: int | None = None,
                                    scope: Literal["worst", "window"] = "worst",
                                    first_frame: int | None = None, last_frame: int | None = None) -> dict:
        """Highlight FN and FP. Use window once for every requested frame, optionally with inclusive playback bounds.
        Use worst to locate one worst frame, or frame_number for one specific frame.
        """
        return apply_diagnosis(view, matrices, addresses, category, frame_number, scope, first_frame, last_frame)
    return diagnose_segmentation


def diagnostic_rows(report):
    return report.get("display_frames") or [report["focus"]]


def percent(value):
    return "—" if value is None else f"{value:.2f}%"


def activate(state, report):
    state["diagnosis"] = report
    state["diagnosis_category_pending"] = report["requested_category"]
    state["diagnosis_revision"] = state.get("diagnosis_revision", 0) + 1
    for key in ("class_filter", "spatial_selection", "comparison", "filter_source_pending"):
        state.pop(key, None)
    state["pending"] = None


def label(name):
    return f"{CHINESE[NAMES.index(name)]} ({name})" if name else "整体（按帧 mIoU）"


def diagnosis_controls(panel, state, matrices, addresses):
    with panel.expander("误分诊断", expanded=bool(state.get("diagnosis"))):
        key = "diagnose_class_" + state["context_key"]
        if "diagnosis_category_pending" in state:
            st.session_state[key] = state.pop("diagnosis_category_pending")
        choice = ui_choice(st.selectbox, "诊断类别", [None, *NAMES], format_func=label, key=key)
        st.caption("按有效标注点计算。橙色为漏掉的目标类点，粉色为其他类被错判为目标类的点。")
        run_all = False
        if len(matrices) > 1:
            left, right = st.columns(2)
            run_all = left.button("逐帧高亮", type="primary", width="stretch")
            run_worst = right.button("定位最差帧", width="stretch")
        else:
            run_worst = st.button("诊断当前帧")
        if run_all or run_worst:
            report = (display_diagnosis(matrices, addresses, choice, matrices) if run_all
                      else diagnose(matrices, addresses, choice))
            if "error" in report:
                st.info(report["error"])
            else:
                activate(state, report)
                st.rerun()
        report = state.get("diagnosis")
        if not report:
            return
        row = report["focus"]
        if len(diagnostic_rows(report)) > 1:
            st.caption(f"已为 {len(diagnostic_rows(report))} 帧保留独立高亮，可点击时间轴下方的帧卡检查。")
        st.markdown(f"**{row['scene']} · 第 {row['frame']} 帧**　{report['metric']} {percent(row['score_percent'])}")
        st.write(f"{label(row['category'])} · 类别 IoU {percent(row['class_iou_percent'])} · "
                 f"正确 {row['tp']:,} 点 · 漏分 {row['fn']:,} 点（橙） · 误检 {row['fp']:,} 点（粉）")
        if report["metric"] == "帧 mIoU":
            st.caption(f"本帧 mIoU 计入 {row['classes_in_mean']} 个并集非空类别，点云展示其中 IoU 最低的类别。")
        for field, title in (("missed_as", "漏分点被预测为"), ("false_from", "误检点的真实类别")):
            counts = report[field]
            if counts:
                st.caption(title + "　" + "、".join(f"{CHINESE[NAMES.index(c)]} {n:,}" for c,n in counts.items()))
        if report["total_frames"] > 1:
            st.caption(f"{len(report['ranking'])}/{report['total_frames']} 帧可评估，最低分并列 {len(report['ties'])} 帧。")
            dataframe([{"场景": r["scene"], "帧": r["frame"], report["metric"]+" (%)": r["score_percent"],
                           "诊断类别": r["category"], "漏分点": r["fn"], "误检点": r["fp"]} for r in report["ranking"]],
                         hide_index=True, width="stretch")
        if st.button("退出误分诊断"):
            state.pop("diagnosis", None)
            st.rerun()
