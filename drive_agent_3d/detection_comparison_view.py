"""Detector selection, cache coverage and per-frame diagnostics on the detection page."""
import subprocess

import streamlit as st

from .public_site import public_site

from .i18n import ui_choice, dataframe

from .detection_comparison import ERROR_TYPES, RULE
from .detection_inference import DETECTORS, ego_predictions, prediction_path, run_detector
from .tracking_view import window_predictions


def select_detectors():
    active = st.session_state.get("active_detector", DETECTORS[0])
    requested = st.query_params.get("detectors", "").split(",")
    default = [m for m in dict.fromkeys(requested) if m in DETECTORS] or [active]
    models = ui_choice(st.sidebar.multiselect, "检测模型", DETECTORS, default=default, key="detection_models",
                                    placeholder="选择一个或多个模型", help="同时选择多个模型可逐框对比。")
    if models:
        st.session_state["active_detector"] = models[0]
        if st.query_params.get("detector") != models[0]:
            st.query_params["detector"] = models[0]
        if st.query_params.get("detectors") != ",".join(models):
            st.query_params["detectors"] = ",".join(models)
    return models


def load_comparison_predictions(models, frames, poses, times, namespaces):
    paths = {}
    missing = []
    problems = []
    for model in models:
        paths[model] = []
        for n, (scans, _, _) in frames.items():
            try:
                path = prediction_path(scans, model)
                if not path.is_file():
                    missing.append((model, n, scans, path))
                    path = None
            except (OSError, ValueError, RuntimeError) as error:
                path = None
                problems.append(f"{model} 第 {n} 帧：{error}")
            paths[model].append(path)
    st.caption("　·　".join(f"{model} 已就绪 {sum(p is not None for p in files)}/{len(files)} 帧"
                          for model, files in paths.items()))
    if problems:
        st.warning(problems[0])
    if missing and not public_site() and st.button(f"运行缺少的 {len(missing)} 项检测", type="primary"):
        bar = st.progress(0.)
        for i, (model, n, scans, path) in enumerate(missing):
            bar.progress(i/len(missing), text=f"{model} · 第 {n} 帧")
            try:
                run_detector(scans, path, model)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                st.error(f"{model} 第 {n} 帧推理中断，可重试剩余任务。{error}")
                break
        else:
            st.rerun()
        bar.empty()
    sensors = [r[1] for r in frames.values()]
    predictions = {}
    for model, files in paths.items():
        if len(files) == 1:
            observations = [ego_predictions(files[0], sensors[0]) if files[0] else []]
        else:
            observations = window_predictions(tuple(files), sensors, poses, times, namespaces)
        predictions[model] = [
            [dict(b, id=f"{model}/{b['id']}", detector=model) for b in boxes] if path else None
            for path, boxes in zip(files, observations)
        ]
    return paths, predictions


def comparison_controls(data, index, scope):
    with st.expander("检测模型对比", expanded=True):
        whole = len(data.frames) > 1 and st.radio("统计范围", ["当前分析帧", "整个窗口"], horizontal=True,
                                                  key="detect_summary_range") == "整个窗口"
        indices = range(len(data.frames)) if whole else [index]
        result = data.report(indices)
        if result["models"]:
            dataframe([{"模型": row["model"], "匹配": row["matched"], "误检": row["false_positive"],
                           "漏检": row["missed"], "精确率": _percent(row["precision"]),
                           "召回率": _percent(row["recall"]),
                           "平均中心误差 (m)": round(row["center_error_m"], 3) if row["center_error_m"] is not None else None}
                          for row in result["models"]], hide_index=True, width="stretch")
        st.caption(f"共同就绪 {result['scored_frames']}/{result['requested_frames']} 帧 · "
                   f"匹配半径 {data.radius:g} m · {RULE}")
        choices = {"全部框": None}
        for m in data.models:
            for kind, label in ERROR_TYPES.items():
                if kind == "shared_miss":
                    choices[label] = (data.models[0], kind)
                else:
                    choices[f"{m} · {label}"] = (m, kind)
        key = "detect_difference_" + scope
        pending = st.session_state.pop("detect_difference_pending", None)
        if pending and pending["scope"] == scope:
            label = ERROR_TYPES[pending["kind"]]
            st.session_state[key] = label if pending["kind"] == "shared_miss" else f"{pending['model']} · {label}"
            st.session_state["detection_difference_filter"] = pending
        mode = ui_choice(st.selectbox, "高亮检测差异", list(choices), key=key,
                            on_change=lambda: st.session_state.pop("detection_difference_filter", None))
        if choices[mode] is None:
            return {}
        model, kind = choices[mode]
        label = ERROR_TYPES[kind]
        saved = st.session_state.get("detection_difference_filter", {})
        if saved.get("scope") != scope or saved.get("model") != model or saved.get("kind") != kind:
            saved = {}
        hits = {i: {b["id"] for b in data.objects(i, model, kind, saved.get("category"))}
                for i in saved.get("positions", range(len(data.frames)))}
        where = data.addresses[index]
        class_note = f" · {saved['category']}" if saved.get("category") else ""
        st.caption(f"{where[0]} 第 {where[1]} 帧 · {label}{class_note} · "
                   + (f"高亮 {len(hits.get(index, ()))} 个框" if not data.missing[index] else "等待模型预测"))
        return hits


def _percent(value):
    return "—" if value is None else f"{value:.1%}"
