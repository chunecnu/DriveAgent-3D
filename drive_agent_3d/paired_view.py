"""Matched validation-frame comparison with a local point viewer and a GPT tool."""


import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .model_labels import model_label
from .public_site import chat_enabled, public_site
from .i18n import ui_choice, dataframe

from .workspace_layout import scene_plot, workspace_panels

from .box_cloud import DEFAULT, selected_mode, semantic_background

from . import APP_NAME
from .general_chat import render_general_chat
from .chat_layout import show_messages, show_tool_log
from .frame_chat import complete_chat_turn, frame_chat
from .local_inference import CHECKPOINTS, prediction_directory, run_prediction
from .nuscenes_classes import NAMES, RAW_TO_TRAIN
from .nuscenes_lidarseg import read_frame
from .paired_predictions import BASELINE, RANGEPROTO, VIEWS, PairedFrame, build_paired_agent
from .spatial_query import SpatialQuery, calibrations_for, ego_coordinates
from .paired_window import PairedWindow, build_window_agent, contiguous_runs, correction_masks
from .validation_predictions import RUNS, prediction_archive, read_prediction


def comparison_figure(points, frame, group, pair=None, selection=None):
    fig = go.Figure()
    background = frame.valid.copy() if selected_mode() == DEFAULT else np.ones(len(points), dtype=bool)
    groups = [("corrected", "纠正点", "#03ae86", frame.corrected),
              ("new_errors", "新增误分", "#fa673e", frame.new_errors)]
    if pair is not None:
        _, corrected = correction_masks(frame, *pair)
        groups = [("corrected", f"{pair[0]} → {pair[1]} 的纠正点", "#03ae86", corrected)]
    if selection is not None:
        mask = np.zeros(len(points), dtype=bool)
        mask[selection["indices"]] = True
        groups = [("spatial", selection["category"], "#ff532b", mask)]
        group = "spatial"
    for key, title, color, mask in groups:
        if group not in ("both", key):
            continue
        background &= ~mask
        rows = np.flatnonzero(mask)
        xyz = points[rows]
        # Columns retain original point indices and unambiguous per-model labels.
        names = np.asarray(NAMES)
        details = np.column_stack((rows, np.where(frame.valid[rows], names[frame.truth[rows]], "忽略"), names[frame.reference[rows]],
                                   names[frame.candidate[rows]]))
        fig.add_scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
                          name=f"{title} · {len(rows):,}", marker=dict(size=3.3, color=color),
                          customdata=details, hovertemplate="原始点 #%{customdata[0]}<br>真值 %{customdata[1]}"
                          f"<br>{frame.context['reference']} %{{customdata[2]}}"
                          f"<br>{frame.context['candidate']} %{{customdata[3]}}<extra></extra>")
    xyz = points[background]
    fig.add_scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
                      marker=dict(size=1.6, color="#929fa6"), opacity=0.18,
                      name="其余点", hoverinfo="skip")
    fig.update_layout(height=550, uirevision=frame.context["sample_data_token"],
                      margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"),
                      scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)",
                                 zaxis_title="z (m)"))
    return fig


def render_paired_view(root, scenes, raw_names, token_index):
    models_panel = st.sidebar.container(key="seg_models")
    live = not public_site() and models_panel.radio("对比数据来源", ["已保存的验证预测（10 视图）", "本机 GPU 推理（单视图）"]) == "本机 GPU 推理（单视图）"
    options = list(CHECKPOINTS if live else RUNS)
    reference = ui_choice(models_panel.selectbox, "参考模型 A", options, index=options.index(BASELINE))
    others = [name for name in options if name != reference]
    candidate = ui_choice(models_panel.selectbox, "对比模型 B", others,
                                     index=others.index(RANGEPROTO) if RANGEPROTO in others else 0)
    if live:
        # The archived validation run indexes the annotated validation split.
        tokens = token_index(prediction_archive(BASELINE))
    else:
        directories = [prediction_archive(name) for name in (reference, candidate)]
        tokens = token_index(directories[0]) & token_index(directories[1])
    matches = {name: [i for i, f in enumerate(series, start=1) if f.token in tokens]
               for name, series in scenes.items()}
    choices = [name for name, numbers in matches.items() if numbers]
    if not choices:
        st.warning("当前组合没有可对比的验证关键帧。")
        render_general_chat()
        return
    scene_panel = st.sidebar.container(key="seg_scene_comparison")
    scene = ui_choice(scene_panel.selectbox, "驾驶场景", choices, key="paired_scene")
    sequence = scene_panel.radio("对比范围", ["单帧", "连续多帧"]) == "连续多帧"
    if sequence:
        runs = contiguous_runs(matches[scene])
        longest = max(map(len, runs))
        if longest < 2:
            st.info("此场景没有两个模型共有的连续关键帧。")
            render_general_chat()
            return
        count = ui_choice(scene_panel.selectbox, "连续关键帧数", range(2, longest + 1), index=min(5, longest) - 2)
        starts = [n for run in runs for n in run[:max(0, len(run) - count + 1)]]
        start = ui_choice(scene_panel.selectbox, "起始验证帧", starts)
        numbers = list(range(start, start + count))
    else:
        numbers = [ui_choice(scene_panel.selectbox, "验证关键帧", matches[scene], key=f"paired_frame_{scene}")]
    protocol = "本机 GPU 单视图" if live else "验证集 10 视图"
    context = {"scene": scene, "reference": reference, "candidate": candidate, "protocol": protocol}
    models = (reference, candidate)
    sources = {}
    missing = []
    for number in numbers:
        record = scenes[scene][number - 1]
        scan = root / record.scan_path
        dirs = [prediction_directory(scan, name) for name in models] if live else directories
        sources[number] = record, dirs
        if live:
            for name, directory in zip(models, dirs):
                if not (directory / f"{record.token}_pred.npy").is_file():
                    missing.append((number, record, scan, name, directory))
    if missing:
        st.info(f"所选帧还需要生成 {len(missing)} 份模型预测。")
        if st.button("运行所选模型分割"):
            for number, record, scan, name, directory in missing:
                with st.spinner(f"正在运行第 {number} 帧 · {name}…"):
                    run_prediction(scan, record.token, directory, scan.stat().st_size // 20, name)
            st.rerun()
        render_general_chat({**context, "frames": numbers, "预测就绪": False})
        return
    frames, clouds = {}, {}
    for number, (record, dirs) in sources.items():
        points, raw = read_frame(root, record, raw_names)
        predictions = [read_prediction(directory, record.token, len(points)) for directory in dirs]
        clouds[number] = points
        frames[number] = PairedFrame({**context, "frame": number, "sample_data_token": record.token},
                                     RAW_TO_TRAIN[raw], *predictions)
    if sequence:
        window = PairedWindow({**context, "first_frame": numbers[0], "last_frame": numbers[-1]}, frames)
        render_paired_window(root, window, clouds, scenes[scene], f"pair_window_{root}_{scene}_{reference}_{candidate}_{protocol}_{numbers[0]}_{numbers[-1]}")
        return
    number = numbers[0]
    frame, points = frames[number], clouds[number]
    key = f"compare_{reference}_{candidate}_{protocol}_{frame.context['sample_data_token']}"
    chat = frame_chat(key)
    if chat["pending"] is not None:
        st.session_state[key] = chat["pending"]
        chat["pending"] = None
    group = st.sidebar.container(key="seg_layers").radio("高亮范围", list(VIEWS), format_func=VIEWS.get, key=key,
                             on_change=lambda: chat.pop("spatial_selection", None))
    st.header("双模型分割对比")
    st.caption(f"{scene} · 第 {number} 帧 · A：{model_label(reference)} → B：{model_label(candidate)} · {protocol}")
    corrected, added = int(frame.corrected.sum()), int(frame.new_errors.sum())
    st.write(f"有效点 **{frame.valid.sum():,}** · 纠正 **{corrected:,}** · 新增误分 **{added:,}**"
             f" · 正确点净变化 **{corrected-added:+,}**")
    plot, assistant = workspace_panels()
    selection = chat.get("spatial_selection")
    frame.spatial = SpatialQuery(ego_coordinates(root, sources[number][0], points), frame.truth,
                                 frame.candidate, "candidate", selection, reference=frame.reference)
    if selection is not None:
        plot.caption(f"{selection['category']} · 自车坐标系 · 命中 {len(selection['indices']):,} 点")
        if plot.button("退出空间高亮"):
            chat.pop("spatial_selection")
            st.rerun()
    fig = comparison_figure(points, frame, group, selection=selection)
    semantic_background(fig, plot, root, frame.context["sample_data_token"])
    scene_plot(plot, fig, ego_pose=np.linalg.inv(calibrations_for(root)[sources[number][0].calibration_token]), key=f"plot_{key}",
                      config={"scrollZoom": True, "displaylogo": False})
    with assistant:
        st.subheader(APP_NAME)
        show_messages(chat["messages"])
        enabled = chat_enabled()
        if not enabled:
            st.caption("配置项目 API 密钥后可启用对话。")
        prompt = st.chat_input("这一帧纠正了哪些点，又新增了哪些误分？", key=f"prompt_{key}",
                               disabled=not enabled)
        if prompt:
            complete_chat_turn(chat, prompt, frame, build_paired_agent)
            chat["events"].extend(frame.events)
            if frame.spatial.selection is not None:
                chat["spatial_selection"] = frame.spatial.selection
            if frame.focus is not None:
                chat.pop("spatial_selection", None)
            chat["pending"] = frame.focus
            st.rerun()
        show_tool_log(chat["events"])
    with st.expander("逐类变化明细"):
        for category, label in [("corrected", "纠正点"), ("new_errors", "新增误分")]:
            st.write(label)
            rows = [{"真值": r["truth"], reference: r["reference"], candidate: r["candidate"],
                     "点数": r["points"]} for r in frame.transitions(category)]
            if rows:
                dataframe(rows, hide_index=True, width="stretch")
            else:
                st.caption("本帧没有此类变化。")

def render_paired_window(root, window, clouds, series, key):
    chat = frame_chat(key)
    current_key = f"visible_{key}"
    if chat["pending"] is not None:
        st.session_state[current_key] = chat["pending"]
        chat["pending"] = None
    current = ui_choice(st.sidebar.container(key="seg_scene_cursor").selectbox, "当前显示帧", list(window.frames), key=current_key)
    ctx = window.context
    st.header("连续关键帧双模型对比")
    st.caption(f"{ctx['scene']} · 第 {ctx['first_frame']}–{ctx['last_frame']} 帧 · "
               f"A：{ctx['reference']} → B：{ctx['candidate']} · {ctx['protocol']}")
    plot, assistant = workspace_panels()
    ranking = chat.get("ranking")
    pair = None
    if ranking:
        pair = (ranking["truth_class"], ranking["wrong_class"])
        row = next(r for r in ranking["rows"] if r["frame"] == current)
        plot.write(f"第 {current} 帧 · A 将 {pair[0]} 错分为 {pair[1]} 共 {row['reference_errors']} 点，"
                   f"B 纠正 {row['corrected']} 点（绿色）")
        if plot.button("退出纠正点高亮", key=f"clear_{key}"):
            chat.pop("ranking")
            st.rerun()
    frame = window.frames[current]
    fig = comparison_figure(clouds[current], frame, "both", pair)
    semantic_background(fig, plot, root, frame.context["sample_data_token"])
    scene_plot(plot, fig, ego_pose=np.linalg.inv(calibrations_for(root)[series[current-1].calibration_token]),
                      key=f"cloud_{key}", config={"scrollZoom": True, "displaylogo": False})
    with assistant:
        st.subheader(APP_NAME)
        show_messages(chat["messages"])
        enabled = chat_enabled()
        if not enabled:
            st.caption("配置项目 API 密钥后可启用对话。")
        prompt = st.chat_input("这几帧整体的 mIoU 各是多少？", key=f"prompt_{key}", disabled=not enabled)
        if prompt:
            complete_chat_turn(chat, prompt, window, build_window_agent)
            chat["events"].extend(window.events)
            if window.ranking is not None:
                chat["ranking"] = window.ranking
                chat["pending"] = window.ranking["jump_to"]
            st.rerun()
        show_tool_log(chat["events"])
    if ranking:
        with st.expander("逐帧纠正比例", expanded=True):
            dataframe([{"帧号": r["frame"], "A 的该类误分点": r["reference_errors"],
                           "B 纠正点": r["corrected"], "纠正率 (%)": r["percent"]}
                          for r in ranking["rows"]], hide_index=True, width="stretch")
