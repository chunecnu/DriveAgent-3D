"""Streamlit view for nuScenes 16-class ground truth and validation predictions."""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .public_site import public_site

from .model_labels import model_label
from .i18n import ui_choice, dataframe

from .workspace_layout import scene_metadata, scene_toolbar, scene_plot, workspace_panels

from .box_cloud import DEFAULT, selected_mode, semantic_background

from .frame_chat import frame_chat, render_frame_chat
from .general_chat import render_general_chat
from .semantic_filter import GRAY, HIGHLIGHT, SemanticFilter, SOURCE_LABEL, class_distribution, filter_caption, selection_controls, show_background_control
from .spatial_query import SpatialQuery, calibrations_for, ego_coordinates
from .local_inference import CHECKPOINTS, prediction_directory, run_prediction
from .nuscenes_classes import COLORS, NAMES, RAW_TO_TRAIN
from .nuscenes_lidarseg import DEFAULT_ROOT, VERSION, load_index, read_frame
from .sequence_view import render_sequence
from .scene_playlist import choose_clips
from .semantic_commands import SceneSegmentation, batch_summary, restore_batch_page
from .segmentation_diagnosis import ERROR_COLORS, diagnosis_controls, error_masks
from .segmentation_errors import confusion_matrix, ranked_errors
from .validation_predictions import RUNS, available_frames, prediction_archive, read_prediction

index_for = st.cache_resource(show_spinner="首次读取 nuScenes 场景和关键帧索引…")(load_index)
prediction_tokens = st.cache_data(show_spinner=False, ttl=300)(available_frames)


def add_points(fig, points, name, color, size=2, **options):
    fig.add_scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                      name=name, marker=dict(size=size, color=color), **options)


def show_error_pairs(matrix, key):
    pairs = ranked_errors(matrix)
    st.subheader("误分对")
    if not pairs:
        st.caption("本帧没有标注为有效类别的误分点。")
        return None
    st.caption("选择一行可定位该组点；取消选择可查看全部误分点。")
    table = {"真值": [NAMES[i] for i, _, _ in pairs],
             "预测": [NAMES[j] for _, j, _ in pairs],
             "点数": [n for _, _, n in pairs]}
    event = dataframe(table, hide_index=True, width="stretch", height=385,
                         on_select="rerun", selection_mode="single-row", key=key)
    rows = event.selection.rows
    return pairs[rows[0]] if rows else None


def render_lidarseg():
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    restore_batch_page()
    from .instance_case_view import PAGE, render_cases
    if st.session_state.get("instance_case_route") or (st.query_params.get("view")=="instance-cases" and "seg_scope" not in st.session_state):
        st.session_state["seg_scope"] = PAGE
    scope = st.sidebar.container(key="seg_scope_menu").radio("浏览范围", ["全部标注帧", "验证集预测对比", *([] if public_site() else ["本机 GPU 推理"]), "双模型对比", PAGE], key="seg_scope")
    compare = scope == "验证集预测对比"
    live = scope == "本机 GPU 推理"
    pred = None
    try:
        all_scenes, raw_names = index_for(root)
        if scope == PAGE:
            render_cases(root, all_scenes)
            return
        if scope == "双模型对比":
            from .paired_view import render_paired_view

            render_paired_view(root, all_scenes, raw_names, prediction_tokens)
            return
        st.header("点云语义分割")
        scenes = all_scenes
        models_panel = st.sidebar.container(key="seg_models") if live or compare else None
        model = ui_choice(models_panel.selectbox, "分割模型", list(CHECKPOINTS)) if live else None
        directory = None
        if compare:
            model = ui_choice(models_panel.selectbox, "已保存的模型预测（10 视图）", list(RUNS))
            directory = prediction_archive(model)
            tokens = prediction_tokens(directory)
            scenes = {scene: [f for f in series if f.token in tokens]
                      for scene, series in scenes.items()}
            scenes = {scene: series for scene, series in scenes.items() if series}
            if not scenes:
                st.warning(f"没有匹配的验证集预测，请检查 {directory}")
                render_general_chat()
                return
        commands = SceneSegmentation(root, all_scenes, tuple(scenes), model, directory, live)
        report = st.session_state.get("semantic_batch")
        if report and report["scope"] == scope and report["model"] == model:
            batch_summary(report)
        scene_field, view_field, cursor_field = scene_toolbar([1, 1, 1.15])
        from .scene_stream import view_mode, render_stream, ALL, CUSTOM

        view = view_mode(view_field, "seg_view")
        if view in (ALL, CUSTOM):
            # Filter which scenes to offer, never renumber native scans across a prediction gap.
            render_stream(
                "nuscenes", view, list(scenes), scene_field, cursor_field,
                scenes=all_scenes, root=root, raw_names=raw_names,
                archive=directory, model=model, live=live,
            )
            return
        scene = ui_choice(scene_field.selectbox, "驾驶场景", list(scenes), key="seg_scene")
        if view == "多场景连播":
            cursor_field.caption("在侧栏选择场景和各自的起止帧")
            clips = choose_clips(scene, {name: len(all_scenes[name]) for name in scenes}, "seg_playlist",
                                 sidebar=st.sidebar.container(key="seg_scene_playlist"))
            render_sequence(root, all_scenes, raw_names, scene, 1, model, directory, live, commands, clips, models_panel=models_panel)
            return
        sequence = view == "连续多帧"
        series = all_scenes[scene] if sequence else scenes[scene]
        frame_field, count_field = cursor_field.columns(2, gap="small") if sequence else (cursor_field, None)
        number = ui_choice(frame_field.selectbox, "起始帧" if sequence else "关键帧", range(1, len(series) + 1),
                                       key=f"frame_{scene}")
        if sequence:
            render_sequence(root, all_scenes, raw_names, scene, number, model, directory, live, commands, count_field=count_field, models_panel=models_panel)
            return
        frame = series[number - 1]
        points, raw = read_frame(root, frame, raw_names)
        labels = RAW_TO_TRAIN[raw]
        if compare:
            pred = read_prediction(directory, frame.token, len(labels))
        if live:
            models_panel.caption(f"{model_label(model)} · 单视图 · 5 cm 体素")
            scan = root / frame.scan_path
            directory = prediction_directory(scan, model)
            cached = (directory / f"{frame.token}_pred.npy").is_file()
            if models_panel.button("运行分割", type="primary", disabled=cached):
                with st.spinner("正在加载模型并计算当前帧…"):
                    run_prediction(scan, frame.token, directory, len(labels), model)
                st.rerun()
            if cached:
                pred = read_prediction(directory, frame.token, len(labels))
                models_panel.caption("本帧推理结果已就绪")
    except (OSError, ValueError, RuntimeError, IndexError, KeyError) as error:
        st.error(f"读取 nuScenes 帧或预测失败：{error}")
        render_general_chat()
        return

    modes = ["语义真值", "模型预测", "误分点", "原始反射强度"] if pred is not None else ["语义真值", "原始反射强度"]
    context_key = f"{scope}_{model}_{frame.token}"
    mode_key = f"color_{context_key}_{pred is not None}"
    pair_key = f"pairs_{context_key}"
    chat = frame_chat(context_key)
    matrix = confusion_matrix(labels, pred) if pred is not None else None
    protocol = ("本机 GPU 单视图预测" if live else "验证集 10 视图预测") if pred is not None else "语义真值"
    context = {"scene": scene, "frame": number, "sample_data_token": frame.token,
               "model": model if pred is not None else "人工标注", "protocol": protocol,
               "prediction_available": pred is not None}
    if chat["pending"] is not None and pred is not None:
        st.session_state[mode_key] = "误分点"
        st.session_state[pair_key] = {"selection": {"rows": [chat["pending"]], "columns": [], "cells": []}}
        chat["pending"] = None
    if mode_key not in st.session_state:
        st.session_state[mode_key] = "模型预测" if live and pred is not None else "语义真值"
    if pred is None and (chat.get("class_filter") or {}).get("source") == "prediction":
        chat.pop("class_filter")
    source = chat.pop("filter_source_pending", None)
    if source and SOURCE_LABEL[source] in modes:
        st.session_state[mode_key] = SOURCE_LABEL[source]
    def reset_selection():
        chat.pop("nearest_window", None)
        chat.pop("diagnosis", None)
        chat.pop("spatial_selection", None)
        chat.pop("class_filter", None)
    mode = st.sidebar.container(key="seg_layers").radio("点云着色", modes, key=mode_key, on_change=reset_selection)
    scene_metadata([("数据集", VERSION), ("关键帧", f"{number} / {len(series)}"),
                    ("类别", "16 类"), ("分割依据", context["model"]), ("坐标系", "LIDAR_TOP")])
    valid = labels >= 0
    chart_panel, detail_panel = workspace_panels()
    plot_slot = chart_panel.container()
    ego_xyz = ego_coordinates(root, frame, points)
    default_source = "prediction" if pred is not None and mode != "语义真值" else "truth"
    selection = chat.get("spatial_selection")
    semantic = SemanticFilter({number: (ego_xyz, labels, pred)}, chat.get("class_filter"))
    if live:
        semantic.load_prediction = lambda n, size: commands.labels(frame, size)
    from .nuscenes_nearest import nuscenes_action
    from .sequence_view import annotation_boxes
    nearest_action = nuscenes_action(chat, scene, semantic, lambda n: annotation_boxes(root, frame.token))
    with detail_panel:
        render_frame_chat(chat, context, matrix, SpatialQuery(ego_xyz, labels, pred, default_source, selection), semantic, commands, nearest_action)
    class_distribution(detail_panel, chat, semantic, [number], default_source)
    fig = go.Figure()
    diagnosis = chat.get("diagnosis") if pred is not None else None
    nearest = chat.get("nearest_window")
    if nearest:
        hit = nearest["rows"][number]
        mask = np.zeros(len(points), dtype=bool)
        mask[hit["indices"]] = True
        add_points(fig, points[~mask], "背景点", "#85909a", size=1.7, opacity=.55)
        if mask.any():
            identity = hit["instance_id"]
            add_points(fig, points[mask], f"{nearest['category']} #{identity}", nearest["colors"][identity], size=3.6)
        if chart_panel.button("清除高亮", key="nusc_nearest_clear"):
            chat.pop("nearest_window")
            st.rerun()
    elif diagnosis:
        masks = error_masks(labels, pred, diagnosis["focus"]["category"])
        add_points(fig, points[~(masks["漏分"] | masks["误检"])], "背景点", GRAY, size=1.7, opacity=.42)
        for title, mask in masks.items():
            add_points(fig, points[mask], title, ERROR_COLORS[title], size=3.6)
    elif semantic.selection:
        spec = semantic.selection
        rows = semantic.indices(number)
        source_labels = pred if spec["source"] == "prediction" else labels
        chart_panel.write(f"{filter_caption(spec)} · {len(rows):,} 点")
        show_background_control(chart_panel, chat)
        background = spec.get("background", "gray")
        if background != "hidden":
            rest = np.ones(len(points), dtype=bool)
            rest[rows] = False
            tint = GRAY
            if background == "semantic":
                palette = np.asarray([GRAY, *COLORS])
                tint = palette[source_labels[rest].astype(int) + 1]
            add_points(fig, points[rest], "背景点", tint, size=1.7, opacity=.42, hoverinfo="skip")
        if chart_panel.button("恢复全部点云" if background == "hidden" else "清除高亮"):
            chat.pop("class_filter", None)
            st.rerun()
        for category in spec["categories"]:
            cid = NAMES.index(category)
            keep = rows[source_labels[rows] == cid]
            add_points(fig, points[keep], category, HIGHLIGHT[cid], size=3.6, customdata=keep,
                       hovertemplate="原始点 #%{customdata}<extra></extra>")
    elif selection is not None:
        rows = selection["indices"]
        source_label = "语义真值" if selection["source"] == "truth" else model
        chart_panel.write(f"{source_label} · {selection['category']} · 命中 {len(rows):,} 点")
        chart_panel.caption("前后左右以自车朝向为准，距离从自车中心在水平面上量取。")
        if chart_panel.button("退出空间高亮"):
            chat.pop("spatial_selection", None)
            st.rerun()
        rest = np.ones(len(points), dtype=bool)
        rest[rows] = False
        add_points(fig, points[rest], "其余点", "#929fa6", opacity=0.15, hoverinfo="skip")
        add_points(fig, points[rows], selection["category"], "#ff532b", customdata=rows,
                   hovertemplate="原始点 #%{customdata}<extra></extra>")
    elif mode == "原始反射强度":
        fig.add_scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                          name="LiDAR", marker=dict(size=2, color=points[:, 3],
                          colorscale="Viridis", showscale=True, colorbar=dict(title="反射强度")))
    elif mode == "误分点":
        with detail_panel:
            selected = show_error_pairs(matrix, pair_key)
        if selected is None:
            correct = valid & (pred == labels)
            wrong = valid & (pred != labels)
            add_points(fig, points[correct], "预测正确", "#8b99a3", opacity=0.25)
            for true_id in np.unique(labels[wrong]):
                mask = wrong & (labels == true_id)
                add_points(fig, points[mask], NAMES[true_id], COLORS[true_id],
                           text=np.asarray(NAMES)[pred[mask]],
                           hovertemplate="真值 " + NAMES[true_id] + "<br>预测 %{text}<extra></extra>")
        else:
            true_id, pred_id, count = selected
            mask = (labels == true_id) & (pred == pred_id)
            pair_label = f"{NAMES[true_id]} → {NAMES[pred_id]}"
            add_points(fig, points[valid & ~mask], "其余有效点", "#8b99a3",
                       opacity=0.15, hoverinfo="skip")
            add_points(fig, points[mask], pair_label, "#ee572c",
                       hovertemplate=pair_label + "<extra></extra>")
            detail_panel.write(f"已高亮 **{count:,}** 个点 · {pair_label}")
    else:
        shown = pred if mode == "模型预测" else labels
        for i in np.unique(shown):
            if i >= 0:
                add_points(fig, points[shown == i], NAMES[i], COLORS[i])
        if mode == "语义真值" and (~valid).any():
            add_points(fig, points[~valid], "忽略点", "#999999", visible=True if selected_mode() != DEFAULT else "legendonly")

    if mode == "误分点" and not diagnosis and selection is None and not semantic.selection and selected_mode() != DEFAULT:
        add_points(fig, points[~valid], "忽略点", "#999999", opacity=.2, hoverinfo="skip")
    if (semantic.selection or {}).get("background") != "hidden":
        semantic_background(fig, chart_panel, root, frame.token)
    fig.update_layout(height=570, margin=dict(l=0, r=0, t=0, b=0), uirevision=scene,
                      legend=dict(orientation="h", x=.015, xanchor="left", y=.01, yanchor="bottom",
                                  maxheight=.13, font_size=10),
                      scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)",
                                 zaxis_title="z (m)", camera=dict(eye=dict(x=0.9, y=-1.25, z=1.1))))
    scene_plot(plot_slot, fig, ego_pose=np.linalg.inv(calibrations_for(root)[frame.calibration_token]), key="lidarseg_cloud",
                    config={"scrollZoom": True, "displaylogo": False})
    selection_controls(chart_panel, chat, semantic, [number])
    if matrix is not None:
        diagnosis_controls(chart_panel, chat, {number: matrix}, {number: (scene, number)})
    if mode == "误分点":
        with st.expander("16 × 16 混淆矩阵（点数）"):
            st.caption("行是真值，列是预测；对角线是预测正确的点。已排除忽略点。")
            table = {"真值 ↓ / 预测 →": list(NAMES)}
            table.update({name: matrix[:, j] for j, name in enumerate(NAMES)})
            dataframe(table, hide_index=True, width="stretch")
    counts = np.bincount(labels[valid], minlength=len(NAMES))
    total = int(valid.sum())
    with st.expander(f"标注类别明细 · {total:,} 个有效点 · {len(labels)-total:,} 个忽略点"):
        if pred is not None:
            errors = int(matrix.sum() - matrix.trace())
            st.caption(f"{model_label(model)} · {protocol} · 有效点中 {errors:,} 个误分点")
        dataframe({"训练 ID": np.arange(16), "训练类别": NAMES, "真值点数": counts,
                      "占有效点 (%)": np.round(counts * 100 / max(total, 1), 2)},
                     hide_index=True, width="stretch")
    with st.expander("帧标识与数据文件"):
        files = {"sample_data_token": frame.token, "timestamp_us": frame.timestamp,
                 "point_cloud": frame.scan_path, "ground_truth": frame.label_path}
        if pred is not None:
            files["prediction"] = str(directory / f"{frame.token}_pred.npy")
        st.json(files)
