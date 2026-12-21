"""Dataset-specific workspace using the shared replay and conversation panels."""

from functools import partial
from typing import Literal
from uuid import uuid4

import numpy as np
import streamlit as st

from .public_site import public_site

from .model_labels import model_label
from .i18n import ui_choice, dataframe
from agents import Agent, function_tool

from . import APP_NAME
from .general_chat import render_general_chat
from .seg_eval import single_review as solo_review
from .replay_view import cloud_packet, replay, rgb, streamed_scan
from .semantickitti import (
    COLORS,
    MODELS,
    NAMES,
    PREDICTIONS,
    ZH,
    ious,
    metrics,
    nearest_instance,
    prediction,
    read_panoptic_scan,
    sequence_root,
    trajectory,
)
from .semantickitti_errors import (
    ERROR_MODES,
    class_name,
    error_report,
    pair_filter,
    point_mask,
)
from .semantickitti_inference import (
    GPU_MODELS,
    missing_frames,
    output_paths,
    run_window,
)
from .semantickitti_nearest import measure_window, receipt_text, simple_window_category, window_receipt
from .workspace_layout import scene_metadata, scene_toolbar, workspace_panels
from .semantickitti_case_controls import case_library
from .semantickitti_review import DEFAULT_PAIR, LAYER_COLORS, REVIEW_MODELS, review_layers, scan_signature
from .semantickitti_review_controls import apply_review, review_controls, review_tools, session_review

GT = "原始标注"
INTENSITY = "反射强度"
PALETTE = rgb(("#85909a", *COLORS))
INSTANCE_COLOR = "#ffd166"


def summary(counts, matrix):
    result = {"points_by_class": dict(zip(NAMES, counts.tolist()))}
    if matrix is not None:
        result["ignored_gt_points_by_predicted_class"] = dict(
            zip(NAMES, (counts - matrix.sum(axis=0)).tolist())
        )
        result["false_positive_points"] = dict(
            zip(NAMES, (matrix.sum(axis=0) - matrix.diagonal()).tolist())
        )
        result["false_negative_points"] = dict(
            zip(NAMES, (matrix.sum(axis=1) - matrix.diagonal()).tolist())
        )
        scores = ious(matrix)
        result["per_class_iou_percent"] = {
            name: round(float(v), 3) for name, v in zip(NAMES, scores) if np.isfinite(v)
        }
        result["miou_percent"] = (
            round(float(np.nanmean(scores)), 3) if np.isfinite(scores).any() else None
        )
    return result


def queue_highlight(key, value):
    for pending in (solo_review.PENDING, solo_review.CURRENT, "sk_pending_classes", "sk_pending_errors", "sk_pending_instance", "sk_pending_review", "sk_pending_nearest"):
        st.session_state.pop(pending, None)
    st.session_state[key] = value


def highlight_nearest_window(folder, numbers, source, category):
    if source != GT or folder is None:
        return {"error": "逐帧最近实例使用原始实例标注，请在点云着色中选择「原始标注」。"}
    try:
        selection = measure_window(folder, numbers, category)
    except (ValueError, OSError) as error:
        return {"error": str(error)}
    queue_highlight("sk_pending_nearest", selection)
    return window_receipt(selection)


def local_nearest_reply(command, lang, *, folder, numbers, source, frame_number=None):
    from .semantickitti_targets import rank_reply, vehicle_count
    count = vehicle_count(command)
    if count:
        return rank_reply(folder, numbers, source, frame_number, count, lang)
    category = simple_window_category(command)
    if category is None:
        return None
    result = highlight_nearest_window(folder, numbers, source, category)
    if "error" in result:
        from .i18n import tr
        return tr(result["error"], lang)
    return receipt_text(result, lang)


def kitti_agent(rows, model, *, folder=None, source=None, sequence_scans=None):
    @function_tool
    def inspect_semantickitti(frame: int | None = None) -> dict:
        """Get full-resolution class counts and, for model predictions with GT, mIoU. Frame is the native zero-based scan ID. Omit for the entire selected window."""
        if frame is not None and frame not in rows:
            return {"error": "帧号超出所选范围。"}
        selected = list(rows.values()) if frame is None else [rows[frame]]
        if selected[0][0] is None:
            return {"points": sum(row[2] for row in selected), "display": INTENSITY}
        counts = sum(row[0] for row in selected)
        matrix = (
            sum(row[1] for row in selected)
            if all(row[1] is not None for row in selected)
            else None
        )
        return summary(counts, matrix)

    @function_tool
    async def highlight_semantickitti(categories: list[str]) -> dict:
        """Highlight named classes across the selected scans. Empty list clears. Accept training class names or Chinese."""
        if next(iter(rows.values()))[0] is None:
            return {"error": "当前为反射强度视图，请先选择语义标注或模型结果。"}
        try:
            names = [class_name(c) for c in categories]
        except ValueError as exc:
            return {"available_classes": NAMES, "error": str(exc)}
        queue_highlight("sk_pending_classes", list(dict.fromkeys(names)))
        return {
            "classes": names,
            "frames": list(rows),
            "points": sum(
                int(row[0][NAMES.index(c)]) for row in rows.values() for c in set(names)
            ),
        }

    @function_tool
    async def diagnose_semantickitti_errors(
        mode: Literal["related", "missed", "spurious", "pair"],
        categories: list[str],
        predicted: str | None = None,
        frame: int | None = None,
        highlight: bool = True,
    ) -> dict:
        """Compare original points against GT. related: truth OR prediction in classes;
        missed: truth in classes; spurious: prediction in classes; pair: one truth class
        to predicted. Empty categories selects all errors. Omit frame for the selected
        window. With highlight=true apply the exact filter and seek to a requested frame.
        """
        try:
            names = list(dict.fromkeys(class_name(c) for c in categories))
            dest = class_name(predicted) if predicted else None
            pairs = pair_filter(mode, names, dest)
            result = error_report(rows, pairs, frame)
        except ValueError as exc:
            return {"error": str(exc)}
        if highlight:
            queue_highlight("sk_pending_errors", dict(
                mode=mode, categories=names, predicted=dest, frame=frame
            ))
        return {
            **result,
            "highlight": highlight,
            "mode": mode,
            "categories": names,
            "predicted": dest,
            "frame": frame,
        }

    @function_tool
    async def locate_nearest_semantickitti_instance(
        category: str,
        window_position: int | None = None,
        scan_id: int | None = None,
        highlight: bool = True,
    ) -> dict:
        """Find one nearest annotated object of a class in one scan, using original instance IDs.
        For '第十五帧' use window_position=15 (one-based within the selected window).
        For an explicit scan ID or the captured playback cursor use scan_id (native zero-based).
        Supply one frame reference. With highlight=true seek, pause and mark only that instance.
        Distance is the minimum horizontal range of its labeled returns from this scan's LiDAR.
        """
        scans = list(rows)
        if scan_id is not None and window_position is not None:
            return {"error": "请使用扫描号或窗口中的次序，二者选一。"}
        if window_position is not None:
            if not 1 <= window_position <= len(scans):
                return {"error": f"当前窗口共 {len(scans)} 帧，所给次序超出范围。"}
            scan_id = scans[window_position - 1]
        elif scan_id is None and len(scans) == 1:
            scan_id = scans[0]
        if scan_id not in rows:
            return {"error": "请传入当前窗口中的扫描号。询问当前帧时使用提问时播放帧。"}
        if source != GT or folder is None:
            return {"error": "单实例定位使用原始实例编号，请将点云着色切到「原始标注」。语义预测仅提供逐点类别。"}
        try:
            name = class_name(category)
            points, truth, instances = read_panoptic_scan(folder, scan_id)
            hit = nearest_instance(points, truth, instances, name)
        except (ValueError, OSError) as exc:
            return {"error": str(exc), "sequence": folder.name, "scan_id": scan_id}
        hit.update(
            source=GT, sequence=folder.name, scan_id=scan_id,
            window_position=scans.index(scan_id) + 1, highlight=highlight,
            distance_definition="当前扫描的雷达原点到实例最近标注点的水平距离（米）",
        )
        if highlight:
            queue_highlight("sk_pending_instance", dict(
                hit, window=(folder.name, source, scans[0], scans[-1], len(scans)),
                seek_token=uuid4().hex,
            ))
        return hit

    @function_tool
    async def highlight_semantickitti_nearest_each_scan(category: str) -> dict:
        """Highlight the nearest labeled instance independently in EVERY scan in the current
        replay window. The target can change every frame. Each instance keeps its color.
        The tool is bounded to the exact displayed scans; no horizon or anchor is needed.
        """
        return highlight_nearest_window(folder, list(rows), source, category)

    return Agent(
        name=APP_NAME,
        model=model,
        tools=[
            inspect_semantickitti,
            highlight_semantickitti,
            diagnose_semantickitti_errors,
            locate_nearest_semantickitti_instance,
            highlight_semantickitti_nearest_each_scan,
            *review_tools(folder, list(rows), sequence_scans or list(rows)),
        ],
        instructions=(
            "使用 SemanticKITTI 数据和当前所选帧分析。类别数量是点数。只用当前数据源的工具，“这一帧”用上下文的提问时播放帧，整段则省略 frame。"
            "真值忽略点不计误检。错分、误检、漏分、混淆的分析和高亮必须调用 diagnose_semantickitti_errors；查询用 highlight=false，要求标出时为 true。"
            "指代‘这些’时沿用本次数据和对话中指的类别或方向，自行车漏分用 missed。只根据返回的真实点数报告，以 matched_points 计去重总数。"
            "‘一直高亮离我最近的车’、‘逐帧最近’、‘中间有切换就换色’用 highlight_semantickitti_nearest_each_scan。"
            "以该工具返回的当前扫描窗口、实例、切换次数及颜色为准。历史问题和上一个回放窗口不能扩大本次范围。"
            "只有明确要求锁定同一实例才用 follow_semantickitti_instance。"
            "只定位单帧的最近标注目标用 locate_nearest_semantickitti_instance。‘第十五帧’传 window_position=15，"
            "‘扫描号 000015’传 scan_id=15，‘当前帧’传提问时播放帧的 scan_id。只问距离时 highlight=false，要求标出时为 true。"
            "报告窗口次序、原始扫描号、实例 ID、点数及最近标注点水平距离。若结果并列则说明。工具报错时说明原因，"
            "不得退化为高亮整类、手动跳帧或把整类点数当作一辆车的点数。仅在要求整类高亮时使用 highlight_semantickitti。"
            "跟随同一实例或对该实例做双模型对比时用 follow_semantickitti_instance。"
            "复合指令一次传类别、窗口次序或定位扫描、后续扫描数和模型。'往后20帧'传20，含定位帧共21帧。"
            "‘这辆车/刚才那个人’省略 category 沿用实例，未要求换起点时也省略帧参数；单纯跟随传 compare=false。"
            "模型省略则沿用界面 A/B。最大差异为实例逐点召回率差的绝对值，报告方向 B−A、纠正与新增漏分的点数。"
            "打开后查询指定帧或跳转用 inspect_semantickitti_instance_review。看当前画面传提问时播放帧。"
            "peak 为空表明没有可比帧，缺测不能当作零；报告实际范围与测量结果。"
        ),
    )


def render_semantickitti():
    heading = st.empty()
    preparation = None
    try:
        root = sequence_root()
        seq_field, mode_field, frame_field = scene_toolbar([1, 1, 1.3])
        sequences = sorted(
            p.name for p in root.glob("[0-9][0-9]") if (p / "velodyne").is_dir()
        )
        pending_review = session_review("sk_pending_review")
        if pending_review and pending_review.sequence in sequences:
            st.session_state["sk_seq"] = pending_review.sequence
        if solo_review.PENDING in st.session_state:
            st.session_state["sk_seq"] = st.session_state[solo_review.PENDING]["sequence"]
        seq = ui_choice(seq_field.selectbox,
            "序列",
            sequences,
            index=sequences.index("08") if "08" in sequences else 0,
            format_func=lambda s: f"{s} · "
            + ("验证集" if s == "08" else "训练集" if int(s) < 11 else "测试集"),
            key="sk_seq",
        )
        heading.header(f"序列 {seq}")
        folder = root / seq
        frames = sorted(
            int(p.stem)
            for p in (folder / "velodyne").glob("*.bin")
            if len(p.stem) == 6 and p.stem.isdigit()
        )
        if not frames:
            st.warning("当前序列没有可读取的扫描。")
            return
        apply_review(seq, frames)
        solo_review.apply(st.session_state, seq, frames)
        multi = (
            ui_choice(mode_field.selectbox, "展示方式", ("单帧", "连续多帧"), key="sk_view")
            == "连续多帧"
        )
        cursor, length = frame_field.columns(2) if multi else (frame_field, None)
        start = ui_choice(cursor.selectbox,
            "起始帧" if multi else "帧号",
            frames,
            format_func=lambda n: f"{n:06d}",
            key=f"sk_start_{seq}",
        )
        offset = frames.index(start)
        maximum = min(1000, len(frames) - offset)
        length_key = f"sk_window_length_{seq}_{maximum}"
        if multi:
            st.session_state.setdefault(length_key, min(5, maximum))
        count = (
            length.number_input(
                "帧数",
                min_value=1,
                max_value=maximum,
                step=1,
                key=length_key,
            )
            if multi
            else 1
        )
        numbers = frames[offset : offset + count]
        saved = session_review()
        if saved and saved.case_id and (saved.sequence, saved.anchor, len(saved.rows)) == (seq, start, count):
            numbers = list(saved.rows)
        options = (
            [GT]
            if all((folder / "labels" / f"{n:06d}.label").is_file() for n in numbers)
            else []
        )
        models_panel = st.sidebar.container(key="seg_models")
        inference_mode = "标注与已有预测" if public_site() else models_panel.radio(
            "预测来源", ["标注与已有预测", "本机 GPU 推理"], key="sk_inference_mode"
        )
        gpu_outputs = {}
        gpu_layer = None
        if inference_mode == "本机 GPU 推理":
            model = ui_choice(models_panel.selectbox,
                "分割模型", list(GPU_MODELS), key="sk_gpu_model"
            )
            gpu_outputs = output_paths(folder, numbers, model)
            remaining = missing_frames(folder, gpu_outputs)
            run = models_panel.button(
                "运行分割" if count == 1 else f"运行所选 {count} 帧分割",
                disabled=not remaining,
                key="sk_run_gpu",
                width="stretch",
            )
            if run:
                try:
                    with st.spinner(f"正在使用 {model_label(model)} 推理 {len(remaining)} 帧…"):
                        bar = models_panel.progress((count - len(remaining)) / count)

                        def update_progress(done):
                            bar.progress(
                                done / count, text=f"GPU 推理 · {done}/{count} 帧"
                            )

                        run_window(folder, model, gpu_outputs, progress=update_progress)
                except (RuntimeError, OSError) as exc:
                    models_panel.error(f"GPU 推理失败：{exc}")
                else:
                    st.rerun()
                remaining = missing_frames(folder, gpu_outputs)
            models_panel.caption(
                f"单视图推理 · 已就绪 {count - len(remaining)}/{count} 帧"
            )
            if not remaining:
                gpu_layer = f"GPU 预测 · {model}"
                options.insert(0, gpu_layer)
            source_key = f"sk_gpu_source_{seq}_{model}_{gpu_layer is not None}"
        else:
            options.extend(
                name
                for name, dirname in MODELS.items()
                if all(
                    (PREDICTIONS / dirname / f"{seq}_{n:06d}_pred.npy").is_file()
                    for n in numbers
                )
            )
            source_key = f"sk_source_{seq}"
        layers_panel = st.sidebar.container(key="seg_layers")
        source = ui_choice(layers_panel.selectbox, "点云着色", [*options, INTENSITY], key=source_key)
        can_diagnose = GT in options and (source == gpu_layer or source in MODELS)
        scope = (seq, source)
        if st.session_state.get("sk_filter_scope") != scope:
            st.session_state.sk_filter_scope = scope
            st.session_state.sk_highlight_mode = "semantic"
            st.session_state.sk_error_frame = None
        if st.session_state.get("sk_error_frame") not in (None, *numbers):
            st.session_state.sk_error_frame = None
        if "sk_pending_classes" in st.session_state:
            st.session_state.pop("sk_nearest", None)
            st.session_state.pop("sk_review", None)
            st.session_state.pop("sk_instance", None)
            st.session_state.sk_classes = st.session_state.pop("sk_pending_classes")
            st.session_state.sk_highlight_mode = "semantic"
        pending = st.session_state.pop("sk_pending_errors", None)
        if pending and can_diagnose:
            st.session_state.pop("sk_nearest", None)
            st.session_state.pop("sk_review", None)
            st.session_state.pop("sk_instance", None)
            st.session_state.sk_highlight_mode = pending["mode"]
            st.session_state.sk_error_classes = pending["categories"]
            st.session_state.sk_error_frame = pending["frame"]
            if pending["mode"] == "pair":
                st.session_state.sk_error_truth = pending["categories"][0]
                st.session_state.sk_error_dest = pending["predicted"]
        window = (seq, source, numbers[0], numbers[-1], count)
        nearest = st.session_state.pop("sk_pending_nearest", None)
        if nearest and nearest["sequence"] == seq and source == GT and list(nearest["rows"]) == numbers:
            st.session_state["sk_nearest"] = nearest
            st.session_state.pop("sk_instance", None)
            st.session_state.pop("sk_review", None)
            st.session_state.sk_classes = []
            st.session_state.sk_highlight_mode = "semantic"
        requested = st.session_state.pop("sk_pending_instance", None)
        if requested and requested["window"] == window:
            st.session_state.pop("sk_nearest", None)
            st.session_state.pop("sk_review", None)
            st.session_state.sk_instance = requested
            st.session_state[f"sk_review_anchor_{seq}"] = requested["scan_id"]
            st.session_state.sk_review_category = "沿用已选实例"
            st.session_state.sk_classes = []
            st.session_state.sk_highlight_mode = "semantic"
        if st.session_state.get("sk_instance", {}).get("window") != window:
            st.session_state.pop("sk_instance", None)
        review = session_review()
        if review and (review.sequence != seq or list(review.rows) != numbers):
            st.session_state.pop("sk_review")
            review = None
        modes = {"semantic": "语义类别", **ERROR_MODES}
        diagnostics_panel = st.sidebar.container(key="seg_diagnostics") if can_diagnose else None
        mode = (
            ui_choice(diagnostics_panel.selectbox,
                "高亮方式", list(modes), format_func=modes.get, key="sk_highlight_mode"
            )
            if can_diagnose
            else "semantic"
        )

        def label(c):
            return f"{ZH[NAMES.index(c)]} · {c}"

        frame = dest = None
        if mode == "pair":
            classes = [
                ui_choice(diagnostics_panel.selectbox,
                    "真值类别", NAMES, format_func=label, key="sk_error_truth"
                )
            ]
            dest = ui_choice(diagnostics_panel.selectbox,
                "预测类别", NAMES, format_func=label, index=1, key="sk_error_dest"
            )
            if dest == classes[0]:
                diagnostics_panel.info("请选择不同的真值和预测类别。")
        else:
            class_panel = layers_panel if mode == "semantic" else diagnostics_panel
            classes = ui_choice(class_panel.multiselect,
                "高亮类别" if mode == "semantic" else "筛选类别（留空表示全部）",
                NAMES,
                key="sk_classes" if mode == "semantic" else "sk_error_classes",
                format_func=label,
                disabled=source == INTENSITY,
            )
        nearest = st.session_state.get("sk_nearest")
        if nearest and (nearest["sequence"] != seq or list(nearest["rows"]) != numbers or source != GT
                        or classes or mode != "semantic" or review
                        or layers_panel.button("清除逐帧最近实例高亮", key="sk_clear_nearest")):
            st.session_state.pop("sk_nearest", None)
            nearest = None
        cases_panel = st.sidebar.container(key="seg_cases")
        instance = st.session_state.get("sk_instance")
        if instance and (classes or cases_panel.button("清除实例高亮", key="sk_clear_instance")):
            st.session_state.pop("sk_instance")
            instance = None
        if review and (classes or mode != "semantic" or cases_panel.button("退出实例回放", key="sk_clear_review")):
            st.session_state.pop("sk_review")
            review = None
        solo = st.session_state.get(solo_review.CURRENT)
        if solo and (
            seq != solo["sequence"] or source != solo["model"] or mode != "semantic" or classes
            or review or instance or nearest or numbers != list(range(solo["start"], solo["stop"]+1))
            or cases_panel.button("退出单模型回放", key="sk_clear_single")
        ):
            st.session_state.pop(solo_review.CURRENT, None)
            solo = None
        with cases_panel:
            review_controls(folder, frames, start)
        pairs = None
        if mode != "semantic":
            pairs = (
                np.zeros((len(NAMES), len(NAMES)), dtype=bool)
                if mode == "pair" and classes == [dest]
                else pair_filter(mode, classes, dest)
            )
            if count > 1:
                frame = ui_choice(diagnostics_panel.selectbox,
                    "诊断范围",
                    [None, *numbers],
                    key="sk_error_frame",
                    format_func=lambda n: "全部所选帧" if n is None else f"{n:06d}",
                )
        lightweight = count > 1 and ui_choice(layers_panel.selectbox,
            "回放点云密度", ["完整点云", "轻量预览（每帧最多 30,000 点）"],
            key="sk_replay_density",
        ) != "完整点云"
        chosen = [NAMES.index(c) for c in classes] if source != INTENSITY else []
        error_color = "#ed569b" if mode == "spurious" else "#ffae37"
        highlight_label = modes[mode] if pairs is not None else "、".join(classes)
        if instance:
            frame = instance["scan_id"]
            instance_class = NAMES.index(instance["category"])
            highlight_label = f'最近的{ZH[instance_class]} · 实例 {instance["instance_id"]}'
        ranked = instance.get("ranked") if instance else None
        if ranked:
            highlight_label = f'汽车 · 已选 #{instance["instance_id"]}'
        if solo:
            highlight_label = f'{solo["category"]} #{solo["instance"]} · FN'
            if solo["destination"]:
                highlight_label += " → " + solo["destination"]
        poses, times = trajectory(folder, numbers)
        payload, rows = [], {}
        preparation = st.progress(0, text=f"正在准备回放 · 0/{count} 帧") if count > 100 else None
        for n, pose in zip(numbers, poses):
            points, truth, instances = read_panoptic_scan(folder, n)
            if source == gpu_layer:
                values = np.load(gpu_outputs[n], allow_pickle=False)
            elif source in MODELS:
                values = prediction(source, seq, n, len(points))
            else:
                values = truth if source == GT else None
            matrix = (
                metrics(truth, values)
                if truth is not None and (source == gpu_layer or source in MODELS)
                else None
            )
            counts = (
                np.bincount(values[values >= 0], minlength=19)
                if values is not None
                else None
            )
            rows[n] = counts, matrix, len(points)
            budget = min(len(points), 30_000) if lightweight else len(points)
            if solo:
                hits = solo_review.mask(solo, n, points, truth, instances, values)
            elif nearest:
                nearest_row = nearest["rows"][n]
                identity = nearest_row["instance_id"]
                hits = ((truth == NAMES.index(nearest["category"])) & (instances == identity)
                        if identity is not None else np.zeros(len(points), dtype=bool))
            elif review:
                hits = None
            elif instance and n == frame:
                ids = [row["instance_id"] for row in ranked] if ranked else [instance["instance_id"]]
                hits = (truth == instance_class) & np.isin(instances, ids)
            elif pairs is not None:
                hits = (
                    point_mask(truth, values, pairs)
                    if frame in (None, n)
                    else None
                )
            else:
                hits = np.isin(values, chosen) if chosen else None
            if review:
                if review.case_id:
                    member = (np.flatnonzero((truth == NAMES.index(review.category)) & (instances == review.instance_id))
                              if instances is not None else np.empty(0, int))
                    if scan_signature(points, member, instances is not None) != review.evidence[n][0]:
                        raise ValueError(f"扫描 {n:06d} 的点序或实例标注已变更，请核对案例数据。")
                indices, review_groups = review_layers(review, n, truth, instances, len(points), budget)
            elif hits is not None:
                from .sequence_view import sample_selection

                rest, target = sample_selection(
                    np.flatnonzero(hits), len(points), budget, "gray"
                )
                indices = np.concatenate((rest, target))
            else:
                indices = slice(None) if budget == len(points) else np.linspace(0, len(points) - 1, budget, dtype=int)
            xyz = np.einsum("ij,kj->ik", points[indices, :3], pose[:3, :3]) + pose[:3, 3]
            if values is None:
                grey = (40 + 210 * np.clip(points[indices, 3], 0, 1)).astype(np.uint8)
                tint = np.repeat(grey[:, None], 3, axis=1)
            else:
                tint = PALETTE[values[indices].astype(int) + 1]
            item = dict(
                ego=pose[:3, 3].tolist(),
                forward=pose[:3, 0].tolist(),
                up=pose[:3, 2].tolist(),
                boxes=[],
            )
            groups = [dict(first=0, count=len(xyz), diameter=1.65)]
            if review:
                groups = review_groups
                for group in groups:
                    first = group["first"]
                    tint[first:first + group["count"]] = rgb([LAYER_COLORS[group["layer"]]])[0]
                item.update(scopedSelection=True, inspection=dict(
                    kind="instance_review", label=f"{ZH[NAMES.index(review.category)]} #{review.instance_id}",
                    models=review.models, isRetest=bool(review.retest), **review.rows[n],
                ))
            elif hits is not None:
                split = len(rest)
                tint[:split] = PALETTE[0]
                if nearest and identity is not None:
                    tint[split:] = rgb([nearest["colors"][identity]])[0]
                elif ranked:
                    from .semantickitti_targets import decorate_targets
                    item["targets"] = decorate_targets(instance, instances[target], xyz[split:], tint[split:])
                elif instance:
                    tint[split:] = rgb([INSTANCE_COLOR])[0]
                elif pairs is not None or solo:
                    tint[split:] = rgb([error_color])[0]
                groups = [
                    dict(first=0, count=split, layer="context", diameter=1.3, opacity=0.55),
                    dict(first=split, count=len(target), layer="target", diameter=3.4),
                ]
                item.update(scopedSelection=True, inspection=dict(
                    kind="selection", points=int(hits.sum()),
                    label=highlight_label,
                ))
                if nearest:
                    item["inspection"].update(
                        kind="nearest", instanceId=identity, color=nearest["colors"].get(identity),
                        label=nearest["category"], distance=nearest_row["distance"],
                        tied=nearest_row.get("tied", 0),
                    )
            item["clouds"] = []
            if count > 1:
                item["semanticScan"] = streamed_scan(
                    xyz, tint, groups, len(points), f"sk-scan-{seq}-{n}"
                )
            else:
                for group in groups:
                    start_index = group["first"]
                    span = slice(start_index, start_index + group["count"])
                    item["clouds"].append(dict(cloud_packet(xyz[span], tint[span]), **group))
            payload.append(item)
            if preparation is not None and len(payload) % 25 == 0:
                preparation.progress(len(payload) / count, text=f"正在准备回放 · {len(payload)}/{count} 帧")
    except (ValueError, OSError, IndexError, KeyError, np.linalg.LinAlgError) as exc:
        st.error(f"SemanticKITTI 读取失败：{exc}")
        return
    finally:
        if preparation is not None:
            preparation.empty()

    total = sum(r[2] for r in rows.values())
    scene_metadata(
        [
            ("序列", seq),
            ("扫描", f"{numbers[0]:06d}–{numbers[-1]:06d}"),
            ("来源", source),
            ("原始点数", f"{total:,}"),
            ("坐标系", "起始扫描雷达"),
        ]
    )
    replay_scope = f"sk:{seq}:{start}:{count}:{source}" if count > 1 else None
    plot, assistant = workspace_panels()
    with plot:
        legend = (
            [(c, COLORS[NAMES.index(c)]) for c in (classes or NAMES)]
            if source != INTENSITY
            else []
        )
        if pairs is not None:
            legend = [(modes[mode], error_color), ("其余点", "#85909a")]
        seek_token = (mode, classes, dest, frame) if pairs is not None else None
        if instance:
            seek_token = instance["seek_token"]
            legend = [(f"{frame:06d} · {highlight_label}", INSTANCE_COLOR), ("该帧其余点", "#85909a"), *legend]
        if ranked:
            from .semantickitti_targets import SELECTED, NEIGHBOR
            legend = [("已选车辆", SELECTED), ("其他目标", NEIGHBOR), ("背景", "#85909a")]
        if nearest:
            legend = [(f"{nearest['category']} #{identity}", color) for identity, color in nearest["colors"].items()]
            legend.append(("背景", "#85909a"))
        if review:
            frame = review.focus
            seek_token = st.session_state.sk_review_revision
            legend = [("锁定实例", LAYER_COLORS["target"]), ("背景", LAYER_COLORS["context"])]
            if review.models:
                legend += [("已修复" if review.retest else "B 纠正", LAYER_COLORS["corrected"]),
                           ("新增漏分" if review.retest else "B 新增漏分", LAYER_COLORS["regressed"])]
        if solo:
            frame = solo["focus"]
            seek_token = solo["token"]
            legend = [(highlight_label, error_color), ("背景", "#85909a")]
        replay(
            payload,
            times,
            numbers,
            f"sk_player_{seq}_{start}_{count}",
            legend=legend,
            query_scope=replay_scope,
            index=numbers.index(frame) if frame is not None else 0,
            seek_token=seek_token,
        )
        if solo:
            plot.caption(f'{model_label(solo["model"])} · {highlight_label} · {solo["first"]:06d}–{solo["last"]:06d}')
        if instance:
            plot.caption(
                f'窗口第 {instance["window_position"]} 帧 · 扫描 {frame:06d} · {highlight_label} · '
                f'{instance["points"]:,} 个标注点 · 最近点距该帧雷达 {instance["min_horizontal_distance_m"]:.2f} 米（水平）'
            )
        if review:
            note = f"实例 {review.instance_id} · {ZH[NAMES.index(review.category)]} · 扫描 {numbers[0]:06d}–{numbers[-1]:06d}"
            if review.models and review.peak is None:
                note += " · 所选范围没有可计算双模型差异的帧"
            if count < review.following + 1:
                note += " · 已到序列末尾"
            plot.caption(note)
            if review.retest:
                report = review.retest
                percent = report["repair_percent"]
                fixed = f"{report['fixed']:,}" + (f"（{percent:.2f}%）" if percent is not None else "")
                st.markdown(f"**旧漏分 {report['previous_missed']:,} 点**　修复 {fixed}　"
                            f"仍漏 {report['still_missed']:,}　新增漏分 {report['newly_missed']:,}")
                st.caption(f"{model_label(review.models[0])} → {model_label(review.models[1])} · {report['source']} · "
                           f"可比 {report['comparable_frames']}/{count} 帧 · {report['comparable_points']:,} 个实例点观测")
                if report["newly_missed_as"]:
                    st.caption("新增漏分去向　" + "、".join(
                        f"{ZH[NAMES.index(c)]} {v} 点" for c, v in report["newly_missed_as"].items()))
        case_library(root, review)
        if pairs is not None:
            result = error_report(rows, pairs, frame)
            matching = result["matched_points"]
            st.caption(
                f"高亮 {matching:,} 个错分点 · 所选诊断范围共有 {result['all_error_points']:,} 个错分点 · 忽略标注已排除"
            )
            with st.expander("误分去向"):
                if not matching:
                    st.write("该条件下没有错分点。")
                else:
                    dataframe(
                        [
                            {
                                "真值": label(r["truth"]),
                                "预测": label(r["prediction"]),
                                "错分点数": r["points"],
                            }
                            for r in result["pairs"]
                        ],
                        hide_index=True,
                        width="stretch",
                    )
    with assistant:
        render_general_chat(
            {
                "数据源": "SemanticKITTI",
                "序列": seq,
                "帧号": numbers,
                "着色": source,
                "高亮方式": modes[mode],
                "筛选类别": classes,
                "错分目标": dest,
                "诊断帧": frame if pairs is not None else None,
                "单模型漏分": {key: solo[key] for key in ("model","category","instance","first","last","focus","destination")} if solo else None,
                "连续实例回放": review.receipt() if review else None,
                "逐帧最近实例": window_receipt(nearest) if nearest else None,
                "实例对比模型": {"A": st.session_state.get("sk_review_a", DEFAULT_PAIR[0]),
                             "B": st.session_state.get("sk_review_b", DEFAULT_PAIR[1]), "可选": REVIEW_MODELS},
                "当前帧最近车辆": [{k:v for k,v in row.items() if k != "icon"} for row in ranked] if ranked else None,
                "当前实例高亮": (
                    {k: instance[k] for k in ("scan_id", "category", "instance_id", "points", "min_horizontal_distance_m")}
                    if instance else None
                ),
            },
            analysis=rows,
            local_reply=partial(local_nearest_reply, folder=folder, numbers=numbers, source=source),
            agent_factory=partial(kitti_agent, folder=folder, source=source, sequence_scans=frames),
            replay_scope=replay_scope,
            numbers=numbers,
        )
    if rows[start][0] is not None:
        counts = sum(row[0] for row in rows.values())
        table = {"类别": [f"{z} · {c}" for z, c in zip(ZH, NAMES)], "点数": counts}
        if all(row[1] is not None for row in rows.values()):
            result = summary(counts, sum(row[1] for row in rows.values()))
            value = result["miou_percent"]
            plot.caption(
                f"所选 {count} 帧汇总 mIoU　{value if value is not None else '—'}% · 按并集非空类别平均"
            )
            table["IoU (%)"] = [result["per_class_iou_percent"].get(c) for c in NAMES]
        with plot.expander("所选帧类别统计"):
            dataframe(table, hide_index=True, width="stretch")
