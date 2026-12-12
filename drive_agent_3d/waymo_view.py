"""Waymo semantic scenes using the shared playback, layer controls and chat workbench."""
from hashlib import sha256

import re
from typing import Literal
import numpy as np
import streamlit as st
from agents import Agent, function_tool

from .general_chat import render_general_chat
from .i18n import ui_choice
from .nearest_window import inspection, nearest_tool, receipt_text, simple_window_category, window_receipt
from .replay_view import rgb, replay, streamed_scan
from .scene_playlist import playback_times
from .semantic_commands import parse_command, scene_number
from .segmentation_errors import confusion_matrix, iou_metrics
from .waymo_data import available_models, error_mask, prediction
from .waymo_data import ALIASES, COLORS, NAMES, ZH, class_name, intensity_colors, nearest_window, read_frame, waymo_root
from .waymo_playlist import choose_window, scene_label
from .workspace_layout import scene_metadata, scene_toolbar, workspace_panels

GRAY = "#85909a"


def render_waymo(*, personal_device=False):
    st.header("Waymo 点云语义分割")
    lang = st.session_state.get("ui_language", "zh")
    root = waymo_root()
    splits = [s for s in ("validation", "training", "test") if (root / s).is_dir()]
    if not splits:
        st.error(f"Waymo · {root} · 请检查挂载路径或 WAYMO_ROOT。")
        return
    split_ui, seg_ui, view_ui, start_ui = scene_toolbar([.7, 2.4, 1, 1.3])
    split = split_ui.selectbox("数据划分", splits, key="waymo_split")
    segments = sorted(s.name for s in (root / split).glob("segment-*") if s.is_dir())
    if not segments:
        st.info("没有找到可用的场景。")
        return
    from .scene_stream import view_mode, render_stream, ALL, CUSTOM

    view = view_mode(view_ui,"waymo_view")
    if view in (ALL,CUSTOM):
        st.session_state.pop("_waymo_device_packets",None)
        render_stream("waymo",view,segments,seg_ui,start_ui,split_dir=root/split)
        return
    scene = seg_ui.selectbox("驾驶场景", segments, key=f"waymo_scene_{split}", format_func=scene_label)
    window = choose_window(root / split, segments, scene, view, start_ui, lang == "en")
    if window is None:
        return
    numbers = window.numbers
    paths = [frame.path for frame in window.frames]
    ranges = window.ranges(numbers)
    tagged = all((p / "segment.npy").is_file() for p in paths)
    models = available_models(paths)
    layers = st.sidebar.container(key="seg_layers_waymo")
    source = ui_choice(layers.selectbox, "点云着色", (["原始标注"] if tagged else []) + ["原始反射强度", *models], key="waymo_source")
    scope = sha256(repr((view, [(str(f.path), f.local) for f in window.frames], source)).encode()).hexdigest()[:24]
    state = st.session_state.get("waymo_selection", {})
    if state.get("scope") != scope:
        state = st.session_state.waymo_selection = {"scope": scope}
    nearest = state.get("nearest")
    selected = state.get("classes", [])
    widget_key = f"waymo_layers_{scope}"
    pending_classes = state.pop("widget_classes", None)
    if pending_classes is not None:
        st.session_state[widget_key] = pending_classes
    if source != "原始反射强度":
        classes = layers.multiselect("高亮类别", NAMES, key=widget_key,
                        format_func=lambda name: name if lang == "en" else f"{ZH[NAMES.index(name)]} · {name}")
        if classes != selected:
            state.update(classes=classes, target_numbers=numbers)
            state.pop("nearest", None)
            state.pop("errors", None)
            nearest, selected = None, classes
    from .waymo_device import view_state
    st.session_state["_waymo_last_view"] = view_state(st.session_state)
    errors = state.get("errors")
    if (nearest or errors) and layers.button("清除高亮", key="waymo_clear"):
        state.pop("nearest", None)
        state.pop("errors", None)
        st.rerun()
    if not tagged:
        st.caption("This window has no semantic ground truth." if lang == "en" else "这段数据没有语义真值。")
    payload, stats, total = [], {}, 0
    private_packets = [] if personal_device else None
    palette = rgb([GRAY, *COLORS])
    bases = {}
    progress = st.progress(0, text="Preparing replay…" if lang == "en" else "正在准备回放…") if len(paths) >= 100 else None
    try:
        for frame in window.frames:
            n, path = frame.number, frame.path
            points, labels, pose = read_frame(path)
            relative = np.linalg.solve(bases.setdefault(frame.scene, pose), pose)
            xyz = (points @ relative[:3, :3].T + relative[:3, 3]).astype(np.float32)
            total += len(points)
            values = prediction(path, source, len(points)) if source in models else labels
            stats[n] = (np.bincount(values[values >= 0], minlength=len(NAMES)) if values is not None else None)
            tint = intensity_colors(path, len(points)) if source == "原始反射强度" else palette[values + 1]
            groups = [dict(first=0, count=len(points), diameter=1.65)]
            item = dict(boxes=[], clouds=[], ego=relative[:3, 3].tolist(),
                        forward=relative[:3, 0].tolist(), up=relative[:3, 2].tolist())
            if window.playlist:
                item.update(scene=scene_label(frame.scene), local=frame.local, playlistPosition=n)
            indices = None
            if nearest:
                indices = nearest["rows"][n]["indices"]
                item["inspection"] = inspection(nearest, n)
            elif errors and n in errors["numbers"]:
                pred = values if source == errors["model"] else prediction(path, errors["model"], len(points))
                indices = np.flatnonzero(error_mask(labels, pred, errors["kind"], errors["classes"]))
                tint[indices] = [255, 140, 68]
                item["inspection"] = dict(kind="selection", label=errors["model"], color="#ff8c44", points=len(indices))
            elif selected and n in state.get("target_numbers", numbers):
                indices = np.flatnonzero(np.isin(values, [NAMES.index(c) for c in selected]))
                item["inspection"] = dict(kind="selection", label=", ".join(selected), points=len(indices))
            if indices is not None:
                bg = np.ones(len(points), dtype=bool)
                bg[indices] = False
                order = np.concatenate((np.flatnonzero(bg), indices))
                if nearest and len(indices):
                    tint[indices] = rgb([item["inspection"]["color"]])[0]
                tint[bg] = palette[0]
                xyz, tint = xyz[order], tint[order]
                cut = len(points)-len(indices)
                groups = [dict(first=0, count=cut, layer="context", diameter=1.3, opacity=.55),
                          dict(first=cut, count=len(indices), layer="target", diameter=3.4)]
            item["semanticScan"] = streamed_scan(xyz, tint, groups, len(points), f"waymo-{frame.scene}-{path.name}",
                                                private_packets=private_packets)
            payload.append(item)
            if progress is not None and len(payload) % 25 == 0:
                progress.progress(len(payload) / len(paths), text=f"{len(payload)} / {len(paths)}")
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        st.error(str(exc))
        return
    finally:
        if progress is not None:
            progress.empty()
    if personal_device:
        st.session_state["_waymo_device_packets"] = private_packets
    times = playback_times([int(p.name) for p in paths], [f.scene for f in window.frames])
    if window.playlist:
        span = [("Scenes" if lang == "en" else "场景数", len(ranges)), ("帧数", len(paths))]
    else:
        span = [("扫描", f"{numbers[0]}–{numbers[-1]}"), ("时间戳 (µs)", f"{paths[0].name}–{paths[-1].name}")]
    scene_metadata([("数据集", "Waymo"), *span, ("原始点数", f"{total:,}"), ("类别", "22" if tagged else "—")])
    if window.playlist:
        with st.expander("Playback order and scan numbers" if lang == "en" else "播放顺序与场景内帧号"):
            for row in ranges:
                pos = f"#{row['playback_first']}–#{row['playback_last']}"
                local = f"{row['scan_first']}–{row['scan_last']}"
                st.text(f"{pos}  ·  {scene_label(row['scene'])}  ·  {local}")
    plot, chat = workspace_panels()
    legend = list(zip(NAMES, COLORS)) if source != "原始反射强度" else []
    if errors:
        legend = [(errors["model"] + " · " + errors["kind"], "#ff8c44"), ("背景", GRAY)]
    if nearest:
        legend = [(f"#{i}", color) for i, color in nearest["colors"].items()] + [("背景", GRAY)]
    with plot:
        replay(payload, times, numbers, "waymo_player_"+scope, legend=legend, query_scope=scope,
               index=state.get("seek_index", 0), seek_token=state.get("seek_revision"))
        if nearest:
            st.caption("Estimated IDs from semantic clusters and pose alignment. Nearby objects can merge."
                       if lang == "en" else "估计实例 · 按同类点聚类和位姿关联编号。相邻车辆可能合并，遮挡后编号可能变化。")

    def apply_nearest(category):
        if not tagged:
            return {"error": "当前窗口需要可用的原始语义标注。"}
        try:
            plan = nearest_window(paths[0].parent, paths, numbers, category,
                                  local_numbers=[f.local for f in window.frames] if window.playlist else None)
        except (ValueError, OSError) as exc:
            return {"error": str(exc)}
        state.pop("errors", None)
        state.update(nearest=plan, classes=[], widget_classes=[])
        return window_receipt(plan)

    def describe(use):
        return dict(first=use[0], last=use[-1], frames=len(use), clips=window.ranges(use))

    def seek(frame, scene):
        try:
            number = window.select(frame, scene)[0]
        except ValueError as exc:
            return {"error": str(exc)}
        state.update(seek_index=numbers.index(number), seek_revision=state.get("seek_revision", 0) + 1)
        return describe([number])

    def scope_text(rows, language):
        prefix = "scan" if language == "en" else "场景内帧"
        if len(rows) > 3:
            total_frames = sum(row["scan_last"] - row["scan_first"] + 1 for row in rows)
            return (f"{len(rows)} scenes · {total_frames} scans" if language == "en"
                    else f"{len(rows)} 个场景 · {total_frames} 帧")
        return " · ".join(f"`{scene_label(row['scene'])}` {prefix} {row['scan_first']}–{row['scan_last']}"
                          for row in rows)

    def apply_classes(categories, frame=None, scene=None):
        if source == "原始反射强度":
            return {"error": "请先选择原始标注或可用的模型预测。"}
        try:
            use = window.select(frame, scene)
            names = list(dict.fromkeys(class_name(c) for c in categories))
        except ValueError as exc:
            return {"error": str(exc)}
        state.pop("errors", None)
        state.update(classes=names, widget_classes=names, target_numbers=use)
        state.pop("nearest", None)
        return dict(classes=names, **describe(use),
                    points=sum(int(stats[n][NAMES.index(c)]) for n in use for c in names))

    def evaluate(requested, frame=None, scene=None):
        chosen = requested or models
        if not chosen or not tagged or any(m not in models for m in chosen):
            return {"error": "请指定当前有真值和逐点预测的帧段、模型。", "available": models}
        matrices = {m: np.zeros((len(NAMES), len(NAMES)), dtype=np.int64) for m in chosen}
        try:
            use = window.select(frame, scene)
            for n in use:
                path = window.by_number[n].path
                pts, truth, _pose = read_frame(path)
                for m, matrix in matrices.items():
                    matrix += confusion_matrix(truth, prediction(path, m, len(pts)), NAMES)
        except (ValueError, OSError) as exc:
            return {"error": str(exc)}
        return dict(**describe(use), models={m: iou_metrics(matrix, NAMES) for m, matrix in matrices.items()})

    def highlight_errors(model, kind, categories, frame=None, scene=None):
        if not tagged or model not in models:
            return {"error": "当前范围需要真值和所选模型的逐点预测。", "available": models}
        try:
            use = window.select(frame, scene)
            names = [class_name(c) for c in categories]
            per_frame = {}
            for n in use:
                path = window.by_number[n].path
                pts, truth, _pose = read_frame(path)
                mask = error_mask(truth, prediction(path, model, len(pts)), kind, names)
                per_frame[n] = int(mask.sum())
        except (ValueError, OSError) as exc:
            return {"error": str(exc)}
        state.update(errors=dict(model=model, kind=kind, classes=names, numbers=use), classes=[], widget_classes=[])
        state.pop("nearest", None)
        return dict(**describe(use), model=model, kind=kind, classes=names,
                    points=sum(per_frame.values()), points_by_frame=per_frame)

    def agent_factory(_analysis, model):
        @function_tool
        def seek_waymo_frame(frame: int | None = None, scene: str | None = None) -> dict:
            """Pause at a playlist position, or pass a scene and its local scan number.
            Scene can be its name or one-based order. Omit frame to jump to the first selected scan of the scene."""
            return seek(frame, scene)

        @function_tool
        async def highlight_waymo_classes(categories: list[str], frame: int | None = None, scene: str | None = None) -> dict:
            """Highlight labels in the playlist, one scene or one frame. With scene, frame is its local scan."""
            return apply_classes(categories, frame, scene)

        @function_tool
        def inspect_waymo(frame: int | None = None, scene: str | None = None) -> dict:
            """Get per-class full-resolution counts for the current label source, one scan or this window."""
            if stats[numbers[0]] is None:
                return {"error": "帧号不在标注窗口内。"}
            try:
                use = window.select(frame, scene)
            except ValueError as exc:
                return {"error": str(exc)}
            counts = np.sum([stats[n] for n in use], axis=0)
            return dict(**describe(use), counts=dict(zip(NAMES, counts.tolist())))
        @function_tool
        def evaluate_waymo_models(models: list[str], frame: int | None = None, scene: str | None = None) -> dict:
            """Compute full-resolution pooled mIoU (%) and per-class IoU for Baseline and/or RangeProto.
            Empty list compares all available model predictions. Omit frame for the selected window."""
            return evaluate(models, frame, scene)

        @function_tool
        def highlight_waymo_errors(model: str, kind: Literal["missed", "spurious", "related"],
                                   categories: list[str], frame: int | None = None, scene: str | None = None) -> dict:
            """Highlight actual false negatives, false positives or related errors in orange on gray.
            Omit frame for the whole selected window; ignore unlabeled points."""
            return highlight_errors(model, kind, categories, frame, scene)

        return Agent(name="DriveAgent-3D", model=model, tools=[nearest_tool(apply_nearest), seek_waymo_frame, highlight_waymo_classes,
                     inspect_waymo, evaluate_waymo_models, highlight_waymo_errors],
                     instructions="使用当前 Waymo 帧段。逐帧最近用 highlight_nearest_each_scan。Waymo 实例关联是估计值。"
                     "类别高亮用 highlight_waymo_classes，点数用 inspect_waymo。没有模型预测时不能报告 mIoU。"
                     "多场景须以本次播放清单和提问时场景为准。工具传 scene（场景名或从1开始的场景序号）时，"
                     "frame 是该场景从0起的原始帧号；多场景时只传 frame 表示从1起的播放序号。"
                     "跳转用 seek_waymo_frame。回答单帧结果时注明场景和场景内帧号。跨场景边界不计算换车。")

    def local_reply(command, language, frame_number=None):
        jump = re.fullmatch(r"(?:请)?(?:跳到|跳转到|切到)\s*第?\s*(\d+|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])\s*个?场景"
                            r"(?:的?\s*第?\s*(\d+)\s*帧)?[。！!]?", command.strip())
        if jump is None:
            jump = re.fullmatch(r"(?:go|jump|switch) to scene (\d+)(?:[, ]+(?:scan|frame) (\d+))?[.!]?",
                                command.strip(), re.I)
        if jump:
            result = seek(int(jump[2]) if jump[2] is not None else None, str(scene_number(jump[1])))
            if "error" in result:
                return result["error"]
            row = result["clips"][0]
            label = scene_label(row["scene"])
            return (f"Waymo · `{label}` · scan {row['scan_first']}" if language == "en"
                    else f"已跳到 Waymo 场景 `{label}` 的第 {row['scan_first']} 帧。")
        category = simple_window_category(command)
        if category:
            result = apply_nearest(category)
            return result.get("error") or receipt_text(result, language)
        if re.fullmatch(r"(?:所选帧|当前帧|这一帧|这帧|整段回放)有哪些类别[，,]?各有多少点[？?]?", command):
            use = numbers if command.startswith(("所选帧", "整段")) else [frame_number if frame_number is not None else numbers[0]]
            if stats[use[0]] is None:
                return ("No semantic ground truth for these scans." if language == "en" else "所选帧没有语义真值。")
            counts = np.sum([stats[n] for n in use], axis=0)
            title = "Waymo · " + scope_text(window.ranges(use), language)
            return title + "\n\n" + "\n".join(
                f"- {NAMES[i] if language == 'en' else ZH[i]} · {int(v):,}" for i, v in enumerate(counts) if v)
        if re.fullmatch(r"(?:比较|对比)?(?:这几帧|这段回放|所选帧|整段回放)?(?:的)?(?:两个模型|两模型|Baseline\s*(?:和|与|、)\s*RangeProto)?(?:的)?\s*mIoU\s*(?:各)?(?:是)?(?:多少)?[？?]?", command.strip(), re.I):
            report = evaluate(models)
            if "error" in report:
                return report["error"]
            return "Waymo · " + scope_text(report["clips"], language) + " · mIoU\n\n" + "\n".join(
                f"- {m} · " + ("—" if v["miou_percent"] is None else f"{v['miou_percent']:.2f}%")
                for m, v in report["models"].items())
        error_query = re.fullmatch(
            r"(?:请|帮我|给我)?(?:把|将)?(?:这段回放|所选帧|整段回放|当前帧|这帧|这一帧)?(?:的)?"
            r"(Baseline|RangeProto)\s*(?:的)?([\w-]+?)(?:的)?(漏分|误检|错分)点(?:给我)?(?:高亮|标出|标记|显示)(?:出来)?[。！!]?",
            command.strip().replace(" ", ""), re.I)
        if error_query:
            model_name, noun, direction = error_query.groups()
            model_name = next((m for m in models if m.lower() == model_name.lower()), model_name)
            kind = {"漏分":"missed", "误检":"spurious", "错分":"related"}[direction]
            frame = frame_number if re.search("当前帧|这帧|这一帧", command) else None
            report = highlight_errors(model_name, kind, [noun], frame)
            if "error" in report:
                return report["error"]
            source_scope = scope_text(report["clips"], language)
            if not report["points"]:
                return (f"{source_scope} · {model_name} · {report['classes'][0]} · "
                        + ("No matching error points in the selected frames." if language == "en"
                           else f"所选帧共有 0 个{direction}点，画面显示灰色背景。"))
            return (f"{source_scope} · {model_name} · {report['classes'][0]} · {report['points']:,} "
                    + (f"{kind} points highlighted." if language == "en" else f"个{direction}点已标为橙色。"))
        parsed = parse_command(command, vocabulary=NAMES, aliases=ALIASES)
        if parsed and parsed[2] is None and parsed[3] is None:
            names, whole, _, _ = parsed
            result = apply_classes(names, None if whole else frame_number)
            if "error" in result:
                return result["error"]
            classes = ", ".join(result["classes"])
            return ("Waymo · " + scope_text(result["clips"], language) + f" · {classes} · {result['points']:,} "
                    + ("highlighted points." if language == "en" else "个高亮点。"))
        return None
    with chat:
        render_general_chat({"数据源": "Waymo", "场景": window.scenes, "播放清单": ranges, "帧号": numbers, "着色": source,
                             "类别": list(NAMES), "实例依据": "几何估计", "可用模型预测": models, "真值可用": tagged},
                            agent_factory=agent_factory, local_reply=local_reply, replay_scope=scope, numbers=numbers,
                            frame_context=window.snapshot)
