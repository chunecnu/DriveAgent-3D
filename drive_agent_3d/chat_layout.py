"""Shared, bounded scroll regions for the workbench chat panels."""

from html import escape

import streamlit as st

from .chat_markdown import assistant_markdown
from .i18n import language, tr

from .workspace_layout import divider


def prompt_starters(*, compact=False):
    task = st.session_state.get("active_workspace")
    en = language() == "en"
    example = None
    prompts = {
        "分割评测": (("Seg audit pedestrian BC-11", "Open case 2", "Export Parquet") if language() == "en" else
                    ("批量评测 行人 连续全漏", "打开第 2 个案例", "导出 Parquet")),
        "联合感知": ("高亮当前帧前方最近的车", "在这段回放中高亮行人的分割点", "同时显示标注框和预测框"),
        "Waymo": ("逐帧高亮最近的车，换车就换色", "这几帧两个模型的 mIoU 各是多少？", "把所选帧的 RangeProto 行人漏分点高亮出来"),
        "SemanticKITTI": ("标出这帧离我最近的三辆车", "逐帧高亮最近的车，换车就换色", "高亮所选帧的植被", "所选帧有哪些类别，各有多少点？"),
        "语义分割": ("把植被分割出来", "把整段回放的行人和汽车高亮") if st.session_state.get("seg_view") != "单帧"
                    else ("把植被分割出来", "把行人和汽车高亮"),
        "3D 目标检测": ("高亮前方最近的车", "切到第三人称"),
        "OCC 占用预测": ("当前场景有哪些占用类别？", "查询当前帧的 OCC mIoU"),
        "4D 占用预测": ("比较各预测时刻的 IoU", "切到第三人称"),
        "3D 单目标跟踪": ("跳到跟踪误差最大的一帧", "查看前后两帧"),
        "场景问答": ("把最近的车和行人高亮", "前方有几辆车？"),
    }.get(task, ("当前可以查看哪些感知任务？", "打开语义分割页面"))
    if task == "分割评测":
        from .quick_examples import active_example

        session = st.session_state.get("audit_sessions", {}).get(st.session_state.get("dataset_choice"), {})
        example = active_example(session)
        if session.get("tab")=="motion":
            prompts=(("motion analysis pedestrian moving","motion analysis car approach","open motion case 1")
                if language()=="en" else ("动态目标分析 行人 运动","动态目标分析 汽车 相对接近","打开动态案例 1"))
        if session.get("tab") == "impact":
            topics = (session.get("impact_result") or {}).get("topics")
            prompts = (
                ("Impact analysis", "Open topic 1" if topics else "Export impact report HTML", "Export impact report PDF")
                if language() == "en" else
                ("分析错分影响", "打开第 1 个专题" if topics else "导出错分影响报告 HTML", "导出错分影响报告 PDF")
            )
        if session.get("tab") == "events":
            prompts = (("Find pedestrian sustained miss events", "Open event 1", "Export PDF")
                       if language() == "en" else ("归并全验证集行人连续全漏事件", "查看当前事件证据", "导出图文分析报告"))
    if task == "Waymo" and st.session_state.get("waymo_workspace") == "evaluation":
        prompts = ("比较两个模型在当前范围的 mIoU", "哪些类别的 IoU 提升最多？")
    if example:
        from .quick_examples import suggested
        prompts = tuple(dict.fromkeys((*suggested(example, en), *prompts)))

    def buttons(items):
        return "".join(f'<button type="button" data-drive-prompt="{escape(q, quote=True)}">{escape(q)}</button>'
                       for q in items)

    if example:
        title = escape(example.title[en])
        guide = "Click to draft a question" if en else "点击填入，发送后分析"
        st.html(f'<details class="studio-prompts quick-hints" {"" if compact else "open"}>'
                f'<summary>{title}</summary><small>{guide}</small>{buttons(prompts[:3])}</details>')
        if len(prompts) > 3:
            st.html(f'<div class="studio-suggestions" hidden>{buttons(prompts[3:])}</div>')
    elif compact:
        st.html(f'<div class="studio-suggestions" hidden>{buttons(prompts)}</div>')
    else:
        title = "Example prompts" if en else "插入示例指令"
        st.html(f'<details class="studio-prompts" open><summary>{title}</summary>{buttons(prompts)}</details>')


def dataset_messages(messages, dataset):
    selected = []
    current = None
    for message in messages:
        if message["role"] == "user":
            current = (message.get("page") or {}).get("数据源")
        if current == dataset:
            selected.append(message)
    return selected


def show_messages(messages, *, dataset=None):
    if dataset and messages:
        selected = dataset_messages(messages, dataset)
        if len(selected) != len(messages):
            label = "Show conversations from other datasets" if language() == "en" else "显示其他数据源的对话"
            if not st.toggle(label, key=f"chat_all_sources_{dataset}"):
                messages = selected
    if not messages:
        prompt_starters()
        return
    prompt_starters(compact=True)
    with st.container(key="drive_history", gap=None):
        with st.container(height=280, border=False, autoscroll=True, key="chat_history"):
            for message in messages:
                avatar = ":material/person:" if message["role"] == "user" else ":material/terminal:"
                with st.chat_message(message["role"], avatar=avatar):
                    if message["role"] == "user":
                        st.html('<span hidden data-chat-user></span>')
                    else:
                        st.html('<div class="chat-author"><i></i>DriveAgent-3D</div>')
                    page = message.get("page") or {}
                    scans = page.get("帧号")
                    if (message["role"] == "user" and page.get("数据源") == "SemanticKITTI"
                            and page.get("序列") is not None and isinstance(scans, (list, tuple)) and scans
                            and isinstance(scans[0], int) and isinstance(scans[-1], int)):
                        scope = f"{scans[0]:06d}–{scans[-1]:06d}"
                        st.caption(f"SemanticKITTI · Seq. {page['序列']} · {scope}"
                                   if language() == "en" else
                                   f"SemanticKITTI · 序列 {page['序列']} · {scope}")
                    elif message["role"] == "user" and page.get("视图") == "motion" and type(page.get("当前帧")) is int:
                        scene = (page.get("当前动态事件") or {}).get("scene", "")
                        frame = f"{page['当前帧']:06d}"
                        st.caption(f"{scene} · Frame {frame}" if language() == "en" else f"{scene} · 第 {frame} 帧")
                    elif message["role"] == "user" and page.get("数据源") == "Waymo":
                        scene = page.get("提问时场景") or page.get("场景")
                        label = scene.removeprefix("segment-").removesuffix("_with_camera_labels") if isinstance(scene, str) else ""
                        local = page.get("场景内帧号", page.get("提问时播放帧"))
                        frame = f" · {'Scan' if language() == 'en' else '场景内帧'} {local}" if local is not None else ""
                        st.caption(f"Waymo · {label}{frame}")
                    content = message["content"]
                    if message["role"] == "assistant" and isinstance(content, str):
                        st.markdown(assistant_markdown(content))
                    else:
                        st.write(content)
                    if message.get("seg_eval"):
                        from .seg_eval.receipts import export_controls
                        export_controls(message["seg_eval"], language())
                    for measurement in message.get("semantic_distances", []):
                        show_semantic_distance(measurement, message.get("lang", "zh"))
                    if message.get("diagnosis_receipt"):
                        st.caption(message["diagnosis_receipt"])
                    if message.get("voxel_measurement"):
                        st.caption(message["voxel_measurement"])
            if dataset == "SemanticKITTI":
                from .semantickitti_targets import result_cards
                result_cards()
        divider("history")


def show_semantic_distance(measurement, lang="zh"):
    from .semantic_filter import CHINESE, NAMES, SOURCE_LABEL

    en = lang == "en"
    name = measurement["category"] if en else CHINESE[NAMES.index(measurement["category"])]
    label = tr(SOURCE_LABEL[measurement["source"]], lang)
    instances = measurement["instances"]
    title = (f"{measurement['scene']} · Frame {measurement['frame']} · {name} distances" if en else
             f"{measurement['scene']} · 第 {measurement['frame']} 帧 · {name}测距明细")
    with st.expander(title):
        st.caption(f"{label} · {measurement['selected_points']} points · Distances use the ego origin of this frame."
                   if en else f"{label} · {measurement['selected_points']} 个点 · 距离起点为本帧自车坐标原点")
        if instances:
            rows = [{"标注实例": row["instance"][:8], "框内命中点": row["points_in_box"],
                     "框中心三维距离 (m)": row["center_3d_m"], "框中心水平距离 (m)": row["center_horizontal_m"]}
                    for row in instances]
            st.dataframe(rows, column_config={key: tr(key, lang) for key in rows[0]}, hide_index=True, width="stretch")
        if "nearest_point_3d_m" in measurement:
            distance = measurement["nearest_point_3d_m"]
            st.caption(f"3D distance to the nearest semantic point: {distance:.3f} m"
                       if en else f"最近语义点的三维距离 {distance:.3f} m")
        if measurement.get("unmatched_points"):
            count = measurement["unmatched_points"]
            st.caption(f"{count} points fall outside ground-truth boxes of this class."
                       if en else f"{count} 个点位于同类标注框之外。")
        if measurement.get("box_error"):
            st.caption("The ground-truth boxes could not be read. Only point-level distances are available."
                       if en else "当前帧标注框读取失败，仅显示逐点测距。")


def show_tool_log(events):
    if events:
        with st.expander("工具执行日志", expanded=False):
            with st.container(height=200, border=False, autoscroll=False):
                st.json(events[::-1])
