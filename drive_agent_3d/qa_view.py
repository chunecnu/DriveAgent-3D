"""Independent scene QA workspace with six camera views and a blind single-question evaluation."""
import asyncio
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from subprocess import TimeoutExpired

from openai import OpenAIError
import streamlit as st

from .i18n import ui_choice

from .vehicle_view import choose_view, vehicle_view

from .workspace_layout import agent_header, divider, draw_figure, scene_toolbar

from .box_cloud import box_returns, box_mode, inspect_cloud, return_caption
from .chat_layout import show_messages
from .detection_data import detection_index, frame_data
from .detection_inference import DETECTORS, ego_predictions, prediction_path, run_detector
from .detection_view import detection_plot
from .frame_chat import complete_chat_turn, conversation
from .general_chat import render_general_chat
from .public_site import api_notice, public_site, chat_enabled
from .nuscenes_lidarseg import DEFAULT_ROOT
from .qa_agent import QASceneQuery, answer_visual_question, build_qa_agent, normalized
from .qa_data import CAMERAS, cameras_for, frame_list, jpeg, question_index, scene_list


@st.cache_data(show_spinner=False, max_entries=256)
def thumbnail(path, mtime):
    return jpeg(path, 640)


def show_cameras(files):
    with st.container(key="qa_camera_grid", gap=None):
        for name, label in CAMERAS.items():
            path = files.get(name)
            if path and path.is_file():
                st.image(thumbnail(path, path.stat().st_mtime_ns), caption=label,
                         alt=f"{label}相机", width="stretch")
            else:
                st.caption(f"{label} · 图像缺失")


def official_questions(index, sample, split, files, model):
    with closing(sqlite3.connect(index)) as db:
        questions = dict(db.execute("SELECT id,question FROM questions WHERE sample=? AND split=? ORDER BY id",
                                    (sample,split)))
    if not questions:
        st.info("该帧没有官方题目，可以切换到自由提问。")
        return
    labels = {qid:f"第 {n} 题" for n,qid in enumerate(questions,1)}
    qid = ui_choice(st.selectbox, "官方题目", list(questions), format_func=labels.get, key=f"qa_item_{sample}")
    st.write(questions[qid])
    attempts = st.session_state.setdefault("qa_attempts", {})
    key = (str(index),split,model,qid)
    enabled = chat_enabled()
    if not enabled:
        st.caption("配置项目 API 密钥后可启用 GPT 作答。")
    st.caption("模型仅接收本题英文原文和六路相机图像。按题作答会调用当前选择的 OpenAI 模型。")
    if st.button("让 GPT 作答",type="primary",disabled=not enabled):
        try:
            with st.spinner("正在读取六路图像并作答…"):
                answer = asyncio.run(answer_visual_question(questions[qid], files, model))
            with closing(sqlite3.connect(index)) as db:
                reference, = db.execute("SELECT answer FROM questions WHERE id=?", (qid,)).fetchone()
            attempts[key] = (answer, reference, normalized(answer)==normalized(reference))
        except OpenAIError as exc:
            st.error(f"本次作答未完成（{type(exc).__name__}）。可重试或切换支持图像输入的模型。")
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    if key in attempts:
        answer,reference,match = attempts[key]
        st.write("**GPT 作答**", answer)
        if st.toggle("揭示标准答案",key=f"qa_reveal_{qid}_{model}"):
            st.write("**标准答案**",reference)
            st.write("短答案匹配" if match else "短答案不匹配")
    results = [r for k,r in attempts.items() if k[:3]==key[:3]]
    if results:
        st.caption(f"本会话 · {model} · {split} · 已答 {len(results)} 道不同题目。按英文短答案匹配，忽略大小写、末尾句号和多余空格。")
        if st.button("查看已答题准确率"):
            correct = sum(r[2] for r in results)
            st.write(f"{correct}/{len(results)} · {correct/len(results):.1%}")


def show_lidar(root, context, lidar, camera_mode):
    layers, selected = {}, []
    scans = None
    prediction_sources = {f"{name} 预测框": name for name in DETECTORS}
    source = st.sidebar.radio("空间问答依据", [*prediction_sources, "原始标注框"],
                              index=(len(prediction_sources) if st.query_params.get("box_source") == "annotation"
                                     else DETECTORS.index(st.session_state.get("active_detector", "CenterPoint"))),
                              key="qa_evidence")
    detector = prediction_sources.get(source)
    layer = "prediction" if detector else "annotation"
    context.update(box_source=layer, detector=detector)
    if detector:
        st.session_state["active_detector"] = detector
    try:
        index = detection_index(root)
        with closing(sqlite3.connect(index)) as db:
            scans, sensor, truth = frame_data(db,root,lidar)
        if layer == "annotation":
            layers[layer] = truth
        else:
            path = prediction_path(scans, detector)
            if not path.is_file() and not public_site() and st.sidebar.button(f"生成本帧 {detector} 预测框"):
                with st.spinner(f"正在本机运行 {detector}…"):
                    run_detector(scans, path, detector)
            if path.is_file():
                threshold = st.sidebar.slider("检测置信度下限",0.1,1.0,0.3,0.05,key="qa_box_conf")
                context["score_threshold"] = threshold
                layers[layer] = [b for b in ego_predictions(path,sensor) if b["score"]>=threshold]
            else:
                st.sidebar.caption("生成预测框后可查询目标距离和高亮目标。")
    except (OSError, ValueError, RuntimeError, sqlite3.Error, TimeoutExpired) as error:
        st.warning(f"目标框加载失败：{error}")
    scope = f"{root}:{lidar}:{source}"
    key = "qa_targets_" + scope
    ids = {b["id"]:b for b in layers.get(layer,())}
    pending = st.session_state.pop("qa_next_targets", None)
    if pending and pending[0] == scope:
        st.session_state[key] = [k for k in pending[1] if k in ids]
    route = st.session_state.pop("navigation_box", None)
    if route and route["workspace"] == "qa" and route["scene"] == context["scene"] and route["frame"] == context["frame"]:
        if route["annotation"] in ids:
            st.session_state[key] = [route["annotation"]]
    if ids:
        saved = st.session_state.get(key, [])
        if any(k not in ids for k in saved):
            st.session_state[key] = [k for k in saved if k in ids]
        selected = ui_choice(st.sidebar.multiselect,
            "定位目标", list(ids), key=key, placeholder="全景 · 可同时选择多个目标",
            format_func=lambda k: f"{ids[k]['name']} · {k}")
    context["selected_ids"] = list(selected)
    if len(selected) == 1 and ids[selected[0]].get("instance_token"):
        context["instance"] = ids[selected[0]]["instance_token"]
    view = QASceneQuery(context, layers, list(selected))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("点云与目标框", width="content")
        st.caption(f"{source} · {len(ids)} 个" if layer in layers else "原始点云")
    if scans:
        try:
            mode = box_mode()
            pts, current_count, note = inspect_cloud(index, root, lidar, scans, sensor, mode)
            boxes = view.selected_boxes() if selected else list(ids.values())
            inside, counts = box_returns(pts, current_count, boxes)
            fig = detection_plot(pts, layers, selected, lidar, current_count=current_count, inside=inside)
            grid = dict(backgroundcolor="#10202c", gridcolor="#29404d", zerolinecolor="#58717b",
                        showbackground=True, nticks=5, tickfont=dict(color="#a7bcc5",size=10))
            fig.update_layout(height=None, paper_bgcolor="#10202c", showlegend=False,
                              margin=dict(l=0,r=0,b=0,t=0), font=dict(color="#d5e1e5"),
                              scene=dict(bgcolor="#10202c", xaxis=dict(grid, title="前向 (m)"),
                                         yaxis=dict(grid, title="左向 (m)"),
                                         zaxis=dict(grid, visible=False),
                                         camera=dict(eye=dict(x=0,y=0,z=1.32), up=dict(x=1,y=0,z=0),
                                                     projection=dict(type="orthographic"))))
            fig.update_traces(marker=dict(color="#97bdc7",size=1.7,opacity=.78),selector=dict(name="当前帧点云"))
            fig.update_traces(marker=dict(color="#ffe9a1",size=5),selector=dict(name="自车"))
            vehicle_view(fig, camera_mode)
            with st.container(key="qa_lidar_plot"):
                draw_figure(fig, key="qa_pointcloud", config={"displaylogo":False,"scrollZoom":True})
            st.caption(note)
            if selected:
                st.caption(return_caption(counts, boxes))
                context["selected_box_returns"] = {
                    b["id"]: dict(current_scan=counts[b["id"]][0], displayed_scans=counts[b["id"]][1])
                    for b in boxes}
                context["display_scans"] = note
            st.caption("青色为当前扫描框内回波，金色为其他扫描落在当前框内的回波。")
        except (ValueError, OSError, sqlite3.Error) as exc:
            st.warning(f"点云读取失败：{exc}")
    return view, scope


def free_question(root, view, scope):
    messages = conversation()
    show_messages(messages)
    context = view.context
    previous_selection = view.selected.copy()
    enabled = chat_enabled()
    prompt = st.chat_input("例如：同时标出最近的汽车和行人，分别离我多远？", key="qa_prompt",disabled=not enabled)
    if not enabled:
        st.caption(api_notice("配置项目 API 密钥后可启用对话。"))
    if prompt:
        if len(previous_selection) == 1:
            from .qa_agent import distance_series
            box, = view.selected_boxes()
            # Bind the selected object and its immediate observations to this turn.
            # Longer windows stay available through inspect_selected_object.
            try:
                context["selected_object_observations"] = distance_series(root,context["scene"],context["frame"],box,2,context["detector"])
            except (OSError, ValueError, sqlite3.Error) as error:
                context["selected_object_observations"] = {"error":str(error)}
        complete_chat_turn({"messages":messages},prompt,view,build_qa_agent,context=context)
        if view.selected != previous_selection:
            st.session_state["qa_next_targets"] = (scope, view.selected)
        st.rerun()


def render_qa():
    st.html(Path(__file__).with_name("qa_layout.css"))
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    try:
        index = question_index(root)
        st.header("场景问答")
        scene_field, frame_field, split_field = scene_toolbar([1, 1, 1])
        split = ui_choice(split_field.selectbox, "问答数据集", ["val","train"],
                                     format_func=lambda s:"验证集" if s=="val" else "训练集",key="qa_split")
        with closing(sqlite3.connect(index)) as db:
            scenes = scene_list(db,split)
            scene = ui_choice(scene_field.selectbox, "问答场景",scenes,index=scenes.index("scene-0003") if f"qa_scene_{split}" not in st.session_state and "scene-0003" in scenes else 0,
                                         key=f"qa_scene_{split}")
            frames = frame_list(db,scene,split)
            numbers = {n:(sample,count) for n,sample,count in frames}
            frame = ui_choice(frame_field.selectbox, "关键帧",list(numbers),format_func=lambda n:f"第 {n} 帧 · {numbers[n][1]} 题",
                                         key=f"qa_frame_{scene}")
            sample,count = numbers[frame]
            files = {} if public_site() else cameras_for(db,root,sample)
            lidar_row = db.execute("SELECT token FROM sensors WHERE sample=? AND channel='LIDAR_TOP'",(sample,)).fetchone()
            if not lidar_row:
                raise ValueError("当前帧缺少雷达关键帧索引。")
            lidar = lidar_row[0]
        with st.container(key="qa_header", horizontal=True, vertical_alignment="center"):
            st.caption(f"{scene}　·　第 {frame} / {len(frames)} 帧　·　{count} 道官方题目")
            camera_mode = choose_view("qa")
        context = dict(scene=scene, frame=frame, sample_token=sample)
        if public_site():
            with st.container(key="qa_lidar", border=True):
                view, scope = show_lidar(root, context, lidar, camera_mode)
            with st.container(key="qa_console", border=True):
                agent_header(st)
                free_question(root, view, scope)
            return
        with st.container(key="qa_sensors", gap=None):
            with st.container(key="qa_sensor_pair"):
                with st.container(key="qa_cameras", border=True):
                    st.subheader("环视相机")
                    show_cameras(files)
                divider("sensors")
                with st.container(key="qa_lidar", border=True):
                    view, scope = show_lidar(root, context, lidar, camera_mode)
            divider("scene")
        with st.container(key="qa_console", border=True):
            agent_header(st)
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                mode = st.segmented_control("问答方式", ["自由提问","官方题目评测"], default=None if "qa_mode" in st.session_state else "自由提问",
                                            required=True, key="qa_mode", label_visibility="collapsed")
            if mode == "官方题目评测":
                official_questions(index, sample, split, files, st.session_state["agent_model_selection"])
            else:
                free_question(root, view, scope)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.error(f"场景问答数据加载失败：{exc}")
        render_general_chat()
