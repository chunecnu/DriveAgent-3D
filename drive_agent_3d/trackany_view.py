"""Single-target tracking workbench on nuScenes keyframes."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .i18n import ui_choice, dataframe

from .workspace_layout import agent_header, divider, scene_toolbar, workspace_panels

from .box_cloud import DEFAULT, attach_returns, inspect_cloud, selected_mode

from .detection_data import VERSION, detection_index, read_cloud
from .detection_view import detection_clouds
from .general_chat import render_general_chat
from .public_site import public_site
from .qa_data import cameras_for, question_index
from .qa_view import show_cameras
from .workspace_navigation import frame_window
from .nuscenes_lidarseg import DEFAULT_ROOT
from .object_tracking import transform_box, transform_xyz
from .replay_view import box_packet, replay
from .trackany_data import load_scene, candidates, cache_file, run_tracker, read_result, pose, compare_track


def draw_picker(root, frames, cars, scene, labels, chosen, select_key):
    first = frames[0]
    inverse = np.linalg.inv(first["ego"])
    if selected_mode() != DEFAULT:
        cloud, _, note = inspect_cloud(detection_index(root), root, first["token"], None, np.asarray(first["sensor"]), selected_mode())
        st.caption(note)
    else:
        cloud = transform_xyz(read_cloud(first["path"])[::8, :3], np.asarray(first["sensor"]))
    fig = go.Figure(go.Scattergl(x=-cloud[:,1], y=cloud[:,0], mode="markers", hoverinfo="skip",
                                 marker=dict(size=2,color="#929da5")))
    centers = transform_xyz([first["boxes"][i]["center"] for i in cars], inverse)
    fig.add_scatter(x=-centers[:,1], y=centers[:,0], mode="markers", customdata=list(cars),
                    text=[labels[i] for i in cars], hovertemplate="%{text}<extra></extra>",
                    marker=dict(size=12,color=["#ff7396" if i==chosen else "#3b91cf" for i in cars]))
    fig.update_layout(height=350, showlegend=False, clickmode="event+select",
                      margin=dict(l=5,r=5,t=5,b=5), xaxis_title="右向 (m)",
                      yaxis=dict(title="前向 (m)",scaleanchor="x"))
    key="trackany_map_"+scene

    def select_from_map():
        entries=st.session_state[key]["selection"]["points"]
        for point in reversed(entries):
            car=point.get("customdata")
            if point.get("curve_number")==1 and car in cars:
                st.session_state[select_key]=car
                break

    st.plotly_chart(fig, key=key, on_select=select_from_map, selection_mode="points", width="stretch")


def draw_replay(root, frames, instance, predictions, layer, cursor, key, first, last, revision, shared_height):
    indices = range(first-1, last)
    player_key = f"{key}_{first}_{last}"
    reference = np.linalg.inv(frames[0]["ego"])
    poses = [reference @ frame["ego"] for frame in frames]
    transforms = [p @ f["sensor"] for p, f in zip(poses, frames)]
    paths = [(f["path"], Path(f["path"]).stat().st_mtime_ns) for f in frames[first-1:last]]
    clouds = detection_clouds(paths, transforms[first-1:last]) if selected_mode() == DEFAULT else []
    packets, truth_trail, pred_trail = [], [], []
    for local, i in enumerate(indices):
        f, ego = frames[i], poses[i]
        boxes = []
        gt = f["boxes"].get(instance)
        if gt:
            truth = transform_box(dict(center=gt["center"], rotation=pose(gt)[:3,:3],
                                       size=np.asarray(gt["size_wlh"])[[1,0,2]]), reference)
            truth_trail.append(truth["center"])
            if layer != "仅预测" or i == 0:
                boxes.append(box_packet(dict(truth, id="G1", name="car", history=truth_trail), source="annotation"))
        else:
            truth_trail = []
        if predictions is not None:
            predicted = transform_box(predictions[i], reference)
            pred_trail.append(predicted["center"])
            if i and layer != "仅标注":
                boxes.append(box_packet(dict(predicted,id="T1",name="car",history=pred_trail),source="prediction"))
        packets.append(dict(clouds=[clouds[local]] if clouds else [], boxes=boxes, ego=ego[:3,3].tolist(), forward=ego[:3,0].tolist(), up=ego[:3, 2].tolist()))
        attach_returns(packets[-1], root, f["token"], transforms[i])
    times = [(frames[i]["timestamp"]-frames[first-1]["timestamp"])*1e-6 for i in indices]

    def sync_frame():
        value = st.session_state.get(player_key)
        if isinstance(value, dict) and isinstance(value.get("index"),int):
            st.session_state[key+"_frame"] = max(first-1, min(first-1+value["index"], last-1))

    replay(packets, times, list(range(first,last+1)), player_key, index=cursor-first+1,
           seek_token=revision, focus="tracked_pair" if revision else "", on_change=sync_frame, shared_height=shared_height)


def render_trackany():
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    st.header("3D 单目标跟踪")
    context = {"tracker":"TrackAny3D"}
    try:
        names = sorted(s["name"] for s in json.loads((root/VERSION/"scene.json").read_text()))
        previous = st.session_state.get("tracking_focus", {})
        if "trackany_scene" not in st.session_state:
            preferred = previous.get("scene", "scene-0003")
            st.session_state["trackany_scene"] = preferred if preferred in names else names[0]
        scene_field, car_field, layer_field = scene_toolbar([1, 1.4, 1])
        scene = ui_choice(scene_field.selectbox, "跟踪场景", names, key="trackany_scene")
        context["scene"] = scene
        frames = load_scene(root, scene)
        cars = {c["instance"]:c for c in candidates(frames)}
        if not cars:
            st.info("本场景首帧没有框内含激光点的车辆。")
            render_general_chat(context)
            return
        labels = {i:f"{n:02d} · {i[:8]} · {c['points']} 个首帧点" for n,(i,c) in enumerate(cars.items(),1)}
        select_key = "trackany_car_"+scene
        if select_key not in st.session_state and previous.get("scene") == scene and previous.get("instance") in cars:
            st.session_state[select_key] = previous["instance"]
        instance = ui_choice(car_field.selectbox, "首帧车辆",list(cars),format_func=labels.get,key=select_key)
        layer = ui_choice(layer_field.selectbox, "轨迹图层",["预测与标注","仅预测","仅标注"],key="trackany_layer")
        key = f"trackany_replay_{scene}_{instance}"
        destination = st.session_state.pop("tracking_destination", None)
        if destination:
            st.session_state[key+"_frame"] = destination["frame"]-1
            st.session_state[key+"_bounds"] = (destination["first"], destination["last"])
            st.session_state[key+"_seek"] = st.session_state.get(key+"_seek", 0)+1
            st.session_state["trackany_cameras"] = destination["cameras"]
        if "trackany_cameras" not in st.session_state:
            st.session_state["trackany_cameras"] = previous.get("cameras", False)
        cameras = not public_site() and st.sidebar.toggle("显示同帧环视相机", key="trackany_cameras")
        first, last = st.session_state.get(key+"_bounds", (1, len(frames)))
        cursor = st.session_state.get(key+"_frame", 0)
        context.update(instance=instance, frame=cursor+1, first_frame=first, last_frame=last, cameras=cameras)
        st.session_state["tracking_focus"] = dict(scene=scene, instance=instance, frame=cursor+1, cameras=cameras)
        st.caption(f"TrackAny3D · {scene} · {len(frames)} 个关键帧 · 第 1 帧标注框初始化")
        target = cache_file(frames, instance)
        predictions = None
        if target.exists():
            predictions = read_result(target,len(frames))
        elif public_site():
            st.caption("该目标暂无已保存的轨迹预测。 / No archived prediction for this target.")
        elif st.button(f"运行 TrackAny3D · {len(frames)} 帧",type="primary"):
            with st.spinner("正在跟踪所选车辆…"):
                predictions = run_tracker(frames,instance)
        result = compare_track(frames,instance,predictions) if predictions is not None else None

        def seek(frame, bounds, *, inspect=False):
            st.session_state[key+"_frame"] = frame-1
            st.session_state[key+"_bounds"] = bounds
            st.session_state[key+"_seek"] = st.session_state.get(key+"_seek", 0)+1
            if inspect:
                st.session_state["trackany_layer"] = "预测与标注"
                st.session_state["trackany_cameras"] = True

        worst = result["worst_frame"] if result else None
        with st.container(horizontal=True):
            st.button("定位最大误差帧", disabled=worst is None, on_click=seek,
                      args=(worst, (1, len(frames))), kwargs={"inspect": True})
            st.button("查看前后两帧", on_click=seek, args=(cursor+1, frame_window(cursor+1, 2, len(frames))))
            if (first, last) != (1, len(frames)):
                st.button("返回整段轨迹", on_click=seek, args=(cursor+1, (1, len(frames))))
        error = result["frames"][cursor]["center_error_3d_m"] if result else None
        measurement = (f"三维中心误差 **{error:.3f} m**" if error is not None else
                       "首帧标注初始化" if cursor == 0 else "当前帧缺少可比较的预测或标注")
        st.write(f"**{scene} · 第 {cursor+1} 帧**　{measurement}　·　车辆 `{instance[:8]}`　·　回放第 {first}–{last} 帧")
        if cameras:
            st.html(Path(__file__).with_name("qa_layout.css"))
            with st.container(key="qa_sensors", gap=None):
                with st.container(key="qa_sensor_pair"):
                    with st.container(key="qa_cameras", border=True):
                        st.subheader(f"环视相机 · 第 {cursor+1} 帧")
                        try:
                            with closing(sqlite3.connect(question_index(root))) as db:
                                files = cameras_for(db, root, frames[cursor]["sample_token"])
                            show_cameras(files)
                        except (ValueError, OSError, sqlite3.Error) as exc:
                            st.warning(f"同帧相机读取失败：{exc}")
                    divider("sensors")
                    plot = st.container(key="qa_lidar", border=True)
                divider("scene")
            assistant = st.container(key="qa_console")
            agent_header(assistant)
        else:
            plot, assistant = workspace_panels()
        with plot:
            if cameras:
                st.subheader("点云与跟踪框")
            draw_replay(root, frames, instance, predictions, layer, cursor, key, first, last,
                        st.session_state.get(key+"_seek", 0), cameras)
        with assistant if cameras else plot:
            st.caption("青绿色 G1 为标注，粉色 T1 为预测。暂停或拖动时间轴后，同步分析帧与相机。")
            with st.expander("在首帧俯视图上选车"):
                draw_picker(root, frames,cars,scene,labels,instance,select_key)
        with assistant:
            render_general_chat({**context, "prediction_ready":predictions is not None})
        if result:
            st.subheader("预测与标注对比")
            a,b,c = st.columns(3)
            a.metric("有标注的预测帧", f"{result['evaluated_frames']} / {result['predicted_frames']}")
            avg, maximum = result["mean_error_3d_m"], result["max_error_3d_m"]
            b.metric("平均三维中心误差", "—" if avg is None else f"{avg:.3f} m")
            c.metric("最大三维中心误差", "—" if maximum is None else f"{maximum:.3f} m · 第 {result['worst_frame']} 帧")
            with st.expander("逐帧中心误差"):
                dataframe([{"帧":r["frame"],"时间 (s)":r["time_s"],"中心误差 (m)":r["center_error_3d_m"]}
                              for r in result["frames"]], hide_index=True,width="stretch")
    except (OSError, ValueError, KeyError, sqlite3.Error, RuntimeError, subprocess.TimeoutExpired) as err:
        st.error(f"跟踪加载失败：{err}")
        render_general_chat(context)
