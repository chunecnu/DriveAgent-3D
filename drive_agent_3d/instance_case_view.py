"""Browse paired semantic regressions and replay the original labeled points."""
from hashlib import sha256
from uuid import uuid4
from subprocess import TimeoutExpired

import numpy as np
import streamlit as st

from .i18n import ui_choice, dataframe

from .detection_data import detection_index
from .general_chat import render_general_chat
from .instance_regressions import (ARCHIVE, LIVE, CATEGORIES, assigned_points, directories,
                                  load_cloud, scan_cases)
from .local_inference import CHECKPOINTS, run_prediction
from .object_tracking import transform_xyz
from .paired_predictions import BASELINE, RANGEPROTO
from .replay_view import cloud_packet, replay
from .validation_predictions import RUNS, read_prediction
from .workspace_layout import workspace_panels

PAGE = "连续实例退化诊断"
LABELS = {"pedestrian":"行人", "bicycle":"自行车"}


def case_clip(root, series, case, settings):
    index = detection_index(root)
    worst = case["worst"]
    numbers = list(range(max(1,worst-2), min(len(series),worst+2)+1))
    packets, details, times = [], [], []
    origin = None
    for n in numbers:
        rec = series[n-1]
        xyz,truth,boxes,pose = load_cloud(root,index,rec)
        if origin is None:
            origin = pose
        relative = np.linalg.solve(origin,pose)
        dirs = directories(root,rec,(settings["reference"],settings["candidate"]),settings["protocol"])
        rows, ambiguous = assigned_points(xyz,truth,boxes).get(case["instance"], (np.empty(0,dtype=int),0))
        colors = np.tile(np.array([126,140,149],dtype=np.uint8), (len(xyz),1))
        added = np.empty(0,dtype=int)
        detail = {"帧":n,"有效点":len(rows),"排除重叠点":ambiguous}
        if all((d/f"{rec.token}_pred.npy").is_file() for d in dirs):
            a,b = [read_prediction(d,rec.token,len(truth))[rows] for d in dirs]
            good_a,good_b = a==truth[rows], b==truth[rows]
            added = rows[good_a & ~good_b]
            colors[added] = [255,80,32]
            detail.update({"A 分对":int(good_a.sum()),"B 分对":int(good_b.sum()),"新增漏分":len(added),
                           "降幅 (百分点)":round(100*(int(good_a.sum())-int(good_b.sum()))/len(rows),2) if len(rows) else None})
        else:
            detail["状态"] = "缺少预测"
        # Separate full-resolution error points so isolated returns stay visible against the scene.
        scene_xyz = transform_xyz(xyz,relative)
        mask = np.ones(len(xyz),dtype=bool)
        mask[added] = False
        clouds = [dict(cloud_packet(scene_xyz[mask],colors[mask]),opacity=.65)]
        if len(added):
            clouds.append(dict(cloud_packet(scene_xyz[added],colors[added]),diameter=5.5,foreground=True))
        packets.append(dict(clouds=clouds, boxes=[], ego=relative[:3,3].tolist(),
                            forward=relative[:3,0].tolist(), up=relative[:3,2].tolist()))
        details.append(detail)
        times.append((rec.timestamp-series[numbers[0]-1].timestamp)*1.e-6)
    return packets,times,numbers,details


def render_cases(root, scenes):
    state = st.session_state
    route = state.pop("instance_case_route",None)
    if route:
        for k,v in route["settings"].items():
            state["ic_"+k] = v
    st.header(PAGE)
    models_panel = st.sidebar.container(key="seg_models")
    protocol = models_panel.radio("对比数据来源",[ARCHIVE,LIVE],key="ic_protocol")
    options = list(RUNS if protocol==ARCHIVE else CHECKPOINTS)
    if state.get("ic_reference") not in options:
        state["ic_reference"] = BASELINE
    a = ui_choice(models_panel.selectbox, "参考模型 A",options,key="ic_reference")
    others = [m for m in options if m!=a]
    if state.get("ic_candidate") not in others:
        state["ic_candidate"] = RANGEPROTO if RANGEPROTO in others else others[0]
    b = ui_choice(models_panel.selectbox, "对比模型 B",others,key="ic_candidate")
    state.setdefault("ic_selected",["scene-0018"] if "scene-0018" in scenes else [])
    state.setdefault("ic_categories",list(CATEGORIES))
    state.setdefault("ic_radius",30.)
    state.setdefault("ic_minimum",3)
    cases_panel = st.sidebar.container(key="seg_cases")
    names = ui_choice(cases_panel.multiselect, "诊断场景",list(scenes),
                                   key="ic_selected")
    categories = ui_choice(cases_panel.multiselect, "目标类别",CATEGORIES,format_func=LABELS.get,key="ic_categories")
    radius = cases_panel.number_input("前方水平距离上限 (m)",min_value=0.1,key="ic_radius")
    minimum = cases_panel.number_input("最少连续关键帧",min_value=3,key="ic_minimum")
    settings = dict(selected=names,reference=a,candidate=b,protocol=protocol,categories=categories,radius=radius,minimum=minimum)
    state["instance_case_settings"] = settings
    scope = sha256(repr((str(root),settings)).encode()).hexdigest()[:20]
    active = state.get("instance_case_data",{})
    if st.button("查找连续退化案例",type="primary",disabled=not names or not categories):
        with st.spinner("正在逐帧核对标注实例与两个模型的预测…"):
            result = scan_cases(root,scenes,**settings)
        active = state["instance_case_data"] = dict(settings=settings,result=result)
        state["ic_rank"] = 1
        state["ic_revision"] = uuid4().hex
    st.caption("在每帧自车坐标系中，目标框中心须位于前方且在距离上限内。召回率为分对点数除以实例有效真值点数；同类真值点落在多个检测标注框内时排除。缺帧、无有效点或 B 追平 A 均打断连续段。按段内各帧 A−B 的平均百分点降序排列。")
    if active.get("settings") != settings:
        render_general_chat(settings)
        return
    result = active["result"]
    cases = result["cases"]
    st.write(f"共同就绪 {result['ready']}/{result['total']} 帧 · 符合空间条件且有有效点的实例 {result['instances']} 个 · 连续退化片段 {len(cases)} 段")
    if result["missing"]:
        with st.expander(f"缺少预测 · {len(result['missing'])} 帧"):
            dataframe(result["missing"],hide_index=True)
            if protocol==LIVE and st.button("补齐这些帧的 GPU 预测"):
                progress = st.progress(0.)
                for i,item in enumerate(result["missing"]):
                    rec = scenes[item["scene"]][item["frame"]-1]
                    scan = root/rec.scan_path
                    for model,d in zip(item["models"],directories(root,rec,item["models"],LIVE)):
                        try:
                            run_prediction(scan,rec.token,d,scan.stat().st_size//20,model)
                        except (RuntimeError, OSError, ValueError, TimeoutExpired) as error:
                            st.error(f"{item['scene']} 第 {item['frame']} 帧 · {model} 推理中断：{error}")
                            return
                    progress.progress((i+1)/len(result["missing"]))
                active["result"] = scan_cases(root,scenes,**settings)
                state["ic_rank"] = 1
                state["ic_revision"] = uuid4().hex
                st.rerun()
    if not cases:
        st.info("已评估的帧中没有满足这些条件的连续退化片段。")
        render_general_chat(settings)
        return
    rows = [{"排名":i,"场景":c["scene"],"目标":LABELS[c["category"]],"实例":c["instance"][:12],
             "连续帧":f"{c['first']}–{c['last']}","平均降幅 (百分点)":round(c["mean_pp"],2),
             "最差帧":c["worst"],"最大降幅 (百分点)":round(c["peak_pp"],2)} for i,c in enumerate(cases,1)]
    grid_key = f"ic_table_{scope}_{state.get('ic_revision','')}"
    def pick():
        picked = state[grid_key]["selection"]["rows"]
        if picked:
            state["ic_rank"] = picked[0]+1
    dataframe(rows,hide_index=True,on_select=pick,selection_mode="single-row",key=grid_key,width="stretch")
    rank = min(len(cases),state.get("ic_rank",1))
    case = cases[rank-1]
    plot,assistant = workspace_panels()
    with plot:
        st.write(f"第 {rank} 名 · {case['scene']} · {LABELS[case['category']]} · 最差帧 {case['worst']}")
        packets,times,numbers,details = case_clip(root,scenes[case["scene"]],case,settings)
        clip_key = f"ic_play_{scope}_{rank}"
        play_request = None
        if st.button("从片段开头播放",key=clip_key+"_play") or (route and route.get("play")):
            play_request = uuid4().hex
        replay(packets,times,numbers,clip_key,index=numbers.index(case["worst"]),
               seek_token=state.get("ic_revision"),play_request=play_request,
               legend=[("该实例新增漏分点","#ff5020"),("其余原始点","#7e8c95")])
        dataframe(details,hide_index=True,width="stretch")
        with st.expander("查看整个退化片段的逐帧召回率"):
            dataframe([{"帧":r["frame"],"水平距离 (m)":round(r["distance"],2),
                           "有效点":r["valid"],"A 召回率 (%)":round(100*r["a"]/r["valid"],2),
                           "B 召回率 (%)":round(100*r["b"]/r["valid"],2),
                           "新增漏分点":r["added"]} for r in case["frames"]],hide_index=True,width="stretch")
    with assistant:
        render_general_chat({**settings,"scene":case["scene"],"frame":case["worst"],"instance":case["instance"],"rank":rank})
