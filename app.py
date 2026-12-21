"""Streamlit 入口。在项目根目录运行 python -m streamlit run app.py。"""

import os
from pathlib import Path

import streamlit as st

from drive_agent_3d import APP_NAME
from drive_agent_3d.i18n import ui_choice
from drive_agent_3d.public_site import chat_enabled, public_settings, public_site, waymo_results

guide = st.query_params.get("guide")
guide_title = "User guide" if st.context.cookies.get("drive_lang") == "en" else "操作手册"
st.set_page_config(page_title=f"{guide_title} · {APP_NAME}" if guide is not None else APP_NAME,
                   layout="wide", initial_sidebar_state="auto" if guide is not None else "expanded")
if guide is not None:
    from drive_agent_3d.user_guide import render_guide
    render_guide(guide)
    st.stop()

from drive_agent_3d import quick_examples
from drive_agent_3d.workspace_layout import install_layout
from drive_agent_3d.platform_agent import PAGES
from dotenv import load_dotenv
from drive_agent_3d.agent_models import select_agent_model

from drive_agent_3d.workbench_shell import appearance, create_header, install_workbench, model_shortcut

if public_site():
    os.environ.pop("OPENAI_API_KEY", None)
else:
    load_dotenv(Path(__file__).with_name(".env"))

source_field, navigation, preferences = create_header()
settings = preferences.popover("设置", icon=":material/tune:", key="studio_settings", on_change="rerun")
appearance(preferences, settings)
install_layout()
install_workbench()

example_key = quick_examples.selection()
requested = st.session_state.pop("requested_workspace", None)
if isinstance(requested, dict):
    from drive_agent_3d.workspace_navigation import apply_navigation
    apply_navigation(st.session_state, requested)
    requested = requested["workspace"]
if requested in PAGES:
    st.session_state["dataset_choice"] = "nuscenes"
    st.query_params["dataset"] = "nuscenes"
    st.session_state["workspace_task"] = PAGES[requested]
elif not example_key and (st.session_state.get("sk_case_route") or st.query_params.get("case")):
    from drive_agent_3d.semantickitti_case_controls import route_saved_case
    route_saved_case()
datasets = {"nuscenes": "nuScenes", "semantickitti": "SemanticKITTI", "waymo": "Waymo"}
audit_request = st.session_state.pop("audit_request", None)
audit_label = "分割评测"
if example_key:
    example = quick_examples.EXAMPLES[example_key]
    audit_request = (example.dataset, example.tab)
    st.query_params.pop("case", None)
    st.session_state.pop("sk_case_route", None)
if audit_request:
    target, _ = audit_request
    st.session_state["dataset_choice"] = target
    st.query_params.update(dataset=target, task="audit")
    if target == "waymo":
        st.session_state["waymo_workspace"] = "audit"
        st.query_params["waymo_page"] = "audit"
    elif target == "semantickitti":
        st.session_state["sk_workspace"] = audit_label
    else:
        st.session_state["workspace_task"] = audit_label
initial = st.query_params.get("dataset", "nuscenes")
dataset = ui_choice(source_field.selectbox, "数据源", list(datasets), format_func=datasets.get,
                                 index=list(datasets).index(initial) if initial in datasets else 0,
                                 key="dataset_choice", label_visibility="collapsed")
if dataset != initial:
    st.query_params["dataset"] = dataset
if dataset != "waymo" and "waymo_page" in st.query_params:
    del st.query_params["waymo_page"]
if dataset != "semantickitti" and "case" in st.query_params:
    del st.query_params["case"]
    st.session_state.pop("sk_case_link_seen", None)
source = "nuScenes 实景" if dataset == "nuscenes" else datasets[dataset]
task = None
audit_selected = False
in_audit = st.query_params.get("task") == "audit"
if source == "nuScenes 实景":
    from drive_agent_3d.detection_inference import DETECTORS
    requested_detector = st.query_params.get("detector")
    if requested_detector in DETECTORS:
        st.session_state.setdefault("active_detector", requested_detector)
    route = st.query_params.get("task", "fusion")
    selected_task = PAGES.get("occupancy" if route == "occ" else route, PAGES["fusion"])
    # Streamlit drops widget state while another dataset owns the task selector.
    # Send the same canonical task back to the remounted control and renderer.
    current = st.session_state.get("workspace_task")
    tasks = [*PAGES.values(), audit_label]
    if current not in tasks or st.session_state.get("_studio_dataset") != dataset:
        previous_task = audit_label if in_audit else st.session_state.get("_last_nuscenes_task", selected_task)
        st.session_state["workspace_task"] = current if current in tasks else previous_task
    from drive_agent_3d.box_cloud import render_cloud_controls

    task = ui_choice(navigation.selectbox, "感知任务", tasks, label_visibility="collapsed",
                            key="workspace_task")
    st.session_state["_last_nuscenes_task"] = task
    audit_selected = task == audit_label
    if not audit_selected:
        render_cloud_controls(settings)
elif dataset == "waymo":
    from drive_agent_3d.waymo_device import COOKIE, device_view, link_controls, select_workspace, replay_entry
    en = st.session_state.get("ui_language") == "en"
    owner_view = device_view(st.context.cookies.get(COOKIE)) if public_site() else {}
    has_replay = owner_view is not None
    if public_site() and has_replay and not st.session_state.get("_waymo_device_restored"):
        for key, value in owner_view.items():
            st.session_state[key] = value
        st.session_state["_waymo_device_restored"] = True
    if in_audit and "waymo_workspace" not in st.session_state:
        st.session_state["waymo_workspace"] = "audit"
    waymo_page = select_workspace(navigation, en)
    audit_selected = waymo_page == "audit" and has_replay
    if not public_site():
        link_controls(settings, en)
    settings.markdown("[Waymo Open Dataset](https://waymo.com/open/) · "
                      + ("[Dataset license]" if en else "[数据许可]") + "(https://waymo.com/open/terms/)")
else:
    sk_page = ui_choice(navigation.selectbox, "感知任务", ["语义分割", audit_label],
                         key="sk_workspace", label_visibility="collapsed",
                         index=int(in_audit and not st.query_params.get("case")))
    audit_selected = sk_page == audit_label
if audit_selected and not in_audit:
    st.query_params["task"] = "audit"
elif not audit_selected and in_audit:
    st.query_params["task"] = next((k for k,v in PAGES.items() if v == task), "segmentation")
if not audit_selected:
    st.session_state.pop("_audit_packets", None)
if dataset != "waymo" or waymo_page != "replay" or not has_replay:
    st.session_state.pop("_waymo_device_packets", None)
st.session_state["_studio_dataset"] = dataset
st.session_state["active_workspace"] = task or source
if not public_site() or chat_enabled():
    model_shortcut(select_agent_model(settings, discover=settings.open, public=public_site()))
    if chat_enabled() and audit_selected:
        en = st.session_state.get("ui_language") == "en"
        settings.toggle(
            "Use selected GPT for audit commands" if en else "评测快捷指令也由所选 GPT 解析",
            key="audit_use_model",
            help=("Off by default. Includes navigation and exports. Uses GPT budget."
                  if en else "默认关闭。开启后，打开事件、专题和导出等指令也使用模型工具调用，消耗 GPT 额度。"),
        )
    if chat_enabled() and dataset in {"semantickitti", "waymo"} and not audit_selected:
        english = st.session_state.get("ui_language") == "en"
        settings.toggle(
            "Use selected GPT for replay commands" if english else "回放指令也由所选 GPT 解析",
            key="replay_use_model",
            help=("Off by default. Enable to use model tool calls for quick commands as well. Uses GPT budget."
                  if english else "默认优先执行快捷指令。开启后，逐帧最近车辆、跨场景跳转和点数查询也使用模型工具调用，消耗 GPT 额度。"),
        )
if public_site():
    public_settings(settings, dataset, st.session_state.get("ui_language") == "en")
if audit_selected:
    from drive_agent_3d.seg_eval.audit.ui import render as render_audit
    st.session_state["active_workspace"] = audit_label
    render_audit(dataset, st.session_state.get("ui_language") == "en",
                 audit_request[1] if audit_request else None, example_key=example_key)
    st.stop()
if dataset == "waymo":
    if waymo_page == "evaluation":
        replay_entry(en, evaluating=True)
        waymo_results(en)
        st.stop()
    if not has_replay:
        if example_key:
            st.info("请在已配对浏览器中独立打开 Waymo 实例。 / Open this Waymo example in a paired browser.")
        with st.container(key="waymo_connect_panel"):
            replay_entry(en, evaluating=False)
        st.stop()
    if "waymo_view" not in st.session_state:
        for key, value in st.session_state.get("_waymo_last_view", {}).items():
            st.session_state.setdefault(key, value)
    from drive_agent_3d.waymo_view import render_waymo
    render_waymo(personal_device=public_site())
    st.stop()
if source == "SemanticKITTI":
    from drive_agent_3d.semantickitti_view import render_semantickitti

    render_semantickitti()
    st.stop()
if task == PAGES["fusion"]:
    from drive_agent_3d.fusion_view import render_fusion

    render_fusion()
    st.stop()
if task == PAGES["qa"]:
    from drive_agent_3d.qa_view import render_qa

    render_qa()
    st.stop()
if task == PAGES["forecast"]:
    from drive_agent_3d.forecast_view import render_forecast

    render_forecast()
    st.stop()
if task == PAGES["tracking"]:
    from drive_agent_3d.trackany_view import render_trackany

    render_trackany()
    st.stop()
if task == "OCC 占用预测":
    from drive_agent_3d.occupancy_view import render_occupancy

    render_occupancy()
    st.stop()
if task == "3D 目标检测":
    from drive_agent_3d.detection_view import render_detection

    render_detection()
    st.stop()
if task == "语义分割":
    from drive_agent_3d.lidarseg_view import render_lidarseg

    render_lidarseg()
    st.stop()
