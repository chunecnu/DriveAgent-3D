"""Resizable native Streamlit panels. Only local presentation assets execute in the browser."""
from html import escape
from pathlib import Path

import plotly
import streamlit as st
import streamlit.components.v1 as components

from .model_labels import model_label
from .vehicle_view import choose_view, vehicle_view


# Serve the exact JS distribution paired with the installed Plotly Python package.
_plot_assets = components.declare_component("plotly_assets", path=str(Path(plotly.__file__).parent / "package_data"))
_plot = components.declare_component("scene_surface", path=str(Path(__file__).with_name("plot_frontend")))


def draw_figure(figure, *, key, config):
    _plot(spec=figure.to_json(), config=config, bundle=_plot_assets.name, key=key, default=None)


def install_layout():
    st.html(Path(__file__).with_name("workspace_layout.css"))
    script = Path(__file__).with_name("workspace_layout.js").read_text(encoding="utf-8")
    st.html(f'<span hidden data-drive-layout-init></span><script>{script}</script>',
            unsafe_allow_javascript=True)


def scene_toolbar(widths):
    """Primary scene controls stay beside the observation they configure."""
    with st.container(key="scene_toolbar"):
        st.html('<div class="studio-scene"><button type="button" data-scene-edit aria-expanded="false" '
                'title="场景与帧段"><i></i><strong>场景与帧段</strong><span></span><code></code></button>'
                '<button type="button" data-scene-layers title="切换图层"><i></i><span>图层</span></button></div>')
        with st.container(key="scene_fields"):
            return st.columns(widths, gap="small")


def scene_metadata(items):
    body = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(model_label(str(value)))}</dd></div>" for label, value in items)
    st.html(f'<dl class="studio-metadata">{body}</dl>')


def divider(kind):
    label, orientation, value, low, high = {
        "workspace": ("调整视图与对话宽度", "vertical", 66, 0, 100),
        "sensors": ("调整相机与点云宽度", "vertical", 53, 0, 100),
        "scene": ("调整视图区高度", "horizontal", 400, 190, 1000),
        "detail": ("调整当前帧详情高度", "horizontal", 400, 190, 1000),
        "history": ("调整聊天记录高度", "horizontal", 280, 96, 1000),
    }[kind]
    height_control = kind in ("scene", "detail")
    grip = "↕ 拖动调整高度" if height_control else ""
    handle = (f'<div class="drive-divider" data-drive-divider="{kind}" role="separator" tabindex="0" '
              f'aria-orientation="{orientation}" aria-label="{label}" aria-valuenow="{value}" '
              f'aria-valuemin="{low}" aria-valuemax="{high}" title="拖动{label} · 双击恢复默认">'
              f'<span aria-hidden="true">{grip}</span></div>')
    if height_control:
        handle = (
            f'<div class="drive-height-bar">{handle}'
            '<button type="button" data-drive-height-step="-1" aria-label="缩小视图高度" title="缩小视图高度">−</button>'
            '<button type="button" data-drive-height-step="1" aria-label="增大视图高度" title="增大视图高度">+</button></div>'
        )
    st.html(handle)


def scene_plot(panel, figure, *, detail=False, ego_pose=None, key=None, config=None):
    kind = "detail" if detail else "scene"
    with panel.container(key=f"drive_{kind}_resize", gap=None):
        vehicle_view(figure, choose_view(kind), ego_pose)
        surface = st.container(key="drive_plot_surface", height=400, border=False)
        divider(kind)
        with surface:
            figure.update_layout(height=None, autosize=True, paper_bgcolor="#12191f",
                                 font_color="#d6e8ec", legend=dict(bgcolor="rgba(18,25,31,.85)", font_color="#d6e8ec"))
            figure.update_scenes(bgcolor="#12191f")
            for axis in (figure.layout.scene.xaxis, figure.layout.scene.yaxis, figure.layout.scene.zaxis):
                axis.update(backgroundcolor="#12191f", gridcolor="#29333b", zerolinecolor="#46636a")
            draw_figure(figure, key=key or "drive_scene_plot", config=config or {})


def agent_header(panel):
    """The detail tab displays the current selection and live replay telemetry."""
    from .quick_examples import menu
    en = st.session_state.get("ui_language") == "en"
    model = escape(str(st.session_state.get("agent_model_selection") or ""), quote=True)
    panel.html(
        f'<section class="studio-chat" data-model="{model}">'
        '<div class="chat-nav"><button type="button" data-chat-tab="chat" aria-pressed="true">对话</button>'
        '<button type="button" data-chat-tab="details" aria-pressed="false">帧详情</button>'
        f'<button type="button" data-chat-examples aria-expanded="false">{"Examples" if en else "快捷实例"}</button>'
        '<button type="button" data-chat-history aria-label="对话记录" title="对话记录"><i></i></button>'
        '<button type="button" data-chat-compose aria-label="撰写问题" title="撰写问题"><i></i></button></div>'
        '<div class="chat-context"></div><dl class="chat-details" hidden></dl>'
        f'<div class="chat-index" hidden></div>{menu(en)}</section>'
    )


def workspace_panels():
    with st.container(key="drive_workspace", gap=None):
        with st.container(key="drive_split", horizontal=True, gap=None):
            visual = st.container(key="drive_visual")
            divider("workspace")
            assistant = st.container(key="drive_assistant")
            agent_header(assistant)
    return visual, assistant
