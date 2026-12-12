"""Shared dataset navigation and browser preferences for the perception workspaces."""
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from .i18n import catalogue


def model_shortcut(model):
    """Use the same selector and account policy as the settings popover."""
    label = "Chat model" if st.session_state.ui_language == "en" else "对话模型"
    st.sidebar.html(f'<button type="button" class="model-link" data-compose="model">'
                    f'<span>{label}</span><strong>{escape(model)}</strong></button>')


def create_header():
    with st.container(key="workbench_header", horizontal=True, vertical_alignment="center", gap="small"):
        st.html('<div class="drive-wordmark"><i aria-hidden="true"><b></b><b></b><b></b></i>DriveAgent-3D</div>')
        source = st.container(key="header_dataset", width=155)
        tasks = st.container(key="header_tasks", width=185)
        prefs = st.container(key="header_prefs", horizontal=True, width="content", vertical_alignment="center", gap="small")
    return source, tasks, prefs


def _invert_tone():
    st.session_state.ui_tone = "dark" if st.session_state.ui_tone == "light" else "light"


def appearance(prefs, settings):
    for key, cookie, values in (
        ("ui_language", "drive_lang", ("zh", "en")), ("ui_tone", "drive_tone", ("light", "dark"))
    ):
        if key not in st.session_state:
            preferred = st.context.cookies.get(cookie)
            st.session_state[key] = preferred if preferred in values else values[0]
    prefs.segmented_control("界面语言", ["zh", "en"], format_func={"zh":"中文","en":"EN"}.get,
                            key="ui_language", selection_mode="single", required=True,
                            label_visibility="collapsed", width="content")
    settings.segmented_control("外观", ["light", "dark"], format_func={"light":"浅灰","dark":"石墨"}.get,
                               key="ui_tone", required=True)
    dark = st.session_state.ui_tone == "dark"
    en = st.session_state.ui_language == "en"
    prefs.button("Light" if dark else "Dark", icon=":material/light_mode:" if dark else ":material/dark_mode:",
                 key="studio_tone_switch", on_click=_invert_tone,
                 help=("Switch theme" if en else "切换外观"))
    prefs.html('<button type="button" class="studio-dock" aria-label="切换对话面板" title="切换对话面板"><i></i></button>')
    settings.html('<div class="studio-stagebar"><span>布局</span>'
                  '<div class="studio-layout-options" role="group" aria-label="工作区布局">'
                  '<button type="button" data-drive-mode="split">并排</button>'
                  '<button type="button" data-drive-mode="stack">上下</button>'
                  '<button type="button" data-drive-mode="visual">专注视图</button></div></div>')


_RAIL = (
    ("layers","图层","M3 8l9-5 9 5-9 5z M3 12l9 5 9-5 M3 16l9 5 9-5"),
    ("models","模型","M5 5h14v14H5z M8 2v3 M12 2v3 M16 2v3 M8 19v3 M12 19v3 M16 19v3 M2 8h3 M2 12h3 M2 16h3 M19 8h3 M19 12h3 M19 16h3 M9 9h6v6H9z"),
    ("inspect","分析","M4 20V4 M4 20h17 M8 16v-4 M13 16V7 M18 16v-7"),
    ("cases","案例","M3 6h7l2 2h9v12H3z"),
)


def install_workbench():
    folder = Path(__file__).parent
    st.html(folder / "workbench.css")
    st.html(folder / "review_studio.css")
    studio = (folder / "review_studio.js").read_text(encoding="utf-8")
    # st.html sanitizes inline SVG; use CSS masks for app-owned toolbar icons.
    icons = []
    glyphs = {
        ".drive-guide-link i":"M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14",
        ".studio-dock i":"M3 4h18v16H3z M15 4v16 M8 9l3 3-3 3",
        "[data-scene-edit] i":"M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10",
        "[data-scene-layers] i":_RAIL[0][-1],
        ".st-key-header_dataset::before":"M4 6C4 1 20 1 20 6S4 11 4 6V18c0 5 16 5 16 0V6 M4 12c0 5 16 5 16 0",
        ".st-key-ui_language::before":"M3 5h12M9 2v3m4 0Q10 15 3 17M6 8q2 5 6 7m1 6 4.5-11L22 21m-7-4h5",
        "[data-chat-compose] i":"M11 4H4v16h16v-7 M9 15l1-4 9-9 3 3-9 9-4 1z",
        "[data-chat-history] i":"M3 5v6h6M3 11a9 9 0 1 1 1 6M12 7v6l4 2",
    }
    glyphs.update({f'.drive-rail [data-drive-section="{key}"] i': path for key, _, path in _RAIL})
    for selector, path in glyphs.items():
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>'
        icons.append(f'{selector} {{mask-image:url("data:image/svg+xml,{quote(svg)}")}}')
    st.html("<style>" + "".join(icons) + "</style>")
    buttons = "".join(
        f'<button type="button" data-drive-section="{key}" aria-expanded="false">'
        f'<i aria-hidden="true"></i><span>{name}</span></button>'
        for key, name, _ in _RAIL
    )
    st.html(f'<nav class="drive-rail" aria-label="工作台工具">{buttons}'
            '<a class="drive-guide-link" href="?guide=index" target="_blank" rel="noopener" title="操作手册">'
            '<i aria-hidden="true"></i><span>手册</span></a></nav>')
    st.sidebar.html('<div class="drive-drawer-title"><strong>图层</strong>'
                    '<button type="button" data-drive-close aria-label="关闭面板">×</button></div>')
    config = {"language":st.session_state.ui_language, "tone":st.session_state.ui_tone}
    # A literal JSON string is used here so the rendering depends only on app-owned UI strings.
    payload = json.dumps({**config, **catalogue()}, ensure_ascii=False).replace("<", r"\u003c")
    script = (folder / "workbench.js").read_text(encoding="utf-8")
    st.html(f'<span hidden data-drive-layout-init></span><script>({script})({payload}); {studio}</script>',
            unsafe_allow_javascript=True)
