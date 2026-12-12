"""Small, session-only report receipts. Rendering/export never reruns the agent or GPU."""

import re
from uuid import uuid4

import streamlit as st

from .report import DISPLAY, FORMATS, MIME, render, tables, title
from .study import require_access

PENDING = "_seg_eval_receipts"


def begin():
    st.session_state[PENDING] = []


def record(kind, data):
    pending = st.session_state.get(PENDING)
    if pending is not None:
        for section in tables(kind, data):
            if section not in pending:
                pending.append(section)


def requested_format(prompt):
    return next(
        (
            ext
            for pattern, ext in [
                (r"(?:xlsx?|excel)", "xlsx"),
                ("html", "html"),
                ("csv", "csv"),
                ("json", "json"),
            ]
            if re.search(pattern, prompt, re.I)
        ),
        None,
    )


def package(sections, prompt):
    if not sections:
        return None
    return dict(
        id=uuid4().hex,
        sections=sections,
        format=requested_format(prompt) or "xlsx",
        direct=bool(re.search("导出|下载|export|download", prompt, re.I)),
    )


def attach(reply, prompt):
    sections = st.session_state.pop(PENDING, [])
    if sections:
        reply["seg_eval"] = package(sections, prompt)


def repeat_export(prompt, messages, lang, default_dataset):
    """A pure export request reuses exact numbers from the chosen answer with no external call."""
    match = re.fullmatch(
        r"(?:请|帮我|给我|把|将|再|please\s*)*(?:把|将)?(?:刚才|上一条|上次|上述|这份|这个|以上|当前)?"
        r"(?:的)?(?:结果|报告|评测|分析|案例|数据)?\s*(?:导出|下载|export|download)\s*"
        r"(?:the |刚才的|上次的|上条|这份|这个|当前|最新|last |previous |分割|评测|结果|分析|数据|报告|为|成|文件|格式|as |to |report|results?|excel|xlsx|html|csv|json|[\s！。，.!])+",
        prompt.strip(),
        re.I,
    )
    if not match and prompt.strip().lower() not in (
        "导出",
        "下载",
        "export",
        "download",
    ):
        return None
    # Conversation tabs are grouped by the page where the prompt was sent.
    # A user can explicitly ask about another dataset on that very same page.
    current = None
    receipts = []
    for msg in messages:
        if msg.get("role") == "user":
            page = msg.get("page") or {}
            current = (page.get("数据源") or page.get("页面") or "").lower()
            if current not in DISPLAY:
                current = "nuscenes"
        rec = msg.get("seg_eval")
        if rec and current in (None, default_dataset):
            receipts.append(rec)
    if receipts:
        sections = receipts[-1]["sections"]
        sources = list(dict.fromkeys(t["scope"]["dataset"] for t in sections))
        for ds in sources:
            require_access(ds)
        label = " / ".join(DISPLAY[ds] for ds in sources)
        return dict(
            role="assistant",
            content=f"Using the previous {label} results. Select what to download."
            if lang == "en"
            else f"已沿用上一份 {label} 评测结果。可直接下载，或调整导出内容。",
            lang=lang,
            seg_eval=package(sections, prompt),
        )
    return None


@st.fragment
def export_controls(receipt, lang):
    en = lang == "en"
    key = "seg_export_" + receipt["id"]
    sections = receipt["sections"]
    try:
        for ds in {t["scope"]["dataset"] for t in sections}:
            require_access(ds)
    except PermissionError:
        st.caption(
            "Pair this browser to download." if en else "请先配对此浏览器以导出评测。"
        )
        return

    def download(part, ext, suffix):
        try:
            filetype, data = render(part, ext, lang)
        except (ValueError, OSError, ImportError):
            st.error(
                "Export failed. Try another format."
                if en
                else "导出未完成，请切换文件格式重试。"
            )
            return
        ds = "_".join(dict.fromkeys(t["scope"]["dataset"] for t in part))
        revisions = [
            t["scope"]["revision"][:8] for t in part if t["scope"].get("revision")
        ]
        name = f"DriveAgent-3D_{ds}_{revisions[0] if revisions else receipt['id'][:8]}.{filetype}"
        fmt = FORMATS[ext] + (" · ZIP" if filetype == "zip" else "")
        label = ("Download " if en else "下载 ") + fmt
        st.download_button(
            label,
            data,
            file_name=name,
            mime=MIME[filetype],
            key=key + suffix,
            on_click="ignore",
            icon=":material/download:",
            type="secondary",
            width="stretch" if suffix == "file" else "content",
        )

    if receipt["direct"]:
        download(sections, receipt["format"], "quick")
    label = (
        ("Customize export" if en else "调整导出内容")
        if receipt["direct"]
        else ("Export report" if en else "导出报告")
    )

    @st.dialog("Export evaluation report" if en else "导出评测报告")
    def options():
        from html import escape
        from pathlib import Path

        style = Path(__file__).with_name("export.css").read_text()
        ds = " / ".join(dict.fromkeys(DISPLAY[t["scope"]["dataset"]] for t in sections))
        scenes = list(
            dict.fromkeys(
                t["scope"]["scene"] for t in sections if t["scope"].get("scene")
            )
        )
        scope = scenes[0] if len(scenes) == 1 else ("Validation" if en else "验证集")
        if len(scenes) > 1:
            scope = f"{len(scenes)} scenes" if en else f"{len(scenes)} 个场景"
        pairs = list(
            dict.fromkeys(
                " → ".join(t["scope"]["models"])
                for t in sections
                if t["scope"].get("models")
            )
        )
        if all(t["scope"].get("sequence") == "08" for t in sections):
            scope = "Sequence 08" if en else "序列 08"
        for t in sections:
            model = t["scope"].get("model")
            if model and model not in pairs:
                pairs.append(model)
            if t["name"] == "retest":
                for row in t["rows"]:
                    pair = (
                        ("Retest " if en else "复测 ")
                        + row["reference"]
                        + " → "
                        + row["candidate"]
                    )
                    if pair not in pairs:
                        pairs.append(pair)
        caption = " · ".join([ds, scope])
        st.html(
            f'<style>{style}</style><div class="seg-export-label"><strong>{escape(caption)}</strong>'
            + "".join(f"<span>{escape(pair)}</span>" for pair in pairs)
            + "</div>"
        )
        ext = st.segmented_control(
            "File format" if en else "文件格式",
            list(FORMATS),
            format_func=FORMATS.get,
            default=receipt["format"],
            required=True,
            key=key + "_ext",
            width="stretch",
        )
        st.html(
            '<div class="seg-export-heading">'
            + ("Report sections" if en else "报告内容")
            + "</div>"
        )
        chosen = []
        with st.container(key=key + "_checks", gap=None):
            for i, t in enumerate(sections):
                caption = title(t["name"], lang)
                if (
                    len(sections) > 1
                    and t["scope"].get("category")
                    and t["name"] != "summary"
                ):
                    caption += " · " + t["scope"]["category"]
                if st.checkbox(caption, value=True, key=key + "_part_" + str(i)):
                    chosen.append(t)
        if not chosen:
            st.caption("Select at least one section." if en else "请至少选择一项。")
            return
        notes = {
            "xlsx": (
                "Workbooks use one sheet per section.",
                "每项内容单独保存为一个工作表。",
            ),
            "html": ("Open offline in a browser.", "下载后可用浏览器离线查阅。"),
            "csv": (
                "Multiple CSVs are bundled in a ZIP."
                if len(chosen) > 1
                else "UTF-8 encoding.",
                "多张表将打包为一个 ZIP 文件。"
                if len(chosen) > 1
                else "文件使用 UTF-8 编码。",
            ),
            "json": (
                "Includes metadata and unrounded values.",
                "包含评测范围和未舍入的数值。",
            ),
        }
        count = f"{len(chosen)} / {len(sections)}"
        st.caption(
            (count + " selected · " if en else "已选 " + count + " 项 · ")
            + notes[ext][0 if en else 1]
        )
        download(chosen, ext, "file")

    if st.button(
        label,
        key=key,
        icon=":material/tune:" if receipt["direct"] else ":material/file_download:",
        type="tertiary",
    ):
        options()
