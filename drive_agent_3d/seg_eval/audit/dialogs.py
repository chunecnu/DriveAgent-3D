"""Filters recalculating time windows are separate from SQL case-list filters."""

from dataclasses import asdict
from functools import partial
from pathlib import Path
import sqlite3
import tempfile

import streamlit as st

from ...public_site import public_site
from .agent import choose, route
from .catalog import CACHE, opened
from .events import Rules, EN, ZH
from .export import DEFAULT, FORMATS, SECTIONS, export, suffix
from .report import prepare, report
from .player import DEFAULT_COLORS


def reroute(s, tab):
    s["rev"] = s.get("rev", 0) + 1
    route(s["spec"]["dataset"], tab)
    st.rerun()


def apply(s, rules, scene, a, b, filters, *, tab="cases", clips=None, reset_event=False):
    old = s["spec"]
    event_tab = s.get("tab") == "events"
    previous = {} if reset_event else dict(s.get("event_query", {}))
    showing = s.get("show_tail", False)
    if (
        event_tab
        and previous.get("max_points")
        and (rules.min_points if isinstance(rules, Rules) else rules.get("min_points", 1))
        > previous["max_points"]
    ):
        raise ValueError("Point thresholds conflict")
    with st.spinner("正在生成评测结果 / Computing…"):
        spec = prepare(old["dataset"], old["model"], rules, scene, a, b, clips=clips)
        with report(spec) as r:
            choose(spec["dataset"], r, filters)
    if event_tab:
        s.update(event_query=previous, show_tail=showing)
        tab = "events"
    reroute(s, tab)


def scope_dialog(s, en):
    t = lambda zh, eng: eng if en else zh
    spec = s["spec"]
    with opened(spec["dataset"], spec["model"]) as (db, meta):
        ranges = {
            row[0]: tuple(row[1:])
            for row in db.execute(
                "SELECT scene,MIN(n),MAX(n),COUNT(*) FROM frames GROUP BY scene ORDER BY scene"
            )
        }
    if spec.get("clips"):
        with st.expander(t("当前场景与原始帧段", "Current scenes and native frame ranges")):
            st.text("\n".join(f"{name}  ·  {lo}–{hi}" for name, lo, hi in spec["clips"]))
    scenes = [None, *ranges]
    scene = st.selectbox(
        t("场景或序列", "Scene or sequence"),
        scenes,
        index=scenes.index(spec["scene"]),
        format_func=lambda v: v or t("全部验证集", "Full validation"),
    )
    a = b = None
    if scene:
        lo, hi, total = ranges[scene]
        if lo != hi:
            selected = (
                (spec["start"], spec["end"])
                if spec["start"] is not None and spec["scene"] == scene
                else (lo, hi)
            )
            if st.checkbox(
                t("限定帧段", "Limit scans"),
                value=selected != (lo, hi),
                key="limit_" + scene,
            ):
                a, b = st.slider(
                    t("原始帧号 · 含首尾", "Native frame ID · inclusive"),
                    lo,
                    hi,
                    selected,
                    key="span_" + scene,
                )
                l, r = st.columns(2)
                a = l.number_input(t("起始帧", "First"), lo, hi, a, key=f"a_{scene}_{a}")
                b = r.number_input(t("结束帧", "Last"), lo, hi, b, key=f"b_{scene}_{b}")
    st.caption(
        t(
            "所有统计、案例和导出将限定在这个范围内。",
            "Applies to scores, cases and exports.",
        )
    )
    if st.button(t("应用范围", "Apply scope"), type="primary"):
        try:
            apply(s, spec["rules"], scene, a, b, s["filters"])
        except (ValueError, OSError, sqlite3.Error):
            st.error(
                t(
                    "该范围内没有有效结果，请检查帧号。",
                    "Invalid interval or no valid frames.",
                )
            )


def filter_dialog(s, names, en):
    t = lambda zh, eng: eng if en else zh
    spec = s["spec"]
    f = s.get("filters", {})
    v = asdict(Rules(**spec["rules"]))
    labels = EN if en else ZH
    with st.form("audit_rule"):
        st.caption(
            t(
                "以下选项仅筛选原始案例。事件请用「场景与条件」，下方实例阈值对两处都生效。",
                "These filters only apply to raw cases. Use Conditions for events. Both views share the observation thresholds below.",
            )
        )
        l, r = st.columns(2)
        classes = l.multiselect(
            t("类别", "Class"),
            range(len(names)),
            default=f.get("classes", []),
            placeholder=t("全部类别", "All classes"),
            format_func=names.__getitem__,
        )
        codes = r.multiselect(
            t("失效类型", "Error type"),
            range(1, 17),
            default=f.get("codes", []),
            placeholder=t("全部类型", "All types"),
            format_func=lambda i: f"BC-{i:02d}  {labels[i - 1]}",
        )
        l, r, p = st.columns(3)
        priority = l.selectbox(
            t("优先级", "Priority"),
            [None, 0, 1, 2, 3],
            index=0 if f.get("priority") is None else f["priority"] + 1,
            format_func=lambda i: t("全部", "All") if i is None else f"P{i}",
        )
        errors = r.number_input(
            t("至少错误点数", "Min errors"), 1, 100000000, int(f.get("errors", 1))
        )
        frames = p.number_input(
            t("最短案例（帧）", "Min span (scans)"), 1, 100000, int(f.get("frames", 1))
        )
        l, r = st.columns(2)
        unique = l.checkbox(
            t("同类别同实例仅留最高优先级", "Top case per object"),
            value=f.get("unique", False),
        )
        objects = r.checkbox(t("仅实例案例", "Object cases only"), value=f.get("kind") == "object")
        sort = {
            "priority": t("检查优先级", "Priority"),
            "span": t("持续帧数最多", "Longest"),
            "errors": t("错误点数最多", "Most errors"),
            "distance": t("距离最近", "Nearest"),
            "time": t("场景与帧号", "Scene and scan"),
        }
        order = st.selectbox(
            t("案例排序", "Sort cases"),
            list(sort),
            index=list(sort).index(f.get("order", "priority")),
            format_func=sort.get,
        )
        st.divider()
        st.caption(
            t(
                "在划分连续片段之前逐帧筛选实例。点级总分始终使用所选范围内的所有有效点。",
                "Filter each observation before forming tracks. Point metrics use all valid points in scope.",
            )
        )
        l, r, p = st.columns(3)
        v["min_points"] = l.number_input(
            t("每帧最少真值点", "Min GT points"), 1, 1000000, v["min_points"]
        )
        v["minimum"] = r.number_input(
            t("连续全漏 / 误报帧数", "Sustained scans"), 2, 100000, v["minimum"]
        )
        v["front_only"] = p.checkbox(t("前方 x > 0", "Ahead x > 0"), v["front_only"])
        for col, (name, zh, eng) in zip(
            st.columns(3),
            [
                ("min_distance", "最小距离 m", "Min range m"),
                ("max_distance", "距离上限 m（不含）", "Range < (m)"),
                ("half_width", "横向半宽 m", "Half width m"),
            ],
        ):
            v[name] = (
                col.number_input(t(zh, eng), 0.0, 1000.0, float(v[name] or 0), step=1.0) or None
            )
        st.caption(
            t(
                "距离为实例中心水平距离，0 表示不限。",
                "Horizontal range to object center. 0 disables a limit.",
            )
        )
        with st.expander(t("高级规则", "Advanced rules")):
            items = [
                ("low", "低召回阈值 %", "Low recall %"),
                ("drop", "突降百分点", "Drop pp"),
                ("major_share", "主要混淆占比 %", "Confusion %"),
                ("near", "近距上界 m", "Near m"),
                ("far", "远距下界 m", "Far m"),
                ("priority_near", "排序近距 m", "Near boost m"),
                ("sparse", "稀疏点数上限", "Sparse ≤"),
                ("dense", "高密度点数下限", "Dense ≥"),
                ("errors", "帧错误点数下限", "Frame errors ≥"),
                ("cells", "连片网格下限", "Area cells ≥"),
                ("persistence", "单格误报点数下限", "Cell FP ≥"),
            ]
            for i, (k, zh, eng) in enumerate(items):
                if i % 3 == 0:
                    columns = st.columns(3)
                num = k in ("sparse", "dense", "errors", "cells", "persistence")
                v[k] = columns[i % 3].number_input(
                    t(zh, eng), value=int(v[k]) if num else float(v[k])
                )
        l, r = st.columns(2)
        submit = l.form_submit_button(t("应用筛选", "Apply"), type="primary", width="stretch")
        clear = r.form_submit_button(t("恢复默认", "Reset"), width="stretch")
    if submit or clear:
        filters = dict(
            classes=classes,
            codes=codes,
            priority=priority,
            unique=unique,
            frames=frames,
            errors=errors,
            order=order,
        )
        if (
            objects
            or v["front_only"]
            or v["half_width"]
            or v["min_distance"]
            or v["max_distance"]
            or v["min_points"] > 1
        ):
            filters["kind"] = "object"
        try:
            apply(
                s,
                Rules() if clear else Rules(**v),
                spec["scene"],
                spec["start"],
                spec["end"],
                {} if clear else filters,
                clips=spec.get("clips"),
                reset_event=clear,
            )
        except (ValueError, OSError, sqlite3.Error):
            st.error(
                t(
                    "请检查阈值。近距应小于远距，稀疏点数应小于高密度点数。",
                    "Check the distance, density and percentage thresholds.",
                )
            )


def display_options(s, en, allow_camera):
    t = lambda zh, eng: eng if en else zh
    with st.form("audit_display"):
        pad = st.number_input(
            t("前后各补充帧数", "Context frames on each side"),
            0,
            50,
            int(s.get("pad", 2)),
        )
        cameras = (
            st.checkbox(
                t("显示当前帧相机投影", "Show paused camera projection"),
                value=s.get("cameras", False),
            )
            if allow_camera
            else False
        )
        names = t(
            ("背景", "漏分", "误报", "命中 / 修复", "混淆 / 仍错"),
            ("Base", "Miss", "FP", "Hit / fixed", "Pair / residual"),
        )
        colors = [
            col.color_picker(name, value=c)
            for col, name, c in zip(st.columns(5), names, s.get("colors", DEFAULT_COLORS))
        ]
        if st.form_submit_button(t("应用显示选项", "Apply display"), type="primary"):
            s.update(pad=pad, colors=colors, cameras=cameras, resume=False)
            s.pop("seek", None)
            st.rerun()


def read_chunk(path, index, chunk):
    with path.open("rb") as f:
        f.seek(index * chunk)
        return f.read(chunk)


def export_dialog(s, count, en, default, generate=False):
    t = lambda zh, eng: eng if en else zh
    tail = s.get("tail_result", {})
    tail_id = tail.get("summary", {}).get("selection_id")
    entries = s.get("event_result", {}).get("events", [])
    i = s.get("event_rank", 0)
    eid = entries[i]["event_id"] if 0 <= i < len(entries) else None
    fmt = st.selectbox(
        t("文件格式", "Format"),
        list(FORMATS),
        format_func=FORMATS.get,
        index=list(FORMATS).index(default) if default in FORMATS else 0,
    )
    visual = fmt in ("html", "pdf")
    illustrated = False
    if fmt in ("csv", "parquet"):
        illustrated = st.checkbox(
            t("压缩包内附图文报告（HTML）", "Include offline HTML review in ZIP"),
            value=True,
        )
    if fmt == "xlsx":
        illustrated = st.checkbox(
            t("添加图文摘要工作表", "Include illustrated summary sheet"), value=True
        )
    if visual or illustrated:
        st.caption(
            t(
                "首页结论和目录可跳转到误分分析、逐帧曲线和实景点云对照。",
                "Findings, charts, real scans and follow-up checks. PDF and HTML include clickable contents.",
            )
            if fmt != "xlsx"
            else t(
                "首页为诊断摘要，其余工作表保留全量数据。",
                "Summary first, followed by all selected rows.",
            )
        )
    if s.get("show_tail") and tail:
        z = tail["summary"]
        st.caption(
            t(
                f"长尾组合 {z['candidates']:,} 个 · {z['cohort_observations']:,} 个实例帧",
                f"{z['candidates']:,} candidates · {z['cohort_observations']:,} observations",
            )
        )
    elif s.get("event_result"):
        z = s["event_result"]["summary"]
        st.caption(
            t(
                f"当前筛选 · {z['cases']:,} 个片段归并为 {z['events']:,} 个事件 · 去重漏分 {z['missed']:,} 点",
                f"Event filters · {z['cases']:,} segments · {z['events']:,} events · {z['missed']:,} missed points",
            )
        )
    st.caption(
        t(
            f"独立案例表 {count:,} 行，仅使用案例筛选。点级总分使用所选帧段全部有效点。",
            f"Separate cases table · {count:,} rows using case filters only. Point scores use all valid points.",
        )
    )
    focus = None
    selected = s.get("selected")
    if (
        (visual or illustrated)
        and selected
        and count
        and selected.get("id")
        and selected.get("scene")
    ):
        if st.checkbox(
            t(
                f"首个案例使用当前选择　#{selected['id']} · 定位帧 {selected['focus']}",
                f"Lead with selected case #{selected['id']} · scan {selected['focus']}",
            ),
            value=bool(s.get("cursor") or s.get("filters")),
            key=f"report_pick_{s['spec']['revision']}_{selected['id']}",
        ):
            focus = selected["id"]
    photos = False
    if (
        (visual or (illustrated and fmt in ("csv", "parquet")))
        and count
        and not public_site()
        and s["spec"]["dataset"] in ("nuscenes", "semantickitti")
    ):
        photos = st.checkbox(
            t(
                "附相机原图与错点投影（仅本机有图像时）",
                "Include local camera images and error projections",
            ),
            value=bool(s.get("cameras")),
        )
    appendix = False
    with st.expander(
        t(
            "报告内容与专题" if visual else "选择数据表",
            "Content & analysis" if visual else "Choose tables",
        ),
        expanded=not visual,
    ):
        if fmt == "pdf":
            appendix = st.checkbox(
                t(
                    "附专题分析（含图表、解读和关键数据）",
                    "Include topic charts and analysis",
                ),
                value=True,
            )
        if visual:
            st.caption(
                t(
                    "保留“筛选的全部案例”后，各章将按图表范围匹配点云，说明错误、可能原因与验证步骤。案例页遵循案例筛选。HTML 可展开明细。",
                    "Keep cases selected for plot-specific scans, hypotheses and checks. Case pages follow the case filters. HTML includes source tables.",
                )
            )
        parts = st.multiselect(
            t("导出内容", "Sections"),
            list(SECTIONS),
            default=[
                *DEFAULT,
                *(["checks"] if s.get("checks") else []),
                *(["events"] if s.get("event_result") and not s.get("show_tail") else []),
                *(["long_tail"] if tail else []),
                *(["retest"] if s.get("retests") else []),
                *(["batch"] if s.get("batch") else []),
            ],
            format_func=lambda v: SECTIONS[v][int(en)],
        )
    size = (
        st.selectbox(
            t("每个分片最多行数", "Max rows per part"),
            [50000, 100000, 250000, 500000],
            index=2,
        )
        if fmt in ("csv", "xlsx", "parquet")
        else 250000
    )
    signature = (
        "review-event-v6",
        bool(s.get("show_tail")),
        tail_id,
        eid,
        dict(s.get("event_query", {})),
        fmt,
        focus,
        appendix,
        photos,
        illustrated,
        parts,
        size,
        en,
        s["spec"],
        s["filters"],
        s.get("checks", []),
        s.get("retests", []),
    )
    requested = st.button(t("生成文件", "Generate"), type="primary", disabled=not parts)
    if requested or (
        generate
        and fmt == default
        and parts
        and (
            not st.session_state.get("audit_output")
            or st.session_state["audit_output"][0] != signature
        )
    ):
        with st.spinner(
            t("正在核对指标并绘制点云…", "Checking metrics and rendering scans…")
            if visual or illustrated
            else t("正在分批写入…", "Writing in batches…")
        ):
            spec = s["spec"]
            temp = tempfile.TemporaryDirectory(dir=CACHE)
            path = Path(temp.name) / (
                "DriveAgent-" + spec["dataset"] + "-" + spec["revision"][:8] + "." + suffix(fmt)
            )
            try:
                counts = export(
                    spec,
                    path,
                    fmt,
                    parts,
                    s["filters"],
                    s.get("checks", []),
                    s.get("retests", []),
                    event_query=s.get("event_query"),
                    event_id=eid,
                    tail_query=tail.get("query"),
                    prefer_tail=bool(s.get("show_tail")),
                    tail_id=tail_id,
                    share=s.get("tail_share", 20),
                    batch=s.get("batch"),
                    size=size,
                    en=en,
                    focus=focus,
                    appendix=appendix,
                    photos=photos,
                    illustrated=illustrated,
                )
                st.session_state["audit_output"] = (signature, temp, path, counts)
            except (ValueError, sqlite3.Error, OSError, ImportError, RuntimeError):
                temp.cleanup()
                st.error(
                    t(
                        "生成失败，请检查导出范围和可用空间。",
                        "Export failed. Check storage and scope.",
                    )
                )
    prev = st.session_state.get("audit_output")
    if prev and prev[0] == signature:
        _, temp, path, counts = prev
        total = path.stat().st_size
        chunk = 32 * 1024**2
        num = (total + chunk - 1) // chunk
        st.caption(
            f"{fmt.upper()} · {total / 1024**2:,.2f} MiB"
            + (
                ""
                if visual
                else " · "
                + " · ".join(f"{SECTIONS[k][int(en)][0:12]} {n:,}" for k, n in counts.items())
            )
        )
        i = 0
        if num > 1:
            st.info(
                t(
                    "按序下载所有分卷并合并。Linux 可在空目录运行",
                    "Download and join the parts in order. Linux example in an empty folder",
                )
            )
            st.code(f"cat {path.name}.part* > {path.name}", language="bash")
            i = st.selectbox(
                t("分卷", "Volume"),
                range(num),
                format_func=lambda n: f"{n + 1} / {num}",
            )
        st.download_button(
            t("下载", "Download"),
            partial(read_chunk, path, i, chunk),
            file_name=path.name + (f".part{i + 1:05d}" if num > 1 else ""),
            on_click="ignore",
            width="stretch",
        )
