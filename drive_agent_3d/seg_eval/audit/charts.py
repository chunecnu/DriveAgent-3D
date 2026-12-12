"""Drill-downs compute the selected bin from the same full-resolution frame histograms."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from .catalog import GROUPS, array, opened
from .report import summary, frame_source, scope
from .agent import route, select


def score(x):
    return "—" if x is None else f"{x:.2f}%"


def frame_target(r, c, *, group=None, dest=None):
    """Locate the largest FN count within a slice, including errors below event thresholds."""
    spec = r.spec
    winner = None
    with opened(spec["dataset"], spec["model"], spec["revision"]) as (db, meta):
        for scene, n, _, status, _, buf, _, _ in frame_source(db, spec):
            if status != "ok":
                continue
            h = array(buf, -1, len(r.names), len(r.names))
            row = h[GROUPS.index(group), c] if group else h[:7, c].sum(0)
            num = int(row[dest]) if dest is not None else int(row.sum() - row[c])
            if num and (not winner or num > winner["errors"]):
                winner = point_case(scene, n, c, num, int(row.sum()), group=group, dest=dest)
    return winner


def point_case(scene, n, c, num, support, *, group=None, dest=None, fp=False):
    return dict(
        id=0,
        scene=scene,
        first=n,
        last=n,
        focus=n,
        cls=c,
        uid="",
        kind="fp" if fp else "pair" if dest is not None else "slice",
        group=group,
        major=dest,
        errors=num,
        support=support,
        span_s=0,
        tags="04" if fp else "03" if dest is not None else "",
        priority=None,
        score=None,
        x=None,
        y=None,
        distance=None,
        cells=None,
    )


def show(s, r, c):
    if not c:
        st.info("没有匹配的错误点 / No matching errors.")
        return
    select(s, -1, c)
    s["offset"] = 0
    route(r.spec["dataset"], "cases")
    st.rerun()


def layout(fig, height=258):
    dark = st.session_state.get("ui_tone") == "dark"
    return fig.update_layout(
        height=height,
        margin=dict(t=22, r=20, b=28, l=25),
        font=dict(size=12, color="#d1d8dc" if dark else "#495664"),
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        hoverlabel=dict(bgcolor="#202d34", bordercolor="#202d34", font_color="#fff"),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        clickmode="event+select",
    )


def overview(s, r, en):
    tr = lambda a, b: b if en else a
    h = r.summary
    info = r.info
    cols = st.columns(4)
    vals = [
        (tr("有效帧", "Scans"), f"{info['coverage']['ok']:,} / {info['expected']:,}"),
        (tr("有效点", "Labeled points"), f"{h['points']:,}"),
        ("mIoU", score(h["miou"])),
        (tr("点准确率", "Accuracy"), score(h["accuracy"])),
    ]
    for col, (label, v) in zip(cols, vals):
        col.metric(label, v)
    from .findings import class_evidence, briefing

    evidence = class_evidence(r)
    if evidence:
        st.markdown(briefing(evidence, en))
    if len(info["coverage"]) > 1:
        st.warning(str(info["coverage"]))
    st.markdown(
        tr(
            "**按类别评估**　选择一行可定位漏分点最多的帧",
            "**Per-class scores**　Select a row to review the scan with the most misses",
        )
    )
    rows = sorted(h["rows"], key=lambda v: v["iou"] if v["iou"] is not None else 101.0)
    event = st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        height=min(464, len(rows) * 35 + 40),
        key="audit_overview_" + str(hash(str(r.spec))),
        column_order=["category", "gt", "predicted", "fn", "fp", "precision", "recall", "iou"],
        column_config=dict(
            category=tr("类别", "Class"),
            predicted=tr("预测点", "Predicted"),
            gt=tr("真值点", "GT"),
            fn=tr("漏分", "FN"),
            fp=tr("误报", "FP"),
            precision=st.column_config.NumberColumn(tr("精确率", "Precision"), format="%.2f%%"),
            recall=st.column_config.NumberColumn(tr("召回率", "Recall"), format="%.2f%%"),
            iou=st.column_config.ProgressColumn("IoU", min_value=0, max_value=100, format="%.2f%%"),
        ),
    )
    if event.selection.rows:
        c = r.names.index(rows[event.selection.rows[0]]["category"])
        show(s, r, frame_target(r, c))
    st.caption(
        tr(
            "全分辨率逐点汇总，忽略未标注点。并集为零的类别不计入 mIoU。",
            "Full-resolution point counts. Unlabeled points and zero-union classes are excluded.",
        )
    )
    if len(info["coverage"]) > 1:
        st.dataframe(
            [
                dict(row)
                for row in r.db.execute(
                    "SELECT scene,n,status FROM frame_stats WHERE status!='ok' LIMIT 100"
                )
            ]
        )
    st.caption(tr("结果版本 ", "Revision ") + r.spec["revision"][:16] + " · " + info["evidence"])


def confusion_scale(peak, dark):
    # The integer thresholds apply to raw counts. A very frequent confusion
    # must not wash out rarer errors; zero and the masked diagonal are distinct.
    shades = (
        ["#2e343b", "#34444f", "#405667", "#506d81", "#63869b", "#80a6ba", "#a1c9d6", "#c3e5ec"]
        if dark
        else [
            "#f6f7f9",
            "#eaf1f6",
            "#dae8f0",
            "#c5dae7",
            "#a6c6d8",
            "#80a8bf",
            "#577f9d",
            "#365774",
        ]
    )
    edges = [0, 1]
    while edges[-1] * 10 <= peak and len(edges) < len(shades):
        edges.append(edges[-1] * 10)
    colors = [shades[round(i * (len(shades) - 1) / (len(edges) - 1))] for i in range(len(edges))]
    stops = [0, *((edge - 0.5) / max(1, peak) for edge in edges[1:]), 1]
    scale = [[v, color] for i, color in enumerate(colors) for v in stops[i : i + 2]]
    return scale, list(zip(edges, colors))


def heat(matrix, x, y, label, key, *, confusion=False):
    z = np.array(matrix, dtype=float)
    dark = st.session_state.get("ui_tone") == "dark"
    number = ",.0f" if confusion else ".2f"
    hover = f"%{{y}} → %{{x}} · %{{z:{number}}}<extra></extra>"
    if confusion:
        peak = max(1, int(np.nanmax(z, initial=0)))
        scale, legend = confusion_scale(peak, dark)
        swatches = "".join(
            f'<span><i style="background:{color}"></i>{n:,}{"+" if n else ""}</span>'
            for n, color in legend
        )
        st.html(f'<div class="audit-scale"><b>{label}</b><div>{swatches}</div></div>')
    else:
        peak = 100
        scale = ["#30363b", "#456777", "#acd5db"] if dark else ["#f1f6f8", "#a6c9d5", "#365e79"]
        st.markdown("**" + label + "**")
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=scale,
            zmin=0,
            zmax=peak,
            xgap=1,
            ygap=1,
            hoverongaps=False,
            hovertemplate=hover,
            showscale=False,
        )
    )
    # Plotly selection requires a point trace. Put one hit target on each populated tile.
    iy, ix = np.nonzero(np.isfinite(z))
    fig.add_trace(
        go.Scatter(
            x=[x[i] for i in ix],
            y=[y[i] for i in iy],
            customdata=[[int(a), int(b)] for a, b in zip(iy, ix)],
            mode="markers",
            marker=dict(size=19, color="rgba(0,0,0,.001)"),
            hoverlabel=dict(bgcolor="#202d34", bordercolor="#202d34", font_color="#fff"),
            text=[format(z[a, b], number) for a, b in zip(iy, ix)],
            hovertemplate="%{y} → %{x} · %{text}<extra></extra>",
        )
    )
    layout(fig, max(310, len(y) * 24 + 80))
    if confusion:
        # Budget for rotated names without shrinking the cells. Plotly measures
        # the actual glyphs and can grow either margin for the browser font.
        longest = max(map(len, x))
        fig.update_layout(
            height=len(y) * 24 + 40 + longest * 6,
            margin=dict(t=12, r=16, b=20 + longest * 6, l=18 + max(map(len, y)) * 7),
        )
        axis = dict(
            type="category",
            tickmode="array",
            automargin=True,
            showgrid=False,
            ticks="",
            ticklabelstandoff=5,
        )
        fig.update_xaxes(**axis, tickvals=x, ticktext=x, tickangle=-55, range=[-0.5, len(x) - 0.5])
        fig.update_yaxes(**axis, tickvals=y, ticktext=y, tickangle=0, range=[len(y) - 0.5, -0.5])
    else:
        fig.update_yaxes(autorange="reversed")
    if len(x) <= 8:
        fig.data[0].texttemplate = "%{z:.1f}"
    event = st.plotly_chart(
        fig,
        key=key,
        on_select="rerun",
        selection_mode="points",
        width="stretch",
        theme=None,
        config={"displayModeBar": False},
    )
    if event.selection.points:
        v = event.selection.points[0]
        return v.get("customdata") or [y.index(v["y"]), x.index(v["x"])]


def groups(s, r, en):
    tr = lambda a, b: b if en else a
    modes = [
        tr("距离", "Distance"),
        tr("方位", "Bearing"),
        tr("高度", "Height"),
        tr("距离 × 点数", "Density"),
        tr("混淆矩阵", "Confusion"),
        tr("逐帧", "Frames"),
    ]
    # The radio tabs unmount their inactive widgets. Keep actual user choices
    # separately and also supply them as the widget defaults on a fresh mount.
    saved = s.setdefault("breakdown", {})
    ds = r.spec["dataset"]
    dimension_key = f"audit_dimension_{ds}_{int(en)}"
    category_key = f"audit_category_{ds}"
    if s.get("group_target") in r.names:
        saved["cat"] = s.pop("group_target")
        st.session_state[category_key] = saved["cat"]
    mode = saved.get("mode", 0)
    scene_box = st
    if mode == 5:
        a, b, scene_box = st.columns([1, 1, 1.35])
    else:
        a, b = st.columns([1, 2])
    default = saved.get("cat")
    if default not in r.names:
        default = "person" if "person" in r.names else "pedestrian"

    def change_dimension():
        saved["mode"] = modes.index(st.session_state[dimension_key])

    def change_category():
        saved["cat"] = st.session_state[category_key]

    with a.container(key="audit_group_cls"):
        cat = st.selectbox(
            tr("目标类别", "Class"), r.names, key=category_key,
            index=r.names.index(default), on_change=change_category,
        )
    with b.container(key="audit_mode"):
        dimension = st.selectbox(
            tr("分析维度", "Dimension"), modes, key=dimension_key,
            index=mode, on_change=change_dimension,
        )
        mode = modes.index(dimension)
    saved.update(cat=cat, mode=mode)
    k = r.names.index(cat)
    key = str(hash((str(r.spec), mode, k)))
    if mode < 3:
        indexes = [range(7), range(7, 11), range(11, 15)][mode]
        stats = [dict(group=GROUPS[i], **summary(r.cube[i], r.names)["rows"][k]) for i in indexes]
        fig = go.Figure()
        dark = st.session_state.get("ui_tone") == "dark"
        colors = ("#a8b6e4", "#88c8c4", "#dfb992") if dark else ("#6578ab", "#397e7e", "#ae7346")
        for metric, color in zip(("iou", "recall", "precision"), colors):
            fig.add_scatter(
                x=[v["group"] for v in stats],
                y=[v[metric] for v in stats],
                line=dict(color=color, width=2.4),
                mode="markers+lines",
                name=metric,
                connectgaps=False,
            )
        fig.update_yaxes(range=[0, 101], ticksuffix="%")
        layout(fig).update_layout(showlegend=True, legend=dict(orientation="h", y=1.18))
        v = st.plotly_chart(
            fig,
            key="line" + key,
            on_select="rerun",
            selection_mode="points",
            theme=None,
            width="stretch",
        )
        selected = st.dataframe(
            stats,
            key="table" + key,
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
        )
        band = (
            stats[selected.selection.rows[0]]["group"]
            if selected.selection.rows
            else v.selection.points[0]["x"]
            if v.selection.points
            else None
        )
        st.caption(
            tr(
                "点击数据点或表格行，定位该分组漏分最多的帧。距离为传感器三维距离，区间左闭右开，方位按四个 90° 象限。",
                "Select a data point or row for peak misses. Sensor 3D range [a,b), 90° sectors.",
            )
        )
        if band:
            show(s, r, frame_target(r, k, group=band))
    elif mode == 3:
        dirs = ["all", *GROUPS[7:11]]
        direction = st.selectbox(tr("实例中心方位", "Center sector"), dirs)
        densities = ["1-5", "6-10", "11-20", "21-50", "51-100", "101+"]
        selected = [
            v
            for v in r.grouped()
            if v["category"] == cat and (direction == "all" or v["direction"] == direction)
        ]
        if not selected:
            st.info(tr("当前类别或筛选范围没有可关联实例。", "No related instance observations."))
            return
        gt = np.zeros((7, 6))
        tp = gt.copy()
        for row in selected:
            a = GROUPS.index(row["distance"])
            b = densities.index(row["density"])
            gt[a, b] += row["gt"]
            tp[a, b] += row["tp"]
        z = np.divide(100 * tp, gt, out=np.full_like(gt, np.nan), where=gt > 0)
        v = heat(
            z,
            densities,
            GROUPS[:7],
            tr("水平距离 × 实例点数 · 召回率 %", "Horizontal range × density · recall %"),
            "density" + key + direction,
        )
        st.dataframe(selected, hide_index=True, width="stretch")
        if v:
            from bisect import bisect_right, bisect_left
            from ..metrics import EDGES, DENSITY

            win = None
            with opened(r.spec["dataset"], r.spec["model"], r.spec["revision"]) as (db, meta):
                from .events import track_runs, Rules

                where, args = scope(r.spec)
                for run in track_runs(
                    db,
                    meta,
                    r.spec["model"],
                    where + " AND o.cls=?",
                    [*args, k],
                    Rules(**r.spec["rules"]),
                ):
                    for t in run:
                        x, y = t["x"], t["y"]
                        d = (0 if x >= 0 else 2) if abs(x) >= abs(y) else (1 if y >= 0 else 3)
                        fn = t["points"] - t["hits"]
                        if (
                            bisect_right(EDGES, t["distance"]) == v[0]
                            and bisect_left(DENSITY, t["points"]) == v[1]
                            and direction in ("all", GROUPS[d + 7])
                            and fn > 0
                            and (not win or fn > win["errors"])
                        ):
                            win = dict(
                                id=0,
                                scene=t["scene"],
                                first=t["n"],
                                last=t["n"],
                                focus=t["n"],
                                cls=k,
                                uid=t["uid"],
                                kind="object",
                                major=None,
                                errors=fn,
                                support=t["points"],
                                span_s=0,
                                tags="",
                                priority=None,
                            )
            show(s, r, win)
    elif mode == 4:
        m = r.matrix.astype(float).copy()
        np.fill_diagonal(m, np.nan)
        with st.container(key="audit_confusion", gap="small"):
            v = heat(
                m,
                r.names,
                r.names,
                tr("真值行 → 预测列 · 错误点数", "GT rows → predicted columns · points"),
                "conf" + key,
                confusion=True,
            )
        target = st.selectbox(tr("预测为", "Predicted as"), [n for n in r.names if n != cat])
        if st.button(tr("定位这组误分", "Open confusion")):
            v = [k, r.names.index(target)]
        if v:
            show(s, r, frame_target(r, v[0], dest=v[1]))
    else:
        from .frame_curve import display, select_scenes

        clips = select_scenes(s, r, scene_box, en)
        if not clips:
            return
        selected = display(s, r, clips, k, en)
        if selected:
            row, metric, scene = selected
            if not (row["fn"] or row["fp"]):
                # A correct or absent class is still a valid frame to inspect.
                from .review import open_frame

                s.pop("changes", None)
                open_frame(s, scene, row["n"])
                route(r.spec["dataset"], "cases")
                st.rerun()
            fp = row["fp"] and (metric == "precision" or not row["fn"])
            show(
                s,
                r,
                point_case(
                    scene,
                    row["n"],
                    k,
                    row["fp" if fp else "fn"],
                    row["predicted" if fp else "gt"],
                    fp=fp,
                ),
            )
