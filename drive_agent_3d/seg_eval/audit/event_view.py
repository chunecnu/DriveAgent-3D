"""Object incidents in the existing evaluation workspace, with native point replay."""

import streamlit as st
import plotly.graph_objects as go

from . import agent, incidents, conditions, tail_view
from .events import EVENT_EN as EN, EVENT_ZH as ZH
from .review import save, session_hint
from .catalog import THINGS

PAGE = 5


def sync(s, q, index=0):
    s.update(
        event_query=q,
        event_rank=index,
        event_generation=s.get("event_generation", 0) + 1,
    )
    for k in ("event_stamp", "event_result", "event_page_key"):
        s.pop(k, None)


def open_event(s, row, target="focus"):
    n = row.get(target)
    if n is None:
        raise ValueError("没有观测到恢复帧 / Recovery not observed")
    agent.select(s, -1, row)
    s.update(
        seek=n,
        current=n,
        pad=max(2, s.get("pad", 2)),
        generation=s.get("generation", 0) + 1,
    )
    agent.route(s["spec"]["dataset"], "cases")


def filters(s, r, en):
    t = lambda zh, eng: eng if en else zh
    q = s.get("event_query", {})
    labels = EN if en else ZH
    environment = conditions.Environment(r.spec)
    with st.form("event_form"):
        tags, cap, share = tail_view.tag_fields(
            q, en, s.get("tail_share", 20), environment
        )
        any_tags = st.multiselect(
            t("任选条件 · 填写后至少满足一项", "Optional alternatives · match any"),
            environment.choices(),
            default=[tag for tag in q.get("any_tags", []) if tag in environment.choices()],
            format_func=lambda tag: environment.label(tag, en),
            placeholder=t("留空不限，例如左侧或右侧", "Optional, e.g. left or right"),
        )
        codes = st.multiselect(
            t("事件类型 · 匹配任一标签", "Failure · match any"),
            (*incidents.OBJECT_CODES, incidents.ANY_MISS),
            default=q.get("codes", []),
            format_func=lambda v: labels[v - 1],
        )
        a, b = st.columns(2)
        length = a.number_input(
            t("原始片段至少几帧", "Minimum source scans"),
            1,
            100000,
            q.get("min_frames", 1),
        )
        uid = b.text_input(
            t("实例 ID（可选）", "Instance ID (optional)"), q.get("uid", "")
        )
        st.markdown(t("**可信度门槛**", "**Support thresholds**"))
        c, d, e = st.columns(3)
        obs = c.number_input(
            t("最少实例帧", "Observations"), 1, 100000000, q.get("min_samples", 20)
        )
        tracks = d.number_input(
            t("最少独立目标", "Objects"), 1, 10000000, q.get("min_tracks", 5)
        )
        units = e.number_input(
            t(
                "最少时间块" if r.spec["dataset"] == "semantickitti" else "最少场景",
                "Blocks / scenes",
            ),
            1,
            100000,
            q.get("min_units", 5),
        )
        isolate = st.checkbox(
            t("长尾验证按实例隔离（探索性）", "Hold out distinct objects (exploratory)"),
            value=q.get("split_by") == "instance",
        )
        if st.form_submit_button(t("应用条件", "Apply"), type="primary"):
            try:
                conditions.validate({"tags": tags, "any_tags": any_tags, "max_points": cap})
                if incidents.ANY_MISS in codes and len(codes) > 1:
                    raise ValueError(
                        t(
                            "任一漏分点请单独选择，它已经包含全漏与部分漏分。",
                            "Choose Any missed point by itself.",
                        )
                    )
                problem = environment.problem(tags, en, any_tags)
                if problem:
                    raise ValueError(problem)
                if cap and cap < r.spec["rules"]["min_points"]:
                    raise ValueError(t("点数上下限冲突", "Point thresholds conflict"))
            except ValueError as exc:
                st.error(str(exc))
                return
            s.update(tail_share=share)
            apply_filters(
                s,
                dict(
                    q,
                    codes=[] if set(codes) == set(incidents.OBJECT_CODES) else codes,
                    tags=tags,
                    any_tags=any_tags,
                    max_points=cap,
                    min_frames=length,
                    uid=uid.strip(),
                    min_samples=obs,
                    min_tracks=tracks,
                    min_units=units,
                    split_by="instance" if isolate else "default",
                ),
            )
            st.rerun()


def apply_filters(s, query):
    for k in ("tail_parent", "tail_stamp", "tail_result", "tail_combination"):
        s.pop(k, None)
    sync(s, query)


def evidence(stats, r, en):
    t = lambda zh, eng: eng if en else zh
    z = stats
    block = z["unit"] == "100_scans"
    label = t("100 帧时间块", "100-scan blocks") if block else t("场景", "scenes")
    if not z["sample_size"]:
        st.info(t("当前条件没有可用的实例观测。", "No eligible observations."))
        return
    st.write(
        t(
            "分母包括符合条件的正常观测。失效标签和片段长度只筛选事件列表。",
            "All eligible observations count, including correct ones. Failure codes and duration only filter events.",
        )
    )
    st.write(
        t(
            f"归并前 {z['cases']:,} 条片段覆盖 {z['raw_frames']:,} 实例帧，归并后为 {z['event_frames']:,} 实例帧。每个目标的同一帧只统计一次。",
            f"{z['cases']:,} source cases cover {z['raw_frames']:,} observations, {z['event_frames']:,} after interval union.",
        )
    )
    st.write(
        t(
            f"评测有 {z['cohort_scenes']:,} 个场景、{z['cohort_frames']:,} 帧、{z['cohort_tracks']:,} 个目标、{z['sample_size']:,} 次实例观测。",
            f"{z['cohort_scenes']:,} scenes, {z['cohort_frames']:,} scans, {z['cohort_tracks']:,} objects, {z['sample_size']:,} observations.",
        )
    )
    st.write(
        t("已关联目标的点级召回率", "Recall on assigned points")
        + f"　{z['cohort_hits']:,} / {z['cohort_points']:,}　{z['cohort_recall']:.2f}%"
    )
    st.write(
        f"{z['units']:,} {label} · "
        + t("最大组点数占比", "Largest group by points")
        + f" {z['largest_unit_pct']:.1f}%"
    )
    if z["ci_low"] is not None:
        st.write(
            t("95% 自助法区间", "95% bootstrap interval")
            + f"　{z['ci_low']:.2f}% – {z['ci_high']:.2f}%"
        )
    else:
        st.caption(
            t(
                "未达到样本门槛、有效分组少于 5 个或覆盖不完整，暂不估计区间。",
                "Interval withheld for partial coverage, insufficient support or fewer than 5 groups.",
            )
        )
    st.caption(
        t(
            "按场景或序列内固定时间块重采样 1,000 次。单序列不能推断跨场景泛化能力。",
            "1,000 resamples by scene or time block. One sequence cannot establish generalization.",
        )
    )
    st.code(z["query_id"] + " · " + r.spec["revision"][:12], language=None)


def curve(scan, row, low, en):
    t = lambda zh, eng: eng if en else zh
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[x["frame"] for x in scan],
            y=[x["recall"] for x in scan],
            text=[f"{x['hits']} / {x['points']} · {x['major'] or '—'}" for x in scan],
            mode="lines+markers",
            line=dict(color="#497e97", width=2.3),
            marker=dict(
                size=[8 if x["frame"] == row["focus"] else 5 for x in scan],
                color=["#ba6349" if x["recall"] < low else "#497e97" for x in scan],
            ),
            hovertemplate=t("帧 ", "Scan ")
            + "%{x}　%{y:.2f}%<br>%{text}<extra></extra>",
        )
    )
    fig.add_vrect(
        x0=row["first"] - 0.4,
        x1=row["last"] + 0.4,
        line_width=0,
        fillcolor="rgba(194,114,71,.095)",
        layer="below",
    )
    fig.add_vline(x=row["focus"], line_width=1, line_dash="dot", line_color="#b66948")
    fig.update_layout(
        height=173,
        margin=dict(l=50, r=24, t=10, b=33),
        showlegend=False,
        yaxis=dict(
            range=[-6, 106], ticksuffix="%", dtick=50, zeroline=False, fixedrange=True
        ),
        xaxis=dict(
            range=[scan[0]["frame"] - 0.5, scan[-1]["frame"] + 0.5],
            tickformat="d",
            nticks=min(8, len(scan)),
            dtick=1 if len(scan) <= 8 else None,
            fixedrange=True,
        ),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False},
        key="event_curve_" + row["event_id"],
    )


def details(s, r, event, en):
    t = lambda zh, eng: eng if en else zh
    labels = EN if en else ZH
    scan = incidents.timeline(r, event)
    tags = " · ".join(labels[int(i) - 1] for i in event["tags"].split(","))
    with st.container(key="episode_detail", border=True):
        st.markdown(
            f"**{r.names[event['cls']]} · {event['uid']}**　"
            + t("召回率变化", "Recall over time")
            + "　 "
            + tags
        )
        count = event["last"] - event["first"] + 1
        missed = event["fully_missed_frames"]
        streak = event["longest_miss_frames"]
        detail = t(
            f"事件跨度 {count} 帧　全漏 {missed} 帧",
            f"Event span {count} scans　Fully missed {missed}",
        )
        if streak:
            interval = f"{event['longest_miss_first']}–{event['longest_miss_last']}"
            span = event["longest_miss_span_s"]
            detail += (
                t(
                    f"　最长连续全漏 {streak} 帧（{interval}，首尾相隔 {span:.2f} 秒）",
                    f"　Longest complete miss {streak} scans ({interval}, {span:.2f} s between endpoints)",
                )
                if streak > 1
                else t("　最长连续全漏 1 帧", "　Longest complete miss 1 scan")
            )
        st.caption(detail)
        curve(scan, event, r.spec["rules"]["low"], en)
        if agent.private() is not None:
            st.caption(session_hint(agent.private(), event, en))
        with st.container(horizontal=True):
            for k, title in (
                ("onset", t("首次失效", "Onset")),
                ("focus", t("最差帧", "Worst")),
                ("recovery", t("恢复帧", "Recovery")),
            ):
                n = event[k]
                if st.button(
                    title + " " + (str(n) if n is not None else "—"),
                    disabled=n is None,
                    key="evt_" + k,
                ):
                    open_event(s, event, k)
                    st.rerun()
            st.space("stretch")
            if st.button(t("保存事件", "Save event")):
                saved = save(
                    r.spec,
                    event,
                    private=agent.private(),
                    filters=s["filters"],
                    cursor=-1,
                )
                st.toast(
                    t("已保存到验收与复测", "Saved to Retest")
                    + " · "
                    + saved["key"][:6]
                )
            if st.button(t("打开点云回放", "Open cloud"), type="primary"):
                open_event(s, event)
                st.rerun()
    with st.expander(t("逐帧证据与归并依据", "Frame evidence and source intervals")):
        st.text(
            f"{event['scene']} · {event['event_id']} · {event['first']} – {event['last']}"
        )
        st.caption(
            t(
                "恢复帧指最差帧后首次回到阈值的观测，未观测到时留空。区间外为回放上下文。",
                "Recovery is the first observed return to threshold after the worst scan. Outside scans are context.",
            )
        )
        pick = st.dataframe(
            scan,
            hide_index=True,
            width="stretch",
            height=230,
            key="ev_trace_" + event["event_id"],
            column_config=dict(
                frame=t("帧", "Scan"),
                points=t("真值点", "GT"),
                hits=t("正确点", "Hits"),
                recall=st.column_config.NumberColumn(
                    t("召回率", "Recall"), format="%.2f%%"
                ),
                distance=st.column_config.NumberColumn(
                    t("水平距离", "Distance"), format="%.2f m"
                ),
                major=t("主预测", "Dominant"),
                included=t("计入事件", "In event"),
                tags=t("标签", "Codes"),
            ),
            selection_mode="single-row",
            on_select="rerun",
        )
        if pick.selection.rows:
            n = scan[pick.selection.rows[0]]["frame"]
            if st.button(t(f"在点云查看第 {n} 帧", f"Inspect scan {n}")):
                open_event(s, event)
                s["seek"] = s["current"] = n
                st.rerun()
        st.dataframe(
            [dict(first=a, last=b, codes=c) for a, b, c in event["spans"]],
            width="stretch",
            hide_index=True,
        )


def render(s, r, en):
    t = lambda zh, eng: eng if en else zh
    labels = EN if en else ZH
    ds = r.spec["dataset"]
    opts = [i for i, v in enumerate(r.names) if v in THINGS[ds]]
    q = s.setdefault("event_query", {})
    gen = s.get("event_generation", 0)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(t("**失效事件**", "**Incidents**"), width="content")
        classes = st.multiselect(
            t("目标类别", "Target classes"),
            opts,
            default=[v for v in q.get("classes", []) if v in opts],
            placeholder=t("全部实例类", "All object classes"),
            format_func=lambda i: r.names[i],
            width=230,
            label_visibility="collapsed",
            key=f"evt_class_{ds}_{gen}",
        )
        if st.button(t("场景与条件", "Conditions"), icon=":material/tune:"):
            st.dialog(t("事件条件", "Event conditions"), width="large")(filters)(
                s, r, en
            )
        names = {
            "priority": t("按优先级", "Priority"),
            "span": t("按事件跨度", "Event span"),
            "errors": t("按漏分点", "Missed points"),
            "time": t("按时间", "Time"),
            "distance": t("按距离", "Range"),
        }
        order = st.selectbox(
            t("事件排序", "Order"),
            list(names),
            index=list(names).index(q.get("order", "priority")),
            format_func=names.get,
            label_visibility="collapsed",
            width=156,
            key=f"evt_order_{ds}_{gen}",
        )
        st.space("stretch")
        if s.get("tail_parent") is not None:
            if st.button(t("返回长尾组合", "Back to combinations")):
                sync(s, s.pop("tail_parent"))
                s["show_tail"] = True
                st.rerun()
        else:
            text = (
                t("返回事件列表", "Back to events")
                if s.get("show_tail")
                else t("发现长尾组合", "Discover tail")
            )
            if st.button(text, icon=":material/travel_explore:"):
                s["show_tail"] = not s.get("show_tail")
                st.rerun()
    if classes != q.get("classes", []) or order != q.get("order", "priority"):
        if classes != q.get("classes", []):
            for k in ("tail_parent", "tail_stamp", "tail_result"):
                s.pop(k, None)
        s.update(event_rank=0)
        q.update(classes=classes, order=order)
    selected_tags = q.get("tags", [])
    optional = q.get("any_tags", [])
    environment = (
        conditions.Environment(r.spec)
        if (set(selected_tags) | set(optional)).intersection(conditions.ENV)
        else None
    )
    if (
        selected_tags
        or optional
        or q.get("split_by") == "instance"
        or q.get("max_points")
        or q.get("codes")
        or q.get("uid")
        or q.get("min_frames", 1) > 1
    ):
        active = [
            environment.label(k, en) if environment else tail_view.labels(en)[k]
            for k in selected_tags
        ]
        if q.get("split_by") == "instance":
            active.append(t("长尾按实例隔离", "Hold out objects"))
        if optional:
            active.append(
                "(" + (" or " if en else "或").join(tail_view.labels(en)[k] for k in optional) + ")"
            )
        if q.get("max_points"):
            active.append(t("真值点 ≤ ", "GT points ≤ ") + str(q["max_points"]))
        if q.get("uid"):
            active.append("#" + q["uid"])
        if not s.get("show_tail"):
            if set(q.get("codes", [])) != set(incidents.OBJECT_CODES):
                active.extend(labels[k - 1] for k in q.get("codes", []))
            if q.get("min_frames", 1) > 1:
                active.append(t("片段 ≥ ", "Scans ≥ ") + str(q["min_frames"]))
        if active:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("　·　".join(active))
                if st.button(t("清除条件", "Clear"), type="tertiary"):
                    apply_filters(s, dict(classes=classes, order=order))
                    st.rerun()
    # An earlier session or a narrower scene range may retain unobservable
    # conditions. Never report a zero count or silently widen a requested scope.
    if environment:
        problem = environment.problem(selected_tags, en, optional)
        if problem:
            for k in ("event_stamp", "event_result", "tail_stamp", "tail_result"):
                s.pop(k, None)
            st.warning(problem)
            available = set(environment.choices())
            remaining = [k for k in selected_tags if k in available]
            if environment.problem(remaining, en):
                remaining = [k for k in remaining if k not in conditions.ENV]
            if st.button(
                t("移除不可用环境条件", "Remove unavailable environment filters")
            ):
                apply_filters(
                    s,
                    dict(
                        q, tags=remaining, any_tags=[k for k in optional if k not in conditions.ENV]
                    ),
                )
                st.rerun()
            return
    if s.get("show_tail"):
        tail_view.render(s, r, en)
        return
    result = incidents.cached(s, r)
    z, items = result["summary"], result["events"]
    flag = {
        "no_data": t("无匹配观测", "No observations"),
        "insufficient": t("证据不足", "Limited"),
        "incomplete": t("覆盖不全", "Partial"),
        "supported": t("仅单序列", "One sequence")
        if ds == "semantickitti"
        else t("达到门槛", "Supported"),
    }
    with st.container(border=True, key="event_stats"):
        for col, k, v in zip(
            st.columns(4),
            [
                t("归并后事件", "Events"),
                t("涉及目标", "Affected objects"),
                t("去重漏分点", "Missed points"),
                t("样本与可信度", "Support"),
            ],
            [
                f"{z['events']:,}" if z["sample_size"] else "—",
                f"{z['targets']:,}" if z["sample_size"] else "—",
                f"{z['missed']:,}" if z["sample_size"] else "—",
                flag[z["evidence_status"]],
            ],
        ):
            col.metric(k, v)
    st.caption(incidents.coverage_text(z, en))
    with st.expander(t("查看统计依据与置信区间", "Inspect denominator and interval")):
        evidence(z, r, en)
        if z["by_class"]:
            st.dataframe(
                z["by_class"],
                hide_index=True,
                width="stretch",
                column_config=dict(
                    category=t("类别", "Class"),
                    events=t("归并事件", "Events"),
                    targets=t("目标", "Objects"),
                    scenes=t("场景", "Scenes"),
                    event_frames=t("实例帧", "Observations"),
                    missed=t("去重漏分点", "Misses"),
                ),
            )
        tail_view.provenance(result.get("provenance"), en)
    if not items:
        if not z["sample_size"]:
            st.info(
                t(
                    "没有符合当前条件的目标观测，无法判定是否失效。请检查类别、实例 ID、场景和帧段。",
                    "No matching object observations. Check the class, object ID, scene and scan range.",
                )
            )
            return
        st.info(
            t(
                "这些条件下没有实例事件。逐帧及背景错误仍可在错误案例中查看。",
                "No matching object events. Frame and background errors remain in Cases.",
            )
        )
        return
    pos = min(s.get("event_rank", 0), len(items) - 1)
    pages = (len(items) - 1) // PAGE + 1
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(t("**事件列表**", "**Events**"), width="content")
        st.caption(t("点选一行查看全过程", "Select a row for its timeline"))
        st.space("stretch")
        page = st.number_input(
            t("页码", "Page"),
            1,
            pages,
            1 + pos // PAGE,
            label_visibility="collapsed",
            width=105,
            key="ev_page_" + s["event_stamp"] + str(gen),
        )
        st.caption(f"/ {pages:,}")
    offset = (page - 1) * PAGE
    rows = items[offset : offset + PAGE]
    if pos // PAGE != page - 1:
        pos = offset
    data = [
        dict(
            scene=e["scene"],
            category=r.names[e["cls"]],
            uid=e["uid"],
            failure=labels[e["primary"] - 1],
            scans=f"{e['first']:06d} – {e['last']:06d}",
            seconds=e["span_s"],
            focus=e["focus"],
            missed=e["errors"],
            recall=e["recall"],
        )
        for e in rows
    ]
    choice = st.dataframe(
        data,
        key=f"event_table_{s['event_stamp']}_{gen}_{page}",
        width="stretch",
        hide_index=True,
        column_config=dict(
            scene=t("场景", "Scene") if ds != "semantickitti" else None,
            category=t("类别", "Class"),
            uid=t("实例", "Object"),
            failure=t("主要问题", "Failure"),
            scans=t("起止帧", "Scans"),
            seconds=st.column_config.NumberColumn(
                t("事件跨度", "Event span"), format="%.2f s"
            ),
            focus=t("最差帧", "Worst"),
            missed=t("漏分点", "Misses"),
            recall=st.column_config.NumberColumn(
                t("召回率", "Recall"), format="%.1f%%"
            ),
        ),
        selection_mode="single-row",
        on_select="rerun",
    )
    if choice.selection.rows:
        pos = offset + choice.selection.rows[0]
    s["event_rank"] = pos
    details(s, r, items[pos], en)
