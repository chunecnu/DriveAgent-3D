"""Shared dynamic traffic review in the audit workspace."""

from dataclasses import asdict
from pathlib import Path
import streamlit as st
from . import motion as mo, agent, motion_agent as actions
from .conditions import RANGES, DENSITIES
from .motion_evidence import evidence
from .review import save

ROOT = Path(__file__).parent
viewer = st.components.v2.component(
    "audit_motion",
    **{k: (ROOT / f"motion.{k}").read_text("utf8") for k in ("html", "css", "js")},
)


def number(v, unit=""):
    return "—" if v is None else f"{v:.2f}{unit}"


def controls(s, ds, key, en):
    t = lambda a, b: b if en else a
    options = mo.categories(ds)
    default = next(x for x in options if x in mo.PEOPLE)
    q = mo.Query(**s.get("motion_query", {"category": default}))
    a, b, c, d = st.columns([1.1, 1.2, 1.4, 1])
    category = a.selectbox(
        t("目标类别", "Class"),
        options,
        index=options.index(q.category),
        key=key + "class",
    )
    edges = q.bounds if q.bounds and q.category == category else mo.edges(category)
    labels = dict(
        all=t("全部速度", "All speeds"),
        moving=t("运动", "Moving") + f" ≥ {edges[0]:g} m/s",
        unknown=t("速度未知", "Unknown"),
    )
    for i, band in enumerate(mo.BANDS[:-1]):
        labels[band] = (
            (t("近静止 ", "Still ") if i == 0 else "")
            + (f"{(0,*edges)[i]:g}–{edges[i]:g}" if i < 4 else f"≥ {edges[3]:g}")
            + " m/s"
        )
    state = b.selectbox(
        t("运动状态", "Speed"),
        list(labels),
        index=list(labels).index(q.state),
        format_func=labels.get,
        key=key + "state",
    )
    behaviors = {
        "all": t("全部行为", "All cues"),
        **{k: t(v, k.replace("_", " ").title()) for k, v in mo.BEHAVIORS.items()},
    }
    behavior = c.selectbox(
        t("行为候选", "Behavior"),
        list(behaviors),
        index=list(behaviors).index(q.behavior),
        format_func=behaviors.get,
        key=key + "behavior",
    )
    order_labels = dict(
        priority=t("复核优先", "Priority"),
        duration=t("持续最长", "Duration"),
        errors=t("漏分最多", "Misses"),
        distance=t("最近距离", "Distance"),
        time=t("按帧序", "Frame"),
    )
    order = d.selectbox(
        t("排序", "Order"),
        list(order_labels),
        index=list(order_labels).index(q.order),
        format_func=order_labels.get,
        key=key + "order",
    )
    with st.expander(t("距离、点数与时序条件", "Range, density and time")):
        a, b, c = st.columns(3)
        dr = a.selectbox(
            t("水平距离 (m)", "Range (m)"),
            [None, *range(len(RANGES))],
            index=(q.distance_bin + 1 if q.distance_bin is not None else 0),
            format_func=lambda i: RANGES[i] if i is not None else t("全部", "All"),
            key=key + "dr",
        )
        pt = b.selectbox(
            t("每实例点数", "Points per instance"),
            [None, *range(len(DENSITIES))],
            index=(q.density_bin + 1 if q.density_bin is not None else 0),
            format_func=lambda i: DENSITIES[i] if i is not None else t("全部", "All"),
            key=key + "pt",
        )
        uid = c.text_input(
            t("实例 ID", "Track ID"), value=q.uid, key=key + "uid"
        ).strip()
        stable = a.number_input(
            t("稳定命中所需帧数", "Stable frames"),
            1,
            50,
            value=q.stable,
            key=key + "stable",
        )
        duration = b.number_input(
            t("最短低召回时长 (s)", "Min. failure span (s)"),
            0.0,
            value=float(q.min_miss_s),
            step=0.1,
            key=key + "delay",
        )
        maximum = c.number_input(
            t("点数上限 · 0 不限", "Max points · 0 unlimited"),
            0,
            value=q.max_points or 0,
            key=key + "max",
        )
        st.caption(
            t(
                "距离、速度左闭右开。点数含两端。上方「筛选与阈值」中的实例距离、前向范围、最少点数、低召回阈值同步生效。",
                "Half-open range and speed bins. Inclusive point counts. Instance range, corridor, min. points and recall threshold apply.",
            )
        )
        if category == "bicycle":
            st.caption(
                t("自行车类不等同于骑行者。", "Bicycle does not identify a rider.")
            )
    return mo.Query(
        category,
        state,
        behavior,
        order,
        q.bounds if q.category == category else (),
        stable,
        maximum or None,
        duration,
        uid,
        dr,
        pt,
    )


def review(s, out, e, en, key):
    t = lambda a, b: b if en else a
    ds = out["spec"]["dataset"]
    k = s["motion_rank"]
    nav = st.columns([3, 1, 1, 1.25, 1.25], vertical_alignment="center")
    short = lambda v: v if len(v) <= 15 else v.removeprefix("segment-")[:10] + "…"
    nav[0].markdown(
        f"**{k+1} / {len(out['events']):,}**　{short(e['scene'])}　#{short(e['uid'])}"
    )
    for col, step in [(1, -1), (2, 1)]:
        nav[col].button(
            t("上一例", "Prev") if step < 0 else t("下一例", "Next"),
            key=key + str(step),
            disabled=not 0 <= k + step < len(out["events"]),
            on_click=actions.set_rank,
            args=(s, k + step),
            width="stretch",
        )
    if nav[3].button(t("整帧复核", "Full scan"), key=key + "full", width="stretch"):
        agent.select(s, -1, mo.as_case(e))
        agent.route(ds, "cases")
        st.rerun()
    if nav[4].button(t("保存案例", "Save"), key=key + "save", width="stretch"):
        saved = save(
            out["spec"], mo.as_case(e), private=agent.private(), filters=s["filters"]
        )
        st.toast(t("已保存 · ", "Saved · ") + saved["key"][:6])
    at = s.get("motion_at", e["focus"])
    clip = s.get("motion_clip")
    if clip is None or clip["current"] != at:
        clip = s["motion_clip"] = evidence(
            out, e, at, forward=s.get("motion_play", False)
        )
    scope = key + "clip" + str(k)
    result = viewer(
        key=scope,
        data=dict(
            **clip,
            en=en,
            dark=st.session_state.get("ui_tone") == "dark",
            scope=scope,
            auto=s.pop("motion_play", False),
        ),
        on_seek_change=lambda: None,
    )
    req = result.seek
    if (
        isinstance(req, dict)
        and type(req.get("n")) == int
        and e["run_start"] <= req["n"] <= e["run_end"]
        and req["n"] != at
    ):
        s.update(motion_at=req["n"], motion_play=req.get("auto") is True)
        st.rerun()
    life = clip["life"]
    tags = " · ".join(v if en else mo.BEHAVIORS[v] for v in e["behaviors"])
    st.caption(
        f"{e['first']:06d}–{e['last']:06d}　"
        + t("低召回", "Low recall")
        + f" {e['frames']} "
        + t("帧", "frames")
        + f" · {e['span_s']:.2f} s　"
        + t("最差帧", "Worst")
        + f" {e['focus']:06d}　"
        + tags
    )
    with st.expander(
        t(
            "连续可见轨迹 · 首次命中、闪烁与恢复",
            "Visibility · onset, flicker and recovery",
        )
    ):
        st.text(e["scene"] + " / " + e["uid"])

        def stamp(name):
            f = life[name + "_frame"]
            return (
                "—"
                if f is None
                else f"{f:06d} · "
                + number(life[name + "_delay_s"], " s")
                + " · "
                + number(life[name + "_distance"], " m")
            )

        full = life["full_miss"]
        st.write(
            t("首次达标", "First hit")
            + "　"
            + stamp("first_hit")
            + "　"
            + t("首次稳定", "Stable onset")
            + "　"
            + stamp("stable")
        )
        st.write(
            t("最长全漏", "Longest total miss")
            + "　"
            + (
                f"{full['first']}–{full['last']} · {full['frames']} "
                + t("帧", "frames")
                if full
                else "—"
            )
            + "　"
            + t("阈值跨越", "Threshold flips")
            + f" {life['flips']}　"
            + t("主类跳变", "Label changes")
            + f" {life['switches']}"
        )
        st.write(
            t("达标恢复耗时", "Recovery delays")
            + "　"
            + (" / ".join(number(v, " s") for v in life["recovery_s"]) or "—")
            + (
                t("　末段未确认恢复", "  Unresolved at end")
                if life["unresolved"]
                else ""
            )
        )
        for a in clip["recovery"]:
            st.write(
                t("疑似遮挡帧", "Possible occlusion")
                + f" {a['drop']} · {a['before']} → {a['after']}　"
                + t("点数恢复帧", "Point recovery")
                + f" {a['restored'] or '—'}　"
                + t("至稳定命中", "Time to stable")
                + number(a["delay_after_restore_s"], " s")
            )
        st.caption(
            t(
                "按整个连续可见段统计，含筛选外上下文。间断即切段。首次稳定按连续达标段起点计。",
                "Includes surrounding observations. Gaps break runs. Stable onset is backdated to the first confirmed frame.",
            )
        )
        st.dataframe(clip["rows"], hide_index=True, height=230)
    return scope, [v["n"] for v in clip["rows"]]


def render(s, r, en):
    ds = r.spec["dataset"]
    mo.require_access(ds)
    t = lambda a, b: b if en else a
    key = f"motion_{ds}_{s.get('motion_generation',0)}_"
    q = controls(s, ds, key, en)
    if q.max_points and q.max_points < r.spec["rules"]["min_points"]:
        st.warning(
            t("点数上限小于最低点数，请修改。", "Max points is below the minimum.")
        )
        s.pop("motion_result", None)
        return
    out = s.get("motion_result")
    if not out or out["spec"] != r.spec or out["query"] != asdict(q):
        with st.spinner(t("正在核对轨迹与原始帧…", "Checking tracks…")):
            out = mo.analyze(r.spec, q)
        s.update(motion_result=out, motion_query=out["query"])
        for name in ("motion_clip", "motion_download", "motion_rank"):
            s.pop(name, None)
        if out["events"]:
            actions.set_rank(s, 0)
        s["motion_list"] = s.get("motion_list", 0) + 1
    z = out["summary"]
    st.caption(
        t("实例帧", "Observations")
        + f" {z['observations']:,}　"
        + t("目标", "Tracks")
        + f" {z['tracks']:,}　"
        + t("点召回", "Point recall")
        + " "
        + number(z["recall"], "%")
        + "　"
        + t("全漏率", "Total miss rate")
        + " "
        + number(z["full_miss_pct"], "%")
        + "　"
        + t("低召回片段", "Low runs")
        + f" {z['events']:,}　"
        + t("阈值", "Threshold")
        + f" < {r.spec['rules']['low']}%"
    )
    events = out["events"]
    clip = e = None
    listkey = key + str(s.get("motion_list", 0))
    if events:
        e = events[s["motion_rank"]]
        try:
            clip = review(s, out, e, en, listkey)
        except (OSError, ValueError, RuntimeError) as exc:
            st.warning(
                t(
                    "回放校验未通过，保留归档统计。",
                    "Replay unavailable. Archive statistics retained.",
                )
            )
            if agent.private() is None:
                st.caption(str(exc))
        with st.expander(
            t("案例列表 · 选择一行定位", "Cases · select to open"), expanded=True
        ):
            from .ui import compact

            start = s["motion_rank"] // 25 * 25

            def pick(i):
                actions.set_rank(s, i)

            index = st.number_input(
                t("案例序号", "Case rank"),
                1,
                len(events),
                value=s["motion_rank"] + 1,
                key=listkey + "goto" + str(s["motion_rank"]),
            )
            if index != s["motion_rank"] + 1:
                pick(index - 1)
                st.rerun()
            fields = [
                "scene",
                "uid",
                "first",
                "last",
                "focus",
                "low_recall",
                "errors",
                "distance",
                "speed",
                "wrong_as",
                "score",
            ]
            labels = "场景 目标 起始 结束 最差帧 召回% 漏分点 距离m 速度m/s 主错类 优先分".split()
            data = [
                {
                    (k if en else title): (
                        compact(v[k])
                        if k in ("scene", "uid")
                        else round(v[k], 2) if isinstance(v[k], float) else v[k]
                    )
                    for k, title in zip(fields, labels)
                }
                for v in events[start : start + 25]
            ]
            sel = st.dataframe(
                data,
                hide_index=True,
                height=min(252, len(data) * 35 + 39),
                on_select="rerun",
                selection_mode="single-row",
                key=listkey + "cases" + str(s["motion_rank"]),
            )
            if sel.selection.rows and sel.selection.rows[0] + start != s["motion_rank"]:
                pick(sel.selection.rows[0] + start)
                st.rerun()
    else:
        st.info(
            t("没有匹配的低召回片段。", "No matching failures.")
            if z["observations"]
            else t("没有符合条件的观测，无法评估。", "No matching observations.")
        )
    with st.expander(
        t(
            "距离 × 速度 × 点数 · 选择一行筛选案例",
            "Range × speed × density · select to filter",
        )
    ):
        grid = out["grid"]
        if grid:
            rows = [
                dict(
                    range_m=RANGES[v["range_bin"]],
                    speed=v["state"],
                    points=DENSITIES[v["density_bin"]],
                    observations=v["observations"],
                    recall=v["recall"],
                    mean_recall=v["mean_recall"],
                    full_miss_pct=v["full_miss_pct"],
                    missed=v["missed"],
                )
                for v in grid
            ]
            for row in rows:
                if row["speed"] == "unknown":
                    row["speed"] = t("未知", "Unknown")
                else:
                    j = mo.BANDS.index(row["speed"])
                    limits = out["limits"]
                    row["speed"] = (
                        f"{(0,*limits)[j]:g}–{limits[j]:g}"
                        if j < 4
                        else f"≥ {limits[-1]:g}"
                    )
            g = st.dataframe(
                rows,
                column_config=dict(
                    range_m=t("距离 m", "Range m"),
                    speed=t("速度 m/s", "Speed m/s"),
                    points=t("点数", "Points"),
                    observations=t("实例帧", "Observations"),
                    recall=st.column_config.NumberColumn(
                        t("点召回", "Recall"), format="%.1f%%"
                    ),
                    mean_recall=st.column_config.NumberColumn(
                        t("平均召回", "Mean recall"), format="%.1f%%"
                    ),
                    full_miss_pct=st.column_config.NumberColumn(
                        t("全漏率", "Full misses"), format="%.1f%%"
                    ),
                    missed=t("漏分点", "Misses"),
                ),
                hide_index=True,
                height=min(320, 38 + 35 * len(rows)),
                on_select="rerun",
                selection_mode="single-row",
                key=listkey + "grid",
            )
            if g.selection.rows:
                clicked = grid[g.selection.rows[0]]
                actions.reset(s)
                s["motion_query"] = dict(
                    asdict(q),
                    state=clicked["state"],
                    distance_bin=clicked["range_bin"],
                    density_bin=clicked["density_bin"],
                )
                st.rerun()
        if st.button(t("重置动态筛选", "Reset motion filters")):
            actions.reset(s)
            s.update(motion_query=asdict(mo.Query(q.category)))
            st.rerun()
    with st.expander(t("判定依据与覆盖率", "Criteria and coverage")):
        st.write(
            t("有效扫描", "Valid scans")
            + f" {z['valid']}/{z['expected']}　"
            + t("筛选前实例帧", "Source observations")
            + f" {z['source_observations']:,}"
        )
        st.caption(
            t(
                "速度按 0.4–1.25 秒内的位姿补偿位移估算。速度未知不计入运动或静止。前向区域为 x > 0、左右各 2 m。疑似遮挡需近距离前景车与点数骤减同时出现。优先分仅供复核排序，行为需结合点云确认。",
                "Pose-compensated displacement over 0.4–1.25 s. Unknown speed stays separate. Forward corridor ±2 m. Occlusion requires a foreground vehicle and point collapse. Cues and ranking require review.",
            )
        )
        st.write(
            t("速度依据", "Speed sources")
            + "　"
            + " · ".join(
                f"{dict(short='时间不足',invalid='位姿缺失',jump='异常跳变',box='标注框中心',median='实例中位点',estimated_id='估计关联').get(k,k) if not en else k} {v:,}"
                for k, v in z["quality"].items()
            )
        )
        st.write(
            t("稳定起点延迟中位数", "Median delay to stable onset")
            + "　"
            + number(z["median_stable_delay_s"], " s")
            + "　"
            + t("未确认稳定", "Unconfirmed")
            + f" {z['unconfirmed']}/{z['selected_runs']}"
        )
        st.caption(
            t(
                "对齐轨迹把历次位置换算到当前自车坐标。切换相对轨迹时，每个点以当时自车为原点，轨迹包含自车运动。两种模式均只显示当前扫描背景。",
                "Aligned path uses current ego axes. Relative positions use each observation’s ego axes and include ego motion. Both show the current scan only.",
            )
        )
        if e:
            labels = dict(
                near="近距",
                ahead="前向",
                closing="接近",
                crossing="进入或横穿",
                vulnerable="行人或两轮",
                persistent="持续",
                full="全漏",
            )
            st.write(
                t("优先分", "Review score")
                + f" {e['score']}　"
                + " · ".join(
                    f"{k if en else labels[k]} +{v}"
                    for k, v in e["factors"].items()
                    if v
                )
            )
    from .motion_export import downloads

    downloads(s, out, e, en)
    return clip
