"""Native workbench page shared by all three validation archives."""

from pathlib import Path
import sqlite3

import streamlit as st

from ...model_labels import model_label
from ...workspace_layout import workspace_panels
from ...general_chat import render_general_chat
from ...public_site import public_site
from ..sources import DEFAULTS
from ..agent import error_reply
from . import agent, charts, dialogs, player
from .saved_cases import library
from .catalog import DISPLAY, opened, registry
from .events import EVENT_EN as EN, EVENT_ZH as ZH
from .export import case_row
from .report import VERSION, report, prepare
from .review import save, session_hint

FAILURES = (ValueError, KeyError, RuntimeError, sqlite3.Error, OSError, IndexError)


def names(c, en):
    labels = EN if en else ZH
    return " · ".join(labels[int(v) - 1] for v in c["tags"].split(",") if v) or (
        "Slice" if en else "分组复核"
    )


def compact(scene):
    return scene if len(scene) <= 20 else scene.removeprefix("segment-")[:12] + "…"


def jump(s, r, i):
    if i >= 0:
        row = next(r.cases(s["filters"], 1, i), None)
        if row:
            agent.select(s, i, row)
            s.pop("similar", None)
            st.rerun()


def details(s, r, c, en):
    t = lambda zh, eng: eng if en else zh
    ds = r.spec["dataset"]
    target = r.names[c["cls"]]
    dest = r.names[c["major"]] if c["major"] is not None else None
    if c["kind"] == "fp":
        target = f"{dest} → {target}" if dest else target
    elif dest:
        target += f" → {dest}"
    desc = f"**{target}**　{names(c, en)}"
    if c["kind"] == "object":
        desc += f"　ID {compact(c['uid'])}"
        if c.get("distance") is not None:
            desc += f" · {c['distance']:.2f} m"
    st.markdown(desc)
    st.caption(
        f"{compact(c['scene'])}　{c['first']:06d}–{c['last']:06d}　"
        + t("定位帧", "Focus")
        + f" {c['focus']:06d}　"
        + t("段内错误点", "Errors")
        + f" {c['errors']:,}"
    )
    if c["kind"] == "object":
        with opened(ds, r.spec["model"], r.spec["revision"]) as (db, meta):
            from .events import observations

            records = list(
                observations(
                    db,
                    meta,
                    r.spec["model"],
                    "AND o.scene=? AND o.cls=? AND o.id=? AND o.n BETWEEN ? AND ?",
                    (c["scene"], c["cls"], c["uid"], c["first"], c["last"]),
                )
            )
        if records:
            st.markdown(t("**实例召回率**", "**Instance recall**"))
            data = [
                dict(
                    n=f"{v['n']:06d}",
                    rate=v["recall"],
                    gt=v["points"],
                    fn=v["points"] - v["hits"],
                )
                for v in records
            ]
            selected = st.dataframe(
                data,
                key=f"a_rate_{ds}_{c['id']}_{c['focus']}",
                hide_index=True,
                width="stretch",
                column_config=dict(
                    n=t("帧号", "Scan"),
                    gt="GT",
                    fn="FN",
                    rate=st.column_config.ProgressColumn(
                        t("召回率", "Recall"),
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f%%",
                    ),
                ),
                height=min(181, 38 + len(records) * 35),
                on_select="rerun",
                selection_mode="single-row",
            )
            if selected.selection.rows:
                n = records[selected.selection.rows[0]]["n"]
                if s.get("last_rate") != (c["id"], n):
                    s.update(
                        last_rate=(c["id"], n),
                        seek=n,
                        resume=False,
                        generation=s.get("generation", 0) + 1,
                    )
                    st.rerun()
    if agent.private() is not None:
        st.caption(session_hint(agent.private(), c, en))
    a, b = st.columns(2)
    if a.button(
        t("保存案例", "Save case"), icon=":material/bookmark_add:", width="stretch"
    ):
        saved = save(
            r.spec, c, private=agent.private(), filters=s["filters"], cursor=s["cursor"]
        )
        st.toast(t("已保存到「案例库」", "Saved to library") + " · " + saved["key"][:6])
    if b.button(
        t("相似案例", "Similar"), icon=":material/filter_center_focus:", width="stretch"
    ):
        s["similar"] = r.similar(c, 8)
    if "similar" in s:
        if not s["similar"]:
            st.caption(t("暂无相似案例。", "No similar cases."))
        for i, row in enumerate(s["similar"]):
            if st.button(
                f"{compact(row['scene'])} · {row['focus']:06d} · {names(row, en)}",
                key=f"similar_{i}",
                width="stretch",
            ):
                agent.select(s, -1, row)
                s.pop("similar", None)
                st.rerun()
    with st.expander(t("统计口径与定位依据", "How to read this case")):
        st.write(c["scene"])
        st.caption(
            t(
                "优先级由错误占比、持续帧数、错误点数、远近与前后方加权。只用于安排复核顺序。同一帧可命中多种规则，重叠案例的错误点数不可相加。箭头表示主要混淆方向。",
                "Priority weighs fraction, duration, error count, proximity and direction. Overlapping cases cannot be added. Arrows show the main confusion.",
            )
        )
        st.json(case_row(r, c), expanded=True)


def case_list(s, r, count, en):
    t = lambda zh, eng: eng if en else zh
    f = s["filters"]
    off = s["offset"]
    total = (count + 7) // 8
    a, b, d = st.columns([3, 1, 1.3], vertical_alignment="center")
    if "counts" not in s or s["counts"][0] != str((f, r.spec)):
        s["counts"] = (str((f, r.spec)), r.identities(f))
    a.markdown(
        t("**案例列表**", "**Cases**")
        + f"　{count:,} "
        + t("条", "events")
        + f" · {s['counts'][1]:,} "
        + t("个实例", "identities")
    )
    b.caption(
        {
            "priority": t("按检查优先级", "By priority"),
            "span": t("按持续帧数", "By length"),
            "errors": t("按错误点数", "By errors"),
            "distance": t("按距离", "By range"),
            "time": t("按场景顺序", "Scene order"),
        }[f.get("order", "priority")]
    )
    page = d.number_input(
        t("页码", "Page") + f" / {total:,}",
        1,
        total,
        1 + off // 8,
        key=f"p_{hash(str(f))}_{off}_{total}",
        label_visibility="collapsed",
    )
    if page != off // 8 + 1:
        jump(s, r, (page - 1) * 8)
    items = list(r.cases(f, 8, off))
    rows = [
        dict(
            rank=i + 1,
            priority="P" + str(v["priority"]),
            category=r.names[v["cls"]],
            error=names(v, en),
            scene=compact(v["scene"]),
            interval=f"{v['first']:06d}–{v['last']:06d}",
            uid=v["uid"] if v["kind"] == "object" else "—",
            errors=v["errors"],
            status=(
                t("正在查看", "Current") if i == s["cursor"] else t("定位 ↗", "View ↗")
            ),
        )
        for i, v in enumerate(items, off)
    ]
    event = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=min(320, 39 + 35 * len(rows)),
        key="audit_rows_" + str(hash((str(r.spec), str(f), off, s["cursor"]))),
        on_select="rerun",
        selection_mode="single-row",
        column_config=dict(
            rank=st.column_config.NumberColumn("#", width=50),
            priority=t("优先级", "Priority"),
            category=t("类别", "Class"),
            error=t("失效类型", "Failure"),
            scene=t("场景", "Scene"),
            interval=t("帧段", "Scans"),
            uid="ID",
            errors=t("错误点", "Errors"),
            status=t("操作", "Action"),
        ),
    )
    if event.selection.rows:
        i = off + event.selection.rows[0]
        if s["cursor"] != i:
            jump(s, r, i)
    st.caption(
        t(
            "选择任意行定位。页码可直接输入。",
            "Select a row to inspect it. Enter a page number to jump.",
        )
        + f"　{off // 8 + 1:,} / {total:,}"
    )


def cases(s, r, en):
    t = lambda zh, eng: eng if en else zh
    count = r.count(s["filters"])
    if not s.get("selected") and count:
        # A direct scan jump can arrive before the case list was ever opened.
        browsing = s.get("frame_review")
        agent.select(s, 0, next(r.cases(s["filters"], 1)))
        if browsing is not None:
            s["frame_review"] = browsing
    c = s.get("selected")
    if not c and "frame_review" not in s:
        # A strict filter or a perfect prediction should not hide valid scans.
        s["frame_review"] = {}
    whole = "frame_review" in s
    a, b, d, e = st.columns([4, 1, 1, 1.1], vertical_alignment="center")
    if whole:
        label = r.spec["model"]
        a.markdown(
            t("**点云回放**　整帧 · ", "**Replay**　Full frame · ") + model_label(label)
        )
    elif c:
        name = r.names[c["cls"]]
        label = f"{compact(c['scene'])}　/　{c['focus']:06d}　/　{name}"
        if c["kind"] == "object":
            label += f" #{compact(c['uid'])}"
        a.markdown(t("**点云回放**", "**Replay**") + "　" + label)
    if c and c.get("motion_case") and not whole:
        if st.button(t("返回动态目标分析", "Back to motion")):
            agent.route(r.spec["dataset"], "motion")
            st.rerun()
    if c and c.get("event_id") and not whole:
        if st.button(
            t("返回事件分析", "Back to incidents"), icon=":material/arrow_back:"
        ):
            agent.route(r.spec["dataset"], "events")
            st.rerun()
    i = s["cursor"]
    if b.button(t("上一例", "Prev"), disabled=i < 1, width="stretch"):
        jump(s, r, i - 1)
    if d.button(t("下一例", "Next"), disabled=i + 1 >= count, width="stretch"):
        jump(s, r, i + 1)
    if e.button(t("显示", "View"), icon=":material/tune:", width="stretch"):
        st.dialog(t("回放显示", "Replay options"))(dialogs.display_options)(
            s, en, not public_site() and r.spec["dataset"] != "waymo"
        )
    try:
        player.render(s, r, c, en)
    except FAILURES as ex:
        st.error(
            t(
                "无法加载该帧。请确认归档和真值仍与索引一致。",
                "Cannot replay. Verify scan and archive signatures.",
            )
            + " "
            + error_reply(ex)["error"]
        )
    if count:
        case_list(s, r, count, en)
    else:
        st.caption(
            t(
                "没有匹配的案例，仍可浏览评测范围内的有效帧。",
                "No matching cases. Valid scans remain available.",
            )
        )
    return c


def render(ds, en, requested=None, *, example_key=None):
    t = lambda zh, eng: eng if en else zh
    s = agent.state(ds)
    tabs = {
        "summary": t("总览", "Overview"),
        "groups": t("分组统计", "Breakdown"),
        "impact": t("错分影响", "Impact"),
        "motion": t("动态目标分析", "Motion"),
        "events": t("事件分析", "Incidents"),
        "cases": t("错误案例", "Cases"),
        "library": t("案例库", "Saved cases"),
    }
    try:
        available = list(registry(ds))
        if not available:
            st.info(
                t("当前数据集没有可用评测归档。", "No indexed validation archives.")
            )
            return
        if example_key:
            from ...quick_examples import launch

            try:
                with st.spinner(t("正在定位实例，核对归档与原始帧…", "Verifying the example against the archive…")):
                    requested = launch(example_key)
            except FAILURES:
                st.warning(t("该实例未通过当前归档核验，未替换为其他案例。请在快捷实例中重新选择。",
                             "Example unavailable in this archive. No other case was substituted."))
                requested = None
        old = s.get("spec", {})
        picked = old.get("model", DEFAULTS[ds][1])
        if picked not in available:
            picked = available[0]
        st.html(Path(__file__).with_name("panel.css"))
        active = requested or st.session_state.get(
            f"audit_tab_{ds}_{s.get('tab_generation', 0)}", s.get("tab")
        )
        with st.container(
            key="audit_toolbar", horizontal=True, vertical_alignment="center"
        ):
            st.html(
                '<b class="audit-heading">' + t("分割评测", "Evaluation") + "</b>",
                width="content",
            )
            model = st.selectbox(
                t("评测模型", "Archive"),
                available,
                index=available.index(picked),
                format_func=model_label,
                label_visibility="collapsed",
                width=300,
                key=f"eval_{ds}_{s.get('rev', 0)}_{picked}",
            )
            with opened(ds, model) as (_, live):
                revision = live["revision"]
            if (
                old.get("version") != VERSION
                or old["model"] != model
                or old.get("revision") != revision
            ):
                spec = prepare(
                    ds,
                    model,
                    old.get("rules"),
                    old.get("scene"),
                    old.get("start"),
                    old.get("end"),
                    clips=old.get("clips"),
                )
                with report(spec) as r:
                    previous = s.get("event_query")
                    agent.choose(ds, r, s.get("filters"))
                    if previous is not None:
                        s.update(event_query=previous)
            spec = s["spec"]
            with report(spec) as r:
                scene = spec["scene"]
                coverage = r.info["coverage"]["ok"]
                expected = r.info["expected"]
                title = (
                    compact(scene)
                    if scene
                    else (
                        t("序列 08", "Sequence 08")
                        if ds == "semantickitti"
                        else t("验证集", "Validation")
                    )
                )
                if spec.get("clips"):
                    title = f"{len(spec['clips'])} " + t("个场景", "scenes")
                title += " · " + (
                    f"{spec['start']}–{spec['end']}"
                    if spec["start"] is not None
                    else f"{coverage:,}"
                    + (f"/{expected:,}" if expected != coverage else "")
                    + t(" 帧", " scans")
                )
                if st.button(title, icon=":material/expand_more:", key="audit_scope"):
                    st.dialog(t("评测范围", "Scope"))(dialogs.scope_dialog)(s, en)
                st.space("stretch")
                if active != "impact" and st.button(
                    t("筛选与阈值", "Filters"),
                    icon=":material/tune:",
                    key="audit_filter",
                ):
                    st.dialog(t("筛选与阈值", "Filters and thresholds"), width="large")(
                        dialogs.filter_dialog
                    )(s, r.names, en)
                if st.button(
                    t("导出报告", "Export"),
                    type="primary",
                    icon=":material/download:",
                    key="audit_export",
                ) or s.get("export"):
                    request = s.pop("export", None)
                    if active == "impact":
                        s["impact_pending"] = request or s.get("impact_format", "pdf")
                    else:
                        st.dialog(t("导出报告", "Export"), width="large")(
                            dialogs.export_dialog
                        )(
                            s,
                            r.count(s["filters"]),
                            en,
                            request or "pdf",
                            request in ("html", "pdf"),
                        )
        if s.get("tab", "cases") not in tabs:
            requested = requested if requested in tabs else "events"
        if requested in tabs:
            s["tab"] = requested
            s["tab_generation"] = s.get("tab_generation", 0) + 1
        tabkey = f"audit_tab_{ds}_{s.get('tab_generation', 0)}"
        with st.container(
            key="audit_tabs", horizontal=True, vertical_alignment="center"
        ):
            tab = st.radio(
                t("评测内容", "Analysis"),
                list(tabs),
                index=list(tabs).index(s.get("tab", "cases")),
                format_func=tabs.get,
                horizontal=True,
                label_visibility="collapsed",
                key=tabkey,
            )
            s["tab"] = tab
            st.space("stretch")
            st.caption(
                {
                    "semantickitti": t("原生实例 ID", "Native instance IDs"),
                    "waymo": t("实例为聚类与位姿关联估计", "Estimated cluster tracks"),
                    "nuscenes": t(
                        "标注框内唯一匹配的同类点", "Unique box / semantic matches"
                    ),
                }[ds]
            )
        with report(spec) as r:
            if r.info["expected"] != r.info["coverage"]["ok"]:
                st.warning(
                    t(
                        "存在缺帧或校验失败，详见总览。",
                        "Incomplete coverage. See Overview.",
                    )
                )
            visual, chat = workspace_panels()
            motion_replay = None
            with visual:
                if tab == "cases":
                    cases(s, r, en)
                elif tab == "summary":
                    charts.overview(s, r, en)
                elif tab == "groups":
                    charts.groups(s, r, en)
                elif tab == "impact":
                    from . import impact_view

                    impact_view.render(s, r, en)
                elif tab == "motion":
                    from . import motion_view

                    motion_replay = motion_view.render(s, r, en)
                elif tab == "events":
                    from . import event_view

                    event_view.render(s, r, en)
                elif tab == "library":
                    library(s, r, en)
            with chat:
                case = None if tab in ("motion", "impact") else s.get("selected")
                context = {
                    "数据源": DISPLAY[ds],
                    "页面": "分割评测",
                    "评测模型": model,
                    "场景": spec["scene"],
                    "视图": tab,
                    "筛选": s["filters"],
                    "规则": spec["rules"],
                    "档案": available,
                    "帧段": [spec["start"], spec["end"]],
                }
                if spec.get("clips"):
                    context["已应用场景数"] = len(spec["clips"])
                if (
                    tab == "groups"
                    and s.get("breakdown", {}).get("mode") == 5
                    and s.get("curve_view")
                ):
                    v = s["curve_view"]
                    context["当前曲线"] = dict(
                        类别=s["breakdown"]["cat"],
                        指标=v["metric"],
                        横轴区间=v["window"],
                        首帧=v.get("first"),
                        末帧=v.get("last"),
                        场景数=v.get("scene_count"),
                        仅供浏览_评测以应用范围为准=True,
                    )
                if tab == "impact":
                    from .impact_agent import summary

                    context.pop("筛选", None)
                    context.pop("规则", None)
                    context["错分影响"] = summary(s["impact_result"])
                    if s.get("impact_panel") == "proof":
                        context["当前错分代表帧"] = s.get("impact_selection")
                if tab == "motion" and s.get("motion_result"):
                    out = s["motion_result"]
                    context.update(
                        动态筛选=out["query"],
                        动态统计=out["summary"],
                        来源=out["basis"],
                    )
                    if out["events"]:
                        context.update(
                            当前动态事件=out["events"][s["motion_rank"]],
                            动态案例排名=s["motion_rank"] + 1,
                        )
                if tab == "events":
                    context["事件条件"] = s.get("event_query", {})
                    case = None
                    if s.get("event_result"):
                        result = s["event_result"]
                        context["事件概览"] = result["summary"]
                        if result["events"]:
                            from .incidents import row

                            context["当前事件"] = row(
                                r, result["events"][s["event_rank"]]
                            )
                frame = s.get("frame_review") if tab == "cases" else None
                if frame is not None:
                    context.update(
                        视图="整帧对比",
                        场景=frame.get("scene"),
                        当前帧=frame.get("n"),
                        评测模型=model,
                    )
                elif case:
                    context.update(
                        当前案例=case_row(r, case),
                        当前帧=s.get("current", case["focus"]),
                    )

                def local(command, lang, frame_number=None):
                    try:
                        page = (
                            context
                            if frame_number is None
                            else {**context, "当前帧": frame_number}
                        )
                        return agent.local(command, page, lang == "en")
                    except FAILURES as ex:
                        return error_reply(ex)["error"]

                if motion_replay:
                    scope, numbers = motion_replay
                    render_general_chat(
                        context,
                        local_reply=local,
                        replay_scope=scope,
                        numbers=numbers,
                        snapshot_kind="motion",
                        frame_context=lambda n: {"当前帧": n},
                    )
                else:
                    render_general_chat(context, local_reply=local)
                if frame is not None:
                    st.caption(
                        t(
                            "可提问「这一帧的错误点原来是什么，预测成了什么？」",
                            "Try “What were this scan’s misclassified points originally labeled?”",
                        )
                    )
                elif tab == "events":
                    st.caption(
                        t(
                            "可提问「归并全验证集行人连续全漏事件」「打开第 1 个事件的最差帧」。",
                            "Try “Find pedestrian sustained miss events” or “Open event 1”.",
                        )
                    )
                elif tab == "impact":
                    st.caption(
                        t(
                            "可提问「分析错分影响」「打开第 1 个专题」「导出错分影响报告 PDF」。",
                            "Try “Impact analysis”, “Open topic 1” or “Export impact report PDF”.",
                        )
                    )
                elif tab == "motion":
                    st.caption(
                        t(
                            "可接着问「这一帧的点主要漏在哪里？」「其他速度区间怎么样？」",
                            "Try “Where are the misses in this frame?” or “How do the other speed bands compare?”",
                        )
                    )
                elif tab == "cases" and case:
                    details(s, r, case, en)
                else:
                    st.caption(
                        t(
                            "可提问「打开第 2 个案例」「导出图文分析报告」。",
                            "Try “open case 2” or “export PDF”.",
                        )
                    )
    except FAILURES as ex:
        st.warning(
            t(
                "本次评测未完成，请核对归档与数据范围。",
                "Could not open this evaluation.",
            )
            + " "
            + error_reply(ex)["error"]
        )
        if st.button(t("恢复默认评测范围", "Reset evaluation scope")):
            s.clear()
            st.rerun()
