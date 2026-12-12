"""Saved immutable case masks, customizable release criteria and result replays."""

import streamlit as st

from .agent import private, route, select
from .catalog import GROUPS, registry
from .review import saved, retest
from .report import prepare


def acceptance(s, r, en):
    t = lambda zh, eng: eng if en else zh
    ds = r.spec["dataset"]
    checks = s.setdefault("checks", [])
    st.markdown(
        t(
            "**验收标准**　按当前评测范围计算，缺帧或无样本时标记为数据不足。",
            "**Acceptance**　Missing scans or undefined scores yield insufficient evidence.",
        )
    )
    l, m, b, w = st.columns([1.4, 1.4, 1.1, 1.2])
    metric = l.selectbox(
        t("指标", "Metric"),
        ["miou", "accuracy", "iou", "precision", "recall", "f1", "fn", "fp", "longest_miss_s"],
    )
    cat = m.selectbox(
        t("类别", "Class"),
        r.names if metric not in ("miou", "accuracy") else [None],
        format_func=lambda n: n or t("全部", "All"),
    )
    band = b.selectbox(
        t("点级分组", "Point band"),
        [None] if metric == "longest_miss_s" else [None, *GROUPS[:-1]],
        format_func=lambda n: n or t("全部", "All"),
    )
    is_count = metric in ("fp", "fn")
    time = metric == "longest_miss_s"
    val = w.number_input(
        "≤ s" if time else t("≤ 点", "≤ pts") if is_count else "≥ %",
        min_value=0.0,
        value=0.0 if time or is_count else 70.0,
        max_value=None if time or is_count else 100.0,
        key="threshold_" + metric,
    )
    with st.expander(t("证据门槛与置信区间", "Evidence thresholds and intervals")):
        left,right=st.columns(2)
        samples=left.number_input(t("最少有效样本", "Minimum support"),1,100000000,20)
        units=right.number_input(t("最少时间块" if ds=="semantickitti" else "最少场景", "Minimum blocks" if ds=="semantickitti" else "Minimum scenes"),1,100000,5)
        st.caption(t("样本按指标分母计算，最长全漏按实例帧计。按场景或序列内固定 100 帧块重采样，至少 5 组时显示召回率等点级比率的 95% 区间。","Support uses each metric's denominator or observed object frames for longest miss. 95% rate intervals need at least five scenes or 100-scan blocks."))
    a, b = st.columns(2)
    if a.button(t("添加验收条件", "Add criterion"), icon=":material/add:"):
        rule = dict(metric=metric, category=cat, band=band, threshold=val,min_samples=samples,min_units=units)
        if rule not in checks:
            checks.append(rule)
    if b.button(t("清空条件", "Clear criteria"), disabled=not checks):
        checks.clear()
    if checks:
        data = list(r.assess(checks))
        for v in data:
            if v.get("evidence_status") == "no_data":
                v["status"]="no_data"
        flags = [v["status"] for v in data]
        label = {
            "pass": t("通过", "Pass"),
            "fail": t("未通过", "Fail"),
            "insufficient": t("证据不足", "Insufficient"),
            "no_data": t("无有效数据", "No data"),
        }
        st.caption("   ·   ".join(f"{label[k]} {flags.count(k)}" for k in label))
        st.dataframe(
            [{**v, "status": label[v["status"]]} for v in data],
            width="stretch",
            hide_index=True,
            column_config={
                "sample_size": t("有效样本","Support"), "units": t("有效分组","Units"),
                "min_samples":t("样本门槛","Min support"), "min_units":t("分组门槛","Min units"),
                "sampled_scenes":t("有样本场景","Scenes"),"sampled_frames":t("有样本帧","Scans"),
                "largest_unit_pct":st.column_config.NumberColumn(t("最大组占比","Largest group"),format="%.2f%%"),
                "ci_low":st.column_config.NumberColumn(t("区间下限","CI low"),format="%.2f%%"),
                "ci_high":st.column_config.NumberColumn(t("区间上限","CI high"),format="%.2f%%"),
                "evidence_status":None,"unit":None,
                "metric": t("指标", "Metric"),
                "category": t("类别", "Class"),
                "band": t("分组", "Group"),
                "value": t("实际", "Value"),
                "status": t("结论", "Result"),
                "margin": t("余量", "Margin"),
                "threshold": t("阈值", "Threshold"),
                "operator": t("条件", "Rule"),
            },
        )
    st.divider()
    st.markdown(t("**案例库与批量复测**", "**Saved cases and batch retest**"))
    mem = private()
    items = {v["key"]: v for v in saved(ds, mem)}
    st.caption(
        t("本次浏览器会话内保存，断开后可能失效。", "Saved in this browser session only.")
        if mem is not None
        else t(
            "保存原帧的受检区域、错误掩码与点序校验值。新预测须通过相同点序与真值核对。",
            "Saved masks and point order are verified against the candidate archive.",
        )
    )
    if not items:
        st.info(t("在「错误案例」中保存案例后即可复测。", "Save a case in Cases first."))
        return

    def title(key):
        item = items[key]
        v = item["case"]
        return f"{v['scene']} · {v['first']}–{v['last']} · {r.names[v['cls']]} · {item['spec']['model']} · {key[:6]} {item['note']}"

    selected = st.multiselect(
        t("选择待复测案例", "Select saved cases"),
        list(items),
        default=list(items)[: min(5, len(items))],
        format_func=title,
    )
    cols = st.columns([3, 1])
    models = list(registry(ds))
    candidate = cols[0].selectbox(
        t("复测预测归档", "Candidate archive"), models, index=models.index(r.spec["model"])
    )
    cols[1].caption(t("对齐点序及真值", "Order and GT"))
    if cols[1].button(t("批量复测", "Retest"), disabled=not selected, type="primary"):
        if mem is not None and len(selected) > 20:
            st.warning(t("每次最多复测 20 个案例。", "Up to 20 cases per batch."))
        else:
            with st.spinner(t("正在逐点复测…", "Retesting…")):
                results = list(retest(ds, candidate, selected, mem))
                s["retests"] = results
    results = s.get("retests", [])
    if results:
        st.dataframe(
            results,
            width="stretch",
            hide_index=True,
            column_order=[
                "category",
                "first",
                "last",
                "original",
                "fixed",
                "new",
                "remaining",
                "evaluated",
                "requested",
                "status",
                "candidate",
                "reference",
                "scene",
                "case_id",
            ],
            column_config=dict(
                category=t("类别", "Class"),
                first=t("起帧", "First"),
                last=t("末帧", "Last"),
                original=t("原错误", "Old"),
                fixed=t("已修复", "Fixed"),
                new=t("新增", "New"),
                remaining=t("仍错误", "Remaining"),
                evaluated=t("已测帧", "Evaluated"),
                requested=t("总帧", "Requested"),
                status=t("状态", "Status"),
            ),
        )
        st.caption(
            t(
                "缺帧只统计已对齐部分。多个案例可能覆盖同一批点，切勿直接累加。",
                "Counts use aligned scans only. Cases can overlap.",
            )
        )
    key = st.selectbox(t("打开已保存案例", "Open saved case"), list(items), format_func=title)
    entry = items[key]
    candidate_model = next(
        (v["candidate"] for v in results if v["case_id"] == key and v["status"] == "complete"), None
    )
    a, b = st.columns(2)
    original = a.button(t("回看原案例", "Revisit original"))
    changes = b.button(t("高亮修复和新增", "View changes"), disabled=not candidate_model)
    if original or changes:
        spec = entry["spec"]
        now = prepare(
            ds,
            spec["model"],
            spec["rules"],
            spec["scene"],
            spec["start"],
            spec["end"],
            clips=spec.get("clips"),
        )
        # A renderer/event rule upgrade may renumber cases. Keep the saved
        # region and exact frame addresses if the underlying archive is identical.
        if now != {**spec, "version": now["version"]}:
            st.warning(
                t(
                    "原归档已变化，无法恢复原画面。仍可按保存的掩码复测。",
                    "Reference changed. Saved masks are still available for retest.",
                )
            )
            return
        s.update(spec=now, filters=entry.get("filters", {}), rev=s.get("rev", 0) + 1)
        cursor = entry.get("cursor", -1) if now == spec else -1
        # A numeric row ID from a previous scoring version may now refer to
        # another object. Keep the saved evidence detached from the new list.
        case = entry["case"] if now == spec else {**entry["case"], "id": 0}
        select(s, cursor, case)
        if changes:
            s["changes"] = dict(key=key, model=candidate_model)
        route(ds, "cases")
        st.rerun()
