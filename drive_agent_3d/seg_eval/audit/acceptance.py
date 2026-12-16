"""Saved immutable case masks, customizable release criteria and result replays."""

import streamlit as st

from ...model_labels import model_label
from .agent import private
from .catalog import GROUPS, registry
from .review import saved
from . import batch


def _display_rows(rows):
    return [
        {**row, **{k: model_label(row[k]) for k in ("reference", "candidate") if k in row}}
        for row in rows
    ]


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
        [
            "miou",
            "accuracy",
            "iou",
            "precision",
            "recall",
            "f1",
            "fn",
            "fp",
            "longest_miss_s",
        ],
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
        left, right = st.columns(2)
        samples = left.number_input(t("最少有效样本", "Minimum support"), 1, 100000000, 20)
        units = right.number_input(
            t(
                "最少时间块" if ds == "semantickitti" else "最少场景",
                "Minimum blocks" if ds == "semantickitti" else "Minimum scenes",
            ),
            1,
            100000,
            5,
        )
        st.caption(
            t(
                "样本按指标分母计算，最长全漏按实例帧计。按场景或序列内固定 100 帧块重采样，至少 5 组时显示召回率等点级比率的 95% 区间。",
                "Support uses each metric's denominator or observed object frames for longest miss. 95% rate intervals need at least five scenes or 100-scan blocks.",
            )
        )
    a, b = st.columns(2)
    if a.button(t("添加验收条件", "Add criterion"), icon=":material/add:"):
        rule = dict(
            metric=metric,
            category=cat,
            band=band,
            threshold=val,
            min_samples=samples,
            min_units=units,
        )
        if rule not in checks:
            checks.append(rule)
    if b.button(t("清空条件", "Clear criteria"), disabled=not checks):
        checks.clear()
    if checks:
        data = list(r.assess(checks))
        for v in data:
            if v.get("evidence_status") == "no_data":
                v["status"] = "no_data"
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
                "sample_size": t("有效样本", "Support"),
                "units": t("有效分组", "Units"),
                "min_samples": t("样本门槛", "Min support"),
                "min_units": t("分组门槛", "Min units"),
                "sampled_scenes": t("有样本场景", "Scenes"),
                "sampled_frames": t("有样本帧", "Scans"),
                "largest_unit_pct": st.column_config.NumberColumn(
                    t("最大组占比", "Largest group"), format="%.2f%%"
                ),
                "ci_low": st.column_config.NumberColumn(t("区间下限", "CI low"), format="%.2f%%"),
                "ci_high": st.column_config.NumberColumn(t("区间上限", "CI high"), format="%.2f%%"),
                "evidence_status": None,
                "unit": None,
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
    rejected = []
    items = {v["key"]: v for v in saved(ds, mem, rejected=rejected)}
    if rejected:
        st.warning(
            t(
                f"案例库中有 {len(rejected)} 项无法读取，已跳过，其他案例可继续复测。",
                f"Skipped {len(rejected)} unreadable archives. Other cases remain available.",
            )
        )
    st.caption(
        t(
            "本次浏览器会话内保存，断开后可能失效。",
            "Saved in this browser session only.",
        )
        if mem is not None
        else t(
            "保存原帧的受检区域、错误掩码与点序校验值。新预测须通过相同点序与真值核对。",
            "Saved masks and point order are verified against the candidate archive.",
        )
    )
    if s.get("retest_scope_changed") and not s.get("batch"):
        st.caption(
            t(
                "评测模型、帧段或规则有变动。原案例仍保留，请重新复测。",
                "Scope changed. Your saved cases are still available for retest.",
            )
        )
    if not items:
        st.info(t("在「错误案例」中保存案例后即可复测。", "Save a case in Cases first."))
        return

    def title(key):
        item = items[key]
        v = item["case"]
        return f"{v['scene']} · {v['first']}–{v['last']} · {r.names[v['cls']]} · {model_label(item['spec']['model'])} · {key[:6]} {item['note']}"

    all_items = st.checkbox(t(f"复测全部 {len(items)} 个案例", f"Retest all {len(items)} cases"))
    selected = (
        list(items)
        if all_items
        else st.multiselect(
            t("选择待复测案例", "Select saved cases"),
            list(items),
            default=list(items)[: min(5, len(items))],
            format_func=title,
        )
    )
    cols = st.columns([3, 1])
    models = list(registry(ds))
    candidate = cols[0].selectbox(
        t("复测预测归档", "Candidate archive"),
        models,
        index=models.index(r.spec["model"]),
        format_func=model_label,
    )
    cols[1].caption(t("对齐点序及真值", "Order and GT"))
    if cols[1].button(t("批量复测", "Retest"), disabled=not selected, type="primary"):
        bar = st.progress(0.0, text=t("正在对齐点序与真值…", "Checking point order and GT…"))
        try:
            batch.run(s, ds, candidate, selected, mem, bar.progress)
        finally:
            bar.empty()
    info = s.get("batch")
    if info:
        st.markdown(t("**去重复测结果**", "**Deduplicated results**") + "　" + model_label(info["candidate"]))
        st.caption(
            t(
                f"完整 {info['complete']} / {info['cases']} 例，涉及 {info['scans']} 帧。按原归档版本、类别和错误方向分别去重，仅统计对齐帧。",
                f"{info['complete']} / {info['cases']} complete · {info['scans']} scans. Unique aligned points per archive revision, class and direction.",
            )
        )
        st.dataframe(
            _display_rows(info["groups"]),
            hide_index=True,
            width="stretch",
            column_order=[
                "reference",
                "category",
                "direction",
                "regions",
                "aligned_frames",
                "tested",
                "original_correct",
                "original",
                "fixed",
                "new",
                "remaining",
                "current",
                "reference_revision",
                "candidate_revision",
            ],
            column_config=dict(
                reference=t("原模型", "Reference"),
                category=t("类别", "Class"),
                direction=t("方向", "Direction"),
                regions=t("案例数", "Cases"),
                aligned_frames=t("对齐帧", "Aligned"),
                tested=t("受检点", "Tested"),
                original_correct=t("原正确点", "Originally correct"),
                original=t("原错误", "Original"),
                fixed=t("修复", "Fixed"),
                new=t("新增", "New"),
                remaining=t("仍错", "Remaining"),
                current=t("当前", "Current"),
            ),
        )
        if any(g.get("tested") and not g["original_correct"] for g in info["groups"]):
            st.info(t(
                "原正确点为 0 的分组没有可退化的点。新增为 0 仅适用于当前受检区域，不能据此判断全场景无退化。",
                "Groups with no originally correct points cannot incur new errors here. Check a wider region for regressions.",
            ))
        if info["incomplete"]:
            st.warning(
                t(
                    "有案例未完整对齐，详见下表原因列。",
                    "Some cases could not be aligned. Check the reason column.",
                )
            )
        st.markdown(t("**逐案例明细**", "**Case breakdown**"))
    results = s.get("retests", [])
    if results:
        st.dataframe(
            _display_rows(results),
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
                "original_correct",
                "longest_full_miss",
                "full_miss_ranges",
                "evaluated",
                "requested",
                "status",
                "reason",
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
                original_correct=t("原正确点", "Originally correct"),
                longest_full_miss=t("最长连续全漏帧数", "Longest full miss"),
                full_miss_ranges=t("复测全漏帧段", "Full-miss intervals"),
                evaluated=t("已测帧", "Evaluated"),
                requested=t("总帧", "Requested"),
                status=t("状态", "Status"),
                reason=t("未对齐原因", "Reason"),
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
    row = next((v for v in results if v["case_id"] == key), None)
    if row and row.get("longest_full_miss") is not None:
        longest = row["longest_full_miss"]
        spans = row["full_miss_ranges"] or "—"
        st.caption(t(
            f"该实例复测全漏帧段　{spans}　·　最长连续 {longest} 帧。仅统计完整对齐的实例案例。",
            f"Full misses for this instance: {spans} · longest run {longest} frames. Fully aligned instances only.",
        ))
    candidate_model = next(
        (v["candidate"] for v in results if v["case_id"] == key and v["status"] == "complete"),
        None,
    )
    a, b = st.columns(2)
    original = a.button(t("回看原案例", "Revisit original"))
    changes = b.button(t("高亮修复和新增", "View changes"), disabled=not candidate_model)
    if original or changes:
        batch.reopen(s, entry, changes)
        st.rerun()
