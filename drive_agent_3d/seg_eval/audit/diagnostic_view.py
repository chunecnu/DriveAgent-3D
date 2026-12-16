"""Interactive diagnostics use the same versioned receipt and replay as the main audit."""

import json
import streamlit as st
import plotly.graph_objects as go
from ...model_labels import model_label
from ...public_site import public_site
from . import catalog, diagnostics, controls
from .incidents import fingerprint

COLOR = ("#267e79", "#4a6fa4", "#ac7644", "#8565a5", "#4884a0", "#8b7c48")
TERMS = dict(
    distance="水平距离",
    log_points="点数",
    forward="前向分量",
    left="左向分量",
    height="中心高度",
    log_frames="持续帧数",
    miss_fraction="漏分占比",
    all_missed_fraction="全漏帧占比",
    recall_std="召回波动",
    log_size_variation="点数波动",
    vertical_span="可见高度 (m)",
    horizontal_span="水平跨度 (m)",
    neighbor_ratio="邻域与目标点数比",
    context_share="邻域误分类别占比 (%)",
    rank="片段排名",
    scene="场景",
    uid="实例",
    first="起帧",
    last="止帧",
    focus="定位帧",
    errors="漏分点",
    support="真值点",
    recall="召回率 (%)",
    pattern="簇",
    count="片段",
    tracks="目标",
    scenes="场景数",
    outside_rules="规则外",
    median_distance="距离中位 (m)",
    median_points="点数中位",
    miss_pct="平均漏分 (%)",
    refit_jaccard="复拟合 Jaccard",
    representative="代表片段",
    category="类别",
    corrected="修复点",
    new="新增点",
    both_wrong="仍错点",
    changed_wrong="错类变化",
    net_new="净增点",
    n="帧",
    old_fn="旧漏分",
    new_fn="新漏分",
    status="变化",
    fp_fixed="消除误报",
    fp_new="新增误报",
    role="样本",
    wrong="错分为",
    truth="真值",
)
STATUS = dict(
    new="新增",
    resolved="退出低召回",
    persistent="持续",
    split="拆分",
    merged="合并",
    restructured="多对多",
)


def _table(rows, columns, en, key=None):
    if not rows:
        return None
    data = [{c: v[c] for c in columns} for v in rows]
    kwargs = dict(on_select="rerun", selection_mode="single-row", key=key) if key else {}
    out = st.dataframe(
        data,
        hide_index=True,
        width="stretch",
        height=min(268, 38 + 35 * len(data)),
        column_config={
            c: c.replace("_", " ").capitalize()
            if en and c.islower()
            else c
            if en
            else TERMS.get(c, c)
            for c in columns
        },
        **kwargs,
    )
    if key and out.selection.rows:
        return out.selection.rows[0]
    return None


def _download(z, topic, t):
    st.download_button(
        t("导出完整诊断 JSON", "Download full JSON"),
        data=lambda: json.dumps(z, ensure_ascii=False, allow_nan=False).encode(),
        file_name=topic + ".json",
        mime="application/json",
        on_click="ignore",
        key="diag_dl_" + topic,
    )


def _open(s, mode, rank):
    diagnostics.open_result(s, mode, rank)
    st.rerun()


def _plot(events, t):
    fig = go.Figure()
    # Display a bounded, evenly spaced selection; all rows remain in the table.
    stride = max(1, (len(events) + 5999) // 6000)
    sample = events[::stride]
    colors = [
        COLOR[(v["pattern"] - 1) % len(COLOR)] if v["pattern"] > 0 else "#99a2ab" for v in sample
    ]
    fig.add_trace(
        go.Scattergl(
            x=[v["pc1"] for v in sample],
            y=[v["pc2"] for v in sample],
            mode="markers",
            marker=dict(color=colors, size=6, opacity=0.68),
            text=[
                f"#{v['rank']} · {v['scene']} / {v['focus']} · C{v['pattern']} · FN {v['errors']}"
                for v in sample
            ],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        height=256,
        margin=dict(l=12, r=10, t=10, b=8),
        xaxis_title="PC 1",
        yaxis_title="PC 2",
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
    )
    st.plotly_chart(fig, config={"displayModeBar": False})
    st.caption(
        t(
            "PCA 投影 · 灰色为离群或未分配 · 图中抽样",
            "PCA · Grey indicates noise or unassigned · Shown",
        )
        + f" {len(sample):,} / {len(events):,}"
    )


def _pattern_view(s, z, en, t, key):
    events = z["events"]
    st.markdown(
        t("**漏分片段**", "**FN episodes**")
        + f"　{len(events):,}　 ·　"
        + t("候选簇", "Clusters")
        + f"　{len(z['patterns'])}　 ·　"
        + t("离群", "Noise")
        + f"　{z['noise']:,}　 ·　"
        + t("现有实例规则未覆盖", "Outside instance rules")
        + f"　{z['outside_rules']:,}"
    )
    if not events:
        st.info(t("没有符合条件的实例漏分。", "No eligible instances with missed points."))
        return
    if z["unassigned"]:
        st.warning(t("片段不足，保留原始案例。", "Insufficient episodes to fit clusters."))
    if z["patterns"]:
        _plot(events, t)
        st.caption(
            t(
                "选择簇查看代表片段和主要特征",
                "Select a cluster for its representative episode and characteristics",
            )
        )
        i = _table(
            z["patterns"],
            (
                "pattern",
                "count",
                "tracks",
                "scenes",
                "outside_rules",
                "median_distance",
                "median_points",
                "miss_pct",
                "refit_jaccard",
                "representative",
            ),
            en,
            key + "_clusters",
        )
        pat = z["patterns"][i or 0]

        def describe(k):
            if k.startswith("to_"):
                return "→ " + k[3:]
            return k.replace("_", " ") if en else TERMS[k]

        st.write(
            f"C{pat['pattern']}　"
            + "　".join(
                f"{describe(k)} {'↑' if v > 0 else '↓'}" for k, v in pat["contrasts"].items()
            )
        )
        flags = {
            "concentrated": t("少数目标占比高", "Concentrated on few tracks"),
            "single_scene": t("仅一个场景或序列", "One sequence or scene"),
            "unstable": t("重抽样结果不稳定", "Unstable on resampling"),
        }
        dest = pat["destination"]
        if dest:
            st.write(
                t(
                    f"该簇每段漏分点中，平均 {pat['destination_share']:.1%} 错分为 {dest}。规则外片段涉及 {pat['outside_tracks']} 个目标。",
                    f"Mean share of misses assigned to {dest} is {pat['destination_share']:.1%}. {pat['outside_tracks']} tracks outside rules.",
                )
            )
        if pat["flags"]:
            st.caption(" · ".join(flags[f] for f in pat["flags"]))
        with st.container(horizontal=True):
            if st.button(t("回放代表片段", "Replay representative") + f" #{pat['representative']}"):
                _open(s, "cluster", pat["representative"])
            if pat["outside_example"] and st.button(
                t("复查规则外片段", "Review outside rules") + f" #{pat['outside_example']}"
            ):
                _open(s, "cluster", pat["outside_example"])
    with st.expander(t("发现方法与稳定性", "Method and stability")):
        m = z["method"]
        st.write(
            f"PCA + DBSCAN · {m['fit']:,} / {len(events):,} · min_samples {m['min_samples']} · ε {m['eps'] or '—'}"
        )
        st.caption(
            t(
                "同一目标连续出现漏分即成段。使用位置、点数、召回波动和错分分布，箭头表示相对全部片段的特征差异。固定种子拟合最多 1,536 段，其他按最近核心点归类。Jaccard 为重抽 80% 拟合规模后的最佳重叠度，低值需谨慎。规则外仅指与既有实例规则无时间交集。离群和规则外可重叠，均需复核。",
                "Continuous FN runs on one track. Arrows compare location, size, temporal and confusion features against the cohort. Fit up to 1,536 episodes then assign by nearest core. Jaccard measures best overlap after refitting at 80% sample size. Noise and episodes not overlapping existing object rules may overlap. Verify both.",
            )
        )
    options = [None, "rules", -1] + [v["pattern"] for v in z["patterns"]]
    group = st.selectbox(
        t("筛选片段", "Episodes"),
        options,
        format_func=lambda x: {
            None: t("全部", "All"),
            "rules": t("规则外", "Outside rules"),
            -1: t("离群", "Noise"),
        }.get(x, f"C{x}"),
        key=key + "_filter",
    )
    rows = [
        e
        for e in events
        if group is None or group == e["pattern"] or (group == "rules" and not e["rule_overlap"])
    ]
    if rows:
        chosen = _table(
            rows,
            (
                "rank",
                "pattern",
                "scene",
                "uid",
                "first",
                "last",
                "focus",
                "support",
                "errors",
                "recall",
            ),
            en,
            key + str(group),
        )
        rank = rows[chosen or 0]["rank"]
        with st.container(horizontal=True):
            if st.button(t("回放片段", "Replay") + f" #{rank}"):
                _open(s, "cluster", rank)
            if st.button(t("匹配成功样本", "Find controls") + f" #{rank}"):
                diagnostics.remember(
                    s, "attribute", diagnostics.compute(z["spec"], "attribute", rank=rank, prior=z)
                )
                st.rerun()
    else:
        st.caption(t("没有匹配的片段", "No matches"))
    _download(z, "clusters", t)


def _contrast(s, z, en, t, key):
    a = s.get("attribute")
    if not a:
        return
    title = t("失效帧", "Target")
    rows = [dict(a["anchor"], role=title)] + [
        dict(v, role=f"#{i + 1}") for i, v in enumerate(a["controls"])
    ]
    st.write(
        f"**{z['category']} · #{a['rank']}**　"
        + t("可匹配目标", "Eligible tracks")
        + f" {a['eligible']}　"
        + t("主要错分去向", "Confused with")
        + f" {a['destination'] or '—'}"
    )
    st.caption(
        t(
            "同类其他实例，每个实例最多一帧。召回率 ≥95% 且高于失效帧，点数比 ≤1.5，方位差 ≤30°，距离差上限",
            "One scan per other track. Recall ≥95% and higher than target, size ratio ≤1.5, bearing ±30°, distance ±",
        )
        + f" {a['distance_band']:.1f} m"
    )
    idx = _table(
        rows,
        (
            "role",
            "scene",
            "focus",
            "uid",
            "distance",
            "support",
            "recall",
            "vertical_span",
            "horizontal_span",
            "neighbor_ratio",
            "context_share",
        ),
        en,
        key + "_matches_" + str(a["rank"]),
    )
    if st.button(t("打开所选样本", "Replay selected") + " · " + rows[idx or 0]["role"]):
        _open(s, "attribute" if idx else "cluster", idx or a["rank"])
    st.markdown(t("**排查线索**", "**Diagnostic leads**"))
    if not a["hypotheses"]:
        st.info(
            t("有效对照不足 3 个，暂不归因。", "Fewer than three controls.")
            if a["status"] == "insufficient"
            else t(
                "没有足够大的可观察差异，当前证据无法解释漏分。",
                "No sufficiently large observed contrast.",
            )
        )
    for h in a["hypotheses"]:
        k = h["feature"]
        st.write(
            f"**{k.replace('_', ' ') if en else TERMS[k]}**　{h['value']:.2f} vs {h['median']:.2f}　·　"
            + controls.CHECKS[k][int(en)]
        )
    st.caption(
        t(
            "线索中两列数值依次为失效帧与对照中位数。邻域为实例点中心 2 m 内其余有效点。少于 5 点不估计跨度。差异属于观察性证据，不能证明因果。",
            "Compared against control medians. Neighbors are other valid points within 2 m. Spans require five points. Associations only.",
        )
    )
    _download(dict(spec=z["spec"], event=z["events"][a["rank"] - 1], **a), "controls", t)


def _regression(s, r, en, t, key):
    spec = r.spec
    models = [v for v in catalog.registry(spec["dataset"]) if v != spec["model"]]
    if not models:
        st.info(t("需要另一份预测归档。", "A second archive is required."))
        return
    prev = s.get("regression", {}).get("candidate")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        other = st.selectbox(
            t("候选版本 B", "Candidate B"),
            models,
            index=models.index(prev) if prev in models else 0,
            format_func=model_label,
            key=key + "_candidate",
        )
        raw = not public_site() and st.checkbox(t("重读原始点云", "Verify raw scans"), value=False)
        run = st.button(t("运行回归", "Run regression"), type="primary")
    st.caption(
        t("参考版本 A", "Reference A")
        + "　"
        + model_label(spec["model"])
        + " → "
        + model_label(other)
        + t(
            "　·　全部类别，按顶部范围逐帧配对。实例条件仅筛选事件。",
            " · All classes in scope. Instance conditions apply to events only.",
        )
    )
    if run:
        bar = st.progress(0)
        try:
            data = diagnostics.compute(
                spec,
                "regression",
                candidate=other,
                verify_raw=raw,
                progress=lambda i, n: bar.progress(i / n, text=f"{i:,} / {n:,}"),
            )
            s.update(data)
        finally:
            bar.empty()
    z = s.get("regression")
    if not z or z["candidate"] != other:
        return
    if not z["complete"]:
        st.warning(t("存在未配对帧，仅报告交集。", "Incomplete pairing. Intersection only."))
        with st.expander(t("未配对帧", "Unpaired scans")):
            st.dataframe(z["missing"], hide_index=True)
    source = (
        t("配对索引", "Paired snapshots")
        if z["paired_revision"]
        else t("原始数据校验", "Raw verification")
    )
    st.caption(
        f"{source}　·　{z['matched']:,} / {z['expected']:,} "
        + t("帧", "scans")
        + f"　·　{z['points']:,} "
        + t("有效点", "valid points")
    )
    if not z["points"]:
        return
    delta = z["delta_miou"]
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Δ mIoU", t("修复点", "Fixed"), t("新增点", "New errors"), t("仍错点", "Still wrong")],
        [f"{delta:+.2f} pp", *[f"{z[k]:,}" for k in ("corrected", "new", "both_wrong")]],
    ):
        col.metric(label, value)
    ci = z["paired_ci95"]
    ci_text = "—" if ci is None else f"[{ci[0]:+.2f}, {ci[1]:+.2f}] pp"
    st.caption(
        f"mIoU　{z['a']['miou']:.2f}% → {z['b']['miou']:.2f}%　·　"
        + t("共同有效类别 Δ 的配对自助法 95% 区间", "Shared-class paired bootstrap 95% CI")
        + " "
        + ci_text
        + f" · {z['units']} × "
        + (
            t("100 帧分块，仅作序列内描述", "100 scans, within-sequence only")
            if z["unit"] == "100 scans"
            else t("场景", "scene")
        )
    )
    if delta > 0 and z["net_new"] > 0:
        st.write(
            t(
                f"平均 IoU 上升，但总错误点增加 {z['net_new']:,}。建议先查净增最多的类别。",
                f"Mean IoU improved while errors increased by {z['net_new']:,}. Check classes with the largest net increase.",
            )
        )
    by_delta = sorted(
        (v for v in z["rows"] if v["delta"]["iou"] is not None), key=lambda v: v["delta"]["iou"]
    )
    if by_delta:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=[v["category"] for v in by_delta],
                x=[v["delta"]["iou"] for v in by_delta],
                marker_color=["#b6744a" if v["delta"]["iou"] < 0 else COLOR[0] for v in by_delta],
                orientation="h",
                hovertemplate="%{y} · %{x:+.2f} pp<extra></extra>",
            )
        )
        fig.update_layout(
            height=max(170, 20 * len(by_delta) + 48),
            margin=dict(l=10, r=18, t=8, b=5),
            xaxis_title="Δ IoU (B − A) · pp",
            yaxis=dict(automargin=True, dtick=1),
        )
        with st.expander(t("各类别提升与退化", "Class gains and regressions")):
            st.plotly_chart(fig, config={"displayModeBar": False})
    with st.expander(t("按类别与混淆去向", "Classes and confusion pairs")):
        rows = [
            dict(v, **{"IoU A": v["a"]["iou"], "IoU B": v["b"]["iou"], "Δ pp": v["delta"]["iou"]})
            for v in z["rows"]
        ]
        _table(
            rows,
            (
                "category",
                "IoU A",
                "IoU B",
                "Δ pp",
                "corrected",
                "new",
                "both_wrong",
                "fp_fixed",
                "fp_new",
            ),
            en,
        )
        _table(z["transitions"], ("truth", "wrong", "corrected", "new", "net_new"), en)
    st.write(t("**低召回事件**", "**Low recall events**") + f"　< {z['threshold']}%")
    st.caption(
        t(
            "同一实例按时间重叠关联。退出低召回仍可有漏分。按净增漏分点降序。",
            "Overlap on one track. Resolved events may have residual FN. Sorted by net FN.",
        )
    )
    st.write("　".join(f"{k if en else STATUS[k]} {v:,}" for k, v in z["event_counts"].items()))
    status = st.selectbox(
        t("事件变化", "Event change"),
        ["all", *z["event_counts"]],
        format_func=lambda x: t("全部", "All")
        if x == "all"
        else f"{x if en else STATUS[x]} · {z['event_counts'][x]:,}",
    )
    events = [
        dict(
            rank=i + 1,
            category=r.names[v["cls"]],
            status=v["status"] if en else STATUS[v["status"]],
            **{
                k: v[k]
                for k in ("scene", "uid", "first", "last", "focus", "old_fn", "new_fn", "net_new")
            },
        )
        for i, v in enumerate(z["events"])
        if status == "all" or v["status"] == status
    ]
    if events:
        idx = _table(
            events,
            (
                "status",
                "category",
                "scene",
                "uid",
                "first",
                "last",
                "focus",
                "old_fn",
                "new_fn",
                "net_new",
            ),
            en,
            key + other + status,
        )
        if st.button(t("回放事件变化", "Replay event changes")):
            _open(s, "regression", events[idx or 0]["rank"])
    st.write(t("**逐帧变化**", "**Frame changes**"))
    idx = _table(
        z["frames"],
        ("scene", "n", "corrected", "new", "both_wrong", "changed_wrong", "net_new"),
        en,
        key + other + "_frames",
    )
    if st.button(t("回放整帧变化", "Replay frame changes")):
        _open(s, "regression_frame", (idx or 0) + 1)
    _download(z, "regression", t)


def render(s, r, en):
    t = lambda zh, eng: eng if en else zh
    spec = r.spec
    ds = spec["dataset"]
    key = "diag_" + fingerprint(spec) + "_" + str(s.get("diagnostic_generation", 0))
    modes = dict(
        cluster=t("模式发现", "Discovery"),
        attribute=t("成功对照与归因", "Matched controls"),
        regression=t("跨版本回归", "Version regression"),
    )
    mode = st.radio(
        t("专项诊断", "Diagnostics"),
        list(modes),
        format_func=modes.get,
        horizontal=True,
        index=list(modes).index(s.get("diagnostic_mode", "cluster")),
        key=key,
        label_visibility="collapsed",
    )
    s["diagnostic_mode"] = mode
    if mode == "regression":
        _regression(s, r, en, t, key)
        return
    z = s.get("cluster")
    options = [n for n in r.names if n in catalog.THINGS[ds]]
    prev = z["category"] if z else ("person" if ds == "semantickitti" else "pedestrian")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        cat = st.selectbox(
            t("实例类别", "Instance class"), options, index=options.index(prev), key=key + "_class"
        )
        minimum = st.number_input(
            t("最少邻域样本", "Minimum samples"),
            3,
            100,
            value=z["min_samples"] if z else 5,
            key=key + "_minimum",
        )
        if mode == "attribute":
            default = (s.get("attribute") or {}).get("rank", 1) if prev == cat else 1
            rank = st.number_input(
                t("漏分片段排名", "Episode rank"), 1, value=default, key=key + "_rank_" + cat
            )
        else:
            rank = None
        submit = st.button(
            t("发现模式", "Find patterns")
            if mode == "cluster"
            else t("匹配对照", "Match controls"),
            type="primary",
        )
    if submit:
        with st.spinner(t("核查实例与点云…", "Checking evidence…")):
            data = diagnostics.compute(spec, mode, cat, rank=rank, minimum=minimum, prior=z)
        diagnostics.remember(s, mode, data)
        st.rerun()
    if not z or cat != z["category"] or minimum != z["min_samples"]:
        st.caption(
            t(
                "按当前评测范围统计全部实例漏分片段，不受错误案例列表分页影响。",
                "Includes all eligible FN episodes in scope, independent of case pagination.",
            )
        )
        return
    if mode == "cluster":
        _pattern_view(s, z, en, t, key)
    elif (s.get("attribute") or {}).get("rank") == rank:
        _contrast(s, z, en, t, key)
    else:
        st.caption(
            t(
                "按漏分点数排序，可在「模式发现」中选择片段。",
                "Ranked by FN count. Choose an episode in Discovery.",
            )
        )
