"""Interactive tail discovery inside the evaluation tab."""

import streamlit as st

from . import conditions, long_tail


def labels(en):
    return conditions.EN if en else conditions.LABELS


def tag_fields(q, en, limit, environment):
    t = lambda a, b: b if en else a
    choices = environment.choices()
    selected = q.get("tags", [])
    unavailable = [labels(en)[k] for k in [*selected, *q.get("any_tags", [])] if k not in choices]
    if unavailable:
        st.caption(
            t("应用后将移除未标注的条件", "Applying removes untagged filters")
            + " · "
            + " · ".join(unavailable)
        )
    tags = st.multiselect(
        t(
            "场景与观测条件 · 必须同时满足",
            "Scenario and observation filters · match all",
        ),
        choices,
        default=[k for k in selected if k in choices],
        format_func=lambda k: environment.label(k, en),
        placeholder=t(
            "不限条件，可按距离、点数、方向等筛选",
            "Any range, point count, direction…",
        ),
    )
    st.caption(
        t(
            "场景描述按英文整词匹配，覆盖整段场景，不能确认每一帧的环境。人工标签仅覆盖指定帧段。",
            "A whole-word description match is a scene-level clue. Manual labels cover the specified scans.",
        )
        if environment.sources
        else t(
            "当前范围没有环境标注，已隐藏天气、昼夜和路口等条件。留空可查看全部事件。",
            "No environment labels in this range. Weather, lighting and road context are hidden. Leave blank for all events.",
        )
    )
    c, d = st.columns(2)
    cap = c.number_input(
        t("每帧最多真值点 · 0 不限", "Max GT points per scan · 0 unlimited"),
        0,
        10000000,
        q.get("max_points") or 0,
    )
    share = d.number_input(
        t("发现集内同类占比上限 (%)", "Discovery share cap per class (%)"),
        1,
        100,
        limit,
    )
    return tags, cap or None, share


def provenance(data, en):
    t = lambda a, b: b if en else a
    if not data:
        return
    st.caption(
        t(
            f"标签版本 {data['tag_revision']} · {data['frames']:,} 个有效帧中 {data['ego_measured_frames']:,} 帧可估计自车运动。目标运动估计覆盖 {data['motion_estimates']:,} / {data['observations']:,} 个筛选前实例帧。",
            f"Tags {data['tag_revision']} · Ego motion available for {data['ego_measured_frames']:,} / {data['frames']:,} scans. Object motion available for {data['motion_estimates']:,} / {data['observations']:,} pre-filter observations.",
        )
    )
    env = data["environment_sources"]
    if env:
        st.caption(
            "　".join(
                labels(en)[key]
                + " · "
                + "/".join(
                    t("场景描述", "Description")
                    if source == "description"
                    else t("人工", "Manual")
                    for source in sources
                )
                + f" {data['positive_frames'][key]:,}"
                for key, sources in env.items()
            )
        )
    else:
        st.caption(
            t(
                "当前范围无环境正标签。未标注不能视为晴天或白天。",
                "No positive environment tags. Unreported conditions remain unknown.",
            )
        )
    st.caption(
        t(
            "距离取目标中心的水平距离，区间左闭右开。方向按自车坐标划分四个 90° 扇区。运动由连续位姿和中心位移估计，邻车按中心距判断。两者均不能证明遮挡。",
            "Horizontal range uses [lower, upper) intervals. Four 90° sectors are ego-relative. Motion and proximity use poses and centers. Neither establishes occlusion.",
        )
    )


def render(s, r, en):
    t = lambda a, b: b if en else a
    with st.spinner(
        t("按统计单元核对全量实例帧…", "Checking all eligible observations…")
    ):
        data = long_tail.current(s, r)
    z = data["summary"]
    if not z["cohort_observations"]:
        st.info(
            t(
                "没有符合当前条件的目标观测，无法评估长尾组合。请检查类别、场景和帧段。",
                "No matching object observations for discovery. Check the class, scene and scan range.",
            )
        )
        provenance(data["provenance"], en)
        return
    with st.container(border=True):
        for col, k, v in zip(
            st.columns(4),
            [
                t("实例帧", "Observations"),
                t("已检查组合", "Examined"),
                t("长尾候选", "Candidates"),
                t("留出验证通过", "Replicated"),
            ],
            [
                z["cohort_observations"],
                z["combinations"],
                z["candidates"],
                z["replicated"],
            ],
        ):
            col.metric(k, f"{v:,}")
    st.caption(long_tail.split_text(z, en))
    if z["replicated_reversals"]:
        st.caption(
            t(
                f"原检验通过的组合中，有 {z['replicated_reversals']} 项改用同距离对照后差值不再为正。",
                f"{z['replicated_reversals']} replicated gaps are non-positive against range-matched controls.",
            )
        )
    with st.expander(t("查看发现条件和验证方法", "Discovery and validation method")):
        st.write(
            t(
                f"发现集 {z['discovery_units']} 个单元，验证集 {z['validation_units']} 个单元。按类别检索距离与点数、方向和场景的组合。保留发现集中占比不超过 {z['max_share_pct']}% 且全漏率高于同类别其余观测的组合。分母包含正确观测。",
                f"{z['discovery_units']} discovery units · {z['validation_units']} validation units. Cross range with support, sector and context per class. Discovery share ≤ {z['max_share_pct']}%, with higher all-miss rate than the rest of the same class. Correct observations included.",
            )
        )
        st.write(
            t(
                "按发现集样本门槛、全漏率差排序。表内全量统计中的其他观测可能含未知环境。按实例隔离时不做跨场景检验。默认验证集在各单元内配对比较，剔除平局并对所有候选做 Bonferroni 校正，单侧符号检验校正后 p < 0.05 且方向一致才通过。单序列时间块仅供排查。",
                "Ranked by discovery support and excess. The comparison may include unknown conditions. Instance splits are exploratory. Default within-unit sign tests exclude ties and require Bonferroni p < 0.05 plus a positive pooled gap. A single sequence is exploratory.",
            )
        )
        provenance(data["provenance"], en)
    if not data["rows"]:
        st.info(
            t(
                "当前范围没有满足条件的组合。可调整占比或扩大场景范围。",
                "No qualifying combination. Try a wider scope or larger share cap.",
            )
        )
        return
    states = {
        "replicated": t("通过", "Replicated"),
        "instance_holdout": t("实例隔离", "Held-out objects"),
        "single_sequence": t("单序列", "Single sequence"),
        "incomplete": t("覆盖不全", "Incomplete"),
        "insufficient": t("证据不足", "Limited"),
        "exploratory": t("待验证", "Exploratory"),
    }
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(
            t(
                "**长尾组合**　按发现集排序",
                "**Tail combinations**　Ranked on discovery data",
            )
        )
        st.space("stretch")
        choices = list(dict.fromkeys(v["status"] for v in data["rows"]))
        status = st.selectbox(
            t("证据状态", "Evidence status"),
            [None, *choices],
            format_func=lambda k: states.get(k, t("全部证据状态", "All evidence")),
            label_visibility="collapsed",
            width=168,
            key="evidence_" + z["selection_id"],
        )
    visible = [
        (i, v)
        for i, v in enumerate(data["rows"], 1)
        if not status or v["status"] == status
    ]
    st.caption(
        t(
            "全漏率按实例帧计算。差值为该组合减去同类其余观测，单位为百分点。选择一行查看对应事件。",
            "All-miss rate per observation. Gap vs rest of class in percentage points. Select a row to inspect events.",
        )
    )
    names = labels(en)
    rows = [
        dict(
            rank=i,
            category=v["category"],
            conditions=" · ".join(names[k] for k in v["conditions"].split(",")),
            freq=v["observations"],
            missed=v["all_missed"],
            rate=v["miss_rate"],
            gap=v["gap_pp"],
            validation=v["validation_gap_pp"],
            result=states[v["status"]],
            adjusted=v["adjusted_p"],
        )
        for i, v in visible
    ]
    num = st.column_config.NumberColumn
    pick = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=min(370, 38 + 35 * len(rows)),
        key="tail_" + z["selection_id"] + str(status),
        on_select="rerun",
        selection_mode="single-row",
        column_config=dict(
            rank=num("#", width=42),
            category=t("类别", "Class"),
            conditions=t("组合", "Conditions"),
            freq=t("实例帧", "Obs."),
            missed=t("全漏", "Misses"),
            rate=num(t("全漏率", "Rate"), format="%.1f%%"),
            gap=num(t("总差值", "Gap"), format="%+.1f"),
            validation=num(t("验证差值", "Holdout"), format="%+.1f"),
            result=t("证据", "Evidence"),
            adjusted=num(t("校正 p", "Adj. p"), format="%.4g"),
        ),
    )
    i = pick.selection.rows[0] if pick.selection.rows else 0
    rank, item = visible[i]
    st.caption(
        t("留出组全漏率差值（百分点） · ", "Holdout all-miss gaps · ")
        + long_tail.control_text(item, en)
    )
    st.caption(
        t(
            "括号内为可匹配的组合观测数 / 对照观测数。同点数按匹配档的组合观测数加权。— 表示无法对照。仅作描述，不参与显著性判定。",
            "Matched candidate / control observations in parentheses. Point bins weighted by matched candidate counts. — No comparison. Descriptive only.",
        )
    )
    v = rows[i]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(
            f"**#{rank}　{v['category']}**　{v['conditions']}　·　{v['missed']:,} / {v['freq']:,}",
            width="content",
        )
        st.space("stretch")
        if st.button(t("查看全漏事件", "See missed events"), type="primary"):
            long_tail.choose(s, r, item["combination_id"])
            st.rerun()
