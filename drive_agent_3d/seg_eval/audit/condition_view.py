"""Manual event filters and label provenance."""

import streamlit as st

from . import conditions


def labels(en):
    return conditions.EN if en else conditions.LABELS


def tag_fields(q, en, environment):
    t = lambda a, b: b if en else a
    choices = environment.choices()
    selected = q.get("tags", [])
    unavailable = [
        labels(en)[k] for k in [*selected, *q.get("any_tags", [])] if k not in choices
    ]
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
    cap = st.number_input(
        t("每帧最多真值点 · 0 不限", "Max GT points per scan · 0 unlimited"),
        0,
        10000000,
        q.get("max_points") or 0,
    )
    return tags, cap or None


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
