"""Browse and reopen manually saved source cases."""

import streamlit as st

from ...model_labels import model_label
from ..study import require_access
from .agent import private
from .review import saved


def library(s, r, en):
    t = lambda zh, eng: eng if en else zh
    ds = r.spec["dataset"]
    mem = private()
    rejected = []
    items = {v["key"]: v for v in saved(ds, mem, rejected=rejected)}
    if rejected:
        st.warning(
            t(
                f"案例库中有 {len(rejected)} 项无法读取，已跳过，其他案例可继续查看。",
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
            "保存原帧的受检区域、错误掩码与点序校验值。",
            "Includes saved regions, error masks and point-order checksums.",
        )
    )
    if not items:
        st.info(t("尚未保存案例", "No saved cases yet."))
        return

    def title(key):
        item = items[key]
        v = item["case"]
        return f"{v['scene']} · {v['first']}–{v['last']} · {r.names[v['cls']]} · {model_label(item['spec']['model'])} · {key[:6]} {item['note']}"

    key = st.selectbox(
        t("打开已保存案例", "Open saved case"), list(items), format_func=title
    )
    if st.button(t("回看原案例", "Revisit original")):
        reopen(s, items[key])
        st.rerun()


def reopen(s, entry):
    from .agent import route, select
    from .report import prepare

    spec = entry["spec"]
    ds = spec["dataset"]
    require_access(ds)
    now = prepare(
        ds,
        spec["model"],
        spec["rules"],
        spec["scene"],
        spec["start"],
        spec["end"],
        clips=spec.get("clips"),
    )
    expected = {**spec, "version": now["version"]}
    if "range_policy" not in spec and spec["rules"].get("max_distance"):
        expected["range_policy"] = "upper_exclusive"
    if now != expected:
        raise ValueError("原归档已变化，无法打开原案例 / Reference changed")
    case = entry["case"] if now == spec else {**entry["case"], "id": 0}
    if now != s.get("spec"):
        from .agent import choose
        from .report import report

        with report(now) as report_data:
            choose(ds, report_data, entry.get("filters", {}))
    s.update(spec=now, filters=entry.get("filters", {}), rev=s.get("rev", 0) + 1)
    select(s, entry.get("cursor", -1) if now == spec else -1, case)
    route(ds, "cases")
    return case
