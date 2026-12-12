"""Interactive scan window. Only counters and frame addresses leave the archive."""

from pathlib import Path
import sqlite3

import streamlit as st

from ..metrics import scores
from .catalog import array, opened
from .report import frame_source

ROOT = Path(__file__).parent
curve = st.components.v2.component(
    "audit_frame_curve",
    html=(ROOT / "frame_curve.html").read_text(encoding="utf-8"),
    css=(ROOT / "frame_curve.css").read_text(encoding="utf-8"),
    js=(ROOT / "frame_curve.js").read_text(encoding="utf-8"),
)
METRICS = ("recall", "iou", "precision", "f1")


def timeline(spec, clips, k, size):
    """One compact series and an exact playlist-to-native address map."""
    data, addresses, spans = [], [], []
    multi = len(clips) > 1
    allowed = {name: (lo, hi) for name, lo, hi in spec.get("clips", [])}
    with opened(spec["dataset"], spec["model"], spec["revision"]) as (db, _):
        for scene, a, b in clips:
            if spec["scene"] is not None and scene != spec["scene"]:
                raise ValueError("Scene outside the evaluation scope")
            if allowed and (scene not in allowed or a < allowed[scene][0] or b > allowed[scene][1]):
                raise ValueError("Scene outside the evaluation clips")
            if spec["start"] is not None and (a < spec["start"] or b > spec["end"]):
                raise ValueError("Range outside the evaluation scope")
            part = {**spec, "scene": scene, "start": a, "end": b, "clips": None}
            begin = len(data)
            for _, n, _, status, _, buf, _, _ in frame_source(db, part):
                position = len(data) + 1 if multi else n
                addresses.append((scene, n))
                if status != "ok":
                    data.append([position, None, None, None])
                    continue
                h = array(buf, -1, size, size)[:7]
                data.append(
                    [position, int(h[:, k, :].sum()), int(h[:, :, k].sum()), int(h[:, k, k].sum())]
                )
            if len(data) > begin:
                spans.append([data[begin][0], data[-1][0], scene, addresses[begin][1]])
    return data, addresses, spans


def counts(spec, scene, k, size):
    bounds = {name: (a, b) for name, a, b in spec.get("clips", [])}
    lo, hi = bounds.get(scene, (spec["start"], spec["end"]))
    data, _, _ = timeline(spec, [(scene, lo, hi)], k, size)
    return iter(data)


def selected_clips(addresses):
    clips = []
    for scene, n in addresses:
        if not clips or scene != clips[-1][0]:
            clips.append([scene, n, n])
        else:
            clips[-1][-1] = n
    return clips


def select_scenes(s, r, column, en):
    from ...scene_playlist import pick_scenes, scene_title

    t = lambda zh, eng: eng if en else zh
    ds = r.spec["dataset"]
    windows = {
        name: (a, b)
        for name, a, b in r.db.execute(
            "SELECT scene,MIN(n),MAX(n) FROM frame_stats GROUP BY scene ORDER BY scene"
        )
    }
    names = [clip[0] for clip in r.spec.get("clips", [])] or list(windows)
    if not names:
        st.info(t("当前范围没有帧。", "No scans in scope."))
        return []
    if ds == "semantickitti":
        column.selectbox(t("场景", "Scene"), names, key="audit_curve_scene")
        return [(names[0], *windows[names[0]])]
    pref = s.setdefault("frame_selection", {})
    key = "audit_scope_mode_" + ds
    labels = {
        "one": t("单个场景", "Single scene"),
        "all": t("全部场景", "All scenes"),
        "some": t("自选场景", "Selected scenes"),
    }
    options = list(labels)
    default = pref.get("mode", "all")
    mode = column.selectbox(
        t("场景范围", "Scene scope"),
        options,
        format_func=labels.get,
        key=key,
        index=options.index(default),
    )
    pref["mode"] = mode
    selected = names
    if mode == "one":
        last = pref.get("last")
        last = st.selectbox(
            t("场景", "Scene"),
            names,
            key="audit_curve_scene_" + ds,
            format_func=scene_title,
            index=names.index(last) if last in names else 0,
        )
        selected = [last]
        pref["last"] = last
    if mode == "some":
        previous = [n for n in pref.get("custom", []) if n in windows]
        selected = pick_scenes(names, "audit_custom_" + ds, en, previous or names[:2])
        pref["custom"] = selected
    if r.spec.get("clips") or r.spec["scene"]:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(t("当前仅浏览已应用的评测范围。", "Browsing the applied evaluation scope."))
            if st.button(t("恢复完整验证集", "Restore full validation"), key="audit_curve_restore"):
                from .dialogs import apply

                apply(s, r.spec["rules"], None, None, None, s["filters"], tab="groups")
    return [(name, *windows[name]) for name in selected]


def interval(value, low, high):
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(v) is int for v in value)
        and low <= value[0] <= value[1] <= high
    ):
        return tuple(value)
    return low, high


def rows(data, a, b, name):
    for n, gt, pred, tp in data:
        if a <= n <= b:
            fields = scores(tp, gt, pred) if gt is not None else dict.fromkeys(scores(0, 0, 0))
            yield dict(n=n, category=name, gt=gt, predicted=pred, **fields)


def display(s, r, clips, k, en):
    """Brush locally; commit a view change on release, not on every pointer move."""
    t = lambda zh, eng: eng if en else zh
    cat = r.names[k]
    spec = r.spec
    scope = (spec["dataset"], spec["revision"], spec["model"], tuple(clips))
    # Keep one compact series per session. report() verifies permissions and revision on every rerun.
    cache = st.session_state.get("_audit_curve_data")
    if not cache or cache[0] != (scope, k):
        cache = ((scope, k), timeline(spec, clips, k, len(r.names)))
        st.session_state["_audit_curve_data"] = cache
    data, addresses, spans = cache[1]
    multi = len(spans) > 1
    if not data:
        st.info(t("所选范围没有帧。", "No scans in this range."))
        return
    low, high = data[0][0], data[-1][0]
    view = s.get("curve_view", {})
    if view.get("scope") != scope:
        view = {}
    key = f"audit_curve_{hash(scope)}"
    state = st.session_state.get(key, {})
    a, b = interval(state.get("window", view.get("window")), low, high)
    current = state.get("metric", view.get("metric", "recall"))
    if current not in METRICS:
        current = "recall"
    result = curve(
        key=key,
        data=dict(
            rows=data,
            scenes=spans if multi else [],
            native=[n for _, n in addresses] if multi else [],
            window=[a, b],
            metric=current,
            en=en,
            dark=st.session_state.get("ui_tone") == "dark",
        ),
        default=dict(window=[a, b], metric=current),
        on_window_change=lambda: None,
        on_metric_change=lambda: None,
        on_inspect_change=lambda: None,
    )
    a, b = interval(result.window, low, high)
    current = result.metric if result.metric in METRICS else "recall"
    visible = addresses[a - low : b - low + 1] if multi else addresses
    windows = selected_clips(visible) if multi else [[clips[0][0], a, b]]
    s["curve_view"] = dict(
        scope=scope,
        window=[a, b],
        metric=current,
        first=windows[0][:2],
        last=[windows[-1][0], windows[-1][2]],
        scene_count=len(windows),
    )
    records = list(rows(data, a, b, cat))
    if multi:
        for row, (name, n) in zip(records, visible, strict=True):
            row.update(position=row["n"], scene=name, n=n)
    valid = sum(row["gt"] is not None for row in records)
    caption = t(f"逐帧明细　{a}–{b} 帧", f"Frame details　{a}–{b}")
    if multi:
        caption = t(
            f"连播序号　{a}–{b} · {len(windows)} 个场景",
            f"Playlist　{a}–{b} · {len(windows)} scenes",
        )
    scene, start, end = windows[0]
    same = (
        windows == spec.get("clips")
        or (
            len(windows) == 1
            and spec["scene"] == scene
            and (spec["start"], spec["end"]) == (start, end)
        )
        or (spec["scene"] is None and not spec.get("clips") and len(records) == r.info["expected"])
    )
    with st.container(key="audit_frame_details", horizontal=True, vertical_alignment="center"):
        st.markdown("**" + caption + "**")
        st.caption(
            t(
                f"预测可用 {valid:,} / {b - a + 1:,} 帧",
                f"{valid:,} / {b - a + 1:,} predictions available",
            )
        )
        st.space("stretch")
        if not same and st.button(
            t("应用到评测与导出", "Apply to evaluation & export"),
            key="audit_use_curve",
            disabled=not valid,
            help=t(
                "当前帧段只用于曲线和明细。点击后，评测、案例和导出都将限定在这段内。",
                "The chart window is local. Apply to restrict scores, cases and reports to it.",
            ),
        ):
            from .dialogs import apply

            try:
                if len(windows) == 1:
                    apply(s, spec["rules"], scene, start, end, s["filters"], tab="groups")
                else:
                    apply(
                        s,
                        spec["rules"],
                        None,
                        None,
                        None,
                        s["filters"],
                        tab="groups",
                        clips=windows,
                    )
            except (ValueError, OSError, sqlite3.Error):
                st.error(
                    t(
                        "无法应用当前范围，请核对帧号和归档。",
                        "Check the interval and prediction archive.",
                    )
                )
    if not valid:
        st.info(t("这段没有可用的预测结果。", "No valid predictions in this window."))
        return

    config = {
        "n": st.column_config.NumberColumn(t("帧号", "Frame"), format="%d", pinned=True),
        "category": t("类别", "Class"),
        "gt": t("真值点", "GT"),
        "predicted": t("预测点", "Predicted"),
        "fn": t("漏分", "FN"),
        "fp": t("误报", "FP"),
        "tp": t("命中", "TP"),
        "union": t("并集", "Union"),
    }
    for field, name in zip(METRICS, (t("召回率", "Recall"), "IoU", t("精确率", "Precision"), "F1")):
        config[field] = st.column_config.NumberColumn(name, format="%.2f%%")
    columns = [
        "n",
        current,
        "gt",
        "fn",
        "fp",
        "tp",
        *[m for m in METRICS if m != current],
        "predicted",
        "union",
        "category",
    ]
    if multi:
        config["position"] = st.column_config.NumberColumn(
            t("序号", "Index"), format="%d", pinned=True, width="small"
        )
        config["n"] = st.column_config.NumberColumn(
            t("原始帧", "Native ID"), format="%d", width="small"
        )
        config["scene"] = st.column_config.TextColumn(
            t("场景", "Scene"), width=145 if spec["dataset"] == "waymo" else 110
        )
        columns[:0] = ["position", "scene"]
    selected = st.dataframe(
        records,
        column_config=config,
        column_order=columns,
        placeholder="—",
        hide_index=True,
        width="stretch",
        height=min(364, len(records) * 35 + 40),
        on_select="rerun",
        selection_mode="single-row",
        key=f"{key}_table_{k}_{a}_{b}_{current}",
    )
    identity = "position" if multi else "n"
    n = result.inspect
    if n is None and selected.selection.rows:
        idx = selected.selection.rows[0]
        if 0 <= idx < len(records):
            n = records[idx][identity]
    if type(n) is int and a <= n <= b:
        row = next((row for row in records if row[identity] == n), None)
        if row is not None and row["gt"] is not None:
            return row, current, row.get("scene", scene)
        st.info(t("该帧缺少有效预测。", "Missing predictions for this scan."))
