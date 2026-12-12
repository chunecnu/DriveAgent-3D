"""UI and Agent entry points for the same instance replay."""

from dataclasses import fields, replace
from typing import Literal
from uuid import uuid4

import streamlit as st

from .i18n import ui_choice
from agents import function_tool

from .semantickitti import NAMES, ZH
from .semantickitti_errors import class_name
from .semantickitti_review import DEFAULT_PAIR, REVIEW_MODELS, InstanceReview, build_review, resolve_model


def session_review(key="sk_review"):
    """Adopt a comparison retained by Streamlit across a module reload."""
    review = st.session_state.get(key)
    if review is None or (isinstance(review, InstanceReview) and hasattr(review, "evidence")):
        return review
    # Keep the original arrays and measurements. Missing snapshot fields get the
    # dataclass defaults; reading today's predictions would change the baseline.
    stored = {f.name: getattr(review, f.name) for f in fields(InstanceReview) if hasattr(review, f.name)}
    review = InstanceReview(**stored)
    st.session_state[key] = review
    if key == "sk_review" and "sk_review_revision" not in st.session_state:
        st.session_state["sk_review_revision"] = uuid4().hex
    return review


def selected_instance(sequence):
    for key in ("sk_pending_review", "sk_pending_instance", "sk_review", "sk_instance"):
        value = st.session_state.get(key)
        if value is None:
            continue
        if key.endswith("review") and value.sequence == sequence:
            return value.category, value.instance_id, value.anchor
        if key.endswith("instance") and value["sequence"] == sequence:
            return value["category"], value["instance_id"], value["scan_id"]
    return None


def queue_review(review):
    for key in ("sk_pending_classes", "sk_pending_errors", "sk_pending_instance", "sk_pending_nearest"):
        st.session_state.pop(key, None)
    st.session_state["sk_pending_review"] = review


def apply_review(sequence, scans):
    """Move the existing toolbar and player before Streamlit instantiates their widgets."""
    review = st.session_state.pop("sk_pending_review", None)
    if review is None or review.sequence != sequence:
        return
    maximum = min(1000, len(scans) - scans.index(review.anchor))
    size = len(review.rows)
    st.session_state.update({
        "sk_review": review, "sk_review_revision": uuid4().hex,
        "sk_view": "连续多帧" if size > 1 else "单帧",
        f"sk_start_{sequence}": review.anchor,
        f"sk_window_length_{sequence}_{maximum}": size,
        "sk_classes": [], "sk_highlight_mode": "semantic", "sk_error_frame": None,
        "sk_review_next": review.following, f"sk_review_anchor_{sequence}": review.anchor,
        "sk_review_category": "沿用已选实例",
    })
    if len(review.models) == 2 and all(model in REVIEW_MODELS for model in review.models):
        st.session_state["sk_review_a"], st.session_state["sk_review_b"] = review.models
    st.session_state.pop("sk_instance", None)
    st.session_state.pop("sk_nearest", None)


def review_tools(folder, window, sequence_scans):
    @function_tool
    async def follow_semantickitti_instance(
        category: str | None = None, window_position: int | None = None,
        scan_id: int | None = None, following_frames: int | None = None,
        compare: bool = True, model_a: str | None = None, model_b: str | None = None,
        jump_to_max_gap: bool = True,
        instance_id: int | None = None,
    ) -> dict:
        """Lock once and replay the same GT instance, optionally comparing paired semantic models.
        Supply category and a one-based window_position OR native scan_id to lock the nearest
        object in that scan, or supply its known instance_id and category. Omit both to continue the selected instance. following_frames
        excludes the anchor. A/B default to the UI selections. Peak is absolute recall B-A.
        """
        if folder is None:
            return {"error": "当前序列不可用。"}
        locked = selected_instance(folder.name)
        if scan_id is not None and window_position is not None:
            return {"error": "请使用窗口次序或原始扫描号，二者选一。"}
        if window_position is not None:
            if not 1 <= window_position <= len(window):
                return {"error": f"所选窗口有 {len(window)} 帧，窗口次序超出范围。"}
            scan_id = window[window_position - 1]
        try:
            explicit_id = instance_id is not None
            if explicit_id and (category is None or not 1 <= instance_id <= 65535):
                raise ValueError("按 ID 定位时请提供目标类别及 1–65535 的实例编号。")
            if category is None:
                if locked is None:
                    raise ValueError("还没有锁定实例，请指定定位扫描和类别。")
                name, instance_id, previous_anchor = locked
                anchor = previous_anchor if scan_id is None else scan_id
            else:
                name = class_name(category)
                if scan_id is None and len(window) > 1:
                    raise ValueError("请指定定位扫描，‘当前帧’请传提问时播放帧。")
                anchor = window[0] if scan_id is None else scan_id
            models = ()
            if compare:
                models = (resolve_model(model_a, st.session_state.get("sk_review_a", DEFAULT_PAIR[0])),
                          resolve_model(model_b, st.session_state.get("sk_review_b", DEFAULT_PAIR[1])))
            following = st.session_state.get("sk_review_next", 20) if following_frames is None else following_frames
            review = build_review(folder, sequence_scans, anchor, name, instance_id, following, models,
                                  jump_to_max_gap, require_anchor_instance=explicit_id)
        except (OSError, ValueError, IndexError, EOFError) as exc:
            return {"error": str(exc)}
        queue_review(review)
        return review.receipt()

    @function_tool
    async def inspect_semantickitti_instance_review(
        scan_id: int | None = None, jump: bool = False,
        list_frames: Literal["none", "all", "changed", "corrected", "regressed", "missed_a", "missed_b"] = "none",
        offset: int = 0, point_kind: Literal["none", "fixed", "new_misses"] = "none",
        point_offset: int = 0,
    ) -> dict:
        """Get measured recalls, point count, distance and changes for the locked object in a native scan.
        Omit scan_id for the peak. Set jump to seek. For multi-frame questions list all frames,
        changed point assignments or frames with misses for either model; 50 rows per page.
        For exact native point indices in a scan request fixed or new_misses, 100 indices per page.
        """
        review = session_review("sk_pending_review") or session_review()
        if review is None or folder is None or review.sequence != folder.name:
            return {"error": "请先锁定实例并打开连续回放。"}
        scan = scan_id if scan_id is not None else review.focus if review.retest or review.peak is None else review.peak
        if scan not in review.rows:
            return {"error": "该扫描在当前实例回放范围外。"}
        focused = replace(review, focus=scan)
        result = focused.receipt()
        if point_kind != "none":
            if point_offset < 0 or scan not in review.changes:
                return {"error": "该帧需要有效的成对预测，分页起点须大于或等于 0。"}
            indices = review.changes[scan][0 if point_kind == "fixed" else 1]
            result.update(point_kind=point_kind, total_indices=len(indices), point_offset=point_offset,
                          native_point_indices=indices[point_offset:point_offset+100].tolist())
        if list_frames != "none":
            if offset < 0:
                return {"error": "分页起点须大于或等于 0。"}
            rows = list(review.rows.values())
            if list_frames == "changed":
                rows = [r for r in rows if r["corrected"] or r["regressed"]]
            elif list_frames in ("corrected", "regressed"):
                rows = [r for r in rows if r[list_frames]]
            elif list_frames.startswith("missed_"):
                key = "correct_" + list_frames[-1]
                rows = [r for r in rows if r[key] is not None and r[key] < r["points"]]
            result.update(matching_frames=len(rows), offset=offset, measurements=rows[offset:offset+50])
        if jump:
            queue_review(focused)
        return result

    return [follow_semantickitti_instance, inspect_semantickitti_instance_review]


@st.fragment
def review_controls(folder, scans, start):
    locked = selected_instance(folder.name)
    existing = "沿用已选实例"
    categories = ([existing] if locked else []) + list(NAMES[:8])
    state = st.session_state
    if state.get("sk_review_category") not in categories:
        state["sk_review_category"] = categories[0]
    anchor_key = f"sk_review_anchor_{folder.name}"
    state.setdefault(anchor_key, locked[2] if locked else start)
    state.setdefault("sk_review_next", 20)
    state.setdefault("sk_review_b", DEFAULT_PAIR[1])
    with st.expander("连续实例分析"):
        category = ui_choice(st.selectbox, "定位目标", categories, key="sk_review_category",
                                format_func=lambda c: f"{existing} #{locked[1]}" if c == existing
                                else ZH[NAMES.index(c)])
        anchor = st.number_input("定位扫描号", min_value=scans[0], max_value=scans[-1],
                                 step=1, format="%06d", key=anchor_key)
        chosen_id = None
        if category != existing:
            chosen_id = st.number_input("实例 ID", min_value=1, max_value=65535, value=None,
                                        placeholder="留空时选最近的实例", key="sk_review_instance_id")
        following = st.number_input("后续扫描数（另含定位帧）", 0, 999, key="sk_review_next")
        a = ui_choice(st.selectbox, "模型 A", REVIEW_MODELS, key="sk_review_a")
        b = ui_choice(st.selectbox, "模型 B", REVIEW_MODELS, key="sk_review_b")
        compare = st.button("对比并定位最大差异", key="sk_compare_review", type="primary")
        follow = st.button("仅回放该实例", key="sk_follow_review")
        if compare or follow:
            name, instance_id = locked[:2] if category == existing else (category, chosen_id)
            try:
                review = build_review(folder, scans, anchor, name, instance_id, following, (a, b) if compare else (),
                                      require_anchor_instance=chosen_id is not None)
            except (ValueError, OSError, EOFError) as exc:
                st.error(str(exc))
            else:
                queue_review(review)
                st.rerun()
