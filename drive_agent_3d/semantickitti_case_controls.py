"""Case library controls shared by the SemanticKITTI viewer and the platform Agent."""

from typing import Literal
from zipfile import BadZipFile

from agents import function_tool
from agents.agent import ToolsToFinalOutputResult
import streamlit as st

from .model_labels import model_label
from .i18n import ui_choice

from .semantickitti import MODELS, NAMES, ZH, sequence_root
from .i18n import language, tr
from .semantickitti_cases import list_cases, load_case, retest_checkpoints, save_case
from .semantickitti_review import GPU_PREFIX, resolve_model
from .semantickitti_review_controls import queue_review, session_review

CASE_ERRORS = (ValueError, OSError, RuntimeError, EOFError, BadZipFile)
CASE_GUIDANCE = (
    "SemanticKITTI 持久化案例用 list_semantickitti_cases、save_semantickitti_case 和 open_semantickitti_case。"
    "要求复测时 action=retest，传入用户指定或界面选择的新模型；旧模型默认保存时的 B，也可选 A。"
    "要求使用权重推理时选列表中 GPU 或本机权重项，归档项表示逐点预测文件。"
    "打开或复测的工具会切到对应数据源、序列、实例和帧，不需要再导航。对话中的已有案例可传编号。"
    "复测回复给出实际参考版本、有效帧、旧漏分、修复数及比例、仍漏数、新增漏分及其错分去向。"
    "计数单位为各扫描的原始标注点观测。缺测排除。"
)


def title(case):
    category = ZH[NAMES.index(case["category"])]
    return (f'{case["sequence"]} · {category} #{case["instance_id"]} · '
            f'{case["first"]:06d}–{case["last"]:06d} · {case["case_id"][-6:]}')


def queue_case(review):
    queue_review(review)
    st.session_state["sk_case_route"] = review.case_id
    st.session_state["sk_last_case"] = review.case_id


def route_saved_case():
    """Consume a UI/Agent request or a first visit to a saved-case URL before rendering widgets."""
    routed = st.session_state.pop("sk_case_route", None)
    if routed:
        st.session_state["dataset_choice"] = "semantickitti"
        st.query_params.update(dataset="semantickitti", case=routed)
        st.session_state["sk_case_link_seen"] = st.session_state["sk_select_saved"] = routed
        return
    key = st.query_params.get("case")
    if key and st.query_params.get("dataset") == "semantickitti" and key != st.session_state.get("sk_case_link_seen"):
        st.session_state["sk_case_link_seen"] = key
        try:
            review = load_case(sequence_root(), key)
        except CASE_ERRORS as exc:
            st.warning(f"无法打开保存的案例 · {exc}")
        else:
            queue_review(review)
            st.session_state["dataset_choice"] = "semantickitti"
            st.session_state["sk_last_case"] = st.session_state["sk_select_saved"] = key


def models_for_retest():
    return [*MODELS, *retest_checkpoints()]


def model_title(name):
    if name in MODELS:
        return "归档预测 · " + name
    return name.replace(GPU_PREFIX, "本机推理 · ", 1)


def resolve_candidate(name):
    models = models_for_retest()
    if name in (None, "新权重", "所选权重", "当前复测模型"):
        name = st.session_state.get("sk_retest_model")
    if name:
        name = name.removeprefix("归档预测 · ").replace("本机推理 · ", GPU_PREFIX, 1)
    if name in models:
        return name
    if not name:
        raise ValueError("请指定复测用的预测模型或本机权重。")
    matches = [model for model in models if model.casefold().endswith("/" + name.removesuffix(".pth").casefold())]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("多个权重使用这个名字，请提供含配置模板的完整名称。")
    selected = st.session_state.get("sk_retest_model")
    return resolve_model(name, selected if selected in MODELS else tuple(MODELS)[1])


def measured_case_reply(context, tool_results, *, lang=None):
    """Use the same committed measurements for the chat receipt and the replay."""
    for result in tool_results:
        data = result.output
        if result.tool.name != "open_semantickitti_case" or not isinstance(data, dict) or not data.get("retest"):
            continue
        stats, row = data["retest"], data["focused"]
        if (lang or language()) == "en":
            percent = stats["repair_percent"]
            rate = f" ({percent:.2f}%)" if percent is not None else ""
            destinations = ", ".join(f"{name}: {count:,}" for name, count in stats["newly_missed_as"].items())
            focus = (f"Repaired {row['corrected']:,} points and newly missed {row['regressed']:,}."
                     if row["corrected"] is not None else tr(row["status"], "en"))
            lines = [
                f"Retested {data['category']} **#{data['instance_id']}** in sequence {data['sequence']}, "
                f"scans `{data['first']:06d}–{data['last']:06d}`. "
                f"{tr(data['models'][0], 'en')} → {tr(stats['candidate'], 'en')} ({tr(stats['source'], 'en')}).",
                f"Compared {stats['comparable_frames']}/{data['frames']} frames covering "
                f"{stats['comparable_points']:,} instance-point observations. "
                f"Previously missed: **{stats['previous_missed']:,}**. Repaired: **{stats['fixed']:,}{rate}**. "
                f"Still missed: {stats['still_missed']:,}. Newly missed: **{stats['newly_missed']:,}**."
                + (f" Predicted classes for new misses: {destinations}." if destinations else ""),
                f"Focused scan `{row['scan']:06d}`. {focus} Green marks repaired points and orange marks new misses.",
            ]
            return ToolsToFinalOutputResult(is_final_output=True, final_output="\n\n".join(lines))
        label = ZH[NAMES.index(data["category"])]
        percent = stats["repair_percent"]
        rate = f"（{percent:.2f}%）" if percent is not None else ""
        destinations = "、".join(f"{ZH[NAMES.index(c)]} {v:,} 点" for c,v in stats["newly_missed_as"].items())
        lines = [
            f"已复测序列 {data['sequence']} 的{label} **#{data['instance_id']}**，"
            f"扫描 `{data['first']:06d}–{data['last']:06d}`。{data['models'][0]} → "
            f"{stats['candidate']}（{stats['source']}）。",
            f"可比 {stats['comparable_frames']}/{data['frames']} 帧，共 {stats['comparable_points']:,} 个实例点观测。"
            f"旧漏分 **{stats['previous_missed']:,} 点**，修复 **{stats['fixed']:,} 点{rate}**，"
            f"仍漏 {stats['still_missed']:,} 点。另有 **{stats['newly_missed']:,} 个新增漏分点**。"
            + (f"新增漏分被预测为{destinations}。" if destinations else ""),
            f"已定位扫描 `{row['scan']:06d}`。"
            + (f"该帧修复 {row['corrected']} 点，新增漏分 {row['regressed']} 点。" if row['corrected'] is not None else row['status'] + "。")
            + "绿色为已修复点，橙色为新增漏分点。",
        ]
        return ToolsToFinalOutputResult(is_final_output=True, final_output="\n\n".join(lines))
    return ToolsToFinalOutputResult(is_final_output=False)


def case_tools(page, prompt=""):
    archive_requested = any(word in prompt.casefold() for word in ("归档预测", "归档结果", "已有预测", "存档预测", "archived", "archive predictions"))
    gpu_requested = any(word in prompt.casefold() for word in ("gpu", "本机推理", "新权重", ".pth", "local inference", "local weights"))

    @function_tool
    async def list_semantickitti_cases(sequence: str | None = None) -> dict:
        """List persistent instance cases with their immutable IDs, original model pair and available retest models."""
        try:
            return dict(cases=list_cases(sequence), retest_models=[model_title(m) for m in models_for_retest()],
                        last_case=st.session_state.get("sk_last_case"))
        except CASE_ERRORS as exc:
            return {"error": str(exc)}

    @function_tool
    async def save_semantickitti_case() -> dict:
        """Persist the currently displayed or just requested SemanticKITTI two-model review and original point predictions."""
        if (page or {}).get("数据源") != "SemanticKITTI":
            return {"error": "请在 SemanticKITTI 连续实例对比中保存当前案例。"}
        review = session_review("sk_pending_review") or session_review()
        if review is None:
            return {"error": "请先打开目标实例的双模型对比。"}
        try:
            key = save_case(review)
        except CASE_ERRORS as exc:
            return {"error": str(exc)}
        st.session_state["sk_last_case"] = key
        st.session_state["sk_select_saved"] = key
        return {**review.receipt(), "case_id": key, "saved": True}

    @function_tool
    async def open_semantickitti_case(
        action: Literal["open", "retest"], case_id: str | None = None,
        new_model: str | None = None, reference: Literal["A", "B"] | None = None,
        focus_scan: int | None = None,
    ) -> dict:
        """Open a frozen original or retest the same case against saved A or B. Reads archived predictions
        or runs missing scans with the selected installed GPU checkpoint. Navigates and highlights exact point rows.
        Pass focus_scan for an explicitly requested native scan. Otherwise retest seeks the most new misses."""
        key = case_id or st.session_state.get("sk_last_case")
        if not key:
            return {"error": "请先查询案例库并指定案例编号。"}
        side = reference or st.session_state.get("sk_case_reference", "B")
        try:
            candidate = resolve_candidate(new_model) if action == "retest" else None
            if candidate and archive_requested != gpu_requested:
                # An explicit prediction source in the user's request takes precedence over
                # a similarly named tool argument. Only map identical model architectures.
                catalog = list(MODELS) if archive_requested else list(retest_checkpoints())
                if candidate not in catalog:
                    family, _, epoch = candidate.removeprefix(GPU_PREFIX).partition(" · epoch ")
                    matches = []
                    for model in catalog:
                        other, _, other_epoch = model.removeprefix(GPU_PREFIX).partition(" · epoch ")
                        if other == family and (not epoch or not other_epoch or epoch == other_epoch):
                            matches.append(model)
                    if len(matches) != 1:
                        return {"error": "用户指定的预测来源没有该模型，请核对模型及来源。"}
                    candidate = matches[0]
            review = load_case(sequence_root(), key, candidate=candidate, reference=side)
            if focus_scan is not None:
                if focus_scan not in review.rows:
                    return {"error": "指定的扫描号不在保存的案例帧段中。"}
                review.focus = focus_scan
        except CASE_ERRORS as exc:
            return {"error": str(exc)}
        queue_case(review)
        return review.receipt()

    return [list_semantickitti_cases, save_semantickitti_case, open_semantickitti_case]


@st.fragment
def case_library(root, review):
    if review and len(review.models) == 2 and not review.retest:
        if not review.evidence:
            st.caption("这次对比来自旧会话。要保存逐点快照，请在「连续实例分析」中重新对比一次。")
        if st.button("保存当前案例", key="sk_save_case", disabled=not review.evidence):
            try:
                key = save_case(review)
            except CASE_ERRORS as exc:
                st.error(str(exc))
            else:
                st.session_state["sk_last_case"] = st.session_state["sk_select_saved"] = key
                st.success(f"已保存案例 {key}")
    with st.expander("已保存案例与复测"):
        try:
            cases = {c["case_id"]: c for c in list_cases()}
        except CASE_ERRORS as exc:
            st.error(str(exc))
            return
        if not cases:
            st.caption("打开连续实例双模型对比后，点击「保存当前案例」。")
            return
        pending = st.session_state.pop("sk_select_saved", None)
        if pending in cases:
            st.session_state["sk_case_picker"] = pending
        key = ui_choice(st.selectbox, "已保存案例", list(cases), format_func=lambda k: title(cases[k]), key="sk_case_picker")
        case = cases[key]
        st.caption(f'保存时 A · {model_label(case["models"][0])}　 B · {model_label(case["models"][1])}')
        left, right = st.columns([1, 2])
        side = ui_choice(left.selectbox, "对照快照", ["B", "A"], key="sk_case_reference")
        model = ui_choice(right.selectbox, "复测模型或权重", models_for_retest(), index=None, format_func=model_title,
                                placeholder="选择归档预测或 GPU 权重", key="sk_retest_model")
        open_col, run_col = st.columns(2)
        opening = open_col.button("打开原始案例", key="sk_open_case")
        rerun = run_col.button("复测并高亮", key="sk_run_case", type="primary", disabled=model is None)
        if opening or rerun:
            try:
                with st.spinner("正在复测案例…" if rerun else "正在打开快照…"):
                    result = load_case(root, key, candidate=model if rerun else None, reference=side)
            except CASE_ERRORS as exc:
                st.error(str(exc))
            else:
                queue_case(result)
                st.rerun()
