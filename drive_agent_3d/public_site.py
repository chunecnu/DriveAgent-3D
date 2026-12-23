"""Visitor-facing settings and publishable results for the anonymous website."""
import json
import os
from pathlib import Path
import sqlite3


WAYMO_EVALUATION = Path(__file__).resolve().parents[1] / "assets/public/waymo_evaluation.json"


def public_site():
    return os.getenv("DRIVEAGENT_PUBLIC") == "1"


def chat_enabled():
    if public_site():
        return os.getenv("DRIVEAGENT_PUBLIC_GPT") == "1"
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def require_gpu_run():
    if public_site():
        raise RuntimeError("公开站提供已生成的预测。这个帧段尚需在本机运行推理。 / This window needs a prediction on the workstation.")


def api_notice(default, lang=None):
    if not public_site():
        return default
    from .i18n import language
    return ("Hosted GPT is offline. Local analysis remains available."
            if (lang or language()) == "en" else "站点 GPT 当前已关闭，仍可使用本地分析。")


def public_settings(panel, dataset, en):
    if chat_enabled():
        from .public_gpt import BILLION, MONTHLY_LIMIT, PublicGPTError, month_usage
        cap = MONTHLY_LIMIT // BILLION
        panel.caption(f"US${cap} per calendar month shared by all visitors (Shanghai time)."
                      if en else f"所有访客每个自然月共用 {cap} 美元，按北京时间结算。")
        if panel.open:
            try:
                used, pending = month_usage()
                panel.caption(f"Used ${used/BILLION:.4f} · Reserved ${pending/BILLION:.4f}" if en else
                              f"本月已用 ${used/BILLION:.4f} · 调用预留 ${pending/BILLION:.4f}")
            except (OSError, sqlite3.Error, PublicGPTError):
                panel.caption("Usage temporarily unavailable." if en else "额度账本暂时不可用。")
    else:
        panel.caption(api_notice("", "en" if en else "zh"))
    if dataset == "nuscenes":
        panel.markdown("nuScenes · Motional / Caesar et al. · [Dataset terms](https://www.nuscenes.org/terms-of-use) · "
                       "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)")
    if dataset == "semantickitti":
        panel.markdown("SemanticKITTI · Behley et al. · KITTI · Geiger et al. · "
                       "[Dataset and credits](https://semantic-kitti.org/dataset) · "
                       "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)")


def waymo_results(en):
    import streamlit as st

    # Public results must never fall back to the workstation's raw scans.
    try:
        report = json.loads(WAYMO_EVALUATION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    if not report or not isinstance(report, dict):
        st.info("The published Waymo evaluation is currently unavailable." if en else
                "Waymo 评估汇总暂不可用，可切换到点云回放。")
        return
    from .workspace_layout import scene_metadata, workspace_panels
    visual, assistant = workspace_panels() if chat_enabled() else (st.container(), None)
    with visual:
        st.header("Waymo segmentation results" if en else "Waymo 分割评估")
        st.caption("Validation · 22 classes · full-resolution predictions" if en else "验证集 · 22 类 · 逐点预测")
        selected = st.selectbox("Evaluation window" if en else "评估范围", list(report),
                                format_func=lambda key: report[key]["en" if en else "zh"])
        row = report[selected]
        columns = st.columns(2)
        for column, (model, scores) in zip(columns, row["models"].items()):
            column.metric(model + " · mIoU", f"{scores['miou']:.2f}%")
        names = row["models"]["Baseline"]["per_class"]
        st.dataframe([{"Class" if en else "类别": name, **{
            model: None if scores["per_class"][name] is None else round(scores["per_class"][name], 2)
            for model, scores in row["models"].items()}} for name in names],
            hide_index=True, width="stretch")
        st.caption("Class IoU in percent. The mean uses classes with a nonempty union across the selected scans."
                   if en else "表中为各类别 IoU（%）。mIoU 按所选帧累计交并集，再对并集非零的类别取平均。")
        scene_metadata([("Evaluation window" if en else "评估范围", row["en" if en else "zh"]),
                        *[(f"{name} · mIoU", f"{scores['miou']:.2f}%") for name, scores in row["models"].items()]])
    if assistant is not None:
        from agents import Agent
        from .general_chat import render_general_chat

        def evaluation_agent(view, model):
            return Agent(name="DriveAgent-3D", model=model,
                         instructions="按当前屏幕所选范围的已发布评估回答。数值单位是百分比。"
                                      "用户若问全数据集，请明确所选窗口覆盖的范围。")

        with assistant:
            render_general_chat({"数据源": "Waymo", "评估范围": row["en" if en else "zh"],
                                 "模型指标": row["models"]}, agent_factory=evaluation_agent)
