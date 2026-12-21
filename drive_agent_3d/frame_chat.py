"""Frame-scoped chat history and the handoff from a completed tool call to the view."""

import asyncio
import logging
import sqlite3
from time import monotonic

import streamlit as st

from .model_labels import model_label
from . import APP_NAME
from .public_gpt import PublicGPTError
from .public_site import chat_enabled
from .chat_layout import show_messages, show_tool_log
from .chat_markdown import assistant_markdown

from .segmentation_diagnosis import activate
from .frame_agent import FrameAnalysis, build_frame_agent
from .scene_agent import reply_preferences, run_turn
from .i18n import tr

logger = logging.getLogger(__name__)


def conversation():
    return st.session_state.setdefault("driveagent_messages", [])


def frame_chat(context_key):
    state = st.session_state.get("nuscenes_chat")
    if state is None or state["context_key"] != context_key:
        state = {"context_key": context_key, "messages": [], "events": [], "pending": None}
        st.session_state.nuscenes_chat = state
    state["messages"] = conversation()
    return state


class ChatProgress:
    def __init__(self, lang):
        self.en = lang == "en"
        self.started = monotonic()
        self.last_write = 0
        self.previous_label = None
        self.text = ""
        self.draft = None
        self.slot = st.empty()
        with self.slot.container():
            self.status = st.status(
                "Question received" if self.en else "已收到问题", expanded=False
            )
            self.preview = st.empty()

    def label(self, zh, en):
        label = en if self.en else zh
        if label != self.previous_label:
            elapsed = int(monotonic() - self.started)
            self.status.update(label=f"{label} · {elapsed} s" if elapsed else label)
            self.previous_label = label

    def __call__(self, stage, detail=None):
        if stage == "text":
            self.label("正在输出回复", "Writing the reply")
            self.text += detail
            now = monotonic()
            if now - self.last_write >= 0.12:
                if self.draft is None:
                    with self.preview.container(height=220, border=False, autoscroll=True):
                        self.draft = st.empty()
                self.draft.markdown(assistant_markdown(self.text, streaming=True))
                self.last_write = now
            return
        if self.text:
            # If the model continues to a tool call, its preliminary text is superseded.
            self.preview.empty()
            self.text, self.draft, self.last_write = "", None, 0
        if stage == "collecting":
            if detail in ("motion_frame", "motion_evidence"):
                self.label("正在核对当前帧与相邻帧", "Checking the current and adjacent frames")
            elif detail == "motion_speeds":
                self.label("正在统计各速度区间", "Calculating speed-band statistics")
            else:
                self.label("正在查询本地评测数据", "Looking up local evaluation data")
        elif stage == "replying":
            self.label("正在整理分析结果", "Preparing the analysis")
        else:
            self.label("正在理解问题", "Reading the question")


def complete_chat_turn(state, prompt, analysis, agent_factory, *, context=None, progress=None, model_audit=False):
    from agents.exceptions import AgentsException
    from openai import APIConnectionError, APITimeoutError, OpenAIError

    page = {"页面": st.session_state.get("active_workspace", "通用对话")}
    page.update(context or getattr(analysis, "context", {}))
    reply_lang, command = reply_preferences(prompt)
    state["messages"].append({"role": "user", "content": prompt, "page": page})
    from .seg_eval.commands import handle
    from .seg_eval.receipts import begin, attach
    begin()
    local_evaluation = None if model_audit else handle(command, page, state["messages"], reply_lang)
    if local_evaluation is not None:
        state["messages"].append(local_evaluation)
        return
    if getattr(analysis, "nearest_action", None):
        from .nearest_window import simple_window_category, receipt_text
        category = simple_window_category(command)
        if category:
            result = analysis.nearest_action(category)
            answer = result["error"] if "error" in result else receipt_text(result, reply_lang)
            state["messages"].append({"role": "assistant", "content": answer, "lang": reply_lang})
            return
    if getattr(analysis, "commands", None) is not None:
        from .semantic_commands import direct_reply
        answer = direct_reply(command, analysis, lang=reply_lang)
        if answer is None and not chat_enabled():
            answer = tr("这条请求需要 GPT。你也可以直接输入“把植物分割出来”或“连续两个场景分割植被”。", reply_lang)
        if answer is not None:
            state["messages"].append({"role": "assistant", "content": answer, "lang": reply_lang})
            return
    progress = progress or ChatProgress(reply_lang)
    failed = True
    try:
        answer = asyncio.run(run_turn(analysis, state["messages"], agent_factory,
                                      model_name=st.session_state.get("agent_model_selection"), page=page,
                                      reply_lang=reply_lang, progress=progress))
        failed = False
    except PublicGPTError as error:
        answer = str(error)
    except sqlite3.Error:
        answer = tr("暂时无法读取站点账本或场景数据，请稍后重试。", reply_lang)
    except APITimeoutError:
        answer = tr("等待 OpenAI API 超时。请检查本机网络及项目 .env 中的 DRIVEAGENT_OPENAI_PROXY，然后重新发送问题。", reply_lang)
    except APIConnectionError:
        answer = tr("连接 OpenAI API 失败。请检查本机网络和代理服务后重试。", reply_lang)
    except (OpenAIError, AgentsException) as error:
        answer = tr(f"对话未完成（{type(error).__name__}），请检查 API 配置或网络。", reply_lang)
    except Exception as error:
        logger.error("DriveAgent chat failed during the model turn (%s)", type(error).__name__)
        answer = (
            "An error interrupted this reply. Please resend your question."
            if reply_lang == "en" else "生成回复时遇到错误，请重新发送问题。"
        )
    if answer is None or isinstance(answer, str) and not answer.strip():
        failed = True
        answer = (
            "The selected model returned no text. Please retry or choose another model."
            if reply_lang == "en" else "当前对话模型没有返回文字。请重试，或切换对话模型。"
        )
    reply = {"role": "assistant", "content": answer, "lang": reply_lang}
    attach(reply, command)
    diagnosis = getattr(analysis, "diagnosis", None)
    if diagnosis:
        row = diagnosis["focus"]
        rows = diagnosis.get("display_frames") or [row]
        fn, fp = sum(r["fn"] for r in rows), sum(r["fp"] for r in rows)
        reply["diagnosis_receipt"] = (
            f"Highlighted frames: {len(rows)} · False negatives: {fn:,} points (orange) · False positives: {fp:,} points (pink)"
            if reply_lang == "en" else f"高亮 {len(rows)} 帧 · 漏分 {fn:,} 点（橙） · 误检 {fp:,} 点（粉）")
    route = st.session_state.get("requested_workspace")
    if isinstance(route, dict) and route.get("voxel_error"):
        hit = route["voxel_error"]
        frame_label = f"Frame {hit['frame']}" if reply_lang == "en" else f"第 {hit['frame']} 帧"
        reply["voxel_measurement"] = (f"{hit['scene']} · {frame_label} · {hit['model']} · "
                                      f"{hit['source']} → {hit['dest']} · {hit['count']:,} / "
                                      f"{hit['total']:,} = {hit['percent']:.2f}%")
    state["messages"].append(reply)
    if failed:
        progress.preview.empty()
        progress.status.update(label="Reply interrupted" if progress.en else "回复未完成", state="error")
    else:
        progress.status.update(label="Reply ready" if progress.en else "回复已完成", state="complete")


def render_frame_chat(state, context, matrix, spatial=None, semantic=None, commands=None, nearest_action=None):
    st.subheader(APP_NAME)
    st.caption(f"{context['scene']} · 第 {context['frame']} 帧 · {model_label(context['model'] or '人工标注')} · {context['protocol']}")
    show_messages(state["messages"])
    enabled = chat_enabled()
    prompt = st.chat_input("输入指令或问题…", disabled=not enabled and commands is None,
                           key=f"prompt_{state['context_key']}")
    if state.get("diagnosis") and matrix is not None:
        context["active_diagnosis"] = state["diagnosis"]["focus"]
    analysis = FrameAnalysis(context, matrix, spatial=spatial, semantic=semantic, commands=commands, nearest_action=nearest_action)
    if prompt:
        complete_chat_turn(state, prompt, analysis, build_frame_agent)
    elif not enabled and matrix is None:
        st.caption("可直接输入类别分割指令。其他问答需配置 GPT。")
    elif not enabled:
        st.caption("可直接输入类别分割指令。其他问答需配置 GPT，也可使用下方误分工具。")
        first, second = st.columns(2)
        rank = None
        if first.button("高亮第一种", key="local_rank_1"):
            rank = 1
        if second.button("高亮第二种", key="local_rank_2"):
            rank = 2
        if rank:
            result = analysis.get_error_ranking(rank)
            if len(result["ranking"]) >= rank:
                row = result["ranking"][rank-1]
                analysis.highlight_error_pair(row["truth_class"], row["predicted_class"])
            else:
                st.info(f"本帧只有 {result['pair_count']} 种误分。")
    state["events"].extend(analysis.events)
    if spatial is not None and spatial.selection is not None:
        state["spatial_selection"] = spatial.selection
        state.pop("class_filter", None)
    if semantic is not None and semantic.changed:
        state["class_filter"] = semantic.selection
        state.pop("spatial_selection", None)
        if semantic.selection:
            state["filter_source_pending"] = semantic.selection["source"]
    if analysis.selected_row is not None:
        state.pop("spatial_selection", None)
        state.pop("class_filter", None)
        state["pending"] = analysis.selected_row
    if analysis.diagnosis or (semantic and semantic.changed) or analysis.selected_row is not None or (spatial and spatial.selection is not None):
        state.pop("nearest_window", None)
    if analysis.diagnosis:
        activate(state, analysis.diagnosis)
    elif ((semantic is not None and semantic.changed) or
          (spatial is not None and spatial.selection is not None) or analysis.selected_row is not None):
        state.pop("diagnosis", None)
    if prompt or analysis.selected_row is not None:
        st.rerun()
    show_tool_log(state["events"])
