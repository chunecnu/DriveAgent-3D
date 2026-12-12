"""Platform conversation for workspaces without a dedicated interaction panel."""

import streamlit as st

from . import APP_NAME
from .chat_layout import show_messages
from .frame_chat import complete_chat_turn, conversation
from .public_site import api_notice, chat_enabled


def render_general_chat(context=None, *, analysis=None, agent_factory=None, replay_scope=None, numbers=None, local_reply=None,
                        frame_context=None):
    st.subheader(APP_NAME)
    state = {"messages": conversation()}
    show_messages(state["messages"], dataset=(context or {}).get("数据源"))
    online = chat_enabled()
    enabled = online or local_reply is not None
    event = None
    if replay_scope:
        from .replay_prompt import replay_question

        event = replay_question(replay_scope, len(numbers), enabled, "询问当前帧或整段回放…")
        prompt = event["text"] if event else None
        if event:
            context = {**context, "提问时播放帧": numbers[event["index"]], "视角": event["mode"]}
            if frame_context:
                context.update(frame_context(numbers[event["index"]]))
    else:
        prompt = st.chat_input("直接提问，或让我查询场景数据", key="general_prompt", disabled=not enabled)
    if not enabled:
        st.caption(api_notice("配置项目 API 密钥后可启用对话。"))
    if prompt:
        answer = None
        if local_reply is not None:
            from .scene_agent import reply_preferences
            lang, command = reply_preferences(prompt)
            answer = local_reply(command, lang, frame_number=numbers[event["index"]] if event else None)
            if answer is None and not online and not command.lower().startswith(('分割评测','seg eval','单模型','seg solo','导出','export')):
                answer = api_notice("Configure the API key for this question. Per-frame nearest highlighting works locally."
                                    if lang == "en" else "这条问题需要配置 API 密钥。逐帧最近目标高亮可直接在本地运行。", lang)
        if answer is None:
            complete_chat_turn(state, prompt, analysis, agent_factory, context=context)
        else:
            page = {"页面": st.session_state.get("active_workspace"), **(context or {})}
            state["messages"].extend([{"role": "user", "content": prompt, "page": page},
                                      {"role": "assistant", "content": answer, "lang": lang}])
        if event:
            st.session_state["replay_reply_ack"] = event["id"]
        st.rerun()
