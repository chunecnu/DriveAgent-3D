"""Discover models for the workbench's Responses API function-calling agents."""

import os
import re

import streamlit as st

from .i18n import ui_choice
from openai import APIError, DefaultHttpxClient, OpenAI


# The Models API lists IDs without endpoint or tool-capability metadata.
# Match conversational families and their dated snapshots, excluding media-only APIs.
_AGENT_MODEL = re.compile(
    r"(?:chat-latest|o[134](?:-mini|-pro)?|gpt-(?:4(?:\.1|o)|[56](?:\.\d+)?)"
    r"(?:-(?:mini|nano|pro|codex|sol|astra|terra|luna|healthcare))*)"
    r"(?:-\d{4}-\d{2}-\d{2})?"
)


def configured_model():
    return os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"


def agent_model_ids(ids):
    found = {name for name in ids if _AGENT_MODEL.fullmatch(name) or name == configured_model()}
    top = [name for name in ("gpt-6.2-sol", "gpt-6.2-astra") if name in found]
    return top + sorted(found.difference(top), reverse=True)


@st.cache_data(ttl=900, show_spinner=False)
def available_agent_models(public=False):
    from .public_gpt import PublicGPTError, public_credentials
    from .model_rates import MODEL_RATES

    proxy = os.getenv("DRIVEAGENT_OPENAI_PROXY")
    try:
        key = None
        if public:
            key, proxy = public_credentials()
        with OpenAI(api_key=key, base_url="https://api.openai.com/v1" if public else None,
                    http_client=DefaultHttpxClient(proxy=proxy or None), timeout=8, max_retries=0) as client:
            return agent_model_ids(model.id for model in client.models.list()
                                   if not public or model.id in MODEL_RATES), None
    except (APIError, PublicGPTError) as error:
        return [], type(error).__name__


def select_agent_model(panel=st.sidebar, *, discover=True, public=False):
    default = "gpt-4.1-mini" if public else configured_model()
    has_key = public or bool(os.getenv("OPENAI_API_KEY", "").strip())
    options = st.session_state.get("last_agent_models", []) if has_key else []
    error = None
    if has_key and (discover or (public and not options)):
        models, error = available_agent_models(public)
        if not error and models:
            options = models
            st.session_state.last_agent_models = models
    if not options:
        options = [default]
    preferred = st.session_state.get("agent_model_selection", default)
    model = ui_choice(panel.selectbox, "对话模型（OpenAI API）", options,
                            index=options.index(preferred) if preferred in options else 0,
                            key="agent_model_selection")
    if has_key:
        if error:
            panel.caption(f"模型目录暂时无法更新（{error}），可重试刷新。")
        if panel.button("刷新模型列表"):
            available_agent_models.clear()
            st.rerun()
    return model
