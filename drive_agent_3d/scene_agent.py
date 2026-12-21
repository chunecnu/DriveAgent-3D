"""将 SDK 的工具调用接到当前网页会话的场景状态。"""

import json
import logging
import os
import re
import sqlite3

from agents import Agent, OpenAIResponsesModel, RunConfig, RunHooks, Runner, function_tool
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from . import APP_NAME
from . import scene_tools
from .platform_agent import platform_agent
from .agent_models import configured_model
from .i18n import language


# Strip only an explicit output-language instruction at a prompt boundary.
# An ordinary question about English or Chinese must still reach the model intact.
_LANGUAGE_REQUEST = (
    r"(?:(?:please\s+)?(?:answer|reply|respond)\s+in\s+(?P<english>English|Chinese|Mandarin)"
    r"|(?:请)?(?:使用|用|以)(?P<chinese>中文|汉语|英文|英语)(?:来)?(?:回答|回复|作答))"
)


def reply_preferences(prompt, default=None):
    selected = default or language()
    for pattern in (rf"^{_LANGUAGE_REQUEST}[，,.:：。！!\s]+", rf"[\s，,。.!！;；]+{_LANGUAGE_REQUEST}[。.!！\s]*$"):
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            name = (match["english"] or match["chinese"]).lower()
            return ("en" if name in {"english", "英语", "英文"} else "zh",
                    (prompt[:match.start()] + prompt[match.end():]).strip())
    return selected, prompt


def build_agent(view, model):
    @function_tool
    def select_layer(layer: scene_tools.Layer) -> dict:
        """Switch the current scene to the requested perception layer."""
        return scene_tools.select_layer(view, layer)

    @function_tool
    def highlight_nearest(category: scene_tools.Category) -> dict:
        """Find and highlight the nearest object of this class by horizontal center distance."""
        return scene_tools.highlight_nearest(view, category)

    return Agent(
        name=APP_NAME,
        instructions=(
            "你是合成驾驶场景 demo_001 的助手。"
            "涉及定位或切换图层时调用工具，以工具返回结果为准。"
            "距离按目标中心到自车原点的水平距离计算，单位为米。"
            "界面支持两种目标和三个感知图层。超出工具能力时说明限制。"
            f"当前图层为 {view.layer}，当前选中目标为 {view.selected_id}。"
        ),
        model=model,
        tools=[select_layer, highlight_nearest],
    )



class TurnHooks(RunHooks):
    def __init__(self, progress, has_evidence):
        self.progress = progress
        self.has_evidence = has_evidence

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self.progress("replying" if self.has_evidence else "reading_question")

    async def on_tool_start(self, context, agent, tool):
        action = None
        if tool.name == "segmentation_audit":
            try:
                action = json.loads(getattr(context, "tool_arguments", "")).get("action")
            except (ValueError, TypeError, AttributeError):
                pass
        self.progress("collecting", action)

    async def on_tool_end(self, context, agent, tool, result):
        self.has_evidence = True


async def run_with_progress(agent, history, *, progress, has_evidence, hosted):
    options = dict(max_turns=6, run_config=RunConfig(tracing_disabled=True))
    if progress is None:
        return (await Runner.run(agent, history, **options)).final_output
    hooks = TurnHooks(progress, has_evidence)
    if hosted:
        # The public client reserves and settles usage on a complete response.
        return (await Runner.run(agent, history, hooks=hooks, **options)).final_output

    result = Runner.run_streamed(agent, history, hooks=hooks, **options)
    async for event in result.stream_events():
        if event.type == "raw_response_event" and event.data.type == "response.output_text.delta":
            progress("text", event.data.delta)
    return result.final_output

async def run_turn(view, messages, agent_factory=build_agent, *, model_name=None, page=None, reply_lang=None, progress=None):
    from .public_site import api_notice, chat_enabled, public_site
    hosted = public_site()
    if hosted:
        if not chat_enabled():
            return api_notice("", reply_lang)
        from .public_gpt import MODEL, public_client
        client = public_client()
        model_name = model_name or MODEL
    else:
        proxy = os.getenv("DRIVEAGENT_OPENAI_PROXY")
        transport = DefaultAsyncHttpxClient(proxy=proxy) if proxy else None
        client = AsyncOpenAI(http_client=transport, timeout=120, max_retries=1)
        model_name = model_name or configured_model()
    async with client:
        proof = {}
        if page and page.get("视图") == "motion" and type(page.get("当前帧")) is int:
            from .seg_eval.audit.motion_agent import ready_evidence

            if progress:
                progress("collecting", "motion_frame")
            try:
                proof = ready_evidence(page)
            except (OSError, ValueError, KeyError, IndexError, sqlite3.Error) as exc:
                logging.getLogger(__name__).debug("Motion evidence preload unavailable (%s)", type(exc).__name__)
        model = OpenAIResponsesModel(model=model_name, openai_client=client)
        adapter = agent_factory(view, model) if agent_factory else None
        prompt = messages[-1]["content"]
        reply_lang = reply_lang or reply_preferences(prompt)[0]
        tables = {}
        agent = platform_agent(model, page, adapter, prompt=prompt, reply_lang=reply_lang,
                               evidence=proof, tables=tables)
        agent.instructions += f" 本轮使用 OpenAI Responses API，模型 ID 为 {model_name}。"
        preferred = "English" if reply_lang == "en" else "Simplified Chinese"
        agent.instructions += (
            f" Write the answer for this turn in {preferred} unless the user explicitly asks for "
            "another language. Preserve identifiers, measured values, class names and quoted data."
        )
        history = []
        for index, message in enumerate(messages):
            content = message["content"]
            if index < len(messages) - 1 and message["role"] == "user" and message.get("page"):
                previous_page = message["page"]
                if page and page.get("视图") == "motion" and previous_page.get("视图") == "motion":
                    previous_page = {key: previous_page[key] for key in
                                     ("数据源", "评测模型", "当前帧", "动态案例排名") if key in previous_page}
                    case = message["page"].get("当前动态事件") or {}
                    previous_page.update({key: case[key] for key in ("scene", "uid", "category") if key in case})
                content = f"〔提问时的页面上下文 {previous_page}〕\n{content}"
            history.append({"role": message["role"], "content": content})
        answer = await run_with_progress(agent, history, progress=progress,
                                         has_evidence=bool(proof), hosted=hosted)
        if tables:
            return "\n\n".join([answer or "", *tables.values()])
        return answer
