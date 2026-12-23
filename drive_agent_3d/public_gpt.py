"""Meter the public workbench's OpenAI Responses requests, including tool follow-ups."""
from contextlib import closing
from datetime import datetime
from functools import cached_property
from pathlib import Path
import sqlite3
import os

try:
    import httpx2 as httpx
except ImportError:
    import httpx
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from openai import APIStatusError, AsyncOpenAI, DefaultAsyncHttpxClient, omit, not_given
from openai.resources.responses import AsyncResponses

from .model_rates import MODEL_RATES


PROJECT = Path(__file__).resolve().parents[1]
LEDGER = PROJECT / ".runtime/public/gpt_usage.sqlite3"
MONTH_ZONE = ZoneInfo("Asia/Shanghai")
MODEL = "gpt-4.1-mini-2025-04-14"
BILLION = 1_000_000_000
MONTHLY_LIMIT = 50 * BILLION
# Integer nanodollars per token, standard global API rate for this snapshot.
INPUT, CACHED_INPUT, OUTPUT = MODEL_RATES[MODEL][:3]
MAX_OUTPUT = 2048


def output_limit(model):
    # The Responses limit includes reasoning tokens as well as visible text.
    return 4096 if model == "gpt-6.3-astra" else MAX_OUTPUT


class PublicGPTError(Exception):
    """A visitor-safe message, also used when accounting is unavailable."""


def month_key(now=None):
    return (now or datetime.now(MONTH_ZONE)).astimezone(MONTH_ZONE).strftime("%Y-%m")


def connect():
    LEDGER.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(LEDGER, timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS requests (
        id INTEGER PRIMARY KEY, month TEXT NOT NULL,
        reserved INTEGER NOT NULL CHECK(reserved >= 0),
        charged INTEGER CHECK(charged >= 0))""")
    db.execute("CREATE INDEX IF NOT EXISTS requests_month ON requests(month)")
    if "model" not in {row[1] for row in db.execute("PRAGMA table_info(requests)")}:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if "model" not in {row[1] for row in db.execute("PRAGMA table_info(requests)")}:
                db.execute("ALTER TABLE requests ADD COLUMN model TEXT NOT NULL DEFAULT 'gpt-4.1-mini-2025-04-14'")
    return db


def totals(db, month):
    return db.execute("""SELECT COALESCE(SUM(charged),0),
                            COALESCE(SUM(CASE WHEN charged IS NULL THEN reserved END),0)
                         FROM requests WHERE month=?""", (month,)).fetchone()


def shared_budget():
    return os.getenv("DRIVEAGENT_SHARED_BUDGET") == "1"


def ledger_rpc(op, **fields):
    """The legacy public app and the Pages app share one atomic allowance."""
    url = "https://driveagent-gpt.driveagent-3d.workers.dev/ledger"
    try:
        secret = (LEDGER.parent / "cloud-bridge").read_text().strip()
        proxy = dotenv_values(PROJECT / ".env", interpolate=False).get("DRIVEAGENT_OPENAI_PROXY")
        reply = httpx.post(url, json={"op": op, **fields}, timeout=8,
                           headers={"Authorization": "Bearer " + secret},
                           proxy=proxy or None, follow_redirects=False)
        reply.raise_for_status()
        return reply.json()
    except (OSError, ValueError, httpx.HTTPError):
        raise PublicGPTError("共享额度不可用或已达上限，仍可查看评测数据。 / Shared GPT unavailable.") from None


def month_usage():
    if shared_budget():
        usage = ledger_rpc("usage")
        return usage["paid"], usage["held"]
    with closing(connect()) as db:
        return totals(db, month_key())


def reserve(input_count, model=MODEL):
    if type(input_count) is not int or input_count < 0:
        raise PublicGPTError("未能核定输入用量。 / Input usage could not be determined.")
    # The provider counts the same input, instruction and tool payload we send.
    # Leave a small margin for input accounting and reserve the full output allowance.
    rates = MODEL_RATES[model].at(input_count + 256)
    max_input_rate = rates.input * 5 // 2 if rates.cache_writes else rates.input
    required = (input_count + 256) * max_input_rate + output_limit(model) * rates.output
    if shared_budget():
        return ledger_rpc("reserve", hold=required)["id"]
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        month = month_key()
        spent, held = totals(db, month)
        if spent + held + required > MONTHLY_LIMIT:
            raise PublicGPTError("本站本月剩余 GPT 额度不足以完成这次调用。点云与本地分析仍可使用。 / "
                                 "The site's remaining monthly GPT budget cannot cover this request.")
        return db.execute("INSERT INTO requests(month,reserved,model) VALUES(?,?,?)",
                          (month, required, model)).lastrowid


def settle(request_id, cost):
    if shared_budget():
        ledger_rpc("settle", id=request_id, cost=cost)
        return
    with closing(connect()) as db, db:
        db.execute("UPDATE requests SET charged=? WHERE id=? AND charged IS NULL", (cost, request_id))


def usage_cost(usage, model=MODEL):
    if usage is None:
        return None
    uncached_and_cached, output = usage.input_tokens, usage.output_tokens
    details = usage.input_tokens_details
    cached = getattr(details, "cached_tokens", 0) or 0
    writes = getattr(details, "cache_write_tokens", 0) or 0
    split = getattr(details, "cache_write_tokens_details", None)
    short = getattr(split, "ttl_30m_tokens", writes)
    long = getattr(split, "ttl_12h_tokens", 0)
    counts = (uncached_and_cached, output, cached, writes, short, long)
    if any(type(n) is not int or n < 0 for n in counts):
        return None
    if writes + cached > uncached_and_cached or short + long != writes:
        return None
    rates = MODEL_RATES[model].at(uncached_and_cached)
    ordinary = uncached_and_cached - cached
    cost = ordinary * rates.input + cached * rates.cached + output * rates.output
    if rates.cache_writes:
        # Ordinary input already covers 1x the price of each write.
        cost += (short + 6 * long) * rates.input // 4
    return cost


class MeteredResponses(AsyncResponses):
    async def create(self, **kwargs):
        model = kwargs.get("model")
        if kwargs.get("stream") is True or model not in MODEL_RATES:
            raise PublicGPTError("此调用类型未配置公开站费率。 / Unpriced public request.")
        payload = {key: kwargs[key] for key in
                   ("input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "text")
                   if key in kwargs and kwargs[key] is not omit and kwargs[key] is not not_given
                   and kwargs[key] is not None}
        if any(tool.get("type") != "function" for tool in payload.get("tools", [])):
            raise PublicGPTError("公开站仅开放工作台的本地工具。 / Only workspace tools are enabled.")
        payload.update(model=model, truncation="disabled")
        counted = await self.input_tokens.count(**payload)
        request_id = reserve(counted.input_tokens, model)
        if model == "gpt-6.3-astra":
            # Preserve room for the answer within the public output budget.
            payload["reasoning"] = {"effort": "low"}
        try:
            result = await super().create(**payload, max_output_tokens=output_limit(model),
                                          service_tier="default", store=False)
        except APIStatusError as exc:
            if exc.status_code in (400, 401, 403, 404, 413, 422, 429):
                settle(request_id, 0)
            raise
        # A timeout, crash or missing usage leaves the reservation in the original month.
        cost = usage_cost(result.usage, model)
        if cost is not None:
            settle(request_id, cost)
        return result


class MeteredClient(AsyncOpenAI):
    @cached_property
    def responses(self):
        return MeteredResponses(self)


def public_credentials():
    # Keep the key outside the public process environment and out of browser state.
    values = dotenv_values(PROJECT / ".env", interpolate=False)
    key = values.get("OPENAI_API_KEY")
    if not key:
        raise PublicGPTError("站点的 GPT 凭据尚未就绪。 / Site GPT credentials are unavailable.")
    return key, values.get("DRIVEAGENT_OPENAI_PROXY") or None


def public_client():
    key, proxy = public_credentials()
    return MeteredClient(api_key=key, base_url="https://api.openai.com/v1", max_retries=0,
                         http_client=DefaultAsyncHttpxClient(proxy=proxy),
                         timeout=90)
