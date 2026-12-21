"""Frame-specific public Q&A for Pages. Never accept client-supplied labels or file paths."""
import asyncio
import hashlib
import json
from pathlib import Path

from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from drive_agent_3d.public_site import chat_enabled, public_site
from drive_agent_3d.public_gpt import PublicGPTError, public_client

PAGES = "https://chunecnu.github.io"
MODEL = "gpt-6.3-astra"
ROOT = Path(__file__).resolve().parents[1] / "docs/badcase/examples/quick"
PUBLIC = frozenset(("rider", "pedestrian", "recovery", "crossing", "approach", "dedup", "impact", "compare"))
HEADERS = {"Access-Control-Allow-Origin": PAGES, "Cache-Control": "no-store", "Vary": "Origin"}
SLOTS = asyncio.Semaphore(3)
RULES = """你是 DriveAgent-3D 的分割评测助手。只按随本轮提供的已核验归档回答此案例。
界面已定位到 current，上一轮可能是别的帧。历史问题只用于理解指代。没有记录就说缺失。
先给结果再列证据，中文纯文本，尽量不超过 260 字。不要输出公式标记、HTML、星号或链接。
逐帧漏分率=missed/gt。errors 是每帧错类分布。速度 unknown 单列，不和已知速度组排名；
保留行为筛选，区分点级漏分率 point_miss_pct 和全漏实例率。没有观测不报零。
横穿候选 x 前、y 左，核对横向位置过正负阈值、横向速度方向及自车状态。行为是候选，不能认定物理遮挡或碰撞。
遮挡恢复的 stable 是稳定起点，confirmed 才是确认时刻。事件覆盖分母用 scope_fn。
持续错入环境要求召回≤50%的轨迹中至少0.5秒每帧至少10个真值点且过半分入非参与者。
复核优先级不是安全概率。五组对照的数组按 comparison_order 和 columns 解读，同一真值不乘五。
只回答当前分割案例。页面可直接定位第一例、下载已生成的归档报告，但你无法修改文件、训练或启动任务。
用户请求导出时，请提示在页面点击「下载报告」，不声称新建了文件。"""


def evidence(body):
    if not isinstance(body, dict) or set(body) != {"key", "version", "turns"}:
        raise ValueError
    key = body["key"]
    if not isinstance(key, str) or key not in PUBLIC:
        raise ValueError
    raw = (ROOT / f"{key}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != body["version"]:
        raise ValueError
    data = json.loads(raw)
    if data["dataset"] not in {"SemanticKITTI", "nuScenes"}:
        raise ValueError
    turns = body["turns"]
    if not isinstance(turns, list) or not 1 <= len(turns) <= 5:
        raise ValueError
    frames = {r["n"]: r for r in data["frames"]}
    for t in turns:
        if (not isinstance(t, dict) or set(t) != {"n", "q"} or type(t["n"]) is not int
                or t["n"] not in frames or not isinstance(t["q"], str)
                or not t["q"].strip() or len(t["q"]) > 500):
            raise ValueError
    n = turns[-1]["n"]
    data["current"] = frames[n]
    data.pop("questions")
    if key == "compare":
        for row in data["frames"]:
            for k in list(row):
                if k not in {"n", "gt", "time", "distance", "comparison"}:
                    del row[k]
    return data, turns


async def ask(request):
    if request.headers.get("origin") != PAGES or not public_site() or not chat_enabled():
        return Response(status_code=403)
    if request.method == "OPTIONS":
        return Response(status_code=204, headers={**HEADERS, "Access-Control-Allow-Methods": "POST",
                        "Access-Control-Allow-Headers": "content-type", "Access-Control-Max-Age": "300"})
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return Response(status_code=415, headers=HEADERS)
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if len(buf) + len(chunk) > 12000:
                return Response(status_code=413, headers=HEADERS)
            buf.extend(chunk)
        data, turns = evidence(json.loads(buf))
    except (OSError, KeyError, ValueError, RecursionError):
        return JSONResponse({"error": "案例或帧号已变化，请刷新网页后重试。"}, 400, headers=HEADERS)
    if SLOTS.locked():
        return JSONResponse({"error": "正在处理其他请求，请稍后再试。"}, 429, headers=HEADERS)
    try:
        async with SLOTS, public_client() as client:
            r = await client.responses.create(
                model=MODEL, instructions=RULES,
                input=json.dumps(dict(archive=data, questions=turns), ensure_ascii=False, separators=(",", ":")),
            )
            if not r.output_text.strip() or getattr(r, "status", None) != "completed":
                raise RuntimeError
    except PublicGPTError as err:
        return JSONResponse({"error": str(err)}, 503, headers=HEADERS)
    except Exception:
        return JSONResponse({"error": "本次未获取完整回答。可继续逐帧复核或稍后重试。"}, 502, headers=HEADERS)
    return JSONResponse({"frame": turns[-1]["n"], "scene": data["scene"], "model": MODEL,
                         "answer": r.output_text.strip()}, headers=HEADERS)


routes = [Route("/study/question", ask, methods=["POST", "OPTIONS"])]
