"""Frame-specific public Q&A for Pages. Never accept client-supplied labels or file paths."""
import asyncio
import hashlib
import json
import re
from pathlib import Path

from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from deploy.waymo_device_routes import PRIVATE, same_origin
from drive_agent_3d.waymo_device import COOKIE, device_view
from drive_agent_3d.public_site import chat_enabled, public_site
from drive_agent_3d.public_gpt import PublicGPTError, public_client

PAGES = "https://chunecnu.github.io"
MODEL = "gpt-6.3-astra"
ROOT = Path(__file__).resolve().parents[1] / "docs/badcase/examples/quick"
PUBLIC = frozenset(("rider", "pedestrian", "recovery", "crossing", "approach", "dedup", "impact", "compare"))
PRIVATE_ROOT = Path(__file__).resolve().parents[1] / ".runtime/paired-studies"
PAIRED = ("waymo-person", "waymo-truck")
HEADERS = {"Access-Control-Allow-Origin": PAGES, "Cache-Control": "no-store", "Vary": "Origin"}
SLOTS = asyncio.Semaphore(3)
RULES = """你是 DriveAgent-3D 的分割评测助手。只按随本轮提供的已核验归档回答此案例。
本轮只回答 question.q 这一条，界面已定位到 question.n 对应的 current 帧。
previous_questions 仅帮助解析“它”和“刚才”等指代，绝不逐条重答、总结历史或沿用旧帧。
相邻三帧只指当前帧及前后各一帧。切帧后先核对帧号。没有记录就说缺失，勿补造。
Waymo 的 W 编号来自同类语义点聚类与位姿关联，是估计轨迹。前方带指 0<x≤30m 且 |y|≤2m。
代表帧的 corridor 仅为该实例落入前方带的错点数。区分 event.to_env 与 event.main_count 的范围。
仅归并报告有 cases 和 events，依次表示原始候选片段和复核事件。错分影响报告的 total.events 是低召回片段，不能称为归并后事件。
先给结果再列证据，中文纯文本，尽量不超过 260 字。不要输出公式标记、HTML、星号或链接。
逐帧漏分率=missed/gt。errors 是每帧错类分布。速度 unknown 单列，不和已知速度组排名；
保留行为筛选，区分点级漏分率 point_miss_pct 和全漏实例率。没有观测不报零。
横穿候选 x 前、y 左，核对横向位置过正负阈值、横向速度方向及自车状态。行为是候选，不能认定物理遮挡或碰撞。
遮挡恢复的 stable 是稳定起点，confirmed 才是确认时刻。事件覆盖分母用 scope_fn。
持续错入环境要求召回≤50%的轨迹中至少0.5秒每帧至少10个真值点且过半分入非参与者。
P0还要求自车行驶、0<x≤30m、|y|≤2m、接近速度≥0.5m/s、位置有效，连续满足至少0.5秒。
其余依次判定：P1有一帧过半错入环境，P2有错入环境或跨参与者大类，P3其余。优先级不代表碰撞概率。
五组对照按 comparison_order 和 columns 解读，同一真值不乘五。单帧恢复不足以确认连续三帧稳定。
若报告已归档，只说已备好归档报告。
只回答当前分割案例。页面可直接定位第一例、下载已生成的归档报告，但你无法修改文件、训练或启动任务。
用户请求导出时，请提示在页面点击「下载报告」，不声称新建了文件。"""


def evidence(body, *, paired=False):
    if not isinstance(body, dict) or set(body) != {"key", "version", "turns"}:
        raise ValueError
    key = body["key"]
    if not isinstance(key, str) or key not in (PAIRED if paired else PUBLIC):
        raise ValueError
    raw = ((PRIVATE_ROOT if paired else ROOT) / f"{key}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != body["version"]:
        raise ValueError
    data = json.loads(raw)
    if data["dataset"] not in ({"Waymo"} if paired else {"SemanticKITTI", "nuScenes"}):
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
    return await _respond(request, paired=False)


async def _respond(request, *, paired):
    headers = PRIVATE if paired else HEADERS
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return Response(status_code=415, headers=headers)
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if len(buf) + len(chunk) > 12000:
                return Response(status_code=413, headers=headers)
            buf.extend(chunk)
        data, turns = evidence(json.loads(buf), paired=paired)
    except (OSError, KeyError, ValueError, RecursionError):
        return JSONResponse({"error": "案例或帧号已变化，请刷新网页后重试。"}, 400, headers=headers)
    if SLOTS.locked():
        return JSONResponse({"error": "正在处理其他请求，请稍后再试。"}, 429, headers=headers)
    try:
        async with SLOTS, public_client() as client:
            r = await client.responses.create(
                model=MODEL, instructions=RULES,
                input=json.dumps({"archive": data, "previous_questions": turns[:-1], "question": turns[-1]},
                                 ensure_ascii=False, separators=(",", ":")),
            )
            if not r.output_text.strip() or getattr(r, "status", None) != "completed":
                raise RuntimeError
    except PublicGPTError as err:
        return JSONResponse({"error": str(err)}, 503, headers=headers)
    except Exception:
        return JSONResponse({"error": "本次未获取完整回答。可继续逐帧复核或稍后重试。"}, 502, headers=headers)
    return JSONResponse({"frame": turns[-1]["n"], "scene": data["scene"], "model": MODEL,
                         "answer": r.output_text.strip()}, headers=headers)


def _paired(request):
    return public_site() and device_view(request.cookies.get(COOKIE)) is not None


async def paired_ask(request):
    if not same_origin(request) or not _paired(request) or not chat_enabled():
        return Response(status_code=403, headers=PRIVATE)
    return await _respond(request, paired=True)


async def paired_file(request):
    if not _paired(request):
        return Response(status_code=403, headers=PRIVATE)
    name = request.path_params["asset"]
    if not re.fullmatch(r"waymo-(?:person|truck)(?:-[0-9]{1,5}\.png|\.json)|waymo-impact\.pdf", name):
        return Response(status_code=404, headers=PRIVATE)
    path = PRIVATE_ROOT / name
    if not path.is_file() or path.is_symlink():
        return Response(status_code=404, headers=PRIVATE)
    return FileResponse(path, headers=PRIVATE)


async def paired_page(request):
    key = request.path_params["key"]
    if key not in PAIRED:
        return Response(status_code=404, headers=PRIVATE)
    # The existing workspace handles pairing. No device code goes to Pages.
    if not _paired(request) or not (PRIVATE_ROOT / f"{key}.json").exists():
        return RedirectResponse(f"/?dataset=waymo&task=audit&example={key}", headers=PRIVATE)
    docs = ROOT.parents[2]
    page = (docs / "classic.html").read_text(encoding="utf-8")
    panel = page[page.index('<div id="s-review"'):page.index('<div id="desk"')]
    panel = panel.replace('href="#top"', f'href="{PAGES}/DriveAgent-3D/"')
    panel = panel.replace('href="#examples"', f'href="{PAGES}/DriveAgent-3D/#examples"')
    panel = panel.replace('href="#reports"', f'href="{PAGES}/DriveAgent-3D/#reports"')
    css = (docs / "study.css").read_text(encoding="utf-8")
    js = (docs / "study.js").read_text(encoding="utf-8")
    return HTMLResponse(f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriveAgent-3D · Waymo</title>
<style>*{{box-sizing:border-box}}body{{background:#f5f7f6;margin:0}}a{{color:#006d62}}{css}</style>
<body data-paired="{key}">{panel}<script>{js}</script></body></html>""",
                        headers={**PRIVATE, "X-Frame-Options": "DENY",
                                 "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"})


routes = [Route("/study/question", ask, methods=["POST", "OPTIONS"]),
          Route("/device/waymo/study/question", paired_ask, methods=["POST"]),
          Route("/device/waymo/study/assets/{asset}", paired_file),
          Route("/device/waymo/study/{key}", paired_page)]
