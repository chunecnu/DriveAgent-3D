"""One receipt for Agent, topic lists, evidence, and downloads."""

import re
from . import impact, impact_report as pub
from .impact_evidence import read
from .catalog import DISPLAY
from ..sources import EVIDENCE

ACTIONS = ("impact", "impact_export", "impact_open", "impact_evidence", "impact_slices")
GUIDANCE = """错分影响、动静态误判严重程度及 P0-P3 用 impact。按当前归档与场景范围统计，未指定模型时省略 model。回答区分全部点、关联片段与持续专题，P0 仅是复核优先级。impact_slices 可用 category 查询单类分组。impact_open 按完整持续专题排名打开代表帧，impact_evidence 只读该帧。导出错分影响报告必须用 impact_export，支持 pdf、html、csv、json，范围为全部类别。下载在错分影响页。"""


def summary(d):
    return {
        **{
            k: d[k]
            for k in (
                "ds",
                "model",
                "ok",
                "frames",
                "scenes",
                "points",
                "actors",
                "associated",
                "errors",
                "groups",
                "tiers",
                "total",
                "sustained",
                "ped",
                "static",
                "duration",
                "width",
                "top",
            )
        },
        "scope": {k: d["spec"].get(k) for k in ("scene", "start", "end")},
        "clips": len(d["spec"].get("clips") or []),
        "receipt": impact.key(d["spec"])[:12],
        "id_basis": EVIDENCE[d["ds"]],
        "definitions": "Low recall ≤50%. Sustained: majority to environment, ≥10 GT points per observation for ≥0.5 s. P0 also requires closing ≥0.5 m/s, x (0,30], |y|≤2 m and driving straight. Review only. duration tests 0.3/0.5/1s. width tests 1.5/2/3m.",
    }


def representative(d, k):
    if type(k) is not int or not 1 <= k <= len(d["topics"]):
        raise ValueError("持续专题排名超出范围 / No such sustained topic")
    x = d["topics"][k - 1]
    return next(
        e
        for e in d["events"]
        if e["category"] == x["category"]
        and e["scene"] == x["sample_scene"]
        and e["uid"] == x["sample_id"]
        and e["focus"] == x["sample_frame"]
    )


def handle(s, d, action, fmt, rank, offset, limit, cats):
    from .agent import route

    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Use offset ≥0, limit 1–50")
    result = summary(d)
    result.update(
        findings=pub.findings(d),
        topics=d["topics"][offset : offset + limit],
        next_offset=offset + limit if offset + limit < len(d["topics"]) else None,
    )
    if action in ("impact_open", "impact_evidence"):
        if rank is None and s.get("impact_selection") is not None:
            e = s["impact_selection"]
        else:
            e = representative(d, 1 if rank is None else rank)
        packet = read(d, e)
        result["evidence"] = {k: v for k, v in packet.items() if k != "image"}
        result["source_verified"] = bool(packet["image"])
        if action == "impact_open":
            s["impact_selection"] = e
            s["impact_panel"] = "proof"
            s["impact_generation"] = s.get("impact_generation", 0) + 1
        else:
            return result
    elif action == "impact_slices" or cats:
        cat = cats or [pub.slices(d)[0]]
        result["slices"] = [x for x in d["slices"] if x["category"] in cat]
        result["category_flows"] = [
            x for x in d["flows"] if x["gt"] in cat and x["group"] != "correct"
        ][:20]
        result["category_topics"] = [
            (i, x) for i, x in enumerate(d["topics"], 1) if x["category"] in cat
        ][:limit]
        result["scope_note"] = (
            "Global totals; category filter only on slices, category_topics and category_flows."
        )
    if fmt or action == "impact_export":
        fmt = (fmt or "pdf").lower()
        if fmt not in pub.FORMATS or cats:
            raise ValueError(
                "错分影响导出覆盖全部类别，仅支持 PDF、HTML、CSV、JSON / Full-scope exports only"
            )
        s["impact_pending"] = fmt
        result.update(
            format=fmt,
            download="Requested. Download in the Impact tab after generation.",
        )
    if action != "impact_slices":
        route(d["ds"], "impact")
    return result


def shortcut(q, ds, page, en):
    from .agent import run, state

    inside = page.get("视图") == "impact"
    explicit = re.fullmatch(
        r"(?:请|帮我|给我)?(?:打开|分析|生成|导出|下载|运行|查看|export |run )?(?:当前模型的?)?(?:错分影响|错分严重程度|动静态错分|impact)(?: analysis|分析|评估|评审)?(?:图文)?(?:报告| report)?\s*(pdf|html|csv|json)?",
        q,
        re.I,
    )
    match = (
        re.fullmatch(
            r"(?:请|帮我|给我)?(?:导出|下载|生成|export |download )\s*(?:图文)?(?:报告|report)?\s*(pdf|html|csv|json)?(?:报告)?",
            q,
            re.I,
        )
        if inside
        else None
    )
    opener = (
        re.fullmatch(
            r"(?:打开第\s*|open topic )(\d+)\s*(?:个)?(?:持续)?(?:专题)?", q, re.I
        )
        if inside
        else None
    )
    if opener:
        a = run(ds, "impact_open", page=page, rank=int(opener[1]))
        v = a["evidence"]
        if not a["source_verified"]:
            return (
                "Source evidence unavailable."
                if en
                else "原始帧未通过核验，未展示替代图像。"
            )
        return (
            ("Representative scan " if en else "已定位代表帧 ")
            + str(v["n"])
            + " · "
            + str(v["errors"])
            + (" errors" if en else " 个错点")
        )
    if not explicit and not match:
        return None
    export = match or re.search(
        "导出|生成|下载|报告|export|report|pdf|html|csv|json", q, re.I
    )
    fmt = ((explicit or match)[1] or "pdf").lower() if export else None
    z = run(ds, "impact", page=page, fmt=fmt)
    if export:
        return f"{fmt.upper()} · " + (
            "Download in Impact after generation."
            if en
            else "正在准备错分影响报告，生成后可在「错分影响」页下载。"
        )
    rows = pub.findings(state(ds)["impact_result"], en)
    return f"**{DISPLAY[ds]} · {z['model']}**\n\n" + "\n\n".join(
        "**" + a + "**　" + b for a, b in rows
    )
