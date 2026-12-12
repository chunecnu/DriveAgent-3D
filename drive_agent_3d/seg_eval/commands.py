"""Short repeatable local commands. Anything outside this small grammar goes to the existing Agent."""

import re
import sqlite3
from subprocess import TimeoutExpired

from .agent import error_reply, evaluate_cases, examine, remember
from .queries import compare, search
from .receipts import attach, record, repeat_export
from .report import DISPLAY, fmt
from .study import study

LEAD = r"(?:分割评测|seg eval)\s*"
DATA = r"(?:(nuscenes|semantickitti|waymo)\s+)?"
SCENE = r"(?:(scene-\d{4}|08|segment-\w+)\s+)?"
MODELS = r"(?:(litept-s|spvcnn|ptv3)\s+)?"
CLASS = r"([\w-]+)"
ACTIONS = {
    "按距离": "distance",
    "distance": "distance",
    "按点数": "density",
    "density": "density",
    "召回倒退": "opposite",
    "opposite": "opposite",
    "误分方向": "confusions",
    "confusions": "confusions",
    "最差帧": "worst_frames",
    "worst frames": "worst_frames",
    "最差场景": "worst_scenes",
    "worst scenes": "worst_scenes",
}
DIAGNOSTICS = {
    "时序": "temporal",
    "边界": "boundary",
    "置信度": "confidence",
    "特征": "features",
    "相机": "camera",
}


def current_dataset(page):
    name = page.get("数据源") or page.get("页面") or ""
    return name.lower() if name.lower() in DISPLAY else "nuscenes"


def selection(s, category, scene, action, en):
    result = compare(s, "summary", category, scene)
    a, b = result["a"]["miou"], result["b"]["miou"]
    selected = result["selection"]
    heading = f"{DISPLAY[s.dataset]} · {result['scene'] or ('Validation' if en else '验证集')} · {selected['paired']:,} / {selected['total']:,} {'scans' if en else '帧'}"
    pair = " → ".join(s.meta["models"])
    summary = f"**{heading}**\n\n{pair}\n\nmIoU　**{fmt(a)}% → {fmt(b)}%**"
    if result["delta_miou"] is not None:
        summary += f"（{result['delta_miou']:+.2f} {'pp' if en else '个百分点'}）"
    summary += f"\n\n{'Repaired' if en else '纠正'} {result['corrected']:,} · {'New errors' if en else '新增错误'} {result['new']:,}"
    if category:
        r = result["rows"][0]
        summary += f"\n\n{r['category']} · GT {r['gt']:,} · IoU {fmt(r['a']['iou'])} → {fmt(r['b']['iou'])} (%)"
    if action == "summary":
        record("summary", result)
        return summary
    detailed = compare(s, action, category, scene)
    record("summary", result)
    record(action, detailed)
    rows = detailed["rows"]
    if not rows:
        return summary + (
            "\n\nNo matching groups." if en else "\n\n没有符合条件的分组。"
        )
    if action == "distance":
        metric = "iou" if category else "miou"
        head = "Range (m) | A | B | Δ pp" if en else "距离 (m) | A | B | 变化 (百分点)"
        values = [
            (
                r["band"],
                r["a"][metric],
                r["b"][metric],
                r["delta"][metric] if category else r["delta_miou"],
            )
            for r in rows
        ]
    elif action == "density":
        head = (
            "Points | Samples | Recall A | Recall B"
            if en
            else "点数 | 实例帧次 | 召回 A | 召回 B"
        )
        values = [
            (r["points_per_instance"], r["observations"], r["recall_a"], r["recall_b"])
            for r in rows
        ]
    elif action == "confusions":
        head = "Truth | Error | Fixed | New" if en else "真值 | 误分为 | 纠正 | 新增"
        values = [(r["truth"], r["wrong"], r["corrected"], r["new"]) for r in rows]
    else:
        head = (
            "Scene | Frame | Δ IoU | Δ recall" if en else "场景 | 帧 | Δ IoU | Δ 召回"
        )
        values = [
            (r["scene"], r["frame"], r["delta_iou"], r["delta_recall"]) for r in rows
        ]
        summary += f"\n\n{'Matches' if en else '匹配数量'}　{detailed['matches']}"
    return (
        summary
        + "\n\n"
        + head
        + "\n:---|---:|---:|---:\n"
        + "\n".join(" | ".join(fmt(v) for v in row) for row in values)
    )


def local(command, dataset, en):
    suffix = re.search(
        r"[\s,，]+(?:导出|下载|export|download)\s*(?:为|成|as)?\s*(?:excel|xlsx|html|csv|json|报告)?$",
        command,
        re.I,
    )
    if suffix:
        command = command[: suffix.start()].strip()
    m = re.fullmatch(
        LEAD
        + DATA
        + MODELS
        + SCENE
        + r"(?:(?:总体|总览|summary)|(?:"
        + CLASS
        + r"\s+)?("
        + "|".join(ACTIONS)
        + "))",
        command,
        re.I,
    )
    clip = re.fullmatch(
        LEAD
        + DATA
        + MODELS
        + SCENE
        + CLASS
        + r"\s+前方\s*(\d+)\s*米\s*连续(?:至少)?\s*(\d+)\s*帧",
        command,
        re.I,
    )
    diag = re.fullmatch(
        LEAD + DATA + r"第\s*(\d+)\s*名\s*(" + "|".join(DIAGNOSTICS) + ")",
        command,
        re.I,
    )
    retest = re.fullmatch(
        LEAD + DATA + r"复测前\s*(\d+)\s*(?:个|名)(?:案例)?\s*(?:用)?\s*([\w ·\-、,]+)",
        command,
        re.I,
    )
    if diag or retest:
        ds = ((diag or retest)[1] or dataset).lower()
        if retest:
            data = evaluate_cases(
                ds, re.split("[、,]", retest[3]), count=int(retest[2])
            )
            count = data["results"][0]["case_count"]
            heading = (
                f"Cases included　**{count}**" if en else f"实际复测 **{count} 个案例**"
            )
            return (
                heading
                + "\n\n"
                + "\n\n".join(
                    f"{r['reference']} → **{r['candidate']}** · "
                    + ("Object frames " if en else "复测帧次 ")
                    + f"{r['evaluated']}/{r['requested']} · "
                    + (
                        "Repaired {} · New misses {}"
                        if en
                        else "修复 {} 点 · 新增漏分 {} 点"
                    ).format(r["totals"].get("fixed", "—"), r["totals"].get("new", "—"))
                    for r in data["results"]
                )
            )
        kind = DIAGNOSTICS[diag[3]]
        p = examine(ds, kind, case_rank=int(diag[2]))
        prefix = f"{p['scene']} · {p['category']} · {p['instance']}\n\n"
        if kind == "temporal":
            return (
                prefix
                + (
                    f"Full instance history · {p['observations']} observations"
                    if en
                    else f"完整实例轨迹 · 可见 {p['observations']} 帧"
                )
                + "\n\n"
                + ("Dominant class flips A / B" if en else "主类别变化次数 A / B")
                + f"　{p['a']['flips']} / {p['b']['flips']}"
                + (" · Comparable pairs A / B " if en else " · 可判定相邻帧对 A / B ")
                + f"{p['a']['transitions']} / {p['b']['transitions']}"
            )
        prefix += ("Scan " if en else "帧号 ") + str(p["frame"]) + " · "
        if kind == "boundary":
            return (
                prefix
                + (
                    "New misses near another GT class (0.2 m)"
                    if en
                    else "新增漏分中距异类真值点 0.2 米内"
                )
                + f"　{p['boundary']['new']} / {p['total']['new']}\n\n"
                + " · ".join(f"{k} {v}" for k, v in p["new_as"].items())
            )
        if kind == "camera":
            return (
                prefix
                + ("Frustum projection" if en else "视锥投影，可重叠")
                + "\n\n"
                + " · ".join(f"{r['camera']} {r['projected']}" for r in p["views"])
            )
        text = (
            prefix
            + ("Local single-view" if en else "独立单视图诊断")
            + "\n\n"
            + "\n\n".join(
                f"{p[k]['model']} · ECE {fmt(p[k]['ece_pp'])} pp · "
                + ("high-confidence errors " if en else "高置信错分 ")
                + str(p[k]["confident_errors"])
                for k in ("a", "b")
            )
        )
        if kind == "features":
            for side in ("a", "b"):
                r = p[side]
                text += (
                    "\n\n"
                    + side.upper()
                    + (" · feature channels " if en else " · 特征维数 ")
                    + str(r["channels"])
                )
                text += (" · centroid cosine " if en else " · 正误中心余弦 ") + fmt(
                    r["centroid_cosine"]
                )
                if "prototypes" in r:
                    all_points = r["prototypes"]["all"]
                    text += (
                        " · global / range cosine " if en else " · 全局 / 距离原型余弦 "
                    ) + " / ".join(fmt(v) for v in all_points[:2])
        return text
    if not (m or clip):
        return None
    ds, family, scene, category, mode = (m or clip).groups()[:5]
    ds = (ds or dataset).lower()
    if family and not (ds == "waymo" and family.lower() == "litept-s"):
        from .queries import selected

        models = selected(ds, [family + " Baseline", family + " RangeProto"])
    else:
        models = None
    with study(ds, models) as s:
        if m:
            return selection(
                s, category, scene, ACTIONS.get((mode or "").lower(), "summary"), en
            )
        result = search(
            s,
            [category],
            scene,
            front=True,
            radius=float(mode),
            minimum=int(clip[6]),
            limit=10,
            mode="drop",
        )
        remember(result)
        record("cases", result)
        label = f"{DISPLAY[ds]} · {' → '.join(s.meta['models'])}\n\n"
        label += (
            "Matched instances" if en else "符合条件的实例"
        ) + f"　**{result['matching']}**"
        if ds == "waymo":
            label += " · Estimated associations" if en else " · 聚类关联估计"
        for i, c in enumerate(result["cases"][:5], 1):
            label += f"\n\n{i}. {c['scene']} · {c['category']} · {c['instance']} · {c['first']}–{c['last']} · "
            label += (
                "mean drop {:.2f} pp · worst {} · {} new misses"
                if en
                else "平均下降 {:.2f} 个百分点 · 最差第 {} 帧 · 该帧新增漏分 {} 点"
            ).format(c["mean_drop_pp"], c["worst"], c["worst_new"])
        return label


def handle(command, page, messages, lang):
    from .single_commands import is_shortcut, run
    from .audit.agent import local as audit_local

    try:
        result = audit_local(command, page or {}, lang == "en")
        if result is not None:
            return dict(role="assistant",content=result,lang=lang)
    except (ValueError, OSError, RuntimeError, KeyError, sqlite3.Error, IndexError) as err:
        return dict(role="assistant",content=error_reply(err)["error"],lang=lang)

    if (
        not is_shortcut(command)
        and not re.match(LEAD, command, re.I)
        and not re.search("导出|下载|export|download", command, re.I)
    ):
        return None
    ds = current_dataset(page)
    try:
        repeated = repeat_export(command, messages, lang, ds)
        if repeated:
            return repeated
        answer = run(command, ds, lang == "en")
        if answer is None:
            answer = local(command.strip(), ds, lang == "en")
            if answer and ds == "semantickitti":
                import streamlit as st
                from .single_agent import ACTIVE

                st.session_state.pop(ACTIVE, None)
        if answer is None:
            return None
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        TimeoutExpired,
        sqlite3.Error,
    ) as ex:
        detail = error_reply(ex)["error"]
        answer = (
            detail
            if lang == "en"
            else "这次评测未完成。请检查数据集、模型、场景或已选案例。" + detail
        )
    reply = dict(role="assistant", content=answer, lang=lang)
    attach(reply, command)
    return reply
