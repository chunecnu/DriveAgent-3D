"""Evidence-based report shared by the interactive audit and the Agent."""

import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from . import catalog, impact
from .impact_evidence import examples, static_picks, read
from .publication import save_publication
from ...model_labels import model_label
from ..sources import EVIDENCE
from ..study import require_access

TITLES = [
    ("评审摘要", "Review summary"),
    ("错分方向", "Error directions"),
    ("持续失效专题", "Recurring issues"),
    ("距离与点数", "Distance and density"),
    ("运动与分级", "Motion and priority"),
    ("静态环境", "Static environment"),
    ("点云证据", "BEV evidence"),
    ("口径与复现", "Methods and scope"),
]
GROUPS = {
    "background": ("参与者 → 其他环境", "Actor → other environment"),
    "road": ("参与者 → 路面", "Actor → road"),
    "internal": ("参与者内部", "Within actors"),
    "ghost": ("环境 → 参与者", "Environment → actor"),
    "clear": ("固定设施 → 路面", "Structure → road"),
    "block": ("路面 → 固定设施", "Road → structure"),
    "other": ("其余环境间错分", "Other environment errors"),
}
RULES = [
    ("持续失效且在前方接近", "Sustained loss while closing ahead"),
    ("有一帧过半点分入环境", "Majority to environment in any scan"),
    ("部分分入环境或跨组错分", "Partial loss or cross-family errors"),
    ("仅组内类别混淆", "Within-family errors only"),
]
FORMATS = {
    "pdf": "application/pdf",
    "html": "text/html",
    "json": "application/json",
    "csv": "application/zip",
}


def pct(a, b):
    return f"{100 * a / b:.2f}%" if b else "—"


def short(s):
    return s if len(s) <= 22 else s.removeprefix("segment-")[:15] + "…"


def scope(d, en):
    s = d["spec"]
    if s.get("clips"):
        return str(len(s["clips"])) + (" clips" if en else " 个选段")
    if s.get("scene"):
        return short(s["scene"]) + (
            f" · {s['start']}–{s['end']}" if s.get("start") is not None else ""
        )
    return "Validation" if en else "验证集"


def hypothesis(a, b, en):
    def t(zh, eng):
        return eng if en else zh

    if "/" in b:
        return t(
            "片段存在并列去向，逐帧复核类别是否切换。",
            "Tied destinations. Check whether labels alternate across scans.",
        )
    kind = impact.direction(a, b)
    if kind == "internal":
        if impact.family(a) == impact.family(b):
            return t(
                "参与者大类仍保留。复核类别切换是否改变跟踪关联与轨迹预测。",
                "The actor family is retained. Check track continuity and class-conditioned forecasts.",
            )
        return t(
            "目标仍被判为参与者，但类型发生跨组变化。复核相邻对象是否粘连及类别切换时刻。",
            "Check merged neighboring tracks and the onset of the actor-family switch.",
        )
    if kind == "road":
        return t(
            "检查贴地轮廓与路面的分界，再对照前后帧确认目标主体是否也被判成路面。",
            "Compare the contact boundary with the object interior across adjacent scans.",
        )
    if kind == "ghost":
        return t(
            "回查错点是否连片、是否跨帧保持，再核实下游是否产生虚假轨迹。",
            "Check spatial connectivity and persistence before looking for a false downstream track.",
        )
    if kind in ("clear", "block"):
        return t(
            "把边界错点与成片结构分开，叠加实际规划路径后再判断可通行区域是否变化。",
            "Separate edge points from contiguous patches and compare with the actual planned path.",
        )
    if b in ("building", "manmade", "vegetation", "fence", "trunk", "tree-trunk"):
        return t(
            "优先核对目标与相邻背景的分界、实例归属和可见点数。用同距离、相近点数的正确样本排查背景混入。",
            "Inspect the object boundary and assignment. Compare correctly labeled objects at similar distance and support for background leakage.",
        )
    return t(
        "复核真值边界和相邻帧，区分局部错分与整目标持续失效。",
        "Check annotation boundaries and adjacent scans to separate partial from sustained loss.",
    )


def findings(d, en=False):
    def t(zh, eng):
        return eng if en else zh

    out = []
    if d["top"]:
        x = d["top"][0]
        n, k = x["events"], x["ids"]
        out.append(
            (
                x["category"] + " → " + x["main"],
                t(
                    f"按涉及 ID 数居首。{n:,} 个持续片段涉及 {k:,} 个关联 ID、{x['scenes']} 个场景，占持续片段的 {pct(n, d['sustained']['events'])}。",
                    f"Leads by ID count. {n:,} episodes across {k:,} IDs in {x['scenes']} scenes, {pct(n, d['sustained']['events'])} of sustained episodes. ",
                )
                + hypothesis(x["category"], x["main"], en),
            )
        )
    elif d["events"]:
        e = d["events"][0]
        out.append(
            (
                t("持续条件无命中", "No sustained episodes"),
                t(
                    f"有 {len(d['events']):,} 个低召回片段。优先检查 {e['category']} 的短暂失效和点数不足。",
                    f"Check brief failures and low point counts in {len(d['events']):,} low-recall episodes, starting with {e['category']}.",
                ),
            )
        )
    else:
        out.append(
            (
                t("实例筛选结果", "Instance results"),
                t(
                    "没有低召回片段。请结合真值覆盖与未关联点判断，不能据此认定全部预测正确。",
                    "No qualifying episodes. Check support and unassigned points before concluding that the model performs well.",
                ),
            )
        )
    f = next((x for x in d["flows"] if x["group"] in ("background", "road")), None)
    if f:
        out.append(
            (
                t("参与者语义丢失", "Loss of actor semantics"),
                t(
                    f"参与者分入环境的错点中，{f['gt']} → {f['pred']} 最多，共 {f['count']:,} 点，占该真值类 {pct(f['count'], f['gt_total'])}。按点数排查时，应和实例排名交叉核对。",
                    f"{f['gt']} → {f['pred']} leads actor-to-environment errors with {f['count']:,} points ({pct(f['count'], f['gt_total'])} of that GT class). Cross-check the ID ranking.",
                ),
            )
        )
    if d["pins"]:
        a = d["pins"][0]
        out.append(
            (
                t("近距环境误判", "Near-field environment"),
                t(
                    f"近距单帧峰值为 {a['gt']} → {a['pred']}，共 {a['within30']:,} 点。",
                    f"Peak near-field pair {a['gt']} → {a['pred']}, {a['within30']:,} points. ",
                )
                + hypothesis(a["gt"], a["pred"], en),
            )
        )
    if len(out) < 2:
        out.append(
            (
                t("覆盖检查", "Coverage"),
                t(
                    f"有效 {d['ok']:,} 帧，错分 {d['errors']:,} 点。请查看全量类别流向，短帧段无法支持长期趋势判断。",
                    f"{d['ok']:,} valid scans and {d['errors']:,} errors. Inspect all error directions. Short clips cannot establish long-term trends.",
                ),
            )
        )
    return out


def slices(d):
    # Default to the most widespread issue, then the most supported actor.
    support = {a: x.get("observations", 0) for a, x in d["stats"].items()}
    cat = (
        d["top"][0]["category"]
        if d["top"]
        else max(support, key=support.get, default=None)
    )
    if not support.get(cat):
        return None, {}, {}
    a = {(x["axis"], x["band"]): x for x in d["slices"] if x["category"] == cat}
    return (
        cat,
        {b: x for (k, b), x in a.items() if k == "joint"},
        {b: x for (k, b), x in a.items() if k == "motion"},
    )


def contrast(rows, en):
    def t(zh, eng):
        return eng if en else zh

    result = []
    for tag, label in [("near", "<30 m"), ("far", "≥30 m")]:
        a, b = [rows.get(tag + "-" + x) for x in ("sparse", "dense")]
        if not a or not b or min(a["total"], b["total"]) < 20:
            result.append(
                (
                    label,
                    t(
                        "点数分组至少一侧少于 20 次观测，暂不判断差异。",
                        "One or both groups have fewer than 20 observations. Withhold comparison.",
                    ),
                )
            )
            continue
        diff = 100 * (a["major"] / a["total"] - b["major"] / b["total"])
        which = (
            t("稀疏组", "sparser group")
            if diff > 0
            else t("点数较多组", "denser group")
        )
        result.append(
            (
                label,
                t(
                    f"1–9 点组减去 ≥10 点组，相差 {diff:+.2f} 个百分点。按实例去重后复核{which}的目标边界与可见点变化。",
                    f"Sparse minus dense is {diff:+.2f} pp. Check outlines and visibility by ID in the {which}.",
                )
                if abs(diff) >= 0.005
                else t(
                    "两组比例在当前精度下一致。", "Rates agree at displayed precision."
                ),
            )
        )
    return result


def document(d, en=False):
    from .motion import BANDS, edges

    def t(zh, eng):
        return eng if en else zh

    require_access(d["ds"])
    cat, joint, speed = slices(d)
    limits = (0, *edges(cat)) if cat else (0,) * 5
    speeds = [
        (
            b,
            ("≥" + str(limits[i]) if i == 4 else f"{limits[i]}–{limits[i + 1]}")
            if i < 5
            else t("未知", "Unknown"),
        )
        for i, b in enumerate(BANDS)
    ]
    eligible = [
        b
        for b, label in speeds[:-1]
        if speed.get(b, {}).get("total", 0) >= 20 and speed[b]["major"] > 0
    ]
    worst = max(
        eligible, key=lambda b: speed[b]["major"] / speed[b]["total"], default=None
    )
    plates = [read(d, x) for x in examples(d)]
    checks = [read(d, x) for x in static_picks(d)]
    if not checks and not plates:
        f = next((x for x in d["flows"] if x["group"] != "correct"), None)
        if f:
            checks = [read(d, f)]
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=True,
        undefined=StrictUndefined,
    )
    return env.get_template("impact.html").render(
        d=d,
        en=en,
        t=t,
        pct=pct,
        short=short,
        num=lambda n: f"{n:,}",
        titles=[x[int(en)] for x in TITLES],
        rules=[x[int(en)] for x in RULES],
        groups={k: v[int(en)] for k, v in GROUPS.items()},
        dataset=catalog.DISPLAY[d["ds"]],
        model=model_label(d["model"]),
        scope=scope(d, en),
        basis=EVIDENCE[d["ds"]],
        receipt=impact.key(d["spec"])[:12],
        findings=findings(d, en),
        cat=cat,
        joint=joint,
        contrast=contrast(joint, en),
        speed=speed,
        speeds=speeds,
        worst=worst,
        plates=plates,
        checks=checks,
        advice=lambda a, b: hypothesis(a, b, en),
    )


def export(d, fmt, en=False):
    require_access(d["ds"])
    with catalog.opened(d["ds"], d["model"], d["revision"]):
        pass
    if fmt not in FORMATS:
        raise ValueError("Expected pdf, html, csv or json")

    def encode(val):
        return json.dumps(val, ensure_ascii=False, allow_nan=False).encode()

    if fmt == "json":
        return encode(dict(d, findings=findings(d, en)))
    if fmt == "csv":
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            tables = ["events", "pins", "topics", "slices", "flows"]
            z.writestr(
                "summary.json",
                encode(
                    dict(
                        {k: v for k, v in d.items() if k not in tables},
                        findings=findings(d, en),
                    )
                ),
            )
            for key in tables + ["sustained"]:
                rows = (
                    [r for r in d["events"] if impact.batch(r)]
                    if key == "sustained"
                    else d[key]
                )
                buf = io.StringIO()
                if rows:
                    writer = csv.DictWriter(buf, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                z.writestr(key + ".csv", buf.getvalue().encode("utf-8-sig"))
        return out.getvalue()
    html = document(d, en)
    if fmt == "html":
        return html.encode()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "impact.pdf"
        save_publication(path, fmt, html)
        return path.read_bytes()
