"""Render the same offline, evidence-backed document for the workstation, Agent and CLI."""

from __future__ import annotations

import json
import sqlite3
from itertools import islice
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from ...model_labels import model_label
from ..metrics import ratio
from .case_study import read_patch
from .catalog import DISPLAY
from .diagnosis import (
    distance_profile,
    label,
    pct,
    point_facts,
    select_examples,
    takeaways,
)
from .events import EVENT_EN as EN, EVENT_ZH as ZH
from .plates import plate

ROOT = Path(__file__).parent
DENSITY_LABELS = ("1-5", "6-10", "11-20", "21-50", "51-100", "101+")


def _range_notes(d, en):
    if not d:
        return

    def t(a, b):
        return b if en else a

    w, b = d["weak"], d["best"]
    name = label(d["name"], en)
    if w and b and b["recall"] - w["recall"] > 0.05:
        delta = b["recall"] - w["recall"]
        title = t(
            f"{name}召回率在 {w['group']} m 最低",
            f"{name.capitalize()} recall is lowest at {w['group']} m",
        )
        lead = t(
            f"在 {b['group']} m 为 {pct(b['recall'])}，在 {w['group']} m 为 {pct(w['recall'])}，相差 {delta:.1f} 个百分点。",
            f"{pct(b['recall'])} at {b['group']} m vs {pct(w['recall'])} at {w['group']} m, a {delta:.1f} point gap.",
        )
    else:
        title = t(
            f"{name}随距离和点数的表现", f"{name.capitalize()} by range and point count"
        )
        lead = (
            t(
                "有足够真值点的区间召回率接近。",
                "Supported intervals have similar recall.",
            )
            if b
            else t(
                "至少两个区间各有 100 个真值点时才比较距离差异。",
                "Fewer than two bins have 100 labels. A trend is not supported.",
            )
        )
    if w and w["dest"]:
        lead += (
            t(
                f"该区间{w['fn']:,} 个漏分点中有 {pct(w['share'])} 被判为{label(w['dest'])}。",
                f" In the weakest bin, {pct(w['share'])} of {w['fn']:,} misses became {w['dest']}.",
            )
            if b and b["recall"] - w["recall"] > 0.05
            else ""
        )
    matrix = d["matrix"]
    counts = list(DENSITY_LABELS)
    for i, (lo, hi) in enumerate(
        zip((1, 6, 11, 21, 51, 101), (5, 10, 20, 50, 100, None))
    ):
        if hi is not None and hi < d["min_points"]:
            continue
        a = max(lo, d["min_points"])
        counts[i] = str(a) if a == hi else f"{a}-{hi}" if hi else f"{a}+"
    d["density_labels"] = counts
    if d["contrast"]:
        _, i, lo, hi = d["contrast"]
        (a, am), (z, zm) = matrix[i, lo], matrix[i, hi]
        ra, rz = ratio(am, a), ratio(zm, z)
        band = d["bins"][i]["group"].replace("-", "–")
        lo_name, hi_name = (counts[k].replace("-", "–") for k in (lo, hi))
        data = t(
            f"{band} m 内，{lo_name} 点组全漏率为 {pct(ra)}，{hi_name} 点组为 {pct(rz)}，相差 {abs(ra - rz):.1f} 个百分点。",
            f"At {band} m, the miss rate was {pct(ra)} for {lo_name} points and {pct(rz)} for {hi_name} points, a {abs(ra - rz):.1f} point gap.",
        )
    else:
        data = t(
            "同一距离内没有两组各满 20 次观测，暂不比较点数组。",
            "No distance band contains two groups with 20 observations each.",
        )
    d.update(
        has_objects=bool(matrix[:, :, 0].sum()), title=title, lead=lead, finding=data
    )


def _trace(data):
    """Keep the full denominator in long tracks; each column is a sum over adjacent scans."""
    trace = data.get("trace", [])
    group = max(1, (len(trace) + 71) // 72)
    bars = []
    for start in range(0, len(trace), group):
        block = trace[start : start + group]
        n = sum(p[1] for p in block)
        good = sum(p[2] for p in block)
        bars.append((block[0][0], block[-1][0], n, n - good))
    data.update(bars=bars, peak=max((b[2] for b in bars), default=0), step=group)


def _case_copy(a, names, en):
    def t(zh, eng):
        return eng if en else zh

    c = a["case"]
    name = label(names[c["cls"]], en)
    n = c["last"] - c["first"] + 1
    k = c["kind"]
    miss = c["errors"]
    dest = label(names[c["major"]], en) if c["major"] is not None else None
    tag = [(EN if en else ZH)[int(i) - 1] for i in c["tags"].split(",")]
    if k == "object":
        frac = ratio(miss, c["support"])
        if miss == c["support"] and n > 1:
            headline = t(
                f"{name}连续 {n} 帧全漏",
                f"{name.capitalize()} completely missed for {n} scans",
            )
        else:
            headline = t(
                f"{name}漏分 {miss:,} 点，占该实例真值的 {pct(frac)}",
                f"{miss:,} missed {name} points ({pct(frac)} of labels)",
            )
        note = t(
            f"该实例共 {c['support']:,} 个真值点，命中 {c['support'] - miss:,} 个。漏分点最常被判为{dest}。",
            f"{c['support'] - miss:,} hits out of {c['support']:,} labels. Most frequent wrong prediction: {dest}.",
        )
        if dest is None:
            note = t(
                f"该实例 {c['support']:,} 个真值点中漏分 {miss:,} 个。多种误分类别并列。",
                f"{miss:,} of {c['support']:,} labels missed. Several destinations are tied.",
            )
            dest = t("各误分类别", "the tied classes")
        action = t(
            f"固定这个实例和帧段，核对{dest}与{name}在相邻帧的变化。复测同时记录命中点、连续全漏长度和新增漏分。",
            f"Inspect {name} vs {dest} on adjacent scans. Retest the same object for hits, sustained misses and new errors.",
        )
    elif k == "pair":
        headline = t(
            f"{miss:,} 个{name}点被判为{dest}",
            f"{miss:,} {name} points predicted as {dest}",
        )
        note = t(
            f"该误分方向占本帧{name}全部 {c['support']:,} 个真值点的 {pct(ratio(miss, c['support']))}。只高亮这一种错误。",
            f"This pair accounts for {pct(ratio(miss, c['support']))} of the {c['support']:,} true {name} points in this scan. Only this pair is highlighted.",
        )
        action = t(
            f"沿高亮区域复查{name}与{dest}的标注边界。分别核对双向错分，避免只减少一种错误却增加反向误报。",
            f"Inspect the boundary between {name} and {dest}. Track both directions so a gain does not hide new reverse errors.",
        )
    elif k in ("fp", "cell"):
        headline = t(
            f"{name}出现 {miss:,} 个误报点", f"{miss:,} false {name} predictions"
        )
        note = (
            t(
                f"本帧预测为{name}的 {c['support']:,} 个点中，{pct(ratio(miss, c['support']))} 来自其他类别。",
                f"{pct(ratio(miss, c['support']))} of {c['support']:,} predicted {name} points belong to another class.",
            )
            if k == "fp"
            else t(
                f"同一世界坐标网格在 {n} 帧里持续误报。网格内的点未必属于同一物体。",
                f"False positives persisted for {n} scans in the same world grid cell. This does not identify a single object.",
            )
        )
        action = t(
            f"先核对误报点的真值来源。复测时同时检查{name}的精确率和召回率，防止用更多漏分换取较少误报。",
            f"Check the original labels. Track both precision and recall for {name} to catch new misses.",
        )
    else:
        headline = t(
            f"{name}出现{tag[0]}，涉及 {miss:,} 点",
            f"{name.capitalize()} · {tag[0]} · {miss:,} points",
        )
        unit = {
            "edge": t(
                "与异类真值相距不超过 0.2 m 的点",
                "points within 0.2 m of a different label",
            ),
            "interior": t(
                "与异类真值相距超过 0.2 m 的点",
                "points farther than 0.2 m from a different label",
            ),
            "area": t("最大的四邻域连通漏分区", "the largest connected missed area"),
        }[k]
        note = t(
            f"图中只标出{unit}中的错误。本帧该类共有 {c['support']:,} 个真值点。",
            f"Only errors among {unit} are shown. This scan has {c['support']:,} true {name} points.",
        )
        action = t(
            "对照相邻帧，区分局部边缘偏移与整片漏分。复测分别记录边界和内部的漏分点数。",
            "Check adjacent scans for boundary shifts or missing regions. Retest edge and interior counts separately.",
        )
    if k == "pair" and a.get("boundary") is not None:
        inside = miss - a["boundary"]
        hits = next((v for cat, v in a["details"] if cat == names[c["cls"]]), 0)
        fn = c["support"] - hits
        note = t(
            f"本帧{name}共漏分 {fn:,} 点，其中 {miss:,} 点被判为{dest}，占该类漏分的 {pct(ratio(miss, fn))}。",
            f"Of {fn:,} missed {name} points, {miss:,} became {dest} ({pct(ratio(miss, fn))}).",
        )
        action = t(
            f"这 {miss:,} 点中，{inside:,} 点距最近的异类标注超过 0.2 m，另有 {a['boundary']:,} 点在边界附近。",
            f"{inside:,} of these are more than 0.2 m from any different label. The other {a['boundary']:,} lie near a boundary.",
        )
    if k in ("fp", "cell", "edge", "interior", "area") and a.get("details"):
        cat, num = a["details"][0]
        direction = (
            f"{label(cat, en)} → {name}" if a["fp"] else f"{name} → {label(cat, en)}"
        )
        action = t(
            f"定位帧以 {direction} 为主，共 {num:,} 点，占当前高亮错误的 {pct(ratio(num, a['error']))}。",
            f"{direction} accounts for {num:,} points ({pct(ratio(num, a['error']))}) in the highlighted errors on this scan.",
        )
    if k == "object" and a.get("trace") and n > 1 and miss == c["support"]:
        sizes = [x[1] for x in a["trace"]]
        note = t(
            f"每帧有 {min(sizes):,} 到 {max(sizes):,} 个真值点。整段 {miss:,} 点无一命中，最常被判为{dest}。",
            f"{min(sizes):,} to {max(sizes):,} labels per scan. All {miss:,} were missed, most often as {dest}.",
        )
    if k == "object" and a.get("details"):
        cat, num = a["details"][0]
        action = t(
            f"定位帧漏分 {a['error']:,} 点，其中 {num:,} 点被判为{label(cat)}。",
            f"In the focus scan, {num:,} of {a['error']:,} misses were predicted as {cat}.",
        )
    a.update(name=name, title=headline, note=note, action=action, tag=tag, n=n)
    _trace(a)


def _case_bundle(r, c, hero, en, *, comparison=False, photos=False):
    try:
        a = plate(r, c, hero, comparison=comparison, photos=photos)
    except (ValueError, FileNotFoundError, OSError, sqlite3.Error, IndexError):
        # Never substitute another frame or a generic picture for missing point evidence.
        a = dict(
            case=c, images={}, trace=[], details=[], whole=None, photo=None, strip=[]
        )
    a["study"] = (
        read_patch(a["patch"], r.names, c, a["strip"], en=en)
        if a.get("patch")
        else None
    )
    _case_copy(a, r.names, en)
    return a


def _scope(r, filters, facts, en):
    def t(a, b):
        return b if en else a

    rules = r.spec["rules"]
    labels = EN if en else ZH
    test = []
    if facts["selected"]:
        test.extend(label(r.names[i], en) for i in facts["selected"][:3])
        if len(facts["selected"]) > 3:
            test.append("+" + str(len(facts["selected"]) - 3))
    if filters.get("codes"):
        test.extend(labels[int(i) - 1] for i in filters["codes"][:3])
        if len(filters["codes"]) > 3:
            test.append("+" + str(len(filters["codes"]) - 3))
    if rules.get("front_only"):
        test.append(t("前方 x > 0", "ahead x > 0"))
    if rules.get("half_width"):
        test.append(f"|y| ≤ {rules['half_width']:g} m")
    lo, hi = rules.get("min_distance"), rules.get("max_distance")
    if hi:
        test.append(f"[{lo or 0:g}, {hi:g}) m")
    elif lo:
        test.append(f"≥ {lo:g} m")
    if rules["min_points"] > 1:
        test.append(
            t(f"每帧 ≥ {rules['min_points']} 点", f"≥ {rules['min_points']} pts / scan")
        )
    if 11 in (filters.get("codes") or []) or 16 in (filters.get("codes") or []):
        test.append(
            t(
                f"连续 ≥ {rules['minimum']} 帧",
                f"≥ {rules['minimum']} consecutive scans",
            )
        )
    if filters.get("priority") is not None:
        test.append("P" + str(filters["priority"]))
    if filters.get("unique"):
        test.append(t("同实例去重", "deduplicated"))
    if filters.get("frames", 1) > 1:
        test.append(t(f"至少 {filters['frames']} 帧", f"min {filters['frames']} scans"))
    if filters.get("errors", 1) > 1:
        test.append(
            t(f"至少 {filters['errors']} 错点", f"min {filters['errors']} errors")
        )
    return " · ".join(test) or t("全部类型", "All types")


def _table_rows(tables):
    result = {}
    for key, source in tables:
        result[key] = (
            list(source) if key in ("checks", "retest") else list(islice(source, 100))
        )
    return result


def _connect_evidence(briefs, plates, facts, names, en):
    """Link charts to the exact class or direction illustrated, never just the first case."""
    low = facts["low"]
    pair = facts["pairs"][0] if facts["pairs"] else None
    for k in ("weaknesses", "confusion"):
        brief = briefs.get(k)
        if not brief:
            continue
        for i, plate_ in enumerate(plates):
            u = plate_["study"]
            if not u:
                continue
            p, c = plate_["patch"], plate_["case"]
            if k == "weaknesses":
                if not low or names[p.src] != low["category"]:
                    continue
            elif not pair or (names[p.src], names[p.dst]) != (
                pair["truth"],
                pair["dest"],
            ):
                continue
            brief.reference = f"study{i}"
            target = f"{u['src']} → {u['dst']}"
            brief.finding = (
                f"{target} · #{c['id']} · Scan {c['focus']} "
                if en
                else f"{target}　案例 #{c['id']} · 第 {c['focus']} 帧　"
            ) + u["observation"]
            brief.check = (
                u["caution"] + " " + u["hypothesis"] if k == "confusion" else u["check"]
            )
            break


def document(r, meta, tables, en, focus=None, *, appendix=False, photos=False):
    from . import chapter_evidence, figures, topics
    from .export import SECTIONS

    def t(zh, eng):
        return eng if en else zh

    filters = meta["case_filters"]
    facts = point_facts(r, filters)
    d = distance_profile(r, facts)
    if d:
        d["min_points"] = r.spec["rules"]["min_points"]
    _range_notes(d, en)
    parts = meta["sections"]
    examples = (
        select_examples(r, facts, filters, focus)
        if "cases" in parts and meta.get("raw_case_count", meta["matching"])
        else []
    )
    event = meta.get("event_analysis", {}).get("selected")
    tail = meta.get("tail_analysis", {}).get("leading", [])
    if tail and not event:
        v = tail[0]
        event = dict(
            kind="object",
            id=0,
            uid=v["instance"],
            cls=r.names.index(v["category"]),
            scene=v["scene"],
            focus=v["focus"],
            first=v["focus"],
            last=v["focus"],
            distance=v["distance"],
            tags="01",
            errors=v["points"],
            support=v["points"],
            major=r.names.index(v["major"]) if v["major"] else None,
            span_s=0,
            source_ids=[],
            priority=None,
        )
    if event:
        examples = [
            event,
            *[c for c in examples if c["id"] not in event["source_ids"]][:2],
        ]
    hero = (
        0
        if event or focus or facts["selected"] or filters.get("codes")
        else len(examples) - 1
    )
    plates = [
        _case_bundle(r, c, i == hero, en, comparison=True, photos=photos)
        for i, c in enumerate(examples)
    ]
    previews = _table_rows(tables)
    checks = previews.get("checks", [])
    retests = previews.get("retest", [])
    data = meta["spec"]
    ds = data["dataset"]
    ranges = data["scene"] or (
        t("序列 08", "Sequence 08")
        if ds == "semantickitti"
        else t(
            f"验证集 · {meta['scenes']} 个场景", f"Validation · {meta['scenes']} scenes"
        )
    )
    if data.get("clips"):
        ranges = t(
            f"自选 {len(data['clips'])} 个片段", f"{len(data['clips'])} selected clips"
        )
    if data["start"] is not None:
        ranges += f" · {data['start']:06}-{data['end']:06}"
    src = {
        "semantickitti": t("使用原生实例 ID", "Native instance IDs"),
        "waymo": t(
            "实例由聚类和位姿估计，非真值 ID",
            "Estimated clusters and poses, no ground-truth IDs",
        ),
        "nuscenes": t(
            "以同类唯一标注框关联实例",
            "Object evidence from unambiguous annotated boxes",
        ),
    }[ds]
    # Bound the number of pages. Raw exports follow the independent streaming path.
    profile = bool(
        d
        and set(parts).intersection(
            ("density", "objects", "tracks", "slices", "range_pairs", "cases")
        )
    )
    pages = ["overview", "classes"]
    if "confusion" in parts or "range_pairs" in parts:
        pages.append("matrix")
    if facts["pairs"] and "range_pairs" in parts:
        pages.append("flow")
    if profile:
        pages.append("range")
    if "slices" in parts:
        pages.append("space")
    if (
        profile
        and d["has_objects"]
        and set(parts).intersection(("objects", "density", "tracks"))
    ):
        pages.append("density")
    if "frames" in parts or "frame_classes" in parts:
        pages.append("frames")
    for i, example in enumerate(plates):
        pages.append(f"case{i}")
        if example["study"]:
            pages.append(f"study{i}")
    if any(a["strip"] for a in plates):
        pages.append("sequence")
    if any(a["photo"] for a in plates):
        pages.append("cameras")
    if checks or retests:
        pages.append("checks")
    pages.append("actions")
    order = sorted(
        r.summary["rows"], key=lambda v: (v["iou"] is None, v["iou"] or 0, -v["gt"])
    )
    charts = figures.build(r, facts, d, order, en, pages)
    extra = [name for name in parts if name in ("events", "batch", "long_tail")]
    briefs = (
        topics.build(
            r, meta if appendix else {**meta, "sections": extra}, facts, en, previews
        )
        if appendix or extra
        else {}
    )
    proofs = chapter_evidence.build(r, meta, facts, charts, d, briefs, en)
    if "matrix" in proofs:
        charts["confusion"] = figures.confusion(r, en, proofs["matrix"]["indices"])
    all_pages = pages.copy()
    if briefs:
        _connect_evidence(
            {k: v for k, v in briefs.items() if "tab-" + k not in proofs},
            plates,
            facts,
            r.names,
            en,
        )
        all_pages.append("tables")
        all_pages.extend("tab-" + key for key, item in briefs.items() if item)
    env = Environment(
        loader=FileSystemLoader(str(ROOT)), autoescape=True, undefined=StrictUndefined
    )
    html = env.get_template("publication.html").render(
        en=en,
        t=t,
        lab=lambda n: label(n, en),
        meta=meta,
        rows=r.summary["rows"],
        data={**data, "model": model_label(data["model"])},
        ds=DISPLAY[ds],
        scope=ranges,
        source=src,
        f=facts,
        d=d,
        charts=charts,
        proofs=proofs,
        ordered=order,
        hero=hero,
        pinned=bool(focus and plates and plates[0]["case"]["id"] == focus),
        head=takeaways(facts, en),
        pct=pct,
        ratio=ratio,
        fmt=lambda x: "—" if x is None else f"{x:,}",
        plates=plates,
        pages=pages,
        parts=parts,
        checks=checks,
        retests=retests,
        model_label=model_label,
        filt=_scope(r, filters, facts, en),
        sections=SECTIONS,
        previews=previews,
        manifest=json.dumps(meta, ensure_ascii=False, indent=2),
        css=(ROOT / "publication.css").read_text(),
        all_pages=all_pages,
        topics=briefs,
        unavailable=topics.UNAVAILABLE,
        colors=figures.SERIES,
        topic_chart=figures.topic_chart,
    )
    return html, {k: len(v) for k, v in previews.items()}


def save_publication(path, fmt, html):
    if fmt == "html":
        path.write_text(html, encoding="utf-8")
    else:
        from weasyprint import HTML, default_url_fetcher

        def embedded(url, *args, **kwargs):
            if not url.startswith(
                ("data:image/png;base64,", "data:image/jpeg;base64,")
            ):
                raise ValueError("No external resources in reports")
            return default_url_fetcher(url, *args, **kwargs)

        HTML(string=html, url_fetcher=embedded).write_pdf(str(path))


def excel_summary(wb, r, meta, en, focus):
    """Keep the streaming workbook. Only the cover and one scan are retained."""
    import base64
    import io

    from openpyxl.cell import WriteOnlyCell
    from openpyxl.drawing.image import Image
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.workbook.defined_name import DefinedName
    from openpyxl.worksheet.hyperlink import Hyperlink

    from .export import SECTIONS

    def t(zh, eng):
        return eng if en else zh

    s = wb.create_sheet(t("诊断摘要", "Review"))
    s.sheet_view.showGridLines = False
    for i, w in enumerate((26, 17, 17, 17, 17, 22), 1):
        s.column_dimensions[get_column_letter(i)].width = w
    f = point_facts(r, meta["case_filters"])
    cards = (
        select_examples(r, f, meta["case_filters"], focus)
        if "cases" in meta["sections"] and meta.get("raw_case_count", meta["matching"])
        else []
    )
    links = [
        k
        for k in ("classes", "weaknesses", "slices", "confusion", "frames", "cases")
        if k in meta["sections"] and (k != "cases" or meta.get("raw_case_count", meta["matching"]))
    ]
    if not f["ev"] and "weaknesses" in links:
        links.remove("weaknesses")
    n = 0

    def add(values, *, height=24, band=False, links=None, heading=False):
        nonlocal n
        n += 1
        s.row_dimensions[n].height = height
        if len(values) == 1 and not links:
            s.merged_cells.add(f"A{n}:F{n}")
        cells = []
        for i, v in enumerate(values):
            c = WriteOnlyCell(s, value=v)
            if isinstance(v, str):
                c.data_type = "s"
            if links:
                c.hyperlink = Hyperlink(
                    ref=get_column_letter(i + 1) + str(n),
                    location=f"'{links[i]}'!A1",
                    display=v,
                )
            c.font = Font(
                name="Calibri",
                size=14 if heading else 11,
                bold=band or bool(links),
                color="FFFFFF" if band else ("126D60" if links else "182D3C"),
                underline="single" if links else None,
            )
            c.fill = PatternFill(
                "solid",
                fgColor="172D3C" if band else ("EFF5F3" if n % 2 == 0 else "FFFFFF"),
            )
            c.alignment = Alignment(
                horizontal="left" if not i else "center",
                vertical="center",
                indent=1 if not i else 0,
                wrap_text=True,
            )
            cells.append(c)
        s.append(cells)

    add(
        [
            "DriveAgent-3D    /    "
            + DISPLAY[r.spec["dataset"]]
            + "    ·    "
            + model_label(r.spec["model"])
        ],
        band=True,
        height=35,
        heading=True,
    )
    add(
        [
            f"mIoU  {pct(meta['miou'], 2)}     ·     "
            + t("有效帧", "Scans")
            + f"  {meta['coverage']['ok']:,} / {meta['expected']:,}     ·     "
            + t("有效点", "Points")
            + f"  {meta['points']:,}"
        ],
        height=30,
    )
    if links:
        add([SECTIONS[k][int(en)] for k in links], links=links, height=38)
    # This named link resolves after all sheets (including split tables) are written.
    directory = WriteOnlyCell(s, value=t("完整工作表目录 ↓", "Full sheet index ↓"))
    directory.hyperlink = Hyperlink(ref=f"A{n + 1}", location="SheetIndex")
    directory.font = Font(name="Calibri", color="126D60", bold=True, underline="single")
    s.append([directory])
    n += 1
    for v in takeaways(f, en):
        add([v], height=38)
    if cards:
        a = _case_bundle(r, cards[0], True, en)
        add(
            [
                a["title"]
                + "    /    "
                + t("定位帧", "Focus")
                + f"  {cards[0]['focus']:06}"
            ],
            band=True,
            height=27,
        )
        add([a["note"]], height=36)
        if a["images"]:
            for idx, key in enumerate(("plan", "detail")):
                image = Image(
                    io.BytesIO(base64.b64decode(a["images"][key].split(",")[1]))
                )
                image.width, image.height = 365, 186
                s.add_image(image, ("D" if idx else "A") + str(n + 1))
            add([""], height=148)
            add(
                [
                    t(
                        "左图为俯视，右图为局部。橙红表示漏分，黄色表示误报，绿色表示命中。",
                        "Plan and detail. Orange-red shows misses, yellow false positives, green hits.",
                    )
                ],
                height=25,
            )
        study = a["study"]
        if study:
            for heading, text in (
                (
                    t("错误位置", "Location"),
                    study["where"]
                    + "  "
                    + study["observation"]
                    + " "
                    + study["caution"],
                ),
                (t("可能原因", "Hypothesis"), study["hypothesis"]),
                (t("验证方法", "Verification"), study["check"]),
            ):
                add([heading + "    " + text], height=68 if en else 48)
        else:
            add([a["action"]], height=36)
    if r.spec["dataset"] == "waymo":
        add(
            [
                t(
                    "实例由点云聚类和位姿关联估计。",
                    "Object identities are estimated from clusters and poses.",
                )
            ]
        )
    add(
        t(
            ["类别", "IoU", "精确率", "召回率", "漏分点", "误报点"],
            ["Class", "IoU", "Precision", "Recall", "FN", "FP"],
        ),
        band=True,
    )
    for v in f["ev"][:6]:
        x = r.summary["rows"][r.names.index(v["category"])]
        add(
            [
                label(x["category"], en),
                pct(x["iou"], 2),
                pct(x["precision"]),
                pct(x["recall"]),
                x["fn"],
                x["fp"],
            ]
        )

    # Link only sheets actually created by the streaming writer, including all parts.
    wb.defined_names.add(DefinedName("SheetIndex", attr_text=f"'{s.title}'!$A${n + 1}"))
    add(
        [
            t(
                "完整目录    /    点击表名跳转，点击目标表的 A1 返回",
                "Full index    /    Select a sheet. Click its first header to return.",
            )
        ],
        band=True,
        height=32,
    )
    titles = {
        **SECTIONS,
        "manifest": ("复现条件", "Provenance"),
        "row_counts": ("各表行数", "Row counts"),
    }

    def index_sheet(name, sheet, part):
        suffix = f"  ·  {part}" if part > 1 else ""
        add([titles[name][int(en)] + suffix, sheet], links=[sheet, sheet], height=32)

    return index_sheet
