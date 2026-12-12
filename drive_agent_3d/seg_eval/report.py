"""Deterministic, in-memory exports. Only numerical evidence and the chosen scope go in a report."""

import csv
import json
import re
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import single_report

FORMATS = {"xlsx": "Excel", "html": "HTML", "csv": "CSV", "json": "JSON"}
MIME = {
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "html": "text/html",
    "csv": "text/csv",
    "json": "application/json",
    "zip": "application/zip",
}
DISPLAY = {"nuscenes": "nuScenes", "semantickitti": "SemanticKITTI", "waymo": "Waymo"}
LABELS = {
    "summary": "总体表现",
    "classes": "类别指标",
    "density": "实例点数",
    "density_distance": "点数与距离",
    "distance": "距离分段",
    "opposite": "IoU 升、召回降",
    "confusions": "误分方向",
    "worst_scenes": "场景 IoU 退化",
    "worst_frames": "帧 IoU 退化",
    "recall_frames": "帧召回退化",
    "recall_scenes": "场景召回退化",
    "new_frames": "新增漏分排行",
    "cases": "连续案例",
    "temporal": "时序稳定性",
    "timeline": "逐帧召回",
    "boundary": "近边界分析",
    "camera": "相机投影",
    "confidence": "置信度",
    "features": "分类头特征",
    "anchors": "距离原型",
    "calibration": "置信度分箱",
    "retest": "批量复测",
    "observations": "复测明细",
    "model": "模型",
    "category": "类别",
    "scene": "场景",
    "instance": "实例",
    "frame": "帧号",
    "first": "起始帧",
    "last": "结束帧",
    "n": "帧号",
    "count": "数量",
    "points": "点数",
    "gt": "真值点数",
    "corrected": "纠正点",
    "fixed": "修复点",
    "new": "新增错误点",
    "added": "新增漏分点",
    "both_wrong": "共同错分",
    "delta": "变化",
    "miou": "mIoU",
    "iou": "IoU",
    "accuracy": "准确率",
    "recall": "召回率",
    "precision": "精确率",
    "delta_miou": "mIoU 变化",
    "delta_accuracy": "准确率变化",
    "mean_drop_pp": "平均降幅",
    "peak_drop_pp": "峰值降幅",
    "worst": "重点帧",
    "severity": "排序分值",
    "end_reason": "片段结束原因",
    "span_s": "跨度 (s)",
    "band": "距离段 (m)",
    "wrong": "误分为",
    "truth": "真实类别",
    "recall_a": "A 召回率",
    "recall_b": "B 召回率",
    "iou_a": "A IoU",
    "iou_b": "B IoU",
    "delta_iou": "IoU 变化",
    "delta_recall": "召回率变化",
    "candidate": "候选模型",
    "reference": "复测参照",
    "points_per_instance": "每实例点数",
    "instances": "实例数",
    "previous_missed": "原漏分点",
    "still_missed": "仍漏分点",
    "repair_percent": "修复率",
    "case_count": "案例数",
    "evaluated": "已复测帧次",
    "requested": "目标帧次",
    "new_destinations": "新增漏分去向",
    "status": "状态",
    "paired": "可比帧数",
    "total": "范围帧数",
    "protocol": "评测方式",
    "worst_points": "重点帧点数",
    "worst_new": "重点帧新增漏分",
    "major_new_destination": "重点帧主要漏分去向",
    "f1": "F1",
    "tp": "TP",
    "fp": "FP",
    "fn": "FN",
    "union": "并集",
    "a": "A",
    "b": "B",
    "net_new": "净新增",
    "metric": "指标",
    "score": "得分",
    "region": "区域",
    "boundary_radius_m": "邻域半径 (m)",
    "new_as": "新增漏分去向",
    "camera_name": "相机位置",
    "first_hit": "首次达标帧",
    "first_hit_distance": "首次达标距离",
    "flips": "主类变化次数",
    "transitions": "有效帧对",
    "flip_percent": "主类变化率",
    "longest_below_frames": "最长低召回帧数",
    "threshold": "阈值",
    "high_confidence": "高置信点数",
    "confident_errors": "高置信错误",
    "mean_margin": "平均置信差",
    "top2_recall": "Top-2 召回率",
    "channels": "特征维数",
    "centroid_cosine": "正误中心余弦",
    "projected": "投影点数",
    "offset_s": "时间差 (s)",
    "dataset": "数据集",
    "revision": "快照",
    "common_classes": "共同有效类别数",
    "common_miou": "共同类别 mIoU",
    "instance_source": "实例依据",
    "mean_recall_a": "A 平均实例召回",
    "mean_recall_b": "B 平均实例召回",
    "missed_a": "A 完全漏分帧次",
    "missed_b": "B 完全漏分帧次",
    "eligible": "符合条件的目标",
    "matching": "匹配数",
    "segments": "片段数",
    "matching_count": "匹配数",
    "matches": "匹配数",
    "pairs": "误分类别对数",
    "categories": "类别",
    "mode": "筛选方式",
    "minimum": "最短连续帧数",
    "min_points": "最少点数",
    "max_points": "最多点数",
    "radius": "半径 (m)",
    "front": "仅前方",
    "deduplicate": "按实例去重",
    "sort": "排序依据",
    "major_a": "A 主类别",
    "major_b": "B 主类别",
    "recall_std_pp": "召回标准差 (百分点)",
    "longest_below_span_s": "最长低召回跨度 (s)",
    "recovery_s": "恢复时间 (s)",
    "unresolved": "结束时仍低于阈值的片段",
    "source_revision": "参照快照",
    "candidate_digest": "候选结果指纹",
    "suite_id": "案例集 ID",
    "totals": "合计",
    "ece_pp": "校准误差 (百分点)",
}
LABELS.update(single_report.LABELS)
NOTE = {
    "zh": "比例以 % 表示，差值用百分点。变化按 B 减 A 计算，降幅按 A 减 B 计算。空值表示无有效分母或不适用。",
    "en": "Scores in %, changes in percentage points. Delta = B − A. Drop = A − B. Blanks indicate missing or undefined values.",
}


def title(key, lang):
    if key in {"a.classes", "b.classes"}:
        return key[0].upper() + (" 有效类别数" if lang == "zh" else " valid classes")
    if lang == "zh" and key in LABELS:
        return LABELS[key]
    if "." in key:
        return " · ".join(title(k, lang) for k in key.split("."))
    return {
        "a": "A",
        "b": "B",
        "iou": "IoU",
        "miou": "mIoU",
        "tp": "TP",
        "fp": "FP",
        "fn": "FN",
        "f1": "F1",
        "gt": "GT",
        "band": "Range (m)",
        "delta_miou": "Δ mIoU",
        "common_miou": "Common mIoU",
        "mean_drop_pp": "Mean drop (pp)",
        "ece_pp": "ECE (pp)",
    }.get(key, key.replace("_", " ").capitalize())


def flat(row):
    result = {}
    for key, value in row.items():
        if isinstance(value, dict) and key not in (
            "new_as",
            "new_destinations",
            "prototypes",
        ):
            result.update({key + "." + k: v for k, v in flat(value).items()})
        elif isinstance(value, (list, dict)):
            result[key] = json.dumps(value, ensure_ascii=False)
        else:
            result[key] = value
    return result


def tables(kind, data):
    """Use the receipt, not a second query that might resolve to another model or selection."""
    if kind == "single":
        return single_report.sections(data)
    run = data.get("run", {})
    scope = {
        k: run[k]
        for k in ("dataset", "models", "protocol", "revision", "instance_source")
        if k in run
    }
    scope.update(
        {
            k: data[k]
            for k in (
                "dataset",
                "scene",
                "frame",
                "category",
                "instance",
                "categories",
                "filters",
                "selection",
                "band",
                "threshold",
                "wrong",
                "boundary_radius_m",
                "protocol",
                "suite_id",
                "matches",
                "pairs",
                "matching",
                "eligible",
                "segments",
                "units",
                "distance",
                "note",
                "observations",
                "first",
                "last",
            )
            if data.get(k) is not None
        }
    )
    result = []

    def add(name, rows, extra=None):
        result.append(
            dict(
                name=name,
                scope={**scope, **(extra or {})},
                rows=[flat(r) for r in rows],
            )
        )

    if kind == "summary":
        add(
            kind,
            [
                {
                    **data["selection"],
                    **{
                        k: data[k]
                        for k in (
                            "a",
                            "b",
                            "delta_miou",
                            "delta_accuracy",
                            "common_classes",
                            "corrected",
                            "new",
                        )
                    },
                }
            ],
        )
        # The aggregate is over the whole selection, even for a class-specific question.
        result[0]["scope"].pop("category", None)
        add("classes", data["rows"])
    elif "rows" in data:
        add(kind, data["rows"])
    elif kind == "cases":
        add(kind, data["cases"])
    elif kind == "temporal":
        add(
            kind,
            [dict(model=run["models"][i], **data[k]) for i, k in enumerate(("a", "b"))],
        )
        add("timeline", data.get("frames", data.get("window", [])))
    elif kind == "boundary":
        add(
            kind,
            [
                dict(region=k, **data[k], new_as=data["new_as"] if k == "total" else {})
                for k in ("total", "boundary", "interior")
            ],
        )
    elif kind == "camera":
        add(
            kind,
            [
                dict(
                    camera_name=r["camera"],
                    projected=r["projected"],
                    offset_s=r["offset_s"],
                )
                for r in data["views"]
            ],
            dict(new=data["new"]),
        )
    elif kind in ("features", "confidence"):
        sides = [data["a"], data["b"]]
        add(
            kind,
            [
                {k: v for k, v in d.items() if k not in ("calibration", "anchors")}
                for d in sides
            ],
        )
        for label in ("calibration", "anchors"):
            rows = [
                dict(model=d["model"], **row) for d in sides for row in d.get(label, [])
            ]
            if rows:
                add(label, rows)
    elif kind == "retest":
        results = data["results"]
        detail = [
            dict(reference=r["reference"], candidate=r["candidate"], **obs)
            for r in results
            for obs in r.get("observations", [])
        ]
        add(
            kind,
            [
                {k: v for k, v in r.items() if k not in ("observations", "largest_new")}
                for r in results
            ],
        )
        if detail:
            add("observations", detail)
    return result


def fields(rows):
    return list(dict.fromkeys(k for r in rows for k in r))


def scalar(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        if 0 < abs(value) < 0.0005:
            return f"{value:.3g}"
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def scope_text(scope, lang):
    parts = []
    for k, v in scope.items():
        if k == "dataset":
            parts.append(DISPLAY[v])
        elif k == "models":
            parts.append(" → ".join(v))
        elif k == "selection":
            parts.extend(
                f"{title(n, lang)} {fmt(x)}" for n, x in v.items() if x is not None
            )
        elif (
            k in ("first", "last", "focus", "replay_start", "replay_stop")
            and scope.get("model")
            and isinstance(v, int)
        ):
            parts.append(f"{title(k, lang)} {v:06d}")
        elif k == "probe_id":
            parts.append(f"{title(k, lang)} {v[:12]}")
        elif k in ("revision", "units") or v is None:
            continue
        elif k == "filters":
            parts.extend(f"{title(n, lang)} {x}" for n, x in v.items() if x is not None)
        else:
            if isinstance(v, list):
                v = ", ".join(map(str, v))
            if lang == "zh" and isinstance(v, str):
                v = {
                    "annotated box + unique semantic point": "标注框内唯一归属的同类点",
                    "archive": "归档预测",
                    "single-view · seed 42": "独立单视图推理 · 种子 42",
                    "native instance ID": "原始实例 ID",
                    "estimated XY cluster + pose association (not GT IDs)": "平面聚类和位姿关联估计",
                    "3D norm of native XYZ, meters, [low,high)": "三维距离，单位米，左闭右开",
                    "horizontal instance center, m": "实例中心水平距离，单位米",
                    "horizontal object center in meters; front is x>0": "目标中心水平距离，前方为 x > 0",
                    "Projection only. Fields of view can overlap. Occlusion unknown.": "仅统计投影点，视野可重叠，未判断遮挡。",
                    "local one-view, seed 42. Independent of archive scores.": "独立单视图推理，随机种子 42，与归档指标分开",
                }.get(v, v)
            parts.append(f"{title(k, lang)} {fmt(v)}")
    return "  ·  ".join(parts)


def csv_file(table, lang):
    buf = StringIO(newline="")
    out = csv.writer(buf)
    cols = fields(table["rows"])
    meta = flat(table["scope"])
    out.writerow([title(k, lang) for k in cols] + ["scope." + k for k in meta])
    for r in table["rows"] or [{}]:
        out.writerow(
            [scalar(r.get(k)) for k in cols] + [scalar(v) for v in meta.values()]
        )
    return buf.getvalue().encode("utf-8-sig")


def workbook(sections, lang):
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.page import PageMargins

    wb = Workbook()
    wb.remove(wb.active)

    def fill(color):
        return PatternFill("solid", fgColor=color)

    def text_len(v):
        return sum(2 if ord(c) > 127 else 1 for c in str(v))

    for index, t in enumerate(sections, 1):
        name = title(t["name"], lang)
        ws = wb.create_sheet(re.sub(r"[\\/*?:\[\]]", "_", f"{index:02d} {name}")[:31])
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "B5"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.page_margins = PageMargins(
            left=0.4, right=0.4, top=0.55, bottom=0.5, header=0.2, footer=0.2
        )
        ws.print_title_rows = "1:4"
        ws.sheet_properties.tabColor = "276F63"
        keys = fields(t["rows"])
        right = max(5, len(keys))
        for i, (line, bg, fg, h) in enumerate(
            [
                (f"DriveAgent-3D     /     {name}", "202A35", "FFFFFF", 34),
                (scope_text(t["scope"], lang), "EFF3F6", "30465C", 45),
                (
                    single_report.note([t], lang, NOTE[lang])
                    + "   "
                    + t["scope"].get("revision", "")[:14],
                    "FAFBFC",
                    "506377",
                    32,
                ),
            ],
            1,
        ):
            ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=right)
            cell = ws.cell(i, 1, line)
            cell.fill = fill(bg)
            cell.font = Font(
                name="Calibri", size=15 if i == 1 else 10, bold=i == 1, color=fg
            )
            cell.alignment = Alignment(indent=1, vertical="center", wrap_text=True)
            if t["scope"].get("model") and i > 1:
                h = max(h, 18 * (1 + text_len(line) // (right * 13)))
            ws.row_dimensions[i].height = h
        for j, key in enumerate(keys, 1):
            col = get_column_letter(j)
            label = title(key, lang)
            cell = ws.cell(4, j, label)
            cell.fill = fill("DFE7EE")
            cell.font = Font(name="Calibri", bold=True, size=11, color="274257")
            cell.alignment = Alignment(vertical="center", horizontal="center")
            width = max(
                [text_len(label)] + [text_len(fmt(r.get(key))) for r in t["rows"]]
            )
            ws.column_dimensions[col].width = min(48, max(17, width + 5))
            if key.startswith(("delta", "mean_drop", "peak_drop")):
                for op, color in [("greaterThan", "DDF3EA"), ("lessThan", "FFE7D7")]:
                    if "drop" in key:
                        color = "FFE7D7" if op == "greaterThan" else "DDF3EA"
                    ws.conditional_formatting.add(
                        f"{col}5:{col}{4 + len(t['rows'])}",
                        CellIsRule(operator=op, formula=["0"], fill=fill(color)),
                    )
        ws.row_dimensions[4].height = 26
        for i, row in enumerate(t["rows"], 5):
            lines = 1
            for j, key in enumerate(keys, 1):
                val = row.get(key)
                if isinstance(val, str):
                    val = ILLEGAL_CHARACTERS_RE.sub("", val)
                cell = ws.cell(i, j, val)
                if (
                    t["scope"].get("model")
                    and key in ("first", "last", "frame", "worst")
                    and isinstance(val, int)
                ):
                    cell.number_format = "000000"
                if isinstance(val, str):
                    cell.data_type = "s"
                    lines = max(
                        lines,
                        1
                        + text_len(val)
                        // int(ws.column_dimensions[get_column_letter(j)].width - 2),
                    )
                if i % 2 == 0:
                    cell.fill = fill("F3F6F8")
                if isinstance(val, float):
                    cell.number_format = "0.000"
                if isinstance(val, int):
                    cell.number_format = "#,##0"
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            ws.row_dimensions[i].height = min(120, 16 * lines + 6)
        if keys:
            ws.auto_filter.ref = (
                f"A4:{get_column_letter(len(keys))}{len(t['rows']) + 4}"
            )
        else:
            ws.cell(4, 1, "没有匹配结果" if lang == "zh" else "No matches")
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def comparison_plot(t, lang):
    """An offline chart of paired scores. Fixed 0–100 scale, gaps for undefined values."""
    rows = t["rows"]
    if not rows:
        return ""
    kind = t["name"]
    if kind in ("distance", "classes"):
        group = "band" if kind == "distance" else "category"
        score = "iou" if "a.iou" in rows[0] else "miou"
        left, right = "a." + score, "b." + score
    elif kind == "density":
        group, score = "points_per_instance", "recall"
        left, right = "recall_a", "recall_b"
    else:
        return ""
    if len(rows) == 1 and kind == "classes":
        raw = rows[0]
        group, score = "metric", "score"
        left, right = "a", "b"
        rows = [
            {
                "metric": title(metric, lang),
                "a": raw.get("a." + metric),
                "b": raw.get("b." + metric),
            }
            for metric in ("iou", "recall", "precision", "f1")
        ]
    hint = "变化 (百分点)" if lang == "zh" else "Δ (pp)"
    lines = [
        '<div class="plot"><div class="plot-row plot-key">'
        f"<span>{title(group, lang)}</span><span>{title(score, lang)} · 0–100%</span>"
        f'<span class="legend-a">A</span><span class="legend-b">B</span><span>{hint}</span></div>'
    ]
    for r in rows:
        a, b = r.get(left), r.get(right)
        bars = "".join(
            f'<i style="width:{max(0.0, min(100.0, float(v))):.5f}%"></i>'
            if v is not None
            else "<i></i>"
            for v in (a, b)
        )
        delta = b - a if a is not None and b is not None else None
        diff = f"{delta:+.2f}" if delta is not None else "—"
        tone = "" if not delta else ("good" if delta > 0 else "bad")
        lines.append(
            f'<div class="plot-row"><span>{escape(str(r[group]))}</span>'
            f'<span class="track" aria-hidden="true">{bars}</span>'
            f'<span>{fmt(a)}</span><span>{fmt(b)}</span><span class="{tone}">{diff}</span></div>'
        )
    return "".join(lines) + "</div>"


def web_report(sections, lang):
    page_title = "点云分割评测" if lang == "zh" else "Point cloud segmentation"
    if all(t["scope"].get("model") for t in sections):
        page_title = "单模型失效分析" if lang == "zh" else "Single-model error analysis"
    head = Path(__file__).with_name("report.css").read_text()
    datasets = " / ".join(
        dict.fromkeys(DISPLAY[s["scope"]["dataset"]] for s in sections)
    )
    # Show shared run information once. Standalone exports remain self-contained.
    shared = {
        k: v
        for k, v in sections[0]["scope"].items()
        if all(t["scope"].get(k) == v for t in sections)
        and k
        in (
            "dataset",
            "models",
            "model",
            "sequence",
            "first",
            "last",
            "valid_scans",
            "missing_scans",
            "category",
            "selection",
            "revision",
            "protocol",
            "instance_source",
            "scene",
            "instance",
            "frame",
        )
    }
    fragments = [
        f'<!doctype html><html lang="{lang}"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>DriveAgent-3D · {page_title}</title><style>{head}</style><body><main>"
        f"<header>DriveAgent-3D<span>{datasets}</span></header><h1>{page_title}</h1>"
    ]
    models = shared.get("models", [])
    if models:
        fragments.append(
            '<div class="models">'
            + "".join(
                f"<span><strong>{side}</strong>{escape(m)}</span>"
                for side, m in zip("AB", models)
            )
            + "</div>"
        )
    context = scope_text(
        {k: v for k, v in shared.items() if k not in ("models", "dataset")}, lang
    )
    if context:
        fragments.append(f'<p class="context">{escape(context)}</p>')
    fragments.append(f"<p>{single_report.note(sections, lang, NOTE[lang])}</p>")
    if len(sections) > 4 and all(t["scope"].get("model") for t in sections):
        fragments.append(
            '<nav class="report-nav">'
            + "".join(
                f'<a href="#sec-{n}">{n:02d} {escape(title(item["name"], lang))}</a>'
                for n, item in enumerate(sections, 1)
            )
            + "</nav>"
        )
    for num, t in enumerate(sections, 1):
        scope = {k: v for k, v in t["scope"].items() if k not in shared}
        fragments.append(
            f'<section id="sec-{num}"><h2><small>{num:02d}</small>{escape(title(t["name"], lang))}</h2>'
        )
        description = scope_text(scope, lang)
        if description:
            fragments.append(f"<p>{escape(description)}</p>")
        rows = t["rows"]
        keys = fields(rows)
        plot = single_report.plot(t, lang, fmt) or comparison_plot(t, lang)
        if plot:
            fragments.append(plot)
        if t["name"] == "summary" and rows:
            fragments.append('<div class="metrics">')
            for k in ["a.miou", "b.miou", "delta_miou", "corrected", "new"]:
                val = rows[0].get(k)
                s = fmt(val)
                if val is not None and k.endswith(".miou"):
                    s += "%"
                if val is not None and k == "delta_miou":
                    s = f"{val:+.3f}"
                fragments.append(f"<div>{title(k, lang)}<b>{escape(s)}</b></div>")
            fragments.append("</div>")
            keys = [
                k
                for k in keys
                if k
                not in (
                    "a.miou",
                    "b.miou",
                    "delta_miou",
                    "corrected",
                    "new",
                    "first",
                    "last",
                    "band",
                )
            ]
        priority = [
            "category",
            "band",
            "gt",
            "a.iou",
            "b.iou",
            "delta.iou",
            "a.recall",
            "b.recall",
            "delta.recall",
            "corrected",
            "new",
        ]
        if t["scope"].get("model"):
            priority = [
                "rank",
                "frame",
                "instance",
                "first",
                "last",
                "band",
                "points_per_instance",
                "category",
            ]
        keys = [k for k in priority if k in keys] + [
            k for k in keys if k not in priority
        ]
        if t["name"] == "distance":
            keys = ["band"] + [k for k in keys if k != "band"]
        if rows:
            if plot:
                label = "查看全部指标" if lang == "zh" else "View all metrics"
                fragments.append(f"<details><summary>{label}</summary>")
            fragments.append(
                '<div class="scroll" tabindex="0"><table><thead><tr>'
                + "".join(f"<th>{escape(title(k, lang))}</th>" for k in keys)
                + "</tr></thead><tbody>"
            )
            for r in rows:
                fragments.append("<tr>")
                for k in keys:
                    value = r.get(k)
                    if (
                        t["scope"].get("model")
                        and k in ("first", "last", "frame", "worst")
                        and isinstance(value, int)
                    ):
                        value = f"{value:06d}"
                    if (
                        t["scope"].get("model")
                        and lang == "zh"
                        and isinstance(value, str)
                        and k in ("mode", "sort", "group", "region")
                    ):
                        value = {
                            "flicker": "时序闪烁",
                            "dense": "高密度完全漏分",
                            "miss": "连续完全漏分",
                            "duration": "时间跨度",
                            "points": "漏分点数",
                            "near": "近边界",
                            "interior": "内部",
                            "all": "全部",
                            "correct": "正确",
                            "wrong": "漏分",
                            "high_confidence_errors": "高置信错误",
                        }.get(value, value)
                    tone = ""
                    if k.startswith(("delta", "mean_drop", "peak_drop")) and value:
                        tone = "good" if (value > 0) != ("drop" in k) else "bad"
                    fragments.append(f'<td class="{tone}">{escape(fmt(value))}</td>')
                fragments.append("</tr>")
            fragments.append("</tbody></table></div>")
            if plot:
                fragments.append("</details>")
        else:
            fragments.append(
                "<p>没有匹配结果</p>" if lang == "zh" else "<p>No matches</p>"
            )
        if scope.get("revision"):
            digest = escape(scope["revision"])
            fragments.append(
                f'<footer title="SHA-256 · {digest}">SHA-256 · {digest[:14]}</footer>'
            )
        fragments.append("</section>")
    if shared.get("revision"):
        fragments.append(f"<footer>SHA-256 · {escape(shared['revision'])}</footer>")
    fragments.append("</main></body></html>")
    return "".join(fragments).encode()


def render(sections, ext, lang="zh"):
    if not sections or lang not in NOTE:
        raise ValueError("Select report sections and language.")
    if ext == "json":
        payload = dict(
            schema=1,
            notes=single_report.note(sections, lang, NOTE[lang]),
            sections=sections,
        )
        return ext, json.dumps(
            payload, ensure_ascii=False, allow_nan=False, indent=2
        ).encode()
    if ext == "xlsx":
        return ext, workbook(sections, lang)
    if ext == "html":
        return ext, web_report(sections, lang)
    if ext != "csv":
        raise ValueError("Unsupported report format.")
    if len(sections) == 1:
        return ext, csv_file(sections[0], lang)
    out = BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED) as archive:
        for i, t in enumerate(sections, 1):
            archive.writestr(f"{i:02d}_{t['name']}.csv", csv_file(t, lang))
    return "zip", out.getvalue()
