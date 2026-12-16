"""Disk-backed exports. Full tables never pass through a DataFrame or the LLM."""

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from itertools import islice
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .catalog import CACHE, DISPLAY, GROUPS, array, opened, registry
from .events import EN, observations
from .report import report, scope, frame_source, summary, prepare

SECTIONS = {
    "classes": ("类别指标", "Class metrics"),
    "slices": ("距离、方位和高度", "Range, direction and height"),
    "weaknesses": ("类别失效与主要混淆", "Class findings"),
    "range_pairs": ("分距离误分去向", "Range confusions"),
    "confusion": ("混淆矩阵明细", "Confusions"),
    "density": ("实例交叉分析", "Instance slices"),
    "cases": ("筛选的全部案例", "All matching cases"),
    "frames": ("逐帧统计与缺失检查", "Frame coverage"),
    "frame_classes": ("逐帧分类别", "Per-frame classes"),
    "objects": ("逐实例逐帧", "Object observations"),
    "tracks": ("时序稳定性", "Temporal stability"),
    "checks": ("验收结果", "Acceptance"),
    "retest": ("复测明细", "Retest"),
    "long_tail": ("长尾组合与验证", "Tail validation"),
    "events": ("归并事件与证据", "Event evidence"),
    "batch": ("复测去重统计", "Unique retest points"),
}
FORMATS = {
    "csv": "CSV · ZIP",
    "xlsx": "Excel",
    "json": "JSON",
    "parquet": "Parquet · ZIP",
    "html": "HTML",
    "pdf": "PDF",
}
DEFAULT = (
    "classes",
    "weaknesses",
    "slices",
    "confusion",
    "range_pairs",
    "density",
    "cases",
    "frames",
    "frame_classes",
    "objects",
    "tracks",
)


def clean(v):
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + v
    return v


def case_row(r, c):
    return dict(
        case_id=str(c["id"]) if c["id"] else None,
        priority="P" + str(c["priority"]) if c["priority"] is not None else None,
        score=c.get("score"),
        codes=",".join("BC-" + i for i in c["tags"].split(",") if i),
        scene=c["scene"],
        category=r.names[c["cls"]],
        evidence=c["kind"],
        instance_or_cell=c["uid"],
        first=c["first"],
        last=c["last"],
        focus=c["focus"],
        span_s=c["span_s"],
        support=c["support"],
        errors=c["errors"],
        counterpart=None if c["major"] is None else r.names[c["major"]],
        x=c.get("x"),
        y=c.get("y"),
        distance=c.get("distance"),
        cells=c.get("cells"),
    )


def rows(r, name, filters, checks, retests, extra=None):
    if name in ("events", "batch", "long_tail"):
        if extra and name in extra:
            yield from extra[name]()
        return
    if name == "classes":
        yield from r.summary["rows"]
    elif name == "slices":
        for band, m in zip(GROUPS[:-1], r.cube):
            yield from (dict(group=band, **v) for v in summary(m, r.names)["rows"])
    elif name == "weaknesses":
        from .findings import class_evidence

        yield from class_evidence(r)
    elif name == "range_pairs":
        from ..metrics import ratio

        for band, m in zip(GROUPS[:7], r.cube[:7]):
            for i, category in enumerate(r.names):
                gt = int(m[i].sum())
                fn = gt - int(m[i, i])
                for j, pred in enumerate(r.names):
                    num = int(m[i, j])
                    if not num or i == j:
                        continue
                    yield dict(
                        group=band,
                        truth=category,
                        prediction=pred,
                        gt=gt,
                        fn=fn,
                        points=num,
                        gt_share_pct=ratio(num, gt),
                        fn_share_pct=ratio(num, fn),
                    )
    elif name == "confusion":
        for i, src in enumerate(r.names):
            for j, dst in enumerate(r.names):
                yield dict(truth=src, prediction=dst, points=int(r.matrix[i, j]))
    elif name == "density":
        yield from r.grouped()
    elif name == "cases":
        for c in r.cases(filters):
            yield case_row(r, c)
    elif name == "frames":
        for row in r.db.execute("SELECT * FROM frame_stats ORDER BY scene,n"):
            yield dict(row)
    elif name == "tracks":
        for (t,) in r.db.execute("SELECT data FROM temporal"):
            v = json.loads(t)
            yield dict(category=r.names[v.pop("category_index")], **v)
    elif name == "checks":
        yield from r.assess(checks)
    elif name == "retest":
        yield from retests
    elif name in ("frame_classes", "objects"):
        s = r.spec
        with opened(s["dataset"], s["model"], s["revision"]) as (db, meta):
            if name == "frame_classes":
                k = len(r.names)
                for scene, n, _, status, _, buf, _, _ in frame_source(db, s):
                    if status != "ok":
                        continue
                    m = array(buf, -1, k, k)[:7].sum(0)
                    for row in summary(m, r.names)["rows"]:
                        yield dict(scene=scene, n=n, **row)
            else:
                for v in observations(db, meta, s["model"], *scope(s)):
                    yield dict(
                        scene=v["scene"],
                        n=v["n"],
                        stamp=v["time"],
                        category=r.names[v["cls"]],
                        instance=v["uid"],
                        x=v["x"],
                        y=v["y"],
                        z=v["z"],
                        distance=v["distance"],
                        gt=v["points"],
                        hits=v["hits"],
                        fn=v["points"] - v["hits"],
                        recall=v["recall"],
                        major=r.names[v["major"]] if v["major"] is not None else None,
                    )
    else:
        raise ValueError("Unknown export table")


def metadata(r, parts, filters):
    raw_case_count = r.count(filters)
    return dict(
        **r.info,
        **{k: v for k, v in r.summary.items() if k != "rows"},
        sections=parts,
        case_filters=filters,
        matching=raw_case_count,
        matching_unit="cases",
        raw_case_count=raw_case_count,
        matching_object_identities=r.identities(filters),
        scope="Case filters apply to cases only. Tracks and density apply observation rules. Point scores and raw object observations cover the entire selected scope.",
        percentages="All scores in percent. IoU with zero union is null. Range findings use >=100 GT points per bin. Miss and FP shares use FN and FP respectively.",
        priority="Review heuristic only. Score = 40 * case error fraction (rounded) + up to 25 for span, 15 for count, 10 for proximity, 10 for ahead. P0 >=80, P1 >=60, P2 >=40.",
        ordering="Ranking within this exact report and filters. Case IDs are local to the report revision, scope and rules.",
        units="meters, seconds, percentages. Null = undefined. Frame ordinals are native.",
        groups="3D range [a,b) from sensor. Direction quadrants in ego axes. Object distances are horizontal. Height is ego z (KITTI LiDAR).",
        errors="edge within 0.2m of another GT class, interior outside; area = largest 4-connected 1m FN footprint. Persistent FP = same 2m world cell, background GT to thing.",
        stability="A class must have a unique maximum. Transitions exclude adjacent pairs with a tie on either side. Recall crossings use all adjacent observations.",
        acceptance_support="FN needs GT positives. FP needs valid GT negatives. Missing coverage or undefined support yields insufficient evidence.",
        cases_note="Cases can overlap. Never sum case errors as unique points. Counterpart = truth for fp and prediction for misses.",
        codes={f"BC-{i + 1:02}": name for i, name in enumerate(EN)},
    )


def csv_parts(z, name, source, size):
    row = next(source, None)
    total = 0
    num = 0
    while row is not None:
        num += 1
        with (
            z.open(f"{name}-{num:04}.csv", "w", force_zip64=True) as raw,
            io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as out,
        ):
            w = csv.writer(out)
            w.writerow(row.keys())
            for _ in range(size):
                w.writerow([clean(v) for v in row.values()])
                total += 1
                row = next(source, None)
                if row is None:
                    break
    return total


def parquet_parts(z, name, source, size):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Predetermine nullable fields so an all-null first group cannot fix the wrong type.
    integers = {
        "tested",
        "original_correct",
        "longest_full_miss",
        "fully_missed_frames",
        "longest_miss_frames",
        "longest_miss_first",
        "longest_miss_last",
        "validation_missed",
        "range_control_n",
        "range_control_misses",
        "range_reversal",
        "density_matched_n",
        "density_control_n",
        "joint_matched_n",
        "joint_control_n",
        "discovery_n",
        "validation_n",
        "control_n",
        "other_observations",
        "wins",
        "losses",
        "tracks",
        "discovery_supported",
        "recovery",
        "onset",
        "major_points",
        "raw_cases",
        "raw_frames",
        "aligned_frames",
        "regions",
        "missed_points",
        "fp_points",
        "min_gt_per_range",
        "worst_range_gt",
        "gt",
        "tp",
        "fn",
        "fp",
        "union",
        "predicted",
        "samples",
        "all_missed",
        "observations",
        "sample_size",
        "units",
        "min_samples",
        "min_units",
        "sampled_scenes",
        "sampled_frames",
        "instances",
        "first",
        "last",
        "focus",
        "support",
        "errors",
        "score",
        "cells",
        "n",
        "points",
        "valid",
        "hits",
        "flips",
        "transitions",
        "first_hit",
        "unresolved",
        "longest_below_frames",
        "threshold_changes",
        "fixed",
        "new",
        "remaining",
        "evaluated",
        "requested",
        "original",
        "current",
    }
    strings = {
        "full_miss_ranges",
        "event_id",
        "primary",
        "source_ids",
        "combination_id",
        "conditions",
        "reference_revision",
        "candidate_revision",
        "reason",
        "missed_as",
        "fp_from",
        "worst_recall_range",
        "category",
        "scene",
        "instance",
        "instance_or_cell",
        "group",
        "distance_group",
        "density",
        "direction",
        "case_id",
        "evidence",
        "codes",
        "counterpart",
        "major",
        "priority",
        "status",
        "truth",
        "prediction",
        "metric",
        "operator",
        "evidence_status",
        "unit",
        "band",
        "recovery_s",
        "candidate",
        "reference",
        "id",
        "note",
        "model",
        "source",
    }
    count = part = 0
    while True:
        chunk = list(islice(source, min(size, 8192)))
        if not chunk:
            return count
        fields = [
            (
                k,
                pa.int64()
                if k in integers
                else pa.string()
                if k in strings or k == "distance" and name == "density"
                else pa.float64(),
            )
            for k in chunk[0]
        ]
        schema = pa.schema(fields)
        part += 1
        with (
            z.open(f"{name}-{part:04}.parquet", "w", force_zip64=True) as raw,
            pq.ParquetWriter(raw, schema, compression="zstd") as writer,
        ):
            written = 0
            while chunk:
                for key, tp in fields:
                    if tp == pa.string():
                        for row in chunk:
                            v = row[key]
                            if v is not None:
                                row[key] = str(v)
                writer.write_table(pa.Table.from_pylist(chunk, schema=schema))
                written += len(chunk)
                count += len(chunk)
                chunk = list(islice(source, min(8192, size - written)))


def excel(path, meta, tables, size, *, r=None, en=False, focus=None):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook(write_only=True)
    directory = None
    if r is not None:
        from .publication import excel_summary
        from openpyxl.worksheet.hyperlink import Hyperlink

        directory = excel_summary(wb, r, meta, en, focus)
    counts = {}

    def write(name, source):
        size_limit = min(size, 1048575)
        n = 0
        sheet = None
        for line in source:
            if n % size_limit == 0:
                sheet = wb.create_sheet(
                    name + ("_" + str(n // size_limit + 1) if n else "")
                )
                sheet.freeze_panes = "A2"
                if directory:
                    directory(name, sheet.title, n // size_limit + 1)
                head = []
                for i, key in enumerate(line):
                    sheet.column_dimensions[get_column_letter(i + 1)].width = (
                        38
                        if key in ("scene", "value", "instance_or_cell")
                        else max(14, len(key) + 3)
                    )
                    c = WriteOnlyCell(sheet, value=key)
                    if directory and not i:
                        c.hyperlink = Hyperlink(
                            ref="A1",
                            location="SheetIndex",
                            tooltip="Sheet index" if en else "返回工作表目录",
                        )
                    c.font = Font(
                        color="FFFFFF",
                        bold=True,
                        underline="single" if directory and not i else None,
                    )
                    c.fill = PatternFill("solid", fgColor="25333D")
                    head.append(c)
                sheet.append(head)
            sheet.append([clean(v) for v in line.values()])
            n += 1
        return n

    write("manifest", (dict(field=k, value=v) for k, v in meta.items()))
    for name, source in tables:
        counts[name] = write(name, source)
    write("row_counts", (dict(section=k, rows=v) for k, v in counts.items()))
    wb.save(path)
    return counts


def export(
    spec,
    path,
    fmt="csv",
    parts=DEFAULT,
    filters=None,
    checks=(),
    retests=(),
    *,
    event_query=None,
    tail_query=None,
    prefer_tail=False,
    share=20,
    tail_id=None,
    event_id=None,
    batch=None,
    size=250000,
    en=False,
    focus=None,
    appendix=False,
    illustrated=False,
    photos=False,
):
    if (
        fmt not in FORMATS
        or not parts
        or set(parts) - set(SECTIONS)
        or not 1 <= size <= 1048575
    ):
        raise ValueError("Invalid export options")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with (
        report(spec) as r,
        tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f,
    ):
        tmp = Path(f.name)
        try:
            parts = list(dict.fromkeys(parts))
            meta = metadata(r, parts, filters or {})
            extra = {}
            if "events" in parts:
                from . import incidents

                result = incidents.analyze(r, event_query)
                items = result["events"]
                if event_id and not any(e["event_id"] == event_id for e in items):
                    raise ValueError("Selected event no longer matches this report")
                event = next(
                    (e for e in items if e["event_id"] == event_id),
                    items[0] if items else None,
                )
                meta["event_analysis"] = dict(
                    query=result["query"],
                    summary=result["summary"],
                    provenance=result["provenance"],
                    selected=event,
                    timeline=incidents.timeline(r, event) if event else [],
                    method="Intersecting inclusive intervals for one scene/class/object within a continuous track. Cohort includes successes. CI: 1,000 scene or 100-scan block resamples, descriptive only.",
                )
                z = result["summary"]
                meta["event_counts"] = dict(
                    events=z["events"],
                    segments=z["cases"],
                    missed=z["missed"],
                    query_id=z["query_id"],
                )
                meta.update(matching=z["events"], matching_unit="events")
                meta["codes"]["BC-17"] = "Any missed point (object events only)"
                extra["events"] = lambda: (incidents.row(r, e) for e in items)
            if "long_tail" in parts:
                from . import long_tail

                tails = long_tail.analyze(
                    r, tail_query if tail_query is not None else event_query, share
                )
                if tail_id and tails["summary"]["selection_id"] != tail_id:
                    raise ValueError("Long-tail selection changed")
                meta["tail_analysis"] = {k: v for k, v in tails.items() if k != "rows"}
                meta["tail_analysis"]["leading"] = tails["rows"][:5]
                if "events" not in parts or prefer_tail:
                    meta.update(matching=tails["summary"]["candidates"], matching_unit="long_tail")
                extra["long_tail"] = lambda: iter(tails["rows"])
            if batch and ("retest" in parts or "batch" in parts):
                if batch["dataset"] != spec["dataset"]:
                    raise ValueError("Retest belongs to another dataset")
                meta["batch_summary"] = {k: v for k, v in batch.items() if k != "rows"}
                extra["batch"] = lambda: iter(batch["groups"])
                retests = batch["rows"]
            tables = (
                (name, rows(r, name, filters, checks, retests, extra)) for name in parts
            )
            counts = {}
            if fmt in ("csv", "parquet"):
                with ZipFile(
                    tmp, "w", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True
                ) as z:
                    write = csv_parts if fmt == "csv" else parquet_parts
                    for name, source in tables:
                        counts[name] = write(z, name, source, size)
                    if illustrated:
                        from .publication import document

                        sources = (
                            (name, rows(r, name, filters, checks, retests, extra))
                            for name in parts
                        )
                        html, _ = document(
                            r, meta, sources, en, focus, appendix=True, photos=photos
                        )
                        z.writestr("report.html", html)
                    z.writestr(
                        "manifest.json",
                        json.dumps(
                            dict(**meta, row_counts=counts),
                            ensure_ascii=False,
                            indent=2,
                        ),
                    )
            elif fmt == "json":
                with tmp.open("w", encoding="utf8") as out:
                    out.write(
                        '{"manifest":'
                        + json.dumps(meta, ensure_ascii=False)
                        + ',"tables":{'
                    )
                    for i, (name, source) in enumerate(tables):
                        out.write(("," if i else "") + json.dumps(name) + ":[")
                        counts[name] = 0
                        for v in source:
                            if counts[name]:
                                out.write(",")
                            out.write(
                                json.dumps(
                                    v,
                                    ensure_ascii=False,
                                    allow_nan=False,
                                    separators=(",", ":"),
                                )
                            )
                            counts[name] += 1
                        out.write("]")
                    out.write('},"row_counts":' + json.dumps(counts) + "}")
            elif fmt == "xlsx":
                counts = excel(
                    tmp,
                    meta,
                    tables,
                    size,
                    r=r if illustrated else None,
                    en=en,
                    focus=focus,
                )
            else:
                from .publication import document, save_publication

                html, counts = document(
                    r,
                    meta,
                    tables,
                    en,
                    focus,
                    appendix=appendix or fmt == "html",
                    photos=photos,
                )
                save_publication(tmp, fmt, html)
            os.replace(tmp, path)
            return counts
        finally:
            tmp.unlink(missing_ok=True)


def suffix(fmt):
    return fmt + ".zip" if fmt in ("parquet", "csv") else fmt


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=[*DISPLAY, "all"])
    p.add_argument("--model", help="Exact model name, 'all', or a unique alias")
    p.add_argument("--format", choices=FORMATS, nargs="+", default=["csv"])
    p.add_argument("--sections", nargs="+", choices=DEFAULT, default=DEFAULT)
    p.add_argument("--rows-per-part", type=int, default=250000)
    p.add_argument("--out", type=Path, default=CACHE / "exports")
    p.add_argument("--scene")
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--codes", type=int, nargs="+")
    p.add_argument("--category")
    p.add_argument("--rules", type=json.loads)
    p.add_argument("--en", action="store_true")
    p.add_argument(
        "--illustrated",
        action="store_true",
        help="Include illustrated summaries in XLSX and HTML reports in CSV and Parquet ZIPs",
    )
    p.add_argument(
        "--appendix",
        action="store_true",
        help="Include illustrated topic analyses after the PDF review",
    )
    a = p.parse_args()
    from ..queries import model_name, category_name
    from ..sources import DEFAULTS, TAXONOMY

    for ds in DISPLAY if a.dataset == "all" else [a.dataset]:
        requested = a.model or DEFAULTS[ds][1]
        models = registry(ds)
        for m in (
            models
            if requested == "all"
            else [requested if requested in models else model_name(ds, requested)]
        ):
            spec = prepare(ds, m, a.rules, a.scene, a.start, a.end)
            filters = dict(codes=a.codes)
            if a.category:
                filters["cls"] = TAXONOMY[ds].index(category_name(ds, a.category))
            for fmt in a.format:
                slug = re.sub("[^a-zA-Z0-9_-]+", "-", m)
                digest = hashlib.sha256(
                    json.dumps([spec, filters, a.sections], sort_keys=True).encode()
                ).hexdigest()[:10]
                path = a.out / f"{ds}-{slug}-{digest}.{suffix(fmt)}"
                print(
                    path,
                    export(
                        spec,
                        path,
                        fmt,
                        a.sections,
                        filters,
                        size=a.rows_per_part,
                        en=a.en,
                        illustrated=a.illustrated,
                        appendix=a.appendix,
                    ),
                    flush=True,
                )
