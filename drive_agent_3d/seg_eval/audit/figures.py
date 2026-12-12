"""Compact vector figures for both print and offline HTML. No remote assets or JS."""

from __future__ import annotations

import math
from html import escape

import numpy as np
from markupsafe import Markup

from ..metrics import DENSITY, ratio
from .catalog import GROUPS
from .diagnosis import label, pct
from .report import summary

INK = "#172f40"
SUB = "#506779"
TEAL = "#147a79"
BLUE = "#42698c"
FAINT = "#ecf1f4"
RULE = "#d8e1e5"
# Equal steps are ordered by lightness, also legible on monochrome prints.
BLUES = (
    "#f3f6f7",
    "#e0ecf0",
    "#c2dce4",
    "#97c4d2",
    "#6ba6ba",
    "#487f9d",
    "#315b80",
    "#1c3c60",
)


class Plot:
    """Escape every data label. Only numeric positions and internal colors enter attributes."""

    def __init__(self, w, h, title):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}" '
            'font-family="Liberation Sans, Noto Sans CJK SC, sans-serif">'
            f"<title>{escape(title)}</title>"
        ]

    def text(self, x, y, s, size=13, color=INK, align="start", bold=False, rotate=None):
        rot = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate else ""
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{align}" '
            f'font-weight="{700 if bold else 400}" fill="{color}"{rot}>{escape(str(s))}</text>'
        )

    def rect(self, x, y, w, h, color=FAINT, title=""):
        if w <= 0 or h <= 0:
            return
        desc = f"<title>{escape(str(title))}</title>" if title else ""
        self.items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{color}">{desc}</rect>'
        )

    def dot(self, x, y, r, color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def svg(self):
        return Markup("".join(self.items) + "</svg>")


def classes(rows, en):
    """IoU and a precision/recall dumbbell share a fixed 0–100 scale across all runs."""
    p = Plot(
        1024, 514, "IoU / Precision / Recall" if en else "类别 IoU、精确率与召回率"
    )
    step = min(40, 478 / len(rows))
    labels = (
        ("Class", "GT points", "IoU", "Precision", "Recall", "FN", "FP")
        if en
        else ("类别", "真值点", "IoU", "精确率", "召回率", "漏分点", "误报点")
    )
    for j, x in enumerate((5, 248, 512, 747, 821, 919, 1019)):
        p.text(
            x,
            17,
            labels[j],
            13,
            (BLUE if j == 3 else TEAL if j == 4 else SUB),
            "end" if j else "start",
            True,
        )
    for x, w in [(270, 179), (544, 132)]:
        for k in (0, 0.5, 1):
            pos = x + w * k
            p.text(pos, 17, f"{k * 100:g}", 11, SUB, "middle")
            p.rect(pos, 27, 0.8, step * len(rows), RULE)
    for i, r in enumerate(rows):
        mid = 28 + (i + 0.5) * step
        y = mid + 4.5
        p.rect(0, mid - step / 2, 1024, 0.75, "#e6ebed")
        p.text(5, y, label(r["category"], en), 13.5, INK, bold=i < 3)
        p.text(248, y, f"{r['gt']:,}", 13.2, SUB, "end")
        if r["iou"] is not None:
            p.rect(270, mid - 4, 179, 8)
            p.rect(270, mid - 4, r["iou"] * 1.79, 8, TEAL if i < 3 else "#88adbc")
        p.text(512, y, pct(r["iou"], 2), 13.4, INK, "end", True)
        pr, rc = r["precision"], r["recall"]
        if pr is not None and rc is not None:
            p.rect(544 + min(pr, rc) * 1.32, mid - 1, abs(pr - rc) * 1.32, 2, "#9cb0be")
        for val, col, x in [(pr, BLUE, 747), (rc, TEAL, 821)]:
            if val is not None:
                p.dot(544 + val * 1.32, mid, 4.1 if col == BLUE else 3, col)
            p.text(x, y, pct(val), 13.2, col, "end")
        for k, x in (("fn", 919), ("fp", 1019)):
            p.text(x, y, f"{r[k]:,}", 13.2, INK, "end")
    return p.svg()


def confusion(r, en, highlight=None):
    m = r.matrix.copy()
    np.fill_diagonal(m, 0)
    k = len(r.names)
    # Absolute count bands, same meaning for each data source and orientation.
    p = Plot(693, 535, "GT × Prediction" if en else "真值行与预测列的误分点数")
    x0 = 144 if en else 90
    h = (402 if en else 439) / k
    w = (686 - x0) / k
    for i, truth in enumerate(r.names):
        y = 3 + i * h
        name = label(truth, en)
        p.text(x0 - 9, y + h * 0.5 + 4, name, 12.6, INK, "end")
        p.text(x0 + (i + 0.5) * w, 15 + h * k, name, 12.3, INK, "end", rotate=-55)
        for j, dest in enumerate(r.names):
            n = int(m[i, j])
            col = BLUES[min(7, len(str(n)))] if n else BLUES[0]
            tip = (
                f"{name} → {label(dest, en)}   {n:,}"
                if i != j
                else f"TP   {r.matrix[i, i]:,}"
            )
            p.rect(x0 + j * w, y, w - 1.2, h - 1.2, col if i != j else "#fff", tip)
            if i == j:
                p.dot(x0 + (j + 0.5) * w, y + 0.5 * h, 1.6, "#bbc7cf")
    if highlight is not None:
        i, j = highlight
        for inset, ink in ((0, "#142f45"), (2, "#ffffff")):
            p.items.append(
                f'<rect x="{x0 + j * w + inset}" y="{3 + i * h + inset}" width="{w - 1 - 2 * inset}" '
                f'height="{h - 1 - 2 * inset}" stroke="{ink}" fill="none" stroke-width="2"/>'
            )
    return p.svg()


# Text-bearing cells stay light in print, including the highest error rate.
WASH = ("#fafcfc", "#edf6f6", "#e0f0f0", "#d1e8e7", "#bcdedc", "#a7d4d1", "#92c7c4")


def tint(percent):
    return WASH[min(6, int(percent * 7 / 100))]


def distance_grid(r, en, order):
    """Use real table text so print viewers don't stroke light SVG numerals."""
    cols = [summary(m, r.names)["rows"] for m in r.cube[:7]]
    rows = []
    for row in order:
        i = r.names.index(row["category"])
        cells = []
        for col in cols:
            v = col[i]
            score = v["recall"]
            cells.append(
                dict(
                    gt=v["gt"],
                    hits=v["tp"],
                    rate=score,
                    fill=tint(100 - score) if score is not None else "#fff",
                )
            )
        rows.append((label(row["category"], en), cells))
    return dict(labels=GROUPS[:7], rows=rows)


def density(d):
    """Pool counts before division. A missing denominator is distinct from 0%."""

    def cell(n, miss):
        n, miss = int(n), int(miss)
        rate = ratio(miss, n)
        return dict(
            n=n,
            miss=miss,
            rate=rate,
            fill=tint(rate) if n >= 20 else "#f1f3f5" if n else "#fff",
        )

    mat = d["matrix"]
    shown = [
        (j, name.replace("-", "–"))
        for j, name in enumerate(d["density_labels"])
        if (*DENSITY, math.inf)[j] >= d["min_points"]
    ]
    rows, empty = [], []
    for group, row in zip(GROUPS, mat):
        band = group.replace("-", "–")
        if row[:, 0].sum():
            rows.append((band, [cell(*row[j]) for j, _ in shown]))
        else:
            empty.append(band)
    return dict(
        labels=[name for _, name in shown],
        rows=rows,
        empty=empty,
        totals=[cell(*mat[:, j].sum(axis=0)) for j, _ in shown],
    )


def topic_chart(chart, en, heading):
    """Draw only the bounded, aggregated series. All labels remain vector text."""
    p = Plot(680, 264, heading)
    data = chart["rows"]
    if chart["kind"] == "columns":
        dx = 668 / len(data)
        for y in (46, 102, 158, 214):
            p.rect(5, y, 668, 1, RULE)
        for i, (label_, n, percent) in enumerate(data):
            x = 5 + (i + 0.5) * dx
            w = min(92, 0.69 * dx)
            h = 177 * percent / 100
            p.rect(x - w / 2, 214 - h, w, h, TEAL if percent == 100 else "#79a5ba")
            p.text(x, 203 - h, f"{n:,}", 17, INK, "middle", True)
            p.text(x, 242, label_, 14.8, SUB, "middle")
        return p.svg()

    if chart["kind"] == "stack":
        longest = max(len(s) for s, *_ in data)
        start = 266 if en and longest > 22 else 188 if en or longest > 11 else 150
        dy = min(48, 252 / len(data))
        size = 13.5 if longest > 25 else 15.5
        for i, (name, n, values) in enumerate(data):
            x, y = start, 5 + (i + 0.5) * dy
            p.text(0, y + 5, name, size)
            p.rect(x, y - 9, 571 - x, 18, FAINT)
            for j, (v, percent) in enumerate(values):
                width = percent * (571 - start) / 100
                p.rect(
                    x,
                    y - 9,
                    width,
                    18,
                    SERIES[j],
                    f"{chart['labels'][j]}  {v:,}  ({pct(ratio(v, n))})",
                )
                x += width
            p.text(677, y + 5, f"{n:,}", 15, INK, "end", True)
        return p.svg()

    # Two aligned numbers remain legible even when the markers coincide.
    x0, width = (162, 305) if en else (108, 355)
    peak = chart["peak"]
    dy = min(50, 222 / len(data))
    for v in range(5):
        x = x0 + width * v / 4
        p.rect(x, 32, 1, dy * len(data), RULE)
        text = f"{v * 25}%" if chart["rates"] else f"{peak * v / 4:,.0f}"
        if chart["rates"] or v in (0, 4):
            p.text(x, 17, text, 14, SUB, "middle")
    for i, (name, values) in enumerate(data):
        y = 32 + dy * (i + 0.5)
        p.text(0, y + 5, name, 15)
        coords = [x0 + v * width / 100 for _, v in values if v is not None]
        if len(coords) == 2:
            p.rect(min(coords), y - 1.6, abs(coords[1] - coords[0]), 3.2, "#b0c4cb")
        for j, (text, v) in enumerate(values):
            if v is not None:
                p.dot(x0 + v * width / 100, y, 6.1 if j == 0 else 4.5, SERIES[j])
            p.text(566 + 110 * j, y + 5, text, 15.7, SERIES[j], "end", True)
    return p.svg()


SERIES = (BLUE, TEAL, "#cc975d", "#b7c8d1")


def frames(db, spec):
    """Keep native addresses and user-ordered clips. Only compact scan summaries touch RAM."""
    order = {name: i for i, (name, *_rest) in enumerate(spec.get("clips", ()))}
    rows = [
        tuple(x)
        for x in db.execute(
            "SELECT scene,n,valid,errors,miou FROM frame_stats WHERE status='ok' AND valid>0 ORDER BY scene,n"
        )
    ]
    if not rows:
        return None
    if order:
        rows.sort(key=lambda row: order[row[0]])
    rates = np.array([100 * e / v for _, _, v, e, _ in rows])
    worst = np.argsort(-rates, kind="stable")
    # Each scan contributes once, including zero-error scans and the final partial bin.
    size = math.ceil(len(rows) / 180)
    bins = []
    for i in range(0, len(rows), size):
        clip = rows[i : i + size]
        bins.append(
            (
                i + 1,
                i + len(clip),
                ratio(sum(v[3] for v in clip), sum(v[2] for v in clip)),
                float(rates[i : i + size].max()),
            )
        )
    count = math.ceil(len(rows) / 10)
    by_count = sorted(rows, key=lambda v: -v[3])
    concentrated = sum(x[3] for x in by_count[:count])
    total = sum(x[3] for x in rows)
    return dict(
        n=len(rows),
        median=float(np.median(rates)),
        p95=float(np.percentile(rates, 95)),
        n_top=count,
        top_errors=concentrated,
        top_share=ratio(concentrated, total),
        size=size,
        bins=bins,
        worst=[(*rows[i], float(rates[i]), int(i) + 1) for i in worst[:5]],
        most=by_count[0],
        clean=int((rates == 0).sum()),
    )


def concentration(r, en):
    """Rank scenes by *volume*. In a single sequence, use native 100-scan windows."""
    if not r.summary["points"]:
        return None
    windows = r.info["scenes"] == 1
    sql = (
        """SELECT scene,min(n),max(n),count(*),sum(valid),sum(errors)
             FROM frame_stats WHERE status='ok' AND valid>0
             GROUP BY scene"""
        + (", cast(n/100 as integer)" if windows else "")
        + """
             ORDER BY sum(errors) DESC, scene, min(n)"""
    )
    rows = [
        dict(scene=s, a=a, b=b, n=n, valid=v, errors=e, rate=ratio(e, v))
        for s, a, b, n, v, e in r.db.execute(sql)
    ]
    n = len(rows)
    if n < 2 or not rows[0]["errors"]:
        return None
    count = math.ceil(n / 10)
    counts = np.array([[x["errors"], x["valid"]] for x in rows], dtype=np.int64).cumsum(
        axis=0
    )
    pct_curve = 100 * counts / counts[-1]
    share, load = pct_curve[count - 1]
    p = Plot(612, 226, "Cumulative shares" if en else "累计错误点和有效点占比")
    for v in (0, 25, 50, 75, 100):
        p.rect(48, 192 - v * 1.71, 544, 1, RULE)
        p.text(38, 196 - v * 1.71, f"{v}%", 12, SUB, "end")
    for k in sorted({round(j * n / 5) for j in range(6)}):
        p.text(48 + 544 * k / n, 215, str(k), 12, SUB, "middle")
    pos = 48 + 544 * count / n
    p.rect(pos, 20, 1.5, 172, "#95aab7")
    # Always include the cutoff and the endpoint even for very large archives.
    show = sorted({*np.linspace(0, n - 1, min(n, 450), dtype=int), count - 1})
    for idx, color in [(1, TEAL), (0, BLUE)]:
        coords = " ".join(
            f"{48 + 544 * (j + 1) / n:.2f},{192 - pct_curve[j, idx] * 1.71:.2f}"
            for j in show
        )
        p.items.append(
            f'<polyline points="48,192 {coords}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        p.dot(pos, 192 - pct_curve[count - 1, idx] * 1.71, 4.3, color)
    return dict(
        plot=p.svg(),
        rows=rows[:5],
        windows=windows,
        n=n,
        count=count,
        share=float(share),
        load=float(load),
        lift=float(share / load),
        peak=rows[0]["errors"],
        total=int(counts[count - 1, 0]),
        points=int(counts[count - 1, 1]),
        scans=sum(v["n"] for v in rows[:count]),
    )


def variation(f, en):
    p = Plot(1024, 228, "Error rate by scan" if en else "逐帧错误率与区间峰值")
    top = max(4, math.ceil(f["worst"][0][5] / 4) * 4)

    def y(v):
        return 172 - 152 * v / top

    for v in range(0, top + 1, top // 4):
        p.rect(54, y(v), 954, 1, RULE)
        p.text(47, y(v) + 6, f"{v}%", 18, SUB, "end")
    # Use the same scan coordinates for bars and ticks. The last bin may
    # represent fewer scans than the others, especially near 180 scans.
    for lo, hi, avg, peak in f["bins"]:
        dx = 948 * (hi - lo + 1) / f["n"]
        x = 56 + ((lo + hi - 1) / 2) * 948 / f["n"]
        w = min(32, max(0.8, dx - 0.9))
        p.rect(
            x - w * 0.5,
            y(peak),
            w,
            172 - y(peak),
            "#afcbd9",
            f"{lo}–{hi}   {peak:.2f}%",
        )
        p.rect(
            x - w * 0.5,
            y(avg),
            w,
            max(0.8, 172 - y(avg)),
            BLUE,
            f"{lo}–{hi}   {avg:.2f}%",
        )
    for i in sorted(
        {
            round(i * (f["n"] - 1) / min(8, len(f["bins"])))
            for i in range(9)
            if i <= len(f["bins"])
        }
    ):
        x = 56 + (i + 0.5) * 948 / f["n"]
        p.text(min(x, 992), 206, f"{i + 1:,}", 19, SUB, "middle")
    p.rect(55, y(f["median"]), 950, 1.5, TEAL)
    return p.svg()


def composition(slices, names, en):
    """Pair per-region error rate with absolute volume. Do not compare raw counts alone."""
    p = Plot(496, 229, "Error share and rate" if en else "区域错点数量与错误率")
    dx = 95
    peak = max((z["errors"] for z in slices), default=0) or 1
    ceiling = max([1.0, *(z["rate"] or 0 for z in slices)])
    for j, x in enumerate(slices):
        y = 39 + j * 50
        p.text(0, y + 4, names[j], 13, INK)
        p.rect(104, y - 6, dx, 11)
        p.rect(104, y - 6, dx * x["errors"] / peak, 11, BLUE)
        p.text(279, y + 4, f"{x['errors']:,}", 13, INK, "end")
        p.rect(306, y - 6, dx, 11)
        p.rect(306, y - 6, dx * (x["rate"] or 0) / ceiling, 11, TEAL)
        p.text(480, y + 4, pct(x["rate"], 2), 13, INK, "end")
        p.rect(0, y + 23, 493, 1, FAINT)
    p.text(104, 12, "Errors" if en else "错误点数", 13, BLUE, bold=True)
    p.text(306, 12, "Error rate" if en else "错误率", 13, TEAL, bold=True)
    return p.svg()


def spatial(r, en):
    directions = (
        ("Front", "Left", "Rear", "Right") if en else ("前方", "左侧", "后方", "右侧")
    )
    heights = ("z < −1", "−1 ≤ z < 0", "0 ≤ z < 2", "z ≥ 2")
    sections = []
    for idx, names in [(7, directions), (11, heights)]:
        groups = []
        for name, m in zip(names, r.cube[idx : idx + 4]):
            valid = int(m.sum())
            errors = valid - int(m.trace())
            groups.append(
                dict(name=name, valid=valid, errors=errors, rate=ratio(errors, valid))
            )
        hot = max(
            (v for v in groups if v["valid"] >= 100),
            key=lambda v: v["rate"],
            default=None,
        )
        sections.append(
            dict(
                plot=composition(groups, names, en),
                rows=groups,
                hot=hot,
                most=max(groups, key=lambda v: v["errors"]),
            )
        )
    edges = []
    for row, n in zip(r.summary["rows"], r.cube[-1].sum(axis=1)):
        if row["fn"]:
            edges.append(
                dict(
                    name=row["category"],
                    n=int(n),
                    fn=row["fn"],
                    rate=ratio(n, row["fn"]),
                )
            )
    edges.sort(key=lambda v: -v["fn"])
    return dict(groups=sections, edge=sum(v["n"] for v in edges), rows=edges[:5])


def build(r, f, d, order, en, pages):
    peak = max(f["ev"], key=lambda v: v["fp"], default=None)
    gaps = [
        row
        for row in order
        if row["precision"] is not None
        and row["recall"] is not None
        and min(row["gt"], row["predicted"]) >= 100
        and (not f["selected"] or r.names.index(row["category"]) in f["selected"])
    ]
    gap = max(gaps, key=lambda v: abs(v["precision"] - v["recall"]), default=None)
    share = ratio(sum(v["n"] for v in f["pairs"][:5]), f["errors"])
    figures = dict(
        classes=classes(order, en), top_fp=peak, gap=gap, top_share=share, blues=BLUES
    )
    if "matrix" in pages:
        figures["confusion"] = confusion(r, en)
    if "flow" in pages:
        figures["flow"] = crossflow(r, f["pairs"][0], en)
    if "range" in pages:
        figures["grid"] = distance_grid(r, en, order)
        figures["lost"] = max(d["bins"], key=lambda v: v["fn"])
    if "density" in pages:
        counts = d["matrix"].sum(axis=0)
        figures["density"] = density(d)
        figures["observed"] = int(counts[:, 0].sum())
        figures["fully"] = int(counts[:, 1].sum())
    if "space" in pages:
        figures["space"] = spatial(r, en)
    if "frames" in pages:
        fr = frames(r.db, r.spec)
        if fr:
            fr["plot"] = variation(fr, en)
            figures["frames"] = fr
            grouped = concentration(r, en)
            if grouped:
                pages.insert(pages.index("frames"), "concentration")
                figures["concentration"] = grouped
        else:
            pages.remove("frames")
    return figures


def crossflow(r, pair, en):
    """Decompose the selected direction using each source class as its own denominator."""
    a, b = r.names.index(pair["truth"]), r.names.index(pair["dest"])
    forward, reverse = label(pair["truth"], en), label(pair["dest"], en)
    p = Plot(1024, 339, "Directional errors by range" if en else "分距离双向误分")
    rows = []
    for name, m in zip(GROUPS[:7], r.cube[:7]):
        rows.append(
            dict(
                name=name,
                ab=int(m[a, b]),
                ba=int(m[b, a]),
                gt=int(m[a].sum()),
                other=int(m[b].sum()),
                risk=ratio(m[a, b], m[a].sum()),
                back=ratio(m[b, a], m[b].sum()),
            )
        )
    peak = max(v[axis] for v in rows for axis in ("ab", "ba"))
    high = max(
        (v for v in rows if v["gt"] >= 100), key=lambda v: v["risk"], default=None
    )
    most = max(rows, key=lambda v: v["ab"])
    p.text(3, 21, "Range (m)" if en else "距离 (m)", 14, SUB, bold=True)
    for x, txt, col in (
        (137, f"{forward} → {reverse}", BLUE),
        (576, f"{reverse} → {forward}", TEAL),
    ):
        p.text(x, 21, txt, 13.5, col, bold=True)
        p.text(x + 392, 21, "/ GT" if en else "占真值", 13, SUB, "end")
    for i, v in enumerate(rows):
        y = i * 43 + 54
        p.rect(0, y - 21, 1024, 1, RULE)
        p.text(5, y + 5, v["name"], 14, INK)
        for x, k, _den, rate, col in (
            (137, "ab", "gt", "risk", BLUE),
            (576, "ba", "other", "back", TEAL),
        ):
            p.rect(x, y - 5, 182, 10)
            p.rect(x, y - 5, 182 * v[k] / peak, 10, col)
            p.text(x + 300, y + 5, f"{v[k]:,}", 14, INK, "end")
            p.text(x + 392, y + 5, pct(v[rate], 2), 14, col, "end", True)
    edge = int(r.cube[-1, a, b])
    return dict(
        plot=p.svg(),
        most=most,
        bands=rows,
        maximum=peak,
        high=high,
        edge=edge,
        fwd=ratio(pair["n"], r.matrix[a].sum()),
        rev=ratio(pair["reverse"], r.matrix[b].sum()),
    )
