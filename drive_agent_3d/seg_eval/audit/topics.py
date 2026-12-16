"""Narratives for the optional appendix. Each figure covers the selected population.

Only the collapsible source rows are sampled. Large case/scan tables are reduced in
SQLite, and class histograms are read one compressed scan at a time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..metrics import ratio
from .catalog import GROUPS, array, opened
from .diagnosis import label, pct
from .report import case_sql, scope


@dataclass
class Brief:
    title: str
    lead: str
    figure: str
    chart: dict
    finding: str
    check: str
    columns: tuple
    rows: list
    reference: str
    case_class: int | None = None
    peak: tuple | None = None
    shot: tuple | None = None


def comparison(labels, rows, *, rates=True):
    """Aligned bars or dots, sharing one scale across all series and categories."""
    peak = 100 if rates else max((v or 0 for _, *a in rows for v in a), default=0)
    data = []
    for name, *values in rows:
        points = [
            (
                pct(v) if rates else f"{v:,}",
                100 * v / (peak or 1) if v is not None else None,
            )
            for v in values
        ]
        data.append((name, points))
    return dict(kind="compare", labels=labels, rows=data, peak=peak, rates=rates)


def stacks(labels, rows, *, relative=False):
    """Widths always correspond to non-overlapping counts within one bar."""
    peak = max((sum(a) for name, *a in rows), default=0)
    data = []
    for name, *values in rows:
        n = sum(values)
        widths = [(v, ratio(v, n if relative else peak) or 0) for v in values]
        data.append((name, n, widths))
    return dict(kind="stack", labels=labels, rows=data, relative=relative)


def columns(bins):
    peak = max((n for _, n in bins), default=0)
    return dict(
        kind="columns", rows=[(name, n, ratio(n, peak) or 0) for name, n in bins]
    )


def scan_id(scene, n):
    return f"{scene} / {n:06d}"


def frame_failures(r, indices, minimum=20):
    """Separate full misses, partial recall under 50%, and the rest. Never count absent classes."""
    spec = r.spec
    k = len(r.names)
    where, args = scope(spec)
    stats = np.zeros((k, 3), dtype=np.int64)
    peaks = [None] * k
    # Read only the confusion cube. Do not fetch scan geometry or rasterize for ranking.
    with opened(spec["dataset"], spec["model"], spec["revision"]) as (db, _):
        sql = (
            """SELECT f.scene, f.n, m.hist FROM frames f JOIN metrics m USING(scene,n)
                 WHERE m.model=? AND m.status='ok'"""
            + where
            + " ORDER BY f.scene, f.n"
        )
        for scene, n, buf in db.execute(sql, (spec["model"], *args)):
            m = array(buf, -1, k, k)[:7].sum(axis=0)
            support = m.sum(axis=1)
            for i in indices:
                gt, hits = int(support[i]), int(m[i, i])
                if gt < minimum:
                    continue
                stats[i, 0 if not hits else 1 if 2 * hits < gt else 2] += 1
                if not hits and (not peaks[i] or gt > peaks[i][0]):
                    peaks[i] = (gt, scene, n)
    return sorted(
        [(i, *map(int, stats[i]), peaks[i]) for i in indices if stats[i].sum()],
        key=lambda v: (-v[1], -v[2], -v[3]),
    )


def object_totals(r, indices):
    """Per-point vs per-observation recall. Grouped means need sample weights."""
    result = []
    sql = """SELECT cls, SUM(samples), SUM(gt), SUM(tp), SUM(samples*mean)/SUM(samples),
             SUM(missed) FROM grouped GROUP BY cls"""
    for i, n, gt, tp, mean, missed in r.db.execute(sql):
        if i in indices:
            result.append((i, n, ratio(tp, gt), mean, missed))
    return sorted(result, key=lambda v: -abs(v[2] - v[3]))


def track_totals(r, indices):
    # Aggregate transitions, never average percentages from unequal runs.
    stats = {}
    worst = None
    for (data,) in r.db.execute("SELECT data FROM temporal"):
        v = json.loads(data)
        i = v["category_index"]
        if i not in indices:
            continue
        a = stats.setdefault(i, [0, 0, 0, 0, 0, 0])
        a[0] += 1
        a[1] += v["transitions"]
        a[2] += v["flips"]
        a[3] += v["threshold_changes"]
        a[4] += v["longest_below_frames"] >= r.spec["rules"]["minimum"]
        a[5] += v["observations"] - 1
        if not worst or v["longest_below_frames"] > worst["longest_below_frames"]:
            worst = v
    return sorted(
        ((i, *v) for i, v in stats.items()), key=lambda x: (-x[5], -x[2])
    ), worst


class Topics:
    def __init__(self, report, meta, facts, en):
        self.r, self.en, self.meta, self.f = report, en, meta, facts
        self.ids = list(dict.fromkeys(facts["selected"] or range(len(report.names))))
        self.names = [label(name, en) for name in report.names]
        self.cls = self.t("类别", "Class")
        self.fn = self.t("漏分点", "Missed")
        self.fp = self.t("误报点", "False positives")
        self.n = self.t("观测次数", "Observations")
        self.rate = self.t("全漏率", "Full miss rate")

    def t(self, zh, en):
        return en if self.en else zh

    def lab(self, name):
        return label(name, self.en)

    def classes(self):
        t = self.t
        valid = [
            self.r.summary["rows"][i]
            for i in self.ids
            if self.r.summary["rows"][i]["iou"] is not None
        ]
        if not valid:
            return
        bands = [
            ("0–25%", 0, 25),
            ("25–50%", 25, 50),
            ("50–75%", 50, 75),
            ("75–100%", 75, 101),
        ]
        groups = [[v for v in valid if a <= v["iou"] < b] for _, a, b in bands]
        total = sum(v["gt"] for v in valid)
        if not total:
            return
        rows = [
            (
                b[0],
                len(g),
                sum(v["gt"] for v in g),
                sum(v["fn"] for v in g),
                sum(v["fp"] for v in g),
            )
            for b, g in zip(bands, groups)
        ]
        count = sum(v[1] for v in rows[:2])
        share = pct(ratio(sum(v[2] for v in rows[:2]), total), 2)
        worst = min(valid, key=lambda v: v["iou"])
        c = self.lab(worst["category"])
        return Brief(
            t(
                f"{len(valid)} 个有效类别中，{count} 个 IoU 低于 50%",
                f"{count} of {len(valid)} scored classes have IoU below 50%",
            ),
            t(
                f"这些类别占真值点的 {share}。按类别平均时，每一类对 mIoU 的影响相同。",
                f"These classes contain {share} of labeled points. Each scored class has the same weight in mean IoU.",
            ),
            t("各 IoU 区间的类别占比与真值点占比", "Class share vs label share by IoU"),
            comparison(
                (t("类别占比", "Classes"), t("真值点占比", "GT points")),
                [
                    (b, ratio(n, len(valid)), ratio(gt, total))
                    for b, n, gt, fn, fp in rows
                ],
            ),
            t(
                f"{c}的 IoU 最低，为 {pct(worst['iou'], 2)}。该类有 {worst['gt']:,} 个真值点，另有 {worst['fp']:,} 个误报点。",
                f"{c} has the lowest IoU at {pct(worst['iou'], 2)}, with {worst['gt']:,} labeled points and {worst['fp']:,} false positives.",
            ),
            t(
                "先检查低分组的样本量，再看漏分总量。分组按左闭右开统计，最后一组包括 100%。",
                "Read counts alongside rates. Intervals include their lower edge. The last includes 100%.",
            ),
            ("IoU", t("类别数", "Classes"), t("真值点", "GT points"), self.fn, self.fp),
            rows,
            "classes",
        )

    def weaknesses(self):
        t = self.t
        v = self.f["low"]
        if not v:
            return
        i = self.r.names.index(v["category"])
        name = self.names[i]
        m = self.r.matrix
        sides = sorted(
            [
                (n, int(m[i, j]), int(m[j, i]))
                for j, n in enumerate(self.names)
                if i != j and (m[i, j] or m[j, i])
            ],
            key=lambda x: -sum(x[1:]),
        )
        if not sides:
            return
        dest, a, b = sides[0]
        share = pct(ratio(a + b, v["fn"] + v["fp"]))
        return Brief(
            t(
                f"{name}与{dest}之间有 {a + b:,} 个错点",
                f"{a + b:,} errors between {name} and {dest}",
            ),
            t(
                f"{name}的 IoU 最低，为 {pct(v['iou'], 2)}。它与{dest}之间的错点占该类漏分和误报总量的 {share}。",
                f"{name} ranks last on IoU. This pair accounts for {share} of its misses and false positives.",
            ),
            t(f"{name}的主要混淆对象 · 点数", f"Confusions involving {name} · points"),
            comparison((self.fn, self.fp), sides[:6], rates=False),
            t(
                f"真值是{name}却被判为{dest}的有 {a:,} 点。反过来，{b:,} 个{dest}点被误判为{name}。",
                f"{a:,} true {name} points were predicted as {dest}. Another {b:,} went in the opposite direction.",
            ),
            t(
                f"复测分别跟踪两个方向。只看{name}预测点数的净变化，会抵消方向相反的错误。",
                "Track the two directions separately. Opposing errors can cancel in the predicted class count.",
            ),
            (
                self.cls,
                self.fn,
                t("占漏分", "Share of misses"),
                self.fp,
                t("占误报", "Share of FP"),
            ),
            [
                (n, x, pct(ratio(x, v["fn"])), y, pct(ratio(y, v["fp"])))
                for n, x, y in sides[:4]
            ],
            "matrix",
        )

    def slices(self):
        t = self.t

        def counts(i):
            m = self.r.cube[i]
            gt = int(m[self.ids].sum())
            return gt, gt - int(m.diagonal()[self.ids].sum())

        regions = [(GROUPS[i].replace("-", "–") + " m", *counts(i)) for i in range(7)]
        n = sum(v[2] for v in regions)
        if not n:
            return
        biggest = max(regions, key=lambda x: x[2])
        supported = [v for v in regions if v[1] >= 100]
        weak = max(supported, key=lambda x: x[2] / x[1], default=None)
        directions = t(
            ("前方", "左侧", "后方", "右侧"), ("Front", "Left", "Rear", "Right")
        )
        az = [(s, *counts(i + 7)) for i, s in enumerate(directions)]
        height = max(range(11, 15), key=lambda i: counts(i)[1])
        z = GROUPS[height].replace("<=", " ≤ ").replace("<", " < ").replace(">=", " ≥ ")
        return Brief(
            t(
                f"{biggest[0]} 集中了 {pct(ratio(biggest[2], n))} 的漏分点",
                f"{biggest[0]} accounts for {pct(ratio(biggest[2], n))} of misses",
            ),
            t(
                f"按点到传感器的三维距离统计，{biggest[1]:,} 个真值点中漏分 {biggest[2]:,} 个。",
                f"By 3D range from the sensor, this bin contains {biggest[2]:,} misses among {biggest[1]:,} labels.",
            ),
            t("各距离段的漏分点占比与漏分率", "Share of misses vs local miss rate"),
            comparison(
                (t("占全部漏分", "Volume share"), t("段内漏分率", "Local rate")),
                [(g, ratio(fn, n), ratio(fn, gt)) for g, gt, fn in regions],
            ),
            (
                t(
                    f"在至少有 100 个真值点的区间，{weak[0]} 漏分率最高，达到 {pct(ratio(weak[2], weak[1]))}。",
                    f"Among bins with at least 100 labels, {weak[0]} has the highest miss rate at {pct(ratio(weak[2], weak[1]))}.",
                )
                if weak
                else t(
                    "各段均不足 100 个真值点，不对漏分率排名。",
                    "No bin has 100 labels to support ranking.",
                )
            ),
            t(
                f"按高度单独统计，{z} m 的错点最多，共 {counts(height)[1]:,} 个。下表按方位再次拆分同一批点，各维度不可相加。",
                f"The busiest height band is {z} m with {counts(height)[1]:,} misses. Direction below groups the same points. Do not sum across views.",
            ),
            (
                t("方位", "Direction"),
                t("真值点", "GT points"),
                self.fn,
                t("占全部漏分", "Volume share"),
                t("方位内漏分率", "Local rate"),
            ),
            [(s, gt, fn, pct(ratio(fn, n)), pct(ratio(fn, gt))) for s, gt, fn in az],
            "space",
        )

    def confusion(self):
        t = self.t
        pairs = self.f["pairs"]
        if not pairs:
            return
        total = sum(v["n"] for v in pairs)
        top = sum(v["n"] for v in pairs[:5])

        def code(v):
            return self.lab(v["truth"]) + " → " + self.lab(v["dest"])

        a = pairs[0]
        return Brief(
            t(
                f"前 {min(5, len(pairs))} 个误分方向占错点的 {pct(ratio(top, total))}",
                f"Top {min(5, len(pairs))} directions account for {pct(ratio(top, total))} of errors",
            ),
            t(
                f"所选真值类别中，共有 {len(pairs):,} 个方向出现误分，前 {min(5, len(pairs))} 项合计 {top:,} / {total:,} 点。",
                f"{len(pairs):,} directions occur across the selected true classes. The leading group accounts for {top:,} of {total:,} misses.",
            ),
            t("真值 → 预测 · 按错点数排序", "True → predicted · error count"),
            stacks((self.fn,), [(code(v), v["n"]) for v in pairs[:6]]),
            t(
                f"{code(a)} 最多。{self.lab(a['truth'])}的漏分点中有 {pct(a['share'])} 落在这个方向。",
                f"{code(a)} leads. It accounts for {pct(a['share'])} of all missed {a['truth']} points.",
            ),
            t(
                "排查影响范围看错点总量，定位单类短板看该类漏分占比。对角线的正确点不计入分母。",
                "Use the total to assess volume. For a specific class, use the share of its misses. Correct points are excluded.",
            ),
            (
                t("误分方向", "Direction"),
                self.fn,
                t("占该类漏分", "Class share"),
                t("占所选漏分", "Selected share"),
            ),
            [
                (code(v), v["n"], pct(v["share"]), pct(ratio(v["n"], total)))
                for v in pairs[:4]
            ],
            "matrix",
        )

    def range_pairs(self):
        t = self.t
        v = self.f["many"]
        if not v:
            return
        i = self.r.names.index(v["category"])
        name = self.names[i]
        out = self.r.cube[:7, i, :].copy()
        out[:, i] = 0
        dest = [
            j for j in np.argsort(-out.sum(axis=0), kind="stable") if out[:, j].sum()
        ][:3]
        groups = []
        top = []
        for label_, counts in zip(GROUPS, out):
            n = int(counts.sum())
            if n:
                g = label_.replace("-", "–") + " m"
                main = [int(counts[j]) for j in dest]
                groups.append((g, *main, n - sum(main)))
                j = int(counts.argmax())
                top.append(
                    (g, n, self.names[j], int(counts[j]), pct(ratio(counts[j], n)))
                )
        top.sort(key=lambda x: -x[1])
        peak = top[0]
        changed = [v for v in top if v[2] != self.names[dest[0]] and v[1] >= 100]
        if changed:
            g, n, other, count, share = changed[0]
            note = t(
                f"{g} 的首要去向变为{other}，占该段漏分的 {share}。复测时应单独核对这组误分。",
                f"The leading prediction changes to {other} at {g}, accounting for {share} of misses. Check this pair separately.",
            )
        else:
            note = t(
                "只比较至少有 100 个漏分点的区间。行末是该段的漏分点数，颜色表示去向占比。",
                "Only compare bands with at least 100 misses. Row totals give the volume behind each mix.",
            )
        return Brief(
            t(
                f"{name}最常被判为{self.names[dest[0]]}",
                f"Missed {name} most often becomes {self.names[dest[0]]}",
            ),
            t(
                f"在漏分最多的类别中，{v['missed_points']:,} / {v['fn']:,} 个漏分点被判为{self.names[dest[0]]}，占 {pct(v['fn_share_pct'])}。",
                f"{name} has the most misses. Of these, {v['missed_points']:,} of {v['fn']:,} ({pct(v['fn_share_pct'])}) became {self.names[dest[0]]}.",
            ),
            t(
                "各距离段的误分去向 · 每行合计 100%",
                "Destinations within each range · 100% per row",
            ),
            stacks(
                [self.names[j] for j in dest] + [t("其余", "Other")],
                groups,
                relative=True,
            ),
            t(
                f"{peak[0]} 漏分最多。该段 {peak[1]:,} 个漏分点中，{peak[3]:,} 个被判为{peak[2]}，占 {peak[4]}。",
                f"Most misses occur at {peak[0]}. Of {peak[1]:,} missed points, {peak[3]:,} became {peak[2]} ({peak[4]}).",
            ),
            note,
            (
                t("距离", "Range"),
                self.fn,
                t("首要去向", "Leading prediction"),
                t("点数", "Points"),
                t("占该段漏分", "Share of misses"),
            ),
            top[:4],
            "range",
        )

    def density(self):
        t = self.t
        # Use the exact recorded density bins, independent of any configurable sparse threshold.
        counts = {}
        for i, j, n, miss in self.r.db.execute(
            "SELECT cls,density,SUM(samples),SUM(missed) FROM grouped GROUP BY cls,density"
        ):
            if i in self.ids and (j <= 1 or j == 5):
                a = counts.setdefault(i, [0, 0, 0, 0])
                k = 0 if j <= 1 else 2
                a[k] += n
                a[k + 1] += miss
        values = [
            (self.names[i], a, b, c, d, ratio(b, a), ratio(d, c))
            for i, (a, b, c, d) in counts.items()
        ]
        values.sort(key=lambda v: (min(v[1], v[3]) < 20, -(v[1] + v[3])))
        if not values:
            return
        low = max(1, self.r.spec["rules"]["min_points"])
        small = t("≤10 点", "≤10 pts")
        big = t(">100 点", ">100 pts")
        # Keep chart, heading and failure example on the same class when possible.
        named = {self.names[i]: i for i in self.ids}
        focus = next(
            (
                row
                for row in values[:4]
                if row[4]
                and min(row[1], row[3]) >= 20
                and self.r.names[named[row[0]]] in ("person", "pedestrian")
            ),
            values[0],
        )
        name, a, b, c, d, left, right = focus
        supported = min(a, c) >= 20
        return Brief(
            (
                t(
                    f"{name}的两组全漏率相差 {abs(left - right):.1f} 个百分点",
                    f"{name} · {abs(left - right):.1f} point gap in full misses",
                )
                if supported
                else t("两端点数组的观测量不足", "Limited evidence at the two extremes")
            ),
            t(
                f"只看每帧至多 10 个点或超过 100 个点的实例。仅纳入真值点数 ≥ {low} 的观测。",
                f"Objects with up to 10 or over 100 points per scan. The current rules require at least {low} labels.",
            ),
            t("各类别的实例帧全漏率", "Full miss rates per object observation"),
            comparison((small, big), [(v[0], v[5], v[6]) for v in values[:6]]),
            (
                t(
                    f"{name}在低点数组全漏 {b:,} / {a:,} 次，在高点数组全漏 {d:,} / {c:,} 次。",
                    f"{name} was entirely missed in {b:,} of {a:,} low-count and {d:,} of {c:,} high-count observations.",
                )
                if supported
                else t(
                    "没有类别在两组中都达到 20 次观测。缺样本的组不计作零漏分。",
                    "No class has 20 observations in both groups. Missing data is left blank.",
                )
            ),
            t(
                "两组各满 20 次的类别优先，组内按观测总数排序。距离分布也可能不同，可在实例密度页对照同一距离段。",
                "Classes with 20 samples in both groups come first, then by volume. Distance may vary. Compare bins at the same range.",
            ),
            (
                self.cls,
                t("≤10 点 · 全漏 / 观测", "≤10 missed / total"),
                self.rate,
                t(">100 点 · 全漏 / 观测", ">100 missed / total"),
                self.rate,
            ),
            [
                (
                    n,
                    f"{b:,} / {a:,}" if a else "—",
                    pct(low_rate),
                    f"{d:,} / {c:,}" if c else "—",
                    pct(h),
                )
                for n, a, b, c, d, low_rate, h in values[:4]
            ],
            "density",
            case_class=named[name] if d else None,
        )

    def cases(self):
        t = self.t
        sql, args = case_sql(self.meta["case_filters"])
        buckets = {}
        for i, p, n in self.r.db.execute(
            f"SELECT cls,priority,count(*) FROM ({sql}) GROUP BY cls,priority", args
        ):
            buckets.setdefault(i, [0] * 4)[p] += n
        groups = sorted(
            ((self.names[i], *v) for i, v in buckets.items()),
            key=lambda x: (-x[1], -sum(x[1:])),
        )
        if not groups:
            return
        total = sum(sum(g[1:]) for g in groups)
        urgent = sum(g[1] for g in groups)
        name, first, *rest = groups[0]
        return Brief(
            t(
                f"{total:,} 个匹配案例中有 {urgent:,} 个 P0",
                f"{urgent:,} P0 cases out of {total:,} matches",
            ),
            t(
                f"按优先级分组，P0 占 {pct(ratio(urgent, total))}。一条案例即使有多个错误标签，也只记一次。",
                f"P0 cases account for {pct(ratio(urgent, total))}. A case with several error tags counts once.",
            ),
            t("按 P0 数量排序 · 各级案例数", "Case volume by priority · ranked by P0"),
            stacks(("P0", "P1", "P2", "P3"), groups[:6]),
            (
                t(
                    f"{name}有 {sum(rest) + first:,} 个案例，其中 {first:,} 个为 P0，占所有 P0 的 {pct(ratio(first, urgent))}。",
                    f"{name} has {sum(rest) + first:,} matches including {first:,} P0 cases, {pct(ratio(first, urgent))} of P0 volume.",
                )
                if urgent
                else t(
                    "当前筛选没有 P0，按各类案例总量排序。",
                    "No P0 cases. Classes are ordered by total count.",
                )
            ),
            t(
                "同一实例可能对应多段，多个案例也可能包含相同点。按场景、实例和帧段复核，避免重复计算。",
                "Cases can share points or overlap on the same object. Check scene, ID and time before counting unique failures.",
            ),
            (self.cls, "P0", "P1", "P2", "P3", t("合计", "Total")),
            [(*g, sum(g[1:])) for g in groups[:4]],
            "",
            case_class=min(buckets, key=lambda i: (-buckets[i][0], -sum(buckets[i]))),
        )

    def frames(self):
        t = self.t
        ranges = [0, 2, 5, 10, 15, 20, 30, 50]
        # Avoid rounding scan rates into neighboring bins at exact cut-offs.
        counts = np.zeros((len(ranges), 3), dtype=np.int64)
        for valid, bad in self.r.db.execute(
            "SELECT valid,errors FROM frame_stats WHERE status='ok' AND valid>0"
        ):
            group = sum(100 * bad >= v * valid for v in ranges) - 1
            counts[group] += (1, valid, bad)
        values = [
            (f"{x}–{y}%", int(n), int(points), int(err))
            for x, y, (n, points, err) in zip(ranges, ranges[1:] + [100], counts)
        ]
        n = sum(v[1] for v in values)
        if not n:
            return
        common = max(values, key=lambda v: v[1])
        high = sum(v[1] for v in values[3:])
        lost = self.meta["expected"] - n
        errors = sum(v[3] for v in values)
        high_errors = sum(v[3] for v in values[3:])
        lead = t(
            f"在 {n:,} 帧有效数据中，这些帧占 {pct(ratio(high, n))}",
            f"These scans represent {pct(ratio(high, n))} of {n:,} scored scans",
        )
        if errors:
            lead += t(
                f"，贡献了 {pct(ratio(high_errors, errors))} 的错点",
                f" and {pct(ratio(high_errors, errors))} of errors",
            )
        lead += t("。", ".")
        if lost:
            lead += t(
                f"缺少有效预测或标注的 {lost:,} 帧未计入。",
                f" {lost:,} scans lacking predictions or labels are excluded.",
            )
        return Brief(
            t(
                f"{high:,} 帧的错点率达到或超过 10%",
                f"{high:,} scans have an error rate of 10% or more",
            ),
            lead,
            t("单帧错点率分布 · 帧数", "Scans by point error rate"),
            columns([(g, n) for g, n, *_ in values]),
            t(
                f"帧数最多的区间为 {common[0]}，共有 {common[1]:,} 帧。这些帧合计 {common[3]:,} 个错点。",
                f"The most populated band is {common[0]}, with {common[1]:,} scans and {common[3]:,} errors.",
            ),
            t(
                "分界值归入右侧区间。下表按错点数排序。",
                "Each scan counts once. Shared edges enter the higher bin. The table ranks occupied bins by total errors.",
            ),
            (
                t("错点率", "Error band"),
                t("帧数", "Scans"),
                t("占有效帧", "Scan share"),
                t("有效点", "Valid points"),
                t("错点", "Errors"),
            ),
            [
                (g, c, pct(ratio(c, n)), v, b)
                for g, c, v, b in sorted(values, key=lambda x: -x[-1])
                if c
            ][:4],
            "frames",
        )

    def frame_classes(self):
        t = self.t
        stats = frame_failures(self.r, self.ids)
        if not stats:
            return
        i, miss, part, ok, peak = stats[0]
        pick = self.names[i]
        total = miss + part + ok
        reading = t(
            f"{pick}在 {total:,} 帧中达到点数门槛，全漏率为 {pct(ratio(miss, total))}。另有 {part:,} 帧命中了部分点，召回率低于 50%。",
            f"{pick} was entirely missed in {miss:,} of {total:,} scans. Another {part:,} had partial recall below 50%.",
        )
        # Volume and frequency can identify different priorities. Compare supported rates only.
        eligible = [(a / (a + b + c), j) for j, a, b, c, _ in stats if a + b + c >= 20]
        if eligible and total >= 20 and max(eligible)[0] > miss / total + 0.001:
            high, j = max(eligible)
            reading = t(
                f"{pick}全漏帧最多，全漏率为 {pct(ratio(miss, total))}。在至少有 20 帧达标的类别中，{self.names[j]}全漏率最高，达 {pct(high * 100)}。",
                f"{pick} leads in full misses ({pct(ratio(miss, total))} of scans). Among classes with 20+ qualifying scans, {self.names[j]} has the highest rate at {pct(high * 100)}.",
            )
        return Brief(
            t(
                f"{pick}在 {miss:,} 帧中整类全漏",
                f"{pick} completely missed in {miss:,} scans",
            )
            if miss
            else t(
                "符合点数条件的帧均有命中",
                "All eligible classes have hits in each scan",
            ),
            t(
                "每类仅统计至少有 20 个真值点的帧。整类全漏表示这一帧中该类的所有真值点都被分错。",
                "At least 20 labeled points per class and scan. A full miss means no point of that class was recognized anywhere in the scan.",
            ),
            t("按帧内该类召回率 R 分组 · 帧数", "Scans by within-class recall"),
            stacks(
                (t("全漏", "No hits"), "0 < R < 50%", "R ≥ 50%"),
                [(self.names[i], a, b, c) for i, a, b, c, _ in stats[:6]],
            ),
            reading,
            (
                t(
                    f"全漏帧中，{scan_id(peak[1], peak[2])} 的{pick}真值点最多，共 {peak[0]:,} 个。",
                    f"The largest complete miss is {scan_id(peak[1], peak[2])}, with {peak[0]:,} {pick} labels.",
                )
                if peak
                else t(
                    "同类多个实例合并计算，仍可能漏掉其中的个体。",
                    "Several objects may share a class. Check individual misses separately.",
                )
            ),
            (
                self.cls,
                t("符合条件的帧", "Eligible scans"),
                t("全漏帧", "Full misses"),
                self.rate,
                t("部分命中且低于 50%", "Partial below 50%"),
            ),
            [
                (self.names[i], a + b + c, a, pct(ratio(a, a + b + c)), b)
                for i, a, b, c, _ in stats[:4]
            ],
            "frames",
            peak=(i, *peak) if peak else None,
        )

    def objects(self):
        t = self.t
        groups = object_totals(self.r, self.ids)
        if not groups:
            return
        i, n, micro, macro, miss = groups[0]
        a = self.names[i]
        return Brief(
            t(
                f"{a}按点和按实例帧统计的召回率相差 {abs(micro - macro):.1f} 个百分点",
                f"{a} · recall differs by {abs(micro - macro):.1f} points across weighting methods",
            ),
            t(
                f"按点汇总召回率为 {pct(micro)}。先算每次观测的召回率，再对 {n:,} 次观测等权平均，结果为 {pct(macro)}。",
                f"Pooled recall is {pct(micro)}. Weighting each of {n:,} object observations equally gives {pct(macro)}.",
            ),
            t("按两种召回率的绝对差值排序", "Ranked by absolute recall gap"),
            comparison(
                (t("点级召回率", "Point-weighted"), t("实例帧等权", "Object-weighted")),
                [(self.names[i], p, a) for i, n, p, a, m in groups[:6]],
            ),
            t(
                f"{a}的 {n:,} 次观测中，{miss:,} 次全漏。点级召回率会给真值点更多的实例更大权重。",
                f"{miss:,} of {n:,} observations of {a} were fully missed. Pooling points weights larger observations more heavily.",
            ),
            t(
                "按当前实例规则统计，同一目标跨帧重复计数。复测时固定筛选条件，分别比较两项召回率。",
                "Uses current object rules. Each scan is counted separately. Keep the same filters when retesting both measures.",
            ),
            (
                self.cls,
                self.n,
                t("点级召回率", "Pooled"),
                t("实例帧等权", "Equal weight"),
                t("全漏次数", "Full misses"),
            ),
            [
                (self.names[i], n, pct(p, 2), pct(a, 2), m)
                for i, n, p, a, m in groups[:4]
            ],
            "density",
        )

    def tracks(self):
        t = self.t
        groups, worst = track_totals(self.r, self.ids)
        if not groups:
            return
        low = self.r.spec["rules"]["low"]
        frames = self.r.spec["rules"]["minimum"]
        runs = sum(g[1] for g in groups)
        total = sum(g[5] for g in groups)
        adjacent = sum(g[6] for g in groups)
        transitions = sum(g[2] for g in groups)
        flips = sum(g[3] for g in groups)
        changes = sum(g[4] for g in groups)
        k = worst["longest_below_frames"]
        peak = self.names[worst["category_index"]]
        return Brief(
            t(
                f"{total:,} 段轨迹连续至少 {frames} 帧召回不足",
                f"{total:,} runs fall below threshold for at least {frames} scans",
            ),
            t(
                f"按同一实例的连续观测分段。共 {runs:,} 段，单帧召回率低于 {low:g}% 计作低召回。",
                f"Grouped into {runs:,} contiguous object runs. A scan falls below threshold when recall is under {low:g}%.",
            ),
            t(
                f"包含连续低召回的轨迹段 · 至少 {frames} 帧",
                f"Runs with at least {frames} consecutive low scans",
            ),
            stacks(
                (t("连续低召回", "Sustained low"), t("其余轨迹段", "Other runs")),
                [
                    (self.names[i], lost, n - lost)
                    for i, n, links, flip, chg, lost, _ in groups[:6]
                ],
            ),
            (
                t(
                    f"最长连续低召回为 {k:,} 帧，出现在{peak}轨迹段 {worst['scene']} / {worst['first']}–{worst['last']}，实例 {worst['instance']}。",
                    f"Longest streak of {k:,} scans within {peak} run {worst['scene']} / {worst['first']}–{worst['last']}, ID {worst['instance']}.",
                )
                if k
                else t(
                    "所有观测均达到设定的召回率门槛。",
                    "All observations reached the recall target.",
                )
            ),
            (
                t(
                    f"共 {adjacent:,} 对相邻帧，召回率跨越门槛 {changes:,} 次。排除类别并列后，{transitions:,} 对可判定，主类别变化 {flips:,} 次。",
                    f"{changes:,} recall crossings in {adjacent:,} adjacent pairs. Excluding ties, {flips:,} class switches in {transitions:,} comparable pairs.",
                )
                if adjacent
                else t(
                    "缺少相邻帧，不计算跳变率。",
                    "No adjacent observations to assess flips.",
                )
            ),
            (
                self.cls,
                t("轨迹段", "Runs"),
                t("连续低召回段", "Sustained low"),
                t("可判定帧对", "Comparable pairs"),
                t("主类别跳变率", "Class flip rate"),
                t("跨阈值次数", "Crossings"),
            ),
            [
                (self.names[i], n, lost, links, pct(ratio(flip, links), 2), chg)
                for i, n, links, flip, chg, lost, _ in groups[:4]
            ],
            "sequence",
        )

    def checks(self, checks):
        if not checks:
            return
        t = self.t
        status = {
            "fail": t("未通过", "Failed"),
            "insufficient": t("证据不足", "Insufficient"),
            "pass": t("通过", "Passed"),
        }
        values = sorted(checks, key=lambda v: list(status).index(v["status"]))
        x = values[0]
        counts = [(s, sum(c["status"] == k for c in checks)) for k, s in status.items()]
        return Brief(
            t(
                f"{counts[2][1]} / {len(checks)} 项满足验收条件",
                f"{counts[2][1]} of {len(checks)} checks passed",
            ),
            t(
                f"{counts[0][1]} 项未通过，另有 {counts[1][1]} 项因样本、分组或帧覆盖不足无法判定。",
                f"{counts[0][1]} failed. {counts[1][1]} lack support or full coverage.",
            ),
            t("按结论统计 · 项数", "Checks by outcome"),
            columns(counts),
            t(
                f"首项 {x['metric']} 要求 {x['operator']} {x['threshold']:g}，结论为{status[x['status']]}。",
                f"First check requires {x['metric']} {x['operator']} {x['threshold']:g}. Result • {status[x['status']]}.",
            ),
            t(
                "先复查未达标项。对证据不足的项，补齐缺失帧并核对类别与区间，再按原门槛验收。",
                "Review failed checks first. Confirm coverage and label support before reassessing inconclusive results.",
            ),
            t(
                ("指标", "类别", "范围", "目标", "实测", "结论"),
                ("Metric", "Class", "Slice", "Target", "Actual", "Status"),
            ),
            [
                (
                    v["metric"],
                    self.lab(v["category"]),
                    v["band"] or "—",
                    f"{v['operator']} {v['threshold']:g}",
                    f"{v['value']:.3f}" if v["value"] is not None else "—",
                    status[v["status"]],
                )
                for v in values[:4]
            ],
            "checks",
        )

    def events(self):
        a = self.meta["event_analysis"]
        z = a["summary"]
        e = a["selected"]
        if not e:
            return
        t = self.t
        scans = a["timeline"]
        anchors = {e[x] for x in ("onset", "focus", "recovery", "first", "last")}
        rows = [v for v in scans if v["frame"] in anchors]
        worst = next(v for v in rows if v["frame"] == e["focus"])
        group = self.names[e["cls"]]
        when = "—" if e["recovery"] is None else str(e["recovery"])
        from .incidents import coverage_text

        where = f"{e['scene'][:18]} · {group} · {e['first']}–{e['last']}"
        if a["query"].get("tags") or a["query"].get("any_tags"):
            from .event_commands import filters_text

            where += " · " + filters_text(a["query"], self.en)
        interval = (
            f"{z['ci_low']:.1f}–{z['ci_high']:.1f}%" if z["ci_low"] is not None else "—"
        )
        return Brief(
            t(
                f"{z['cases']:,} 条诊断归并为 {z['events']:,} 个事件，涉及 {z['targets']:,} 个目标",
                f"{z['cases']:,} findings · {z['events']:,} events · {z['targets']:,} objects",
            ),
            t(
                f"同一目标的重叠区间只计一次。去重后漏分 {z['missed']:,} 点。含正常观测的样本共 {z['sample_size']:,} 个实例帧，召回率 95% 重采样区间 {interval}。",
                f"{z['missed']:,} misses after merging overlaps. All {z['sample_size']:,} eligible observations including successes · 95% resampled recall interval {interval}.",
            ),
            where,
            comparison(
                (t("正确点", "Hits"), t("漏分点", "Misses")),
                [(str(v["frame"]), v["hits"], v["points"] - v["hits"]) for v in rows],
                rates=False,
            ),
            t(
                f"最差帧 {e['focus']} 漏掉 {worst['points'] - worst['hits']} 个点。首次失效帧 {e['onset']}，观测到的恢复帧 {when}。破折号表示未观察到恢复。",
                f"Scan {e['focus']} has {worst['points'] - worst['hits']} misses. Onset {e['onset']}, observed recovery {when}. A dash means no observed recovery.",
            ),
            coverage_text(z, self.en) + " · " + e["event_id"],
            t(
                ("帧号", "真值点", "正确点", "召回率", "水平距离", "主预测"),
                ("Scan", "GT", "Hits", "Recall", "Range", "Dominant"),
            ),
            [
                (
                    v["frame"],
                    v["points"],
                    v["hits"],
                    pct(v["recall"]),
                    f"{v['distance']:.1f} m",
                    v["major"] or "—",
                )
                for v in rows
            ],
            "case0",
        )

    def long_tail(self):
        from .conditions import LABELS, EN

        t = self.t
        a = self.meta["tail_analysis"]
        z = a["summary"]
        rows = a["leading"][:4]
        if not rows:
            return
        words = EN if self.en else LABELS

        def describe(v):
            return " · ".join(words[k] for k in v["conditions"].split(","))

        first = rows[0]
        from .long_tail import control_text, split_text

        if z["unit"] == "instance":
            caution = t(
                "同一目标不会跨组，场景仍可重合。",
                "Track identities are disjoint. Scenes can overlap.",
            )
        elif self.r.spec["dataset"] == "semantickitti":
            caution = t(
                "单序列时间块仍可能包含同一目标。",
                "Single sequence. Verify on independent drives.",
            )
        elif first["status"] == "replicated":
            caution = t(
                "首组通过全距离对照。匹配对照仅供排查。",
                "Replicated vs all ranges. Matched gaps are descriptive.",
            )
        else:
            caution = t(
                "首组未通过独立场景检验。先复核目标关联，补足同场景的对照样本。",
                "First candidate unconfirmed. Check identity and collect matched within-scene controls.",
            )
        caution += t(
            "留出差值（组合 / 对照） · ", " Holdout gaps (selected / controls) · "
        ) + control_text(first, self.en)
        return Brief(
            t(
                f"发现 {z['candidates']} 个长尾候选，{z['replicated']} 个通过留出验证",
                f"{z['candidates']} tail candidates · {z['replicated']} replicated",
            ),
            split_text(z, self.en)
            + t(
                f"。按发现集排序，类内占比上限 {z['max_share_pct']}%。有 {z['replicated_reversals']} 个通过项在同距离对照下差值不再为正。",
                f" · Discovery share ≤ {z['max_share_pct']}%. {z['replicated_reversals']} replications with non-positive range-matched gap.",
            ),
            t("全量实例帧全漏率", "All-miss rate across observations"),
            comparison(
                (t("组合内", "Selected"), t("同类其余", "Other")),
                [
                    (f"#{i} {v['category']}", v["miss_rate"], v["other_rate"])
                    for i, v in enumerate(rows, 1)
                ],
            ),
            t(
                f"首组 {first['category']} 在 {first['scene'][:16]} 的第 {first['focus']} 帧全漏 {first['points']} 点。先核对该帧点云与相邻观测。",
                f"Review {first['category']} in {first['scene'][:16]} at scan {first['focus']}. All {first['points']} points were missed.",
            ),
            caution,
            t(
                ("类别", "组合", "全漏 / 观测", "目标", "统计单元", "校正 p"),
                ("Class", "Combination", "Misses / obs.", "Tracks", "Units", "Adj. p"),
            ),
            [
                (
                    v["category"],
                    describe(v),
                    f"{v['all_missed']} / {v['observations']}",
                    v["tracks"],
                    v["units"],
                    "—" if v["adjusted_p"] is None else f"{v['adjusted_p']:.3g}",
                )
                for v in rows
            ],
            "overview",
        )

    def batch(self):
        x = self.meta.get("batch_summary")
        if not x or not x["groups"]:
            return
        t = self.t
        rows = sorted(x["groups"], key=lambda v: (-v["new"], -v["remaining"]))[:5]
        v = rows[0]
        return Brief(
            t(
                f"复测 {x['cases']} 例，完整对齐 {x['complete']} 例",
                f"{x['complete']} / {x['cases']} retests aligned",
            ),
            t(
                "同一原归档、类别、错误方向内，对齐点仅计一次。按新增错误数排序。",
                "Aligned points counted once per reference revision, class and direction. Sorted by new errors.",
            ),
            x["candidate"],
            comparison(
                (t("修复", "Fixed"), t("新增", "New")),
                [
                    (f"{g['category']} {g['direction']}", g["fixed"], g["new"])
                    for g in rows
                ],
                rates=False,
            ),
            t(
                f"{v['reference']} · {v['category']} {v['direction']} 仍有 {v['remaining']:,} 个原错点，错误净变化 {v['new'] - v['fixed']:+,}。",
                f"{v['reference']} · {v['category']} {v['direction']} retains {v['remaining']:,} errors. Net change {v['new'] - v['fixed']:+,}.",
            ),
            t(
                "先检查新增错误与修复是否发生在不同目标。缺失帧需补齐后再验收。",
                "Review whether regressions affect different targets from the fixes. Complete missing scans before acceptance.",
            ),
            t(
                ("原模型", "类别", "方向", "帧数", "原错误", "修复", "新增", "仍错"),
                (
                    "Reference",
                    "Class",
                    "Type",
                    "Scans",
                    "Original",
                    "Fixed",
                    "New",
                    "Remaining",
                ),
            ),
            [
                (
                    g["reference"][:24],
                    g["category"],
                    g["direction"],
                    g["aligned_frames"],
                    g["original"],
                    g["fixed"],
                    g["new"],
                    g["remaining"],
                )
                for g in rows
            ],
            "checks",
        )

    def retest(self, results):
        if not results:
            return
        t = self.t
        results = sorted(
            results, key=lambda v: (-v["new"], -v["remaining"], v["case_id"])
        )
        x = results[0]
        return Brief(
            t(
                f"共 {len(results)} 例，按新增降序，首例修复 {x['fixed']:,} 点，新增 {x['new']:,} 个错点",
                f"{len(results)} cases by new errors · #1 · {x['fixed']:,} fixed and {x['new']:,} new errors",
            ),
            t(
                f"案例 {x['case_id'][:8]} 对齐 {x['evaluated']} / {x['requested']} 帧，原错误 {x['original']:,} 点，复测后 {x['current']:,} 点。",
                f"Case {x['case_id'][:8]} aligned {x['evaluated']} of {x['requested']} scans. Errors went from {x['original']:,} to {x['current']:,}.",
            ),
            t("按案例比较修复与新增 · 点数", "Fixed and new errors per case"),
            comparison(
                (t("修复", "Fixed"), t("新增", "New")),
                [(v["case_id"][:8], v["fixed"], v["new"]) for v in results[:6]],
                rates=False,
            ),
            t(
                f"首例仍有 {x['remaining']:,} 个原错点未修复，错误总数净变化为 {x['new'] - x['fixed']:+,} 点。",
                f"The first case retains {x['remaining']:,} original errors. Net change is {x['new'] - x['fixed']:+,} points.",
            ),
            t(
                "仅比较对齐帧。对齐不完整的案例需要补齐再复测。案例间可能有重叠，避免相加。",
                "Only aligned scans are compared. Complete partial cases before retesting. Overlapping cases cannot be summed.",
            ),
            t(
                ("案例", "对齐帧", "原错误", "修复", "新增", "仍错", "复测"),
                ("Case", "Aligned", "Original", "Fixed", "New", "Remaining", "Current"),
            ),
            [
                (
                    v["case_id"][:8],
                    f"{v['evaluated']} / {v['requested']}",
                    v["original"],
                    v["fixed"],
                    v["new"],
                    v["remaining"],
                    v["current"],
                )
                for v in results[:4]
            ],
            "checks",
        )


def illustrate(r, briefs, filters, en):
    """Render pinned observations only. Reject stale or misaligned points before drawing."""
    import sqlite3
    from .catalog import aligned
    from .plates import _bitmap, plate
    from .case_study import measure, read_patch

    def t(a, b):
        return b if en else a

    spec = r.spec
    for key in ("cases", "frames", "frame_classes", "density"):
        brief = briefs.get(key)
        if not brief:
            continue
        try:
            if key in ("cases", "density"):
                # Draw the class discussed in this panel, not the unrelated lead case on the cover.
                cls = brief.case_class
                if cls is None:
                    continue
                sql, args = case_sql(filters)
                # A dense full miss is a counterexample to a sparsity-only explanation.
                # Average support is a prefilter. Verify the actual illustrated observation.
                pick = (
                    "AND kind='object' AND errors=support AND support>100*(last-first+1) "
                    "ORDER BY last-first DESC,errors DESC,id"
                    if key == "density"
                    else "ORDER BY priority,errors DESC,id"
                )
                row = r.db.execute(
                    f"SELECT id FROM ({sql}) WHERE cls=? {pick} LIMIT 1", (*args, cls)
                ).fetchone()
                if not row:
                    continue
                c = r.get(row[0])
                frame = plate(r, c)
                if key == "density" and (frame["error"] <= 100 or frame["correct"]):
                    continue
                patch = frame["patch"]
                reading = read_patch(patch, r.names, c, en=en)
                shade = (
                    t("黄色误报", "Yellow FP")
                    if frame["fp"]
                    else t("红色漏分", "Red FN")
                )
                brief.shot = (
                    frame["images"]["detail"],
                    f"#{c['id']}　{shade} {frame['error']:,}",
                )
                pair = reading["src"] + " → " + reading["dst"]
                if key == "density":
                    brief.finding = (
                        t(
                            f"超过 100 点仍全漏。{patch.extent:,} 点从{reading['src']}错分为{reading['dst']}。",
                            f"Dense full miss · {patch.extent:,} {pair} errors. ",
                        )
                        + reading["hypothesis"]
                    )
                else:
                    brief.finding = (
                        t(f"主要方向　{pair}。", f"Leading error · {pair}. ")
                        + reading["hypothesis"]
                    )
                brief.check = (
                    scan_id(c["scene"], c["focus"])
                    + "　"
                    + reading["where"]
                    + "　"
                    + reading["check"]
                )
                if key == "density":
                    brief.lead = t(
                        "同类实例按单帧真值点数分组。只比较两端，图中另选高点数全漏案例。",
                        "Two point-count extremes per object. The detail shows a dense full miss.",
                    )
                continue
            if key == "frames":
                scene, n, expected = r.db.execute(
                    "SELECT scene,n,errors FROM frame_stats WHERE status='ok' AND valid>0 ORDER BY errors DESC,scene,n LIMIT 1"
                ).fetchone()
                cls = None
            elif brief.peak:
                cls, expected, scene, n = brief.peak
            else:
                continue
            if not expected:
                continue
            with opened(spec["dataset"], spec["model"], spec["revision"]) as (db, meta):
                _, xyz, truth, pred, ego, _ = aligned(db, meta, spec["model"], scene, n)
            valid = truth >= 0 if cls is None else truth == cls
            error = valid & (truth != pred)
            if int(error.sum()) != expected or (
                cls is not None and int(valid.sum()) != expected
            ):
                continue
            xyz = xyz @ ego[:3, :3].T + ego[:3, 3]
            if cls is None:
                title = t(
                    f"错点最多的一帧 · 红色 {expected:,} 点",
                    f"Peak error volume · {expected:,} in red",
                )
            else:
                title = t(
                    f"{label(r.names[cls])} · 红色全漏点 {expected:,}",
                    f"{r.names[cls]} · {expected:,} missed points in red",
                )
            patch = measure(xyz, truth, pred, error, valid, r.names)
            reading = read_patch(patch, r.names, {"kind": "scan"}, en=en)
            pair = reading["src"] + " → " + reading["dst"]
            brief.finding = (
                t(f"主要方向　{pair}。", f"Leading error · {pair}. ")
                + reading["hypothesis"]
            )
            brief.check = (
                scan_id(scene, n) + "　" + reading["where"] + "　" + reading["check"]
            )
            brief.shot = (
                _bitmap(
                    xyz,
                    error,
                    np.zeros_like(error),
                    view="detail" if cls is not None else "plan",
                ),
                title,
            )
        except (OSError, ValueError, IndexError, sqlite3.Error):
            # Never replace an absent scan with another example.
            continue


def build(r, meta, facts, en, previews):
    """Each selected table gets one synthesis, never a conclusion from its first 100 rows."""
    reader = Topics(r, meta, facts, en)
    out = {}
    for k in meta["sections"]:
        if k not in UNAVAILABLE:
            raise ValueError("Unknown analysis section")
        method = getattr(reader, k)
        out[k] = method(previews[k]) if k in ("checks", "retest") else method()
    if "cases" in out and meta.get("raw_case_count", meta["matching"]):
        illustrate(r, out, meta["case_filters"], en)
    return out


# Keep reasons for absent charts visible, without printing empty pages.
UNAVAILABLE = {
    "long_tail": ("没有匹配的长尾候选", "No matching tail combinations"),
    "events": ("没有符合条件的实例事件", "No matching object events"),
    "batch": ("未选择复测结果", "No batch results"),
    "classes": ("没有可统计的真值点", "No labeled points in scope"),
    "weaknesses": (
        "最低 IoU 类别未发生漏分或误报",
        "No errors in the lowest-scoring class",
    ),
    "slices": ("没有漏分点", "No misses"),
    "confusion": ("没有可统计的误分方向", "No off-diagonal errors"),
    "range_pairs": ("没有漏分点", "No misses"),
    "density": (
        "两个点数区间均无实例观测",
        "Neither point-count group has observations",
    ),
    "cases": ("没有符合筛选条件的案例", "No matching cases"),
    "frames": ("没有带有效标注的帧", "No scans with valid labels"),
    "frame_classes": (
        "没有类别在单帧达到 20 个真值点",
        "No class has 20 labels in one scan",
    ),
    "objects": ("没有满足规则的实例观测", "No eligible observations"),
    "tracks": ("没有满足规则的轨迹段", "No eligible runs"),
    "checks": ("未设置验收条件", "No acceptance criteria"),
    "retest": ("没有复测记录", "No retest results"),
}
