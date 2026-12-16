"""Mine contiguous GT observations. Equal peak scores use the first scan, tied classes have no winner."""

from dataclasses import dataclass, asdict
from itertools import groupby
from math import hypot, isfinite
import numpy as np
from ..temporal import class_change, max_gap, segments, stability
from ..metrics import dominant, ratio
from .catalog import array

ZH = (
    "完全漏分",
    "部分漏分",
    "类别混淆",
    "误报",
    "远距失效",
    "近距失效",
    "稀疏目标",
    "高密度失效",
    "边界漏分",
    "内部漏分",
    "连续全漏",
    "时序闪烁",
    "突发失效",
    "类别跳变",
    "大面积错误",
    "持续误报",
)
EN = (
    "All missed",
    "Partial miss",
    "Confusion",
    "False positive",
    "Far",
    "Near",
    "Sparse",
    "Dense",
    "Boundary",
    "Interior",
    "Sustained miss",
    "Flicker",
    "Sudden drop",
    "Class switch",
    "Connected errors",
    "Persistent FP",
)


# This extra selector exists only for object events, never for the raw BC table.
EVENT_ZH = (*ZH, "任一漏分点")
EVENT_EN = (*EN, "Any missed point")


@dataclass(frozen=True)
class Rules:
    minimum: int = 3
    min_points: int = 1
    sparse: int = 10
    dense: int = 100
    near: float = 10
    far: float = 30
    low: float = 50
    drop: float = 50
    errors: int = 20
    cells: int = 20
    persistence: int = 5
    major_share: float = 50
    priority_near: float = 30
    min_distance: float | None = None
    max_distance: float | None = None
    half_width: float | None = None
    front_only: bool = False

    def __post_init__(self):
        for name, v in asdict(self).items():
            if name == "front_only":
                if not isinstance(v, bool):
                    raise ValueError("front_only must be a boolean.")
                continue
            if v is None and name in ("min_distance", "max_distance", "half_width"):
                continue
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not isfinite(v)
                or not 0 < v <= 10**7
            ):
                raise ValueError("Thresholds must be positive and finite.")
            if name in (
                "minimum",
                "min_points",
                "sparse",
                "dense",
                "errors",
                "cells",
                "persistence",
            ) and not isinstance(v, int):
                raise ValueError("Use integer counts.")
        if self.min_distance and self.max_distance and self.min_distance >= self.max_distance:
            raise ValueError("Empty distance interval")
        if (
            self.minimum < 2
            or self.sparse >= self.dense
            or self.near >= self.far
            or max(self.low, self.drop, self.major_share) > 100
        ):
            raise ValueError("Invalid thresholds. Check distance, point and percentage intervals.")


def observations(db, meta, model, where, args):
    k = len(meta["names"])
    col = meta["models"].index(model)
    # Preserve the object primary-key order. Starting at metrics would rescan every
    # object in a long sequence for every frame and sort them before yielding row 1.
    sql = (
        """SELECT o.scene,o.n,f.stamp,o.cls,o.id,o.x,o.y,o.z,o.size,o.hist FROM objects o
        CROSS JOIN frames f ON f.scene=o.scene AND f.n=o.n CROSS JOIN metrics m ON m.scene=o.scene AND m.n=o.n
        WHERE m.model=? AND m.status='ok' """
        + where
        + " ORDER BY o.scene,o.cls,o.id,o.n"
    )
    for scene, n, t, c, uid, x, y, z, count, h in db.execute(sql, (model, *args)):
        hist = array(h, -1, k)[col]
        hits = int(hist[c])
        yield dict(
            scene=scene,
            n=n,
            time=t,
            cls=c,
            uid=uid,
            x=x,
            y=y,
            z=z,
            distance=hypot(x, y),
            points=count,
            hits=hits,
            recall=ratio(hits, count),
            major=dominant(hist),
            hist=hist,
        )


def priority(fraction, errors, length, distance, x, rules):
    # Sorting heuristics only. No inference of driving risk from a semantic mask.
    severity = round(40 * fraction)
    span = min(25, 5 * (length - 1))
    support = min(15, int(errors).bit_length() * 2)
    near = 10 if distance is not None and distance <= rules.priority_near else 0
    front = 10 if x is not None and x > 0 else 0
    score = severity + span + support + near + front
    return (0 if score >= 80 else 1 if score >= 60 else 2 if score >= 40 else 3), score


def event(
    tags,
    kind,
    scene,
    c,
    uid,
    first,
    last,
    focus,
    seconds,
    den,
    err,
    *,
    major=None,
    x=None,
    y=None,
    area=None,
    rules,
):
    if not err:
        return None
    d = hypot(x, y) if x is not None else None
    level, score = priority(err / den, err, last - first + 1, d, x, rules)
    return (
        level,
        score,
        ",".join(f"{v:02d}" for v in sorted(tags)),
        kind,
        scene,
        c,
        uid,
        first,
        last,
        focus,
        seconds,
        den,
        err,
        major,
        x,
        y,
        d,
        area,
    )


def instance_events(run, rules):
    """Different semantic labels with the same mask and interval share one case."""
    tags = {}
    c = run[0]["cls"]

    def mark(a, b, code):
        tags.setdefault((a, b), set()).add(code)

    def ranges(cond):
        start = None
        for j, r in enumerate(run):
            if cond(r):
                if start is None:
                    start = j
            elif start is not None:
                yield start, j - 1
                start = None
        if start is not None:
            yield start, len(run) - 1

    for i, j in ranges(lambda r: r["hits"] == 0):
        mark(i, j, 1)
        if j - i + 1 >= rules.minimum:
            mark(i, j, 11)
    for code, cond in (
        (2, lambda r: 0 < r["recall"] < rules.low),
        (
            3,
            lambda r: r["major"] is not None
            and r["major"] != c
            and 100 * r["hist"][r["major"]] >= r["points"] * rules.major_share,
        ),
        (5, lambda r: r["distance"] >= rules.far and r["recall"] < rules.low),
        (6, lambda r: r["distance"] < rules.near and r["recall"] < rules.low),
        (7, lambda r: r["points"] <= rules.sparse and r["recall"] < rules.low),
        (8, lambda r: r["points"] >= rules.dense and r["recall"] < rules.low),
    ):
        for i, j in ranges(cond):
            mark(i, j, code)
    flips = []
    for i in range(1, len(run)):
        a, b = run[i - 1], run[i]
        if a["recall"] - b["recall"] >= rules.drop:
            mark(i - 1, i, 13)
        if class_change(a["major"], b["major"]):
            mark(i - 1, i, 14)
        if (a["recall"] < rules.low) != (b["recall"] < rules.low):
            flips.append(i)
    if len(flips) >= 2:
        mark(flips[0] - 1, flips[-1], 12)
    for (i, j), codes in sorted(tags.items()):
        part = run[i : j + 1]
        a, b = part[0], part[-1]
        worst = min(part, key=lambda r: (r["recall"], r["hits"] - r["points"], r["n"]))
        # The target of a sudden drop is always the second scan.
        hist = sum((p["hist"] for p in part), np.zeros_like(a["hist"], dtype=np.int64))
        total = int(hist.sum())
        hist[c] = 0
        yield event(
            codes,
            "object",
            a["scene"],
            c,
            a["uid"],
            a["n"],
            b["n"],
            worst["n"],
            b["time"] - a["time"],
            total,
            int(hist.sum()),
            major=dominant(hist),
            x=worst["x"],
            y=worst["y"],
            rules=rules,
        )


def frame_events(scene, n, h, area, settings):
    mat = h[:7].sum(0)
    edge = h[-1].sum(1)
    gt = mat.sum(1)
    pred = mat.sum(0)
    tp = mat.diagonal()
    for c in range(len(mat)):
        fn, fp = int(gt[c] - tp[c]), int(pred[c] - tp[c])
        if max(fn, fp) < settings.errors:
            continue

        def row(code, kind, count, den, major=None, uid="", cells=None, *, c=c):
            return event(
                [code],
                kind,
                scene,
                c,
                uid,
                n,
                n,
                n,
                0,
                int(den),
                int(count),
                rules=settings,
                major=major,
                area=cells,
            )

        if fp >= settings.errors:
            src = mat[:, c].copy()
            src[c] = 0
            yield row(4, "fp", fp, pred[c], dominant(src))
        if fn < settings.errors:
            continue
        dest = mat[c].copy()
        dest[c] = 0
        j = dominant(dest)
        if j is not None and dest[j] >= settings.errors and 100 * int(dest[j]) >= settings.major_share * fn:
            yield row(3, "pair", dest[j], gt[c], j)
        for code, kind, count in ((9, "edge", edge[c]), (10, "interior", fn - edge[c])):
            if count >= settings.errors:
                yield row(code, kind, count, gt[c])
        x, y, cells, count = map(int, area[c])
        if cells >= settings.cells and count >= settings.errors:
            yield row(15, "area", count, gt[c], uid=f"{x},{y}", cells=cells)


def persistence(active, scene, n, stamp, cells, rules, gap):
    """Online runs of background-to-thing false positives in the same world grid cell."""
    current = {}
    for c, x, y, count in cells.tolist():
        if count >= rules.persistence:
            current[(scene, c, x, y)] = count
    for key, (start, first, last, t, peak, best, count) in list(active.items()):
        if key in current and n == last + 1 and 0 < stamp - t <= gap:
            v = current.pop(key)
            active[key] = (start, first, n, stamp, max(peak, v), n if v > peak else best, count + v)
            continue
        del active[key]
        if last - start + 1 >= rules.minimum:
            s, c, x, y = key
            yield event(
                [16], "cell", s, c, f"{x},{y}", start, last, best, t - first, count, count, rules=rules
            )
    for key, v in current.items():
        active[key] = (n, stamp, n, stamp, v, n, v)


def track_runs(db, meta, model, where, args, rules):
    gap = max_gap(meta["dataset"])
    rows = observations(db, meta, model, where, args)
    for _, obs in groupby(rows, key=lambda r: (r["scene"], r["cls"], r["uid"])):
        eligible = (
            x
            for x in obs
            if x["points"] >= rules.min_points
            and (not rules.front_only or x["x"] > 0)
            and (not rules.half_width or abs(x["y"]) <= rules.half_width)
            and (not rules.min_distance or x["distance"] >= rules.min_distance)
            and (not rules.max_distance or x["distance"] < rules.max_distance)
        )
        yield from segments(eligible, gap)


def temporal_row(run, ds, low):
    stats = stability(
        [{**r, "recall_current": r["recall"], "major_current": r["major"]} for r in run],
        "current",
        max_gap(ds),
        low,
    )
    a = run[0]
    threshold_changes = sum((r["recall"] >= low) != (t["recall"] >= low) for r, t in zip(run, run[1:]))
    total = sum(r["points"] for r in run)
    return dict(
        scene=a["scene"],
        category_index=a["cls"],
        instance=a["uid"],
        first=a["n"],
        last=run[-1]["n"],
        observations=len(run),
        gt=total,
        recall=ratio(sum(r["hits"] for r in run), total),
        threshold_changes=threshold_changes,
        coverage=ratio(sum(r["recall"] >= low for r in run), len(run)),
        **stats,
    )
