"""Instance diagnostics based on matched visible observations, never matching raw row numbers across time."""

import math
from collections import defaultdict

import numpy as np

from .metrics import DENSITY, ratio


def max_gap(dataset):
    # One extra missed acquisition breaks an observation run, even if scan ordinals are consecutive.
    return {"semantickitti": 0.18, "nuscenes": 0.8, "waymo": 0.8}[dataset]


def segments(rows, gap):
    run = []
    for r in rows:
        if run and (
            r["n"] != run[-1]["n"] + 1 or not 0 < r["time"] - run[-1]["time"] <= gap
        ):
            yield run
            run = []
        run.append(r)
    if run:
        yield run


def class_change(first, second):
    """Only compare consecutive observations with two unique maxima."""
    if first is None or second is None:
        return None
    return first != second


def stability(rows, side, gap, threshold=50):
    """A flip means a change in dominant semantic class within a GT object, not point correspondence."""
    flips = links = longest = 0
    length = 0.0
    recoveries = []
    first = None
    censored = 0
    for run in segments(rows, gap):
        lost = None
        consecutive = 0
        for i, r in enumerate(run):
            if i:
                change = class_change(run[i - 1]["major_" + side], r["major_" + side])
                if change is not None:
                    links += 1
                    flips += int(change)
            if r["recall_" + side] < threshold:
                consecutive += 1
                if lost is None:
                    lost = r["time"]
                length = max(length, r["time"] - lost)
                longest = max(longest, consecutive)
            else:
                if first is None:
                    first = r
                if lost is not None:
                    recoveries.append(r["time"] - lost)
                lost = None
                consecutive = 0
        censored += int(lost is not None)
    recall = [r["recall_" + side] for r in rows]
    return dict(
        flips=flips,
        transitions=links,
        flip_percent=ratio(flips, links),
        recall_std_pp=float(np.std(recall)) if rows else None,
        longest_below_frames=longest,
        longest_below_span_s=round(length, 4),
        first_hit=first["n"] if first else None,
        first_hit_distance=first["distance"] if first else None,
        recovery_s=[round(dt, 4) for dt in recoveries],
        unresolved=censored,
    )


def timeline(study, scene, category, instance, threshold=50):
    result = next(study.tracks(category, scene, instance), None)
    if not result:
        raise ValueError("No visible observations for this instance.")
    rows = result[1]
    gap = max_gap(study.dataset)
    return dict(
        scene=scene,
        category=category,
        instance=instance,
        frames=rows,
        threshold=threshold,
        a=stability(rows, "a", gap, threshold),
        b=stability(rows, "b", gap, threshold),
    )


def mine(
    study,
    category,
    scene=None,
    *,
    mode="drop",
    threshold=30,
    minimum=3,
    radius=None,
    front=False,
    min_points=1,
    max_points=None,
    limit=20,
    deduplicate=True,
    sort="severity",
):
    if (
        minimum < 1
        or not 0 <= threshold <= 100
        or min_points < 1
        or (max_points is not None and max_points < min_points)
        or (radius is not None and (not math.isfinite(radius) or radius <= 0))
    ):
        raise ValueError("Invalid case filters")
    rules = {
        "drop": lambda r: r["a"] > r["b"],
        "low_recall": lambda r: r["recall_b"] < threshold,
        "miss": lambda r: r["b"] == 0,
        "new_miss": lambda r: r["b"] == 0 and r["a"] > 0,
        "improved": lambda r: r["b"] > r["a"],
        "changed": lambda r: r["added"] > 0,
        "flicker": lambda r: True,
    }
    if mode not in rules or sort not in ("severity", "duration", "new") or limit < 1:
        raise ValueError("Invalid mining mode, sort or limit")
    test = rules[mode]

    def exclusion(r):
        if (front and r["x"] <= 0) or radius is not None and r["distance"] > radius:
            return "outside_roi"
        if (
            r["points"] < min_points
            or max_points is not None
            and r["points"] > max_points
        ):
            return "outside_density"
        if not test(r):
            return "condition_cleared"
        return None

    gap = max_gap(study.dataset)
    cases = []
    eligible = 0
    for (s, identity), rows in study.tracks(category, scene):
        times = study.frame_times(s)
        if any(exclusion(r) in (None, "condition_cleared") for r in rows):
            eligible += 1
        by_n = {r["n"]: r for r in rows}
        for run in segments((r for r in rows if not exclusion(r)), gap):
            if len(run) < minimum:
                continue
            start, last = run[0], run[-1]
            n = last["n"] + 1
            if n not in times:
                reason = "scene_end"
            elif times[n][1] != "ok":
                reason = "missing_prediction"
            elif n not in by_n:
                reason = "not_observed"
            elif not 0 < by_n[n]["time"] - last["time"] <= gap:
                reason = "time_gap"
            else:
                reason = exclusion(by_n[n]) or "time_gap"

            def severity(r):
                if mode == "improved":
                    return -r["drop"]
                if mode in ("miss", "low_recall"):
                    return 100 - r["recall_b"]
                if mode == "changed":
                    return ratio(r["added"], r["points"])
                return r["drop"]

            peak = max(run, key=severity)
            value = sum(map(severity, run)) / len(run)
            if mode == "flicker":
                links = [
                    (b, class_change(a["major_b"], b["major_b"]))
                    for a, b in zip(run, run[1:])
                ]
                changes = [b for b, change in links if change]
                if not changes:
                    continue
                peak = changes[0]
                value = ratio(len(changes), sum(v is not None for _, v in links))
            cases.append(
                dict(
                    scene=s,
                    category=category,
                    instance=identity,
                    first=start["n"],
                    last=last["n"],
                    count=len(run),
                    span_s=round(last["time"] - start["time"], 4),
                    worst=peak["n"],
                    end_reason=reason,
                    severity=value,
                    mean_drop_pp=sum(r["drop"] for r in run) / len(run),
                    peak_drop_pp=peak["drop"],
                    added=sum(r["added"] for r in run),
                    fixed=sum(r["fixed"] for r in run),
                    points=sum(r["points"] for r in run),
                    worst_points=peak["points"],
                    worst_new=peak["added"],
                    recall_a=peak["recall_a"],
                    recall_b=peak["recall_b"],
                    distance=peak["distance"],
                    major_new_destination=peak["dest"],
                )
            )
    key = {"severity": "severity", "duration": "span_s", "new": "added"}[sort]
    cases.sort(
        key=lambda c: (
            -c[key],
            -c["peak_drop_pp"],
            c["scene"],
            c["first"],
            c["instance"],
        )
    )
    segments_count = len(cases)
    if deduplicate:
        seen = set()
        unique = []
        for case in cases:
            key = (case["scene"], case["instance"])
            if key not in seen:
                seen.add(key)
                unique.append(case)
        cases = unique
    return dict(
        eligible=eligible,
        segments=segments_count,
        matching=len(cases),
        cases=cases[:limit],
    )


def density(study, category, scene=None, *, by_distance=False):
    """Both equal-observation and pooled point recall. This is not instance detection AP."""
    # Stream one track at a time. Its identity counts once within each bin, not once per return.
    groups = defaultdict(lambda: defaultdict(int))
    for _, track in study.tracks(category, scene):
        seen = set()
        for row in track:
            bucket = sum(row["points"] > limit for limit in DENSITY)
            band = (
                sum(row["distance"] >= x for x in study.meta["edges"])
                if by_distance
                else None
            )
            key = (bucket, band)
            g = groups[key]
            g["instances"] += int(key not in seen)
            seen.add(key)
            g["observations"] += 1
            g["gt"] += row["points"]
            for side in ("a", "b"):
                g["tp_" + side] += row[side]
                g["missed_" + side] += int(row[side] == 0)
                g["mean_recall_" + side] += row["recall_" + side]
    labels = ("1–5", "6–10", "11–20", "21–50", "51–100", ">100")
    result = []
    for (bucket, band), g in sorted(groups.items()):
        for side in ("a", "b"):
            g["recall_" + side] = ratio(g.pop("tp_" + side), g["gt"])
            g["mean_recall_" + side] /= g["observations"]
        result.append(
            dict(
                points_per_instance=labels[bucket],
                distance=study.ranges[band] if band is not None else None,
                **g,
            )
        )
    return result
