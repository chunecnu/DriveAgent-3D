"""Consolidate intersecting diagnostic intervals on one unbroken object track."""

from collections import defaultdict, Counter
from hashlib import sha256
import json

import numpy as np

from ..metrics import dominant, ratio
from .catalog import THINGS, opened
from .events import Rules, priority, track_runs, observations, instance_events
from . import conditions
from .report import scope
from .reliability import minimum, support, unit

OBJECT_CODES = (1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 14)
ANY_MISS = 17
PREFERENCE = (ANY_MISS, 11, 1, 13, 12, 14, 3, 2, 8, 7, 5, 6)
ORDERS = {"priority", "span", "errors", "time", "distance"}


def fingerprint(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def merged(cases):
    """Inclusive, transitive interval union. Adjacent, disjoint cases stay separate."""
    end = -1
    group = []
    for case in sorted(cases, key=lambda c: (c["first"], c["last"])):
        if group and case["first"] > end:
            yield group
            group = []
        group.append(case)
        end = max(end, case["last"])
    if group:
        yield group


def _miss_streak(part):
    """Longest zero-hit run inside a contiguous event, with actual timestamps."""
    missed = start = best = 0
    span = 0.0
    first = last = None
    for i, row in enumerate(part):
        if row["hits"]:
            start = i + 1
            continue
        missed += 1
        count = i - start + 1
        seconds = row["time"] - part[start]["time"]
        if (count, seconds) > (best, span):
            best, span = count, seconds
            first, last = part[start]["n"], row["n"]
    return dict(
        fully_missed_frames=missed,
        longest_miss_frames=best,
        longest_miss_first=first,
        longest_miss_last=last,
        longest_miss_span_s=span,
    )


def _episode(rows, cases, rules, receipt):
    first = cases[0]["first"]
    last = max(c["last"] for c in cases)
    lo, hi = first - rows[0]["n"], last - rows[0]["n"]
    if not 0 <= lo <= hi < len(rows):
        raise ValueError("Case outside the observed track")
    part = rows[lo : hi + 1]
    worst = min(part, key=lambda v: (v["recall"], v["hits"] - v["points"], v["n"]))
    scene, cls, uid = worst["scene"], worst["cls"], worst["uid"]
    hist = np.sum([v["hist"] for v in part], axis=0, dtype=np.int64)
    points = int(hist.sum())
    hits = int(hist[cls])
    hist[cls] = 0
    errors = points - hits
    fraction = errors / points
    level, score = priority(
        fraction, errors, len(part), worst["distance"], worst["x"], rules
    )
    codes = sorted({int(t) for c in cases for t in c["tags"].split(",")})
    raw = sum(x["last"] - x["first"] + 1 for x in cases)
    # Record a recovery only if observed after the worst scan. A split
    # track or its final scan is never used to infer an unobserved recovery.
    failure = next((v["n"] for v in part if v["recall"] < rules.low), None)
    recovery = None
    if failure is not None:
        recovery = next(
            (
                v["n"]
                for v in rows[worst["n"] - rows[0]["n"] + 1 : hi + 2]
                if v["recall"] >= rules.low
            ),
            None,
        )
    return dict(
        id=0,
        kind="object",
        event_id=fingerprint([receipt, scene, cls, uid, first, last, codes]),
        scene=scene,
        cls=cls,
        uid=uid,
        first=first,
        last=last,
        focus=worst["n"],
        onset=failure
        if failure is not None
        else next(v["n"] for v in part if v["hits"] < v["points"]),
        recovery=recovery,
        conditions=list(worst.get("conditions", conditions.intrinsic(worst))),
        span_s=part[-1]["time"] - part[0]["time"],
        **_miss_streak(part),
        context_first=rows[max(0, lo - 2)]["n"],
        context_last=rows[min(len(rows) - 1, hi + 2)]["n"],
        tags=",".join(f"{v:02d}" for v in codes),
        primary=next(i for i in PREFERENCE if i in codes),
        priority=level,
        score=score,
        support=points,
        errors=errors,
        hits=hits,
        recall=ratio(hits, points),
        major=dominant(hist),
        major_points=int(hist.max()),
        cells=None,
        x=worst["x"],
        y=worst["y"],
        distance=worst["distance"],
        raw_frames=raw,
        raw_cases=len(cases),
        source_ids=[e["id"] for e in cases if e.get("id")],
        spans=[[e["first"], e["last"], e["tags"]] for e in cases],
    )


def key(c, order):
    tie = (
        c["priority"],
        -c["score"],
        -c["errors"],
        c["scene"],
        c["first"],
        c["event_id"],
    )
    return {
        "priority": (),
        "span": (-c["span_s"], c["first"] - c["last"]),
        "errors": (-c["errors"],),
        "time": (c["scene"], c["first"]),
        "distance": (c["distance"],),
    }[order] + tie


def timeline(r, event):
    s = r.spec
    with opened(s["dataset"], s["model"], s["revision"]) as (db, meta):
        result = []
        where = "AND o.scene=? AND o.cls=? AND o.id=? AND o.n BETWEEN ? AND ?"
        args = [
            event[k] for k in ("scene", "cls", "uid", "context_first", "context_last")
        ]
        for row in observations(db, meta, s["model"], where, args):
            n = row["n"]
            result.append(
                dict(
                    frame=n,
                    points=row["points"],
                    hits=row["hits"],
                    recall=row["recall"],
                    distance=row["distance"],
                    major=r.names[row["major"]] if row["major"] is not None else None,
                    tags=",".join(
                        sorted(
                            {
                                code
                                for a, b, tags in event["spans"]
                                if a <= n <= b
                                for code in tags.split(",")
                            }
                        )
                    ),
                    included=event["first"] <= n <= event["last"],
                )
            )
    if len(result) != event["context_last"] - event["context_first"] + 1:
        raise ValueError("Incomplete event timeline.")
    return result


def _raw(r, classes):
    groups = defaultdict(list)
    for row in r.db.execute(
        "SELECT scene, cls, uid, first,last,tags,id FROM cases WHERE kind='object'"
    ):
        if not classes or row["cls"] in classes:
            groups[(row["scene"], row["cls"], row["uid"])].append(dict(row))
    return groups


def selected_runs(db, meta, spec, rules, classes):
    where, args = scope(spec)
    if classes:
        where += " AND o.cls IN (" + ",".join("?" for _ in classes) + ")"
        args = [*args, *classes]
    return track_runs(db, meta, spec["model"], where, args, rules)


def _any_miss_runs(run):
    """Any FN, including high-recall scans. Never mask the observation denominator."""
    start = None
    for v in run:
        if v["hits"] < v["points"]:
            if start is None:
                start = v["n"]
        elif start is not None:
            yield dict(first=start, last=v["n"] - 1, tags=str(ANY_MISS))
            start = None
    if start is not None:
        yield dict(first=start, last=run[-1]["n"], tags=str(ANY_MISS))


def analyze(r, query=None):
    """One cohort for scores and sampling. Only the event list uses error predicates."""
    q = dict(query or {})
    classes = sorted(set(q.get("classes", [])))
    codes = set(q.get("codes", []))
    if any(type(i) is not int or not 0 <= i < len(r.names) for i in classes):
        raise ValueError("Unknown class")
    if codes != {ANY_MISS} and not codes.issubset(OBJECT_CODES):
        raise ValueError("Use object codes only. Frame errors remain in Cases.")
    order = q.get("order", "priority")
    if order not in ORDERS:
        raise ValueError("Unknown order")
    size = minimum(q.get("min_frames", 1))
    spec = r.spec
    ds = spec["dataset"]
    uid = q.get("uid")
    rules = Rules(**spec["rules"])
    required = conditions.validate(q)
    custom = bool(required or q.get("any_tags") or q.get("max_points"))
    if q.get("max_points") and q["max_points"] < rules.min_points:
        raise ValueError("点数范围无交集 / Empty point range")
    rule_key = [
        classes,
        sorted(codes),
        size,
        uid or "",
        sorted(required),
        q.get("max_points"),
    ]
    if q.get("any_tags"):
        rule_key.append(sorted(set(q["any_tags"])))
    receipt = fingerprint([spec, rule_key, conditions.revision(ds) if custom else None])
    cases = {} if custom or ANY_MISS in codes else _raw(r, classes)
    entries = []
    tracks = set()
    blocks = defaultdict(lambda: [0, 0])
    scans = set()
    samples = 0
    with opened(ds, spec["model"], spec["revision"]) as (db, meta):
        ctx = conditions.Context(db, spec, r.names) if custom else None
        original = selected_runs(db, meta, spec, rules, classes)
        runs = (
            (
                part
                for raw in original
                for part in conditions.filtered(raw, ctx, q, required)
            )
            if ctx
            else original
        )
        for run in runs:
            v = run[0]
            obj = (v["scene"], v["cls"], v["uid"])
            if uid and v["uid"] != str(uid):
                continue
            tracks.add(obj)
            for x in run:
                samples += 1
                scans.add((x["scene"], x["n"]))
                b = blocks[unit(ds, x["scene"], x["n"])]
                b[0] += x["hits"]
                b[1] += x["points"]
            raw = (
                _any_miss_runs(run)
                if ANY_MISS in codes
                else [
                    dict(first=case[7], last=case[8], tags=case[2])
                    for case in instance_events(run, rules)
                    if case
                ]
                if custom
                else [c for c in cases.get(obj, ()) if v["n"] <= c["first"] <= run[-1]["n"]]
            )
            for group in merged(
                c
                for c in raw
                if (not codes or codes.intersection(map(int, c["tags"].split(","))))
                and c["last"] - c["first"] + 1 >= size
            ):
                entries.append(_episode(run, group, rules, receipt))
    entries.sort(key=lambda e: key(e, order))
    hits = sum(b[0] for b in blocks.values())
    pts = sum(b[1] for b in blocks.values())
    adequate = support(
        ds,
        blocks,
        hits,
        pts,
        1,
        q.get("min_units", 5),
        complete=r.info["coverage"]["ok"] == r.info["expected"],
    )
    min_obs = minimum(q.get("min_samples", 20))
    min_tracks = minimum(q.get("min_tracks", 5))
    if adequate["evidence_status"] == "supported" and (
        samples < min_obs or len(tracks) < min_tracks
    ):
        adequate.update(evidence_status="insufficient", ci_low=None, ci_high=None)
    adequate.update(sample_size=samples, min_samples=min_obs, min_tracks=min_tracks)
    labels = Counter(code for e in entries for code in e["tags"].split(","))
    by_class = []
    buckets = defaultdict(list)
    for e in entries:
        buckets[e["cls"]].append(e)
    for cls, events in sorted(buckets.items(), key=lambda item: -len(item[1])):
        by_class.append(
            dict(
                category=r.names[cls],
                events=len(events),
                targets=len({(e["scene"], e["uid"]) for e in events}),
                scenes=len({e["scene"] for e in events}),
                event_frames=sum(e["last"] - e["first"] + 1 for e in events),
                missed=sum(e["errors"] for e in events),
            )
        )
    # Frame-level FN also include points without a usable instance ID and
    # observations rejected by the object filters. Keep all three sets disjoint.
    scope_rows = [
        v
        for i, v in enumerate(r.summary["rows"])
        if (i in classes if classes else v["category"] in THINGS[ds])
    ]
    scope_fn = sum(v["fn"] for v in scope_rows)
    cohort_fn = pts - hits
    missed = sum(e["errors"] for e in entries)
    if not 0 <= missed <= cohort_fn <= scope_fn:
        raise ValueError("事件漏分与整帧统计不一致 / Inconsistent event coverage")
    stats = dict(
        scope_gt=sum(v["gt"] for v in scope_rows),
        scope_fn=scope_fn,
        cohort_fn=cohort_fn,
        outside_cohort_fn=scope_fn - cohort_fn,
        non_event_fn=cohort_fn - missed,
        event_fn_coverage_pct=ratio(missed, scope_fn),
        by_class=by_class,
        overlapping_tag_counts={f"BC-{code}": count for code, count in sorted(labels.items())},
        query_id=fingerprint([receipt, min_obs, min_tracks, q.get("min_units", 5), order]),
        events=len(entries),
        cases=sum(e["raw_cases"] for e in entries),
        targets=len({(e["scene"], e["cls"], e["uid"]) for e in entries}),
        raw_frames=sum(e["raw_frames"] for e in entries),
        event_frames=sum(e["last"] - e["first"] + 1 for e in entries),
        missed=missed,
        event_points=sum(e["support"] for e in entries),
        cohort_tracks=len(tracks),
        cohort_frames=len(scans),
        cohort_scenes=len({s for s, _ in scans}),
        cohort_points=pts,
        cohort_hits=hits,
        cohort_recall=ratio(hits, pts),
        **adequate,
    )
    return dict(
        summary=stats, events=entries, query=q, provenance=ctx.describe() if ctx else {}
    )


def coverage_text(z, en):
    total, inside, rest, excluded = (
        z[k] for k in ("scope_fn", "missed", "non_event_fn", "outside_cohort_fn")
    )
    if en:
        return f"Frame-level misses for selected classes {total:,} · in events {inside:,} · eligible outside events {rest:,} · filtered or unassigned {excluded:,}"
    return f"所选类别整帧漏分 {total:,} 点 · 事件内 {inside:,} · 符合条件但未入事件 {rest:,} · 筛除或未关联实例 {excluded:,}"


def cached(s, r):
    query = s.get("event_query", {})
    stamp = fingerprint(
        [
            "event-v3",
            r.spec,
            query,
            "coverage-v1",
            conditions.revision(r.spec["dataset"])
            if query.get("tags") or query.get("any_tags") or query.get("max_points")
            else None,
        ]
    )
    if s.get("event_stamp") != stamp:
        s["event_result"] = analyze(r, s.get("event_query"))
        s["event_stamp"] = stamp
    return s["event_result"]


def row(r, e):
    return dict(
        event_id=e["event_id"],
        scene=e["scene"],
        category=r.names[e["cls"]],
        instance=str(e["uid"]),
        conditions=",".join(e.get("conditions", [])),
        primary=f"BC-{e['primary']:02d}",
        codes=e["tags"],
        first=e["first"],
        last=e["last"],
        onset=e["onset"],
        focus=e["focus"],
        recovery=e["recovery"],
        span_s=e["span_s"],
        fully_missed_frames=e["fully_missed_frames"],
        longest_miss_frames=e["longest_miss_frames"],
        longest_miss_first=e["longest_miss_first"],
        longest_miss_last=e["longest_miss_last"],
        longest_miss_span_s=e["longest_miss_span_s"],
        distance=e["distance"],
        support=e["support"],
        hits=e["hits"],
        errors=e["errors"],
        recall=e["recall"],
        counterpart=r.names[e["major"]] if e["major"] is not None else None,
        major_points=e["major_points"],
        raw_cases=e["raw_cases"],
        raw_frames=e["raw_frames"],
        source_ids=",".join(map(str, e["source_ids"])),
    )
