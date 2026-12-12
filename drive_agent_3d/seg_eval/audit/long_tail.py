"""Discover rare all-miss conditions on one partition and check on untouched units."""

from collections import defaultdict
from math import comb
from . import conditions, incidents
from .catalog import opened
from .events import Rules
from .reliability import minimum, unit
from ..metrics import ratio

PAIRABLE = set(conditions.ENV) | {
    "busy",
    "near_vehicle",
    "moving",
    "turning",
    "lateral",
    "stopped",
    "steady",
}


def sign_p(wins, n):
    """Exact one-sided sign test on non-tied units."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / (2**n) if n else None


def _difference(a, b):
    return 100 * (a[0] / a[1] - b[0] / b[1]) if a[1] and b[1] else None


def _pool(counts, units):
    data = [counts.get(k, (0, 0)) for k in units]
    return sum(v[0] for v in data), sum(v[1] for v in data)


def _diff_rates(base, group, units):
    whole = _pool(base, units)
    sub = _pool(group, units)
    other = (whole[0] - sub[0], whole[1] - sub[1])
    return sub, other, _difference(sub, other)


def _test(base, group, hold):
    plus = minus = 0
    for u in hold.intersection(group):
        miss, n = group[u]
        all_miss, total = base[u]
        if total > n:
            delta = miss * total - all_miss * n
            plus += int(delta > 0)
            minus += int(delta < 0)
    return plus, minus, sign_p(plus, plus + minus)


def options(q):
    # Outcome labels, minimum event duration and ranking never filter the denominator.
    return {
        k: v
        for k, v in q.items()
        if k
        in (
            "classes",
            "tags",
            "uid",
            "max_points",
            "min_samples",
            "min_tracks",
            "min_units",
        )
        and v not in (None, "", [])
    }


def analyze(r, query=None, share=20):
    q = options(query or {})
    tags = conditions.validate(q)
    spec = r.spec
    ds = spec["dataset"]
    if not 0 < share <= 100:
        raise ValueError("Use a tail share in (0, 100]")
    obs = minimum(q.get("min_samples", 20))
    obj = minimum(q.get("min_tracks", 5))
    units = minimum(q.get("min_units", 5))
    rules = Rules(**spec["rules"])
    classes = q.get("classes", [])
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    ids = defaultdict(set)
    references = {}
    with opened(ds, spec["model"], spec["revision"]) as (db, meta):
        ctx = conditions.Context(db, spec, r.names)
        for run in incidents.selected_runs(db, meta, spec, rules, classes):
            if q.get("uid") and q["uid"] != run[0]["uid"]:
                continue
            for segment in conditions.filtered(run, ctx, q, tags):
                for v in segment:
                    cls = v["cls"]
                    u = unit(ds, v["scene"], v["n"])
                    miss = int(v["hits"] == 0)
                    totals[cls][u][0] += miss
                    totals[cls][u][1] += 1
                    distance, density, direction, *other = v["conditions"]
                    pairs = [(distance, density), (distance, direction)]
                    pairs.extend(
                        (distance, label) for label in other if label in PAIRABLE
                    )
                    for pair in pairs:
                        k = cls, pair
                        g = groups[k][u]
                        g[0] += miss
                        g[1] += 1
                        ids[k].add((v["scene"], v["uid"]))
                        if miss and (
                            k not in references or references[k]["points"] < v["points"]
                        ):
                            references[k] = v
    # Deterministic split depends only on the requested sampling units, not the scores.
    pool = {unit(ds, scene, n) for scene, n in ctx.frames}
    order = sorted(pool, key=lambda u: incidents.fingerprint(["partition-v1", ds, u]))
    hold = set(order[1::2])
    train = pool - hold
    version = ctx.tag_version
    selection = incidents.fingerprint([spec, q, version, share])
    result = []
    complete = r.info["expected"] == r.info["coverage"]["ok"]
    for k, g in groups.items():
        cls, pair = k
        base = totals[cls]
        selected, others, discovery = _diff_rates(base, g, train)
        if (
            discovery is None
            or discovery <= 0
            or 100 * selected[1] > share * (selected[1] + others[1])
        ):
            continue
        sample, rest, delta = _diff_rates(base, g, pool)
        valid, control, validation = _diff_rates(base, g, hold)
        wins, losses, p = _test(base, g, hold)
        x = references[k]
        supported = (
            selected[1] >= obs and others[1] >= obs and len(set(g) & train) >= units
        )
        result.append(
            dict(
                combination_id=incidents.fingerprint([selection, k]),
                category=r.names[cls],
                conditions=",".join(pair),
                observations=sample[1],
                tracks=len(ids[k]),
                units=len(g),
                all_missed=sample[0],
                miss_rate=ratio(*sample),
                other_observations=rest[1],
                other_rate=ratio(*rest),
                gap_pp=delta,
                share_pct=ratio(sample[1], sample[1] + rest[1]),
                discovery_n=selected[1],
                discovery_gap_pp=discovery,
                discovery_supported=int(supported),
                validation_n=valid[1],
                validation_gap_pp=validation,
                control_n=control[1],
                wins=wins,
                losses=losses,
                p=p,
                scene=x["scene"],
                focus=x["n"],
                instance=x["uid"],
                points=x["points"],
                distance=x["distance"],
                major=r.names[x["major"]] if x["major"] is not None else None,
            )
        )
    # All discovery candidates count in the family, including underpowered ones.
    for item in result:
        p = item["p"]
        adj = min(1.0, p * len(result)) if p is not None else None
        eligible = (
            item["discovery_supported"]
            and item["tracks"] >= obj
            and item["validation_n"] >= obs
            and item["control_n"] >= obs
            and item["wins"] + item["losses"] >= units
        )
        item["adjusted_p"] = adj
        item["status"] = (
            "incomplete"
            if not complete
            else "insufficient"
            if not eligible
            else "single_sequence"
            if ds == "semantickitti"
            else "replicated"
            if item["validation_gap_pp"] > 0 and adj is not None and adj < 0.05
            else "exploratory"
        )
    result.sort(
        key=lambda v: (
            -v["discovery_supported"],
            -v["discovery_gap_pp"],
            -v["discovery_n"],
            v["combination_id"],
        )
    )
    return dict(
        query=q,
        summary=dict(
            selection_id=selection,
            max_share_pct=share,
            cohort_observations=sum(_pool(a, pool)[1] for a in totals.values()),
            discovery_units=len(train),
            validation_units=len(hold),
            combinations=len(groups),
            candidates=len(result),
            replicated=sum(v["status"] == "replicated" for v in result),
            unit="100_scans" if ds == "semantickitti" else "scene",
            partition="partition-v1",
            method="GT object all-miss rate against other observations of the same class. Rank by discovery support and excess. Held-out within-unit sign test with Bonferroni correction. Associations only.",
        ),
        provenance=ctx.describe(),
        rows=result,
    )


def cached(s, r):
    q = options(s.get("event_query", {}))
    share = s.get("tail_share", 20)
    stamp = incidents.fingerprint(
        [r.spec, q, conditions.revision(r.spec["dataset"]), share]
    )
    if s.get("tail_stamp") != stamp:
        s["tail_result"] = analyze(r, q, share)
        s["tail_stamp"] = stamp
    return s["tail_result"]


def drill(r, result, combination):
    selected = next(
        (v for v in result["rows"] if v["combination_id"] == combination), None
    )
    if not selected or result["provenance"]["tag_revision"] != conditions.revision(
        r.spec["dataset"]
    ):
        raise ValueError("组合或标签已变化，请重新发现 / Stale combination")
    q = result["query"]
    return dict(
        q,
        classes=[r.names.index(selected["category"])],
        codes=[1],
        min_frames=1,
        order="errors",
        tags=sorted(set(q.get("tags", [])) | set(selected["conditions"].split(","))),
    )


def start(s, r, share):
    s.update(tail_share=share, show_tail=True)
    s.pop("tail_parent", None)
    return cached(s, r)


def current(s, r):
    parent = s.get("tail_parent")
    if parent is None:
        return cached(s, r)
    snapshot = {
        "event_query": parent,
        "tail_share": s.get("tail_share", 20),
        "tail_result": s.get("tail_result"),
        "tail_stamp": s.get("tail_stamp"),
    }
    data = cached(snapshot, r)
    s.update(tail_stamp=snapshot["tail_stamp"], tail_result=data)
    return data


def page(data, offset, limit):
    if offset < 0 or limit < 1:
        raise ValueError("Invalid page")
    stop = offset + min(limit, 20)
    return dict(
        summary=data["summary"],
        query=data["query"],
        provenance=data["provenance"],
        results=data["rows"][offset:stop],
        offset=offset,
        next_offset=stop if stop < len(data["rows"]) else None,
    )


def choose(s, r, code=None, rank=None):
    from . import event_view

    result = current(s, r)
    if code is None:
        if rank is None or not 1 <= rank <= len(result["rows"]):
            raise ValueError("请输入当前组合编号 / Specify a combination rank")
        code = result["rows"][rank - 1]["combination_id"]
    q = drill(r, result, code)
    s.setdefault("tail_parent", dict(s["event_query"]))
    event_view.sync(s, q)
    s.update(show_tail=False, tail_combination=code)
    return incidents.cached(s, r)
