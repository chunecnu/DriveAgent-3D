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
    data = [counts[k] for k in units.intersection(counts.keys())]
    return sum(v[0] for v in data), sum(v[1] for v in data)


def _diff_rates(base, group, units):
    whole = _pool(base, units)
    sub = _pool(group, units)
    other = (whole[0] - sub[0], whole[1] - sub[1])
    return sub, other, _difference(sub, other)


def _test(base, group, hold, *, exploratory=False):
    plus = minus = 0
    for u in hold.intersection(group):
        miss, n = group[u]
        all_miss, total = base[u]
        if total > n:
            delta = miss * total - all_miss * n
            plus += int(delta > 0)
            minus += int(delta < 0)
    return plus, minus, None if exploratory else sign_p(plus, plus + minus)


def options(q):
    # Outcome labels, minimum event duration and ranking never filter the denominator.
    out = {
        k: v
        for k, v in q.items()
        if k
        in (
            "classes",
            "tags",
            "any_tags",
            "uid",
            "max_points",
            "min_samples",
            "min_tracks",
            "min_units",
            "split_by",
        )
        and v not in (None, "", [])
    }
    for key in ("classes", "tags", "any_tags"):
        if key in out:
            out[key] = sorted(set(out[key]))
    if out.get("split_by", "default") not in ("default", "instance"):
        raise ValueError("Unknown discovery split")
    for key, default in (
        ("min_samples", 20),
        ("min_tracks", 5),
        ("min_units", 5),
        ("split_by", "default"),
    ):
        if key in out and key != "split_by":
            minimum(out[key])
        if out.get(key) == default:
            out.pop(key)
    return out


def _count():
    return [0, 0]


def _increment(count, miss):
    count[0] += miss
    count[1] += 1


def _matched(selected, by_stratum):
    # Each matched bin uses only the unselected controls. Standardize their
    # rates to the candidate's observed support mix; omit unsupported bins.
    weight = total = 0
    gap = 0.0
    for key, sub in selected.items():
        a, b = by_stratum[key]
        other = (a - sub[0], b - sub[1])
        diff = _difference(sub, other)
        if diff is not None:
            weight += sub[1]
            total += other[1]
            gap += sub[1] * diff
    return weight, total, gap / weight if weight else None


class Controls:
    """Descriptive holdout comparisons. Never used to select or validate a lead."""

    def __init__(self):
        self.ranges = defaultdict(_count)
        self.densities = defaultdict(lambda: defaultdict(_count))
        self.cells = defaultdict(lambda: defaultdict(_count))
        self.selected = defaultdict(lambda: defaultdict(_count))

    def add(self, cls, distance, density, pairs, miss):
        _increment(self.ranges[cls, distance], miss)
        _increment(self.densities[cls][density], miss)
        _increment(self.cells[cls, distance][density], miss)
        for pair in pairs:
            _increment(self.selected[cls, pair][density], miss)

    def compare(self, key, valid, validation):
        cls, (distance, _) = key
        a, b = self.ranges[cls, distance]
        other = a - valid[0], b - valid[1]
        gap = _difference(valid, other)
        sub = self.selected[key]
        dn, dc, dg = _matched(sub, self.densities[cls])
        jn, jc, jg = _matched(sub, self.cells[cls, distance])
        return dict(
            validation_missed=valid[0],
            range_control_n=other[1],
            range_control_misses=other[0],
            range_gap_pp=gap,
            range_reversal=int(validation > 0 and gap <= 0)
            if validation is not None and gap is not None
            else None,
            density_matched_n=dn,
            density_control_n=dc,
            density_gap_pp=dg,
            joint_matched_n=jn,
            joint_control_n=jc,
            joint_gap_pp=jg,
        )


def analyze(r, query=None, share=20):
    q = options(query or {})
    tags = conditions.validate(q)
    spec = r.spec
    ds = spec["dataset"]
    if type(share) not in (int, float) or not 0 < share <= 100:
        raise ValueError("Use a tail share in (0, 100]")
    obs = minimum(q.get("min_samples", 20))
    obj = minimum(q.get("min_tracks", 5))
    units = minimum(q.get("min_units", 5))
    rules = Rules(**spec["rules"])
    if q.get("max_points") and q["max_points"] < rules.min_points:
        raise ValueError("点数范围无交集 / Empty point range")
    classes = q.get("classes", [])
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    ids = defaultdict(set)
    references = {}
    separate = q.get("split_by") == "instance"
    train_ids, hold_ids = set(), set()
    controls = Controls()
    with opened(ds, spec["model"], spec["revision"]) as (db, meta):
        ctx = conditions.Context(db, spec, r.names)
        # Neither split uses model predictions. An identity is local to a scene and class.
        pool = set() if separate else {unit(ds, scene, n) for scene, n in ctx.frames}
        partition = "track-v1" if separate else "partition-v1"
        order = sorted(pool, key=lambda u: incidents.fingerprint([partition, ds, u]))
        hold = set(order[1::2])
        for run in incidents.selected_runs(db, meta, spec, rules, classes):
            if q.get("uid") and q["uid"] != run[0]["uid"]:
                continue
            for segment in conditions.filtered(run, ctx, q, tags):
                for v in segment:
                    cls = v["cls"]
                    track = v["scene"], cls, v["uid"]
                    if separate and track not in pool:
                        pool.add(track)
                        if int(incidents.fingerprint([partition, ds, track]), 16) % 2:
                            hold.add(track)
                    u = track if separate else unit(ds, v["scene"], v["n"])
                    (hold_ids if u in hold else train_ids).add(track)
                    miss = int(v["hits"] == 0)
                    totals[cls][u][0] += miss
                    totals[cls][u][1] += 1
                    distance, density, direction, *other = v["conditions"]
                    pairs = [(distance, density), (distance, direction)]
                    pairs.extend(
                        (distance, label) for label in other if label in PAIRABLE
                    )
                    if u in hold:
                        controls.add(cls, distance, density, pairs, miss)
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
    train = pool - hold
    version = ctx.tag_version
    selection = incidents.fingerprint([spec, q, version, float(share)])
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
        wins, losses, p = _test(base, g, hold, exploratory=separate)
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
                **controls.compare(k, valid, validation),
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
            else "instance_holdout"
            if separate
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
            v["category"],
            v["conditions"],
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
            discovery_tracks=len(train_ids),
            validation_tracks=len(hold_ids),
            overlap_tracks=len(train_ids & hold_ids),
            replicated_reversals=sum(
                v["status"] == "replicated" and v["range_reversal"] == 1 for v in result
            ),
            unit="instance" if separate else "100_scans" if ds == "semantickitti" else "scene",
            partition=partition,
            controls="Holdout only, selected observations excluded from controls. Density and joint gaps weighted by matched candidate counts. Missing comparisons are null. Descriptive only.",
            method="Disjoint scene/class/track keys. Shared scenes possible. Exploratory only, no scene-level replication test."
            if separate
            else "GT object all-miss rate against other observations of the same class. Rank by discovery support and excess. Held-out within-unit sign test with Bonferroni correction. Associations only.",
        ),
        provenance=ctx.describe(),
        rows=result,
    )


def control_text(item, en):
    def fmt(key):
        gap = item[key + "_gap_pp"]
        if gap is None:
            return "—"
        n = item.get(key + "_matched_n", item["validation_n"])
        return f"{gap:+.1f} pp ({n:,}/{item[key + '_control_n']:,})"

    labels = ("Range", "Point count", "Both") if en else ("同距离", "同点数", "两者同时")
    return " · ".join(
        f"{title} {fmt(key)}" for title, key in zip(labels, ("range", "density", "joint"))
    )


def split_text(z, en):
    if z["unit"] == "instance":
        method = (
            "Held-out objects, shared scenes possible"
            if en
            else "按实例隔离，场景可能重合，仅供探索"
        )
    elif z["unit"] == "100_scans":
        method = "Single sequence, 100-scan blocks" if en else "单序列按 100 帧分块，仅供探索"
    else:
        method = "Held-out scenes" if en else "按场景隔离"
    a, b, c = z["discovery_tracks"], z["validation_tracks"], z["overlap_tracks"]
    return method + (
        f" · {a:,} discovery / {b:,} holdout objects · {c:,} shared"
        if en
        else f" · 发现组 {a:,} 个目标，留出组 {b:,} 个，共有 {c:,} 个"
    )


def cached(s, r):
    q = options(s.get("event_query", {}))
    share = s.get("tail_share", 20)
    stamp = incidents.fingerprint(
        ["matched-v1", r.spec, q, conditions.revision(r.spec["dataset"]), share]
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
