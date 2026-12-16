"""Unsupervised, class-conditional discovery on visible GT tracks. No network or weights."""

from collections import Counter
import numpy as np
from . import catalog, incidents
from .events import Rules, instance_events

FIT_LIMIT = 1536
FEATURES = (
    "distance",
    "log_points",
    "forward",
    "left",
    "height",
    "log_frames",
    "miss_fraction",
    "all_missed_fraction",
    "recall_std",
    "log_size_variation",
)


def _dist(x, y):
    # Squared Euclidean distance. Bound the largest temporary by FIT_LIMIT squared.
    return np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * (x @ y.T), 0)


def _density(x, minimum):
    d = _dist(x, x)
    np.fill_diagonal(d, 0)
    radius = max(
        1e-10, float(np.quantile(np.partition(d, minimum - 1, axis=1)[:, minimum - 1], 0.60))
    )
    near = d <= radius
    core = np.flatnonzero(near.sum(1) >= minimum)
    labels = np.full(len(x), -1, dtype=int)
    number = 0
    for i in core:
        if labels[i] != -1:
            continue
        number += 1
        labels[i] = number
        stack = [i]
        while stack:
            j = stack.pop()
            extra = core[near[j, core] & (labels[core] == -1)]
            labels[extra] = number
            stack.extend(extra)
    return core, labels[core], radius


def _assign(x, core, labels, radius):
    out = np.full(len(x), -1, dtype=int)
    if len(core):
        for start in range(0, len(x), 512):
            d = _dist(x[start : start + 512], core)
            nearest = d.argmin(1)
            out[start : start + len(d)] = np.where(d.min(1) <= radius, labels[nearest], -1)
    return out


def _embed(x, train):
    source = x[train]
    # A single rare destination must not dominate an event's geometry.
    center = source.mean(0)
    scale = source.std(0)
    scale[scale < 1e-6] = 1
    scale[len(FEATURES) :] = 0.5
    z = np.clip((x - center) / scale, -4, 4)
    _, s, axes = np.linalg.svd(z[train], full_matrices=False)
    for a in axes:
        if a[np.argmax(abs(a))] < 0:
            a *= -1
    return z @ axes.T, s * s / max(1e-12, s @ s), z


def _validate(minimum):
    if type(minimum) is not int or not 3 <= minimum <= 100:
        raise ValueError("min_samples must be 3–100")


def partition(x, minimum):
    _validate(minimum)
    n = len(x)
    rng = np.random.default_rng(2026)
    train = np.sort(rng.choice(n, min(n, FIT_LIMIT), replace=False))
    projection, variance, z = _embed(x, train)
    details = dict(
        method="PCA + DBSCAN",
        fit=len(train),
        min_samples=minimum,
        seed=2026,
        projection_variance=float(variance[:2].sum()),
        eps=None,
    )
    if n < minimum:
        return np.zeros(n, int), projection, z, {}, details
    core, labels, radius = _density(projection[train], minimum)
    details.update(eps=radius**0.5, core=len(core))
    group = _assign(projection, projection[train[core]], labels, radius)
    # Refit on a different 80% sample. Compare memberships on the same anchors.
    stability = {}
    size = int(0.8 * len(train))
    if size >= minimum:
        repeat = np.sort(rng.choice(n, size, replace=False))
        y = _embed(x, repeat)[0]
        c, b, r = _density(y[repeat], minimum)
        other = _assign(y[train], y[repeat[c]], b, r)
        for i in np.unique(labels):
            a = group[train] == i
            stability[int(i)] = max(
                (
                    float(np.sum(a & (other == j)) / np.sum(a | (other == j)))
                    for j in np.unique(other[a])
                    if j > 0
                ),
                default=0.0,
            )
    return group, projection, z, stability, details


def features(part, cls):
    points = np.array([v["points"] for v in part])
    rec = np.array([v["hits"] for v in part]) / points
    hist = np.sum([v["hist"] for v in part], axis=0, dtype=np.int64)
    hist[cls] = 0
    worst = min(part, key=lambda v: (v["recall"], v["hits"] - v["points"], v["n"]))
    d = max(worst["distance"], 1e-8)
    return [
        worst["distance"],
        np.log1p(worst["points"]),
        worst["x"] / d,
        worst["y"] / d,
        worst["z"],
        np.log1p(len(part)),
        hist.sum() / points.sum(),
        np.mean(rec == 0),
        rec.std(),
        np.log1p(points).std(),
        *np.sqrt(hist / hist.sum()),
    ]


def discover(spec, category, minimum=5):
    _validate(minimum)
    ds = spec["dataset"]
    if category not in catalog.THINGS[ds]:
        raise ValueError("需要具有实例关联的类别 / Choose an instance class")
    rules = Rules(**spec["rules"])
    events, vectors = [], []
    observations = 0
    receipt = incidents.fingerprint(spec)
    with catalog.opened(ds, spec["model"], spec["revision"]) as (db, meta):
        names = meta["names"]
        cls = names.index(category)
        for run in incidents.selected_runs(db, meta, spec, rules, [cls]):
            observations += len(run)
            # The raw case tuple uses the report DDL order (no leading row ID).
            known = [v[7:9] for v in instance_events(run, rules) if v]
            for case in incidents._any_miss_runs(run):
                item = incidents._episode(run, [case], rules, receipt)
                part = run[item["first"] - run[0]["n"] : item["last"] - run[0]["n"] + 1]
                item["focus_hits"] = run[item["focus"] - run[0]["n"]]["hits"]
                item["focus_points"] = run[item["focus"] - run[0]["n"]]["points"]
                item["rule_overlap"] = any(
                    lo <= item["last"] and hi >= item["first"] for lo, hi in known
                )
                events.append(item)
                vectors.append(features(part, cls))
    events_order = sorted(range(len(events)), key=lambda i: -events[i]["errors"])
    events = [events[i] for i in events_order]
    keys = [*FEATURES, *("to_" + n for n in names)]
    result = dict(
        spec=spec,
        category=category,
        labels=names,
        definition="Contiguous tracked observations with at least one false negative per scan.",
        rule_scope="Object rules 1,2,3,5,6,7,8,11,12,13,14. Non-overlap is exploratory.",
        observations=observations,
        events=events,
        outside_rules=sum(not e["rule_overlap"] for e in events),
        patterns=[],
        noise=0,
        unassigned=0,
        feature_names=keys,
        min_samples=minimum,
    )
    if not events:
        return result
    x = np.array(vectors)[events_order]
    labels, projection, z, stability, method = partition(x, minimum)
    counts = Counter(map(int, labels))
    result.update(method=method, noise=counts[-1], unassigned=counts[0])
    for i, e in enumerate(events):
        e.update(
            pattern=int(labels[i]),
            pc1=float(projection[i, 0]),
            pc2=float(projection[i, 1]) if projection.shape[1] > 1 else 0.0,
            rank=i + 1,
        )
    average = z.mean(0)
    for group, count in counts.most_common():
        if group <= 0:
            continue
        ix = np.flatnonzero(labels == group)
        center = z[ix].mean(0)
        rep = ix[np.argmin(np.square(z[ix] - center).sum(1))]
        delta = center - average
        top = {
            keys[j]: float(delta[j]) for j in np.argsort(-abs(delta))[:4] if abs(delta[j]) > 0.05
        }
        tracks = Counter((events[i]["scene"], events[i]["uid"]) for i in ix)
        outside = [i for i in ix if not events[i]["rule_overlap"]]
        # Candidate review flag only. Repeated scans of one target are weak evidence.
        flags = []
        if len(tracks) < 3 or max(tracks.values()) / count > 0.5:
            flags.append("concentrated")
        if stability.get(group, 0) < 0.6:
            flags.append("unstable")
        if len({scene for scene, _ in tracks}) < 2:
            flags.append("single_scene")
        destination = np.square(x[ix, len(FEATURES) :]).mean(0)
        dest = int(destination.argmax())
        result["patterns"].append(
            dict(
                pattern=group,
                count=count,
                representative=int(rep) + 1,
                worst=int(ix[0]) + 1,
                tracks=len(tracks),
                flags=flags,
                top_track_share=max(tracks.values()) / count,
                outside_example=int(outside[0]) + 1 if outside else None,
                outside_tracks=len({(events[i]["scene"], events[i]["uid"]) for i in outside}),
                destination=names[dest] if (destination == destination[dest]).sum() == 1 else None,
                destination_share=float(destination[dest]),
                outside_rules=sum(not events[i]["rule_overlap"] for i in ix),
                scenes=len({events[i]["scene"] for i in ix}),
                errors=sum(events[i]["errors"] for i in ix),
                median_distance=float(np.median(x[ix, 0])),
                median_points=float(np.median([events[i]["focus_points"] for i in ix])),
                miss_pct=float(x[ix, 6].mean() * 100),
                refit_jaccard=stability.get(group),
                contrasts=top,
            )
        )
    return result
