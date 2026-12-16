"""Matched observed successes for one event, using no model-specific internals."""

import math
import numpy as np
from . import catalog, incidents
from .events import Rules
from ..metrics import dominant

CHECKS = {
    "vertical_span": (
        "核查目标可见高度与遮挡，按高度分层复测",
        "Inspect visible height and occlusion, then stratify by height",
    ),
    "context_share": (
        "核查邻域中同名背景与误分点的空间接触，换场景复测",
        "Inspect contact with the confusion class and replicate across scenes",
    ),
    "horizontal_span": (
        "核查可见轮廓、点簇分离及实例关联",
        "Check silhouette, cluster separation and track association",
    ),
    "neighbor_ratio": (
        "复核目标附近的点密度及前后景混杂",
        "Inspect surrounding density and foreground/background mixing",
    ),
}


def _measure(db, meta, model, v, destination="anchor"):
    f, xyz, gt, p, ego, _ = catalog.aligned(db, meta, model, v["scene"], v["n"])
    idx = catalog.indices(db, f.scene, f.n, v["cls"], v["uid"])
    if (
        len(idx) != v["points"]
        or not np.all(gt[idx] == v["cls"])
        or not np.array_equal(np.bincount(p[idx], minlength=len(v["hist"])), v["hist"])
    ):
        raise ValueError("Instance evidence mismatch")
    hist = v["hist"].copy()
    hist[v["cls"]] = 0
    major = dominant(hist)
    if destination == "anchor":
        destination = major
    local = xyz[idx] @ ego[:3, :3].T + ego[:3, 3]
    span = np.percentile(local, 95, axis=0) - np.percentile(local, 5, axis=0)
    delta = xyz - xyz[idx].mean(axis=0)
    near = (np.einsum("ij,ij->i", delta, delta) <= 4) & (gt >= 0)
    near[idx] = False
    count = int(near.sum())
    return dict(
        id=0,
        kind="object",
        tags="",
        priority=None,
        score=None,
        span_s=0.0,
        scene=v["scene"],
        cls=v["cls"],
        uid=v["uid"],
        first=v["n"],
        last=v["n"],
        focus=v["n"],
        distance=v["distance"],
        x=v["x"],
        y=v["y"],
        support=v["points"],
        hits=v["hits"],
        errors=v["points"] - v["hits"],
        recall=v["recall"],
        major=major,
        major_points=int(hist.max()),
        cells=None,
        vertical_span=float(span[2]) if len(idx) >= 5 else None,
        horizontal_span=float(np.linalg.norm(span[:2])) if len(idx) >= 5 else None,
        neighbors=count,
        neighbor_ratio=count / len(idx),
        context_share=float(np.mean(gt[near] == destination) * 100)
        if count and destination is not None
        else None,
    )


def match(result, rank, limit=5):
    """Match on covariates only, independently of the candidate explanations."""
    if type(rank) is not int or not 1 <= rank <= len(result["events"]) or not 1 <= limit <= 20:
        raise ValueError("Invalid event rank or match limit")
    spec = result["spec"]
    event = result["events"][rank - 1]
    model = spec["model"]
    base_angle = math.atan2(event["y"], event["x"])
    band = max(3.0, 0.15 * event["distance"])
    pool = {}
    anchor = None
    with catalog.opened(spec["dataset"], model, spec["revision"]) as (db, meta):
        for run in incidents.selected_runs(db, meta, spec, Rules(**spec["rules"]), [event["cls"]]):
            for v in run:
                key = (v["scene"], v["uid"])
                if key == (event["scene"], event["uid"]):
                    if v["n"] == event["focus"]:
                        anchor = v
                    continue
                if (
                    v["hits"] * 100 < v["points"] * 95
                    or v["hits"] * event["focus_points"] <= event["focus_hits"] * v["points"]
                ):
                    continue
                distance = abs(v["distance"] - event["distance"]) / band
                size = abs(math.log(v["points"] / event["focus_points"], 1.5))
                angle = abs(
                    math.remainder(math.atan2(v["y"], v["x"]) - base_angle, 2 * math.pi)
                ) / (math.pi / 6)
                if max(distance, size, angle) > 1 + 1e-10:
                    continue
                cost = math.hypot(distance, size, angle)
                if key not in pool or cost < pool[key][0]:
                    pool[key] = cost, v
        if anchor is None:
            raise ValueError("Missing anchor")
        target = _measure(db, meta, model, anchor)
        controls = [
            dict(_measure(db, meta, model, v, target["major"]), cost=d)
            for d, v in sorted(pool.values(), key=lambda p: p[0])[:limit]
        ]
    factors = []
    for feature in CHECKS:
        values = [c[feature] for c in controls if c[feature] is not None]
        value = target[feature]
        if len(values) < 3 or value is None:
            continue
        lower, median, upper = np.percentile(values, [25, 50, 75])
        floor = dict(
            vertical_span=0.15, horizontal_span=0.25, neighbor_ratio=1.0, context_share=10.0
        )[feature]
        diff = float(value - median)
        strength = abs(diff) / max(floor, float(upper - lower))
        if strength >= 1 and (value < lower or value > upper):
            factors.append(
                dict(
                    feature=feature,
                    value=value,
                    median=float(median),
                    difference=diff,
                    support=len(values),
                    strength=strength,
                    check=CHECKS[feature][0],
                )
            )
    return dict(
        rank=rank,
        anchor=target,
        controls=controls,
        eligible=len(pool),
        scenes=len({v["scene"] for v in controls}),
        distance_band=band,
        policy=dict(
            recall_min=95,
            point_ratio_max=1.5,
            bearing_max_deg=30,
            exclude_same_track=True,
            neighborhood_m=2,
        ),
        interpretation="Matched descriptive differences only. No causal inference.",
        destination=meta["names"][target["major"]] if target["major"] is not None else None,
        hypotheses=sorted(factors, key=lambda h: -h["strength"]),
        status="insufficient"
        if len(controls) < 3
        else "exploratory"
        if factors
        else "inconclusive",
    )
