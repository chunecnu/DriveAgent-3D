"""Support counts and deterministic block intervals for measured rates."""

from collections import defaultdict
import numpy as np

from .catalog import GROUPS, array, opened


def unit(ds, scene, scan):
    # Aligned non-overlapping blocks, never combine two recordings.
    return (scene, scan // 100 if ds == "semantickitti" else 0)


def minimum(value):
    if type(value) is not int or not 1 <= value <= 10**8:
        raise ValueError("Evidence thresholds must be positive integers.")
    return value


def support(ds, blocks, num, denom, min_samples=20, min_units=5, *, complete=True):
    """Resample whole scenes / scan blocks. Each sampled unit carries all its points."""
    minimum(min_samples)
    minimum(min_units)
    values = np.asarray([blocks[k] for k in sorted(blocks)], dtype=np.float64).reshape(
        -1, 2
    )
    values = values[values[:, 1] > 0]
    n = len(values)
    state = (
        "no_data"
        if not denom
        else "incomplete"
        if not complete
        else "insufficient"
        if denom < min_samples or n < min_units
        else "supported"
    )
    lo = hi = None
    if state == "supported" and n >= 5 and num is not None:
        rng = np.random.default_rng(42)
        out = []
        for _ in range(20):
            counts = values[rng.integers(n, size=(50, n))].sum(axis=1)
            out.extend(100 * counts[:, 0] / counts[:, 1])
        lo, hi = map(float, np.percentile(out, (2.5, 97.5)))
    return dict(
        evidence_status=state,
        sample_size=int(denom),
        units=n,
        unit="100_scans" if ds == "semantickitti" else "scene",
        min_samples=min_samples,
        min_units=min_units,
        ci_low=lo,
        ci_high=hi,
        largest_unit_pct=float(100 * values[:, 1].max() / denom)
        if n and denom
        else None,
    )


def point_evidence(r, category, band, metric, min_samples=20, min_units=5):
    """Use the precise denominator of each score, including negative opportunities for FP."""
    from .report import frame_source

    ds = r.spec["dataset"]
    blocks = defaultdict(lambda: [0, 0])
    scenes = set()
    frames = 0
    k = len(r.names)
    c = r.names.index(category) if category else None
    pos = GROUPS.index(band) if band else None
    # Reuse per-frame summaries inside a report when checking several metrics.
    key = (c, pos, metric)
    cache = r.__dict__.setdefault("_supports", {})
    if key not in cache:
        with opened(ds, r.spec["model"], r.spec["revision"]) as (db, meta):
            for scene, n, _, status, _, buf, _, _ in frame_source(db, r.spec):
                if status != "ok":
                    continue
                h = array(buf, 16, k, k)
                m = h[pos] if pos is not None else h[:7].sum(0)
                total = int(m.sum())
                if c is None:
                    top, bottom = int(m.trace()), total
                else:
                    tp = int(m[c, c])
                    gt, pred = int(m[c].sum()), int(m[:, c].sum())
                    top, bottom = {
                        "precision": (tp, pred),
                        "recall": (tp, gt),
                        "iou": (tp, gt + pred - tp),
                        "f1": (2 * tp, gt + pred),
                        "fn": (gt - tp, gt),
                        "fp": (pred - tp, total - gt),
                    }[metric]
                if bottom:
                    scenes.add(scene)
                    frames += 1
                    block = blocks[unit(ds, scene, n)]
                    block[0] += top
                    block[1] += bottom
        cache[key] = (blocks, frames, len(scenes))
    blocks, frames, scene_count = cache[key]
    denom = sum(b[1] for b in blocks.values())
    # Do not estimate a pooled accuracy interval for mIoU or a percentage for a count.
    num = None if metric in ("miou", "fp", "fn") else sum(b[0] for b in blocks.values())
    info = support(
        ds,
        blocks,
        num,
        denom,
        min_samples,
        min_units,
        complete=r.info["coverage"]["ok"] == r.info["expected"],
    )
    return dict(info, sampled_frames=frames, sampled_scenes=scene_count)


def assess_support(r, check):
    """Existing saved gates can opt in without silently changing their thresholds."""
    metric = check["metric"]
    if metric == "longest_miss_s":
        from .events import track_runs, Rules
        from .report import scope

        spec = r.spec
        ds = spec["dataset"]
        c = r.names.index(check["category"])
        where, args = scope(spec)
        blocks = defaultdict(lambda: [0, 0])
        frames = set()
        with opened(ds, spec["model"], spec["revision"]) as (db, meta):
            for run in track_runs(
                db,
                meta,
                spec["model"],
                where + " AND o.cls=?",
                [*args, c],
                Rules(**spec["rules"]),
            ):
                for v in run:
                    frames.add((v["scene"], v["n"]))
                    blocks[unit(ds, v["scene"], v["n"])][1] += 1
        info = support(
            ds,
            blocks,
            None,
            sum(v[1] for v in blocks.values()),
            check.get("min_samples", 20),
            check.get("min_units", 5),
            complete=r.info["coverage"]["ok"] == r.info["expected"],
        )
        return dict(
            info, sampled_frames=len(frames), sampled_scenes=len({s for s, _ in frames})
        )
    return point_evidence(
        r,
        check.get("category"),
        check.get("band"),
        metric,
        check.get("min_samples", 20),
        check.get("min_units", 5),
    )
