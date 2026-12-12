"""Single-model metrics. Never consult the other checkpoint, even to choose eligible frames."""

from collections import defaultdict
import numpy as np

from .metrics import EDGES, DENSITY, ratio, scores
from .single_index import K, NAMES, PERSON, RADIUS, unpack
from .temporal import segments, max_gap

SIZES = ("1–5", "6–10", "11–20", "21–50", "51–100", ">100")
JOINT = ("1–10", "11–20", "21–50", "51–100", ">100")


def destinations(counts, k, *, include_correct=False):
    total = int(counts.sum())
    errors = total - int(counts[k])
    return [
        dict(
            destination=NAMES[j],
            points=int(counts[j]),
            share=ratio(counts[j], total),
            error_share=ratio(counts[j], errors) if j != k else None,
        )
        for j in np.argsort(-counts, kind="stable")
        if counts[j] and (include_correct or j != k)
    ]


def counts_row(counts, k):
    total = int(counts.sum())
    correct = int(counts[k])
    errors = destinations(counts, k)
    return dict(
        gt=total,
        tp=correct,
        fn=total - correct,
        recall=ratio(correct, total),
        main_wrong=errors[0]["destination"] if errors else None,
        main_count=errors[0]["points"] if errors else 0,
    )


def class_row(matrix, k):
    gt = int(matrix[k].sum())
    pred = int(matrix[:, k].sum())
    return dict(
        category=NAMES[k],
        gt=gt,
        predicted_points=pred,
        **scores(int(matrix[k, k]), gt, pred),
    )


def points(s, lo, hi, k, *, rank=None, limit=10, min_points=1):
    hist = np.zeros((len(s.ranges), K, K), dtype=np.int64)
    edge = np.zeros(K, dtype=np.int64)
    frames = []
    used = 0
    for n, raw, near in s.db.execute(
        "SELECT n,hist,edge FROM scans WHERE n BETWEEN ? AND ? AND status='ok' ORDER BY n",
        (lo, hi),
    ):
        cube = unpack(raw)
        used += 1
        hist += cube
        edge += np.frombuffer(near, dtype="<i4")
        if rank:
            m = cube.sum(axis=0)
            row = class_row(m, k)
            if rank == "fp":
                if not row["fp"]:
                    continue
            elif row["gt"] < min_points or (rank == "fn" and not row["fn"]):
                continue
            if row[rank] is not None:
                frames.append(dict(frame=n, **row))
    if not used:
        raise ValueError("No valid annotated scans with predictions.")
    matrix = hist.sum(axis=0)
    classes = [class_row(matrix, j) for j in range(K)]
    valid = [r["iou"] for r in classes if r["iou"] is not None]
    overall = dict(
        miou=sum(valid) / len(valid) if valid else None,
        valid_classes=len(valid),
        accuracy=ratio(matrix.trace(), matrix.sum()),
        points=int(matrix.sum()),
    )
    from_gt = destinations(matrix[k], k, include_correct=True)
    fp = destinations(matrix[:, k], k)
    parts = dict(
        single_overview=[overall],
        single_classes=classes,
        single_distance=[
            dict(band=band, **class_row(m, k)) for band, m in zip(s.ranges, hist)
        ],
        single_destinations=from_gt,
        single_fp=[
            dict(
                source_class=r["destination"],
                points=r["points"],
                fp_share=r["error_share"],
            )
            for r in fp
        ],
    )
    if rank:
        frames.sort(
            key=lambda r: (
                (-1 if rank in ("fp", "fn") else 1) * r[rank],
                -r["gt"],
                r["frame"],
            )
        )
        parts["single_frames"] = frames[:limit]
    if k == PERSON:
        parts["single_boundary"] = [
            dict(region=zone, **counts_row(values, k))
            for zone, values in (("near", edge), ("interior", matrix[k] - edge))
        ]
    return used, parts


def observations(s, k, lo, hi, uid=None):
    sql = "SELECT id,n,stamp,points,x,d,pred FROM instances WHERE cls=? AND n BETWEEN ? AND ?"
    args = [k, lo, hi]
    if uid is not None:
        sql += " AND id=?"
        args.append(str(uid))
    for obj, n, t, size, x, d, raw in s.db.execute(sql + " ORDER BY id,n", args):
        v = np.frombuffer(raw, "<i4")
        yield dict(
            instance=obj,
            n=n,
            time=t,
            points=size,
            x=x,
            distance=d,
            hist=v,
            hits=int(v[k]),
            recall=ratio(v[k], size),
        )


def by_size(s, k, lo, hi):
    """The denominator is an instance in a scan. Unassigned ID 0 is never an instance."""
    buckets = defaultdict(list)
    for row in observations(s, k, lo, hi):
        n = row["points"]
        i = sum(n > v for v in DENSITY)
        d = sum(row["distance"] >= v for v in EDGES)
        buckets[(None, i)].append(row)
        buckets[(d, max(0, i - 1))].append(row)
    density = []
    joint = []
    detail = []
    for d in [None, *range(len(s.ranges))]:
        for i, label in enumerate(SIZES if d is None else JOINT):
            obs = buckets[d, i]
            v = sum((r["hist"] for r in obs), np.zeros(K, dtype=np.int64))
            missed = sum(r["hits"] == 0 for r in obs)
            head = dict(points_per_instance=label)
            if d is not None:
                head = dict(band=s.ranges[d], **head)
                detail.extend(dict(**head, **r) for r in destinations(v, k))
            r = dict(
                **head,
                observations=len(obs),
                instances=len({r["instance"] for r in obs}),
                missed_frames=missed,
                miss_rate=ratio(missed, len(obs)),
                mean_recall=sum(r["recall"] for r in obs) / len(obs) if obs else None,
                **counts_row(v, k),
            )
            (density if d is None else joint).append(r)
    return dict(single_density=density, single_joint=joint, single_joint_errors=detail)


def mine(
    s,
    k,
    lo,
    hi,
    *,
    mode="miss",
    min_points=20,
    max_points=None,
    minimum=3,
    low=50.0,
    radius=None,
    min_distance=0.0,
    front=False,
    limit=10,
    unique=False,
    sort="duration",
):
    if mode not in ("miss", "low_recall", "flicker") or sort not in (
        "duration",
        "points",
        "severity",
    ):
        raise ValueError("Unknown single-model case filter.")
    if not (
        1 <= limit <= 100
        and 1 <= minimum <= 10000
        and min_points >= 1
        and 0 <= low <= 100
        and (max_points is None or max_points >= min_points)
        and 0 <= min_distance <= 500
        and (radius is None or min_distance < radius <= 500)
    ):
        raise ValueError("Invalid point, duration, distance or result limit.")
    from itertools import groupby

    def eligible(row):
        if row["points"] < min_points or (
            max_points is not None and row["points"] > max_points
        ):
            return False
        if (
            (front and row["x"] <= 0)
            or row["distance"] < min_distance
            or (radius is not None and row["distance"] > radius)
        ):
            return False
        if mode == "miss":
            return row["hits"] == 0
        if mode == "low_recall":
            return row["recall"] < low
        return True

    cases = []
    for obj, rows in groupby(observations(s, k, lo, hi), key=lambda r: r["instance"]):
        for run in segments(filter(eligible, rows), max_gap("semantickitti")):
            if len(run) < minimum:
                continue
            changes = sum(
                (a["hits"] > 0) != (b["hits"] > 0) for a, b in zip(run, run[1:])
            )
            if mode == "flicker" and changes < 2:
                continue
            start, end = run[0], run[-1]
            worst = min(run, key=lambda r: (r["recall"], -r["points"], r["n"]))
            counts = sum((r["hist"] for r in run), np.zeros(K, dtype=np.int64))
            cases.append(
                dict(
                    instance=obj,
                    first=start["n"],
                    last=end["n"],
                    count=len(run),
                    span_s=round(end["time"] - start["time"], 6),
                    worst=worst["n"],
                    first_points=start["points"],
                    first_distance=start["distance"],
                    worst_recall=worst["recall"],
                    flips=changes,
                    **counts_row(counts, k),
                )
            )

    def order(r):
        primary = dict(duration=-r["span_s"], points=-r["fn"], severity=r["recall"])[
            sort
        ]
        return (primary, -r["fn"], r["first"], r["instance"])

    cases.sort(key=order)
    all_count = len(cases)
    ids = len({r["instance"] for r in cases})
    if unique:
        seen = set()
        cases = [
            c
            for c in cases
            if c["instance"] not in seen and not seen.add(c["instance"])
        ]
    for i, c in enumerate(cases, 1):
        c["rank"] = i
    return dict(segments=all_count, instances=ids), cases[:limit]


def timeline(s, k, lo, hi, instance):
    rows = list(observations(s, k, lo, hi, instance))
    if not rows:
        raise ValueError("No observations for this instance in the requested range.")
    counts = sum((r["hist"] for r in rows), np.zeros(K, dtype=np.int64))
    runs = list(segments(rows, max_gap("semantickitti")))
    pairs = [(a, b) for run in runs for a, b in zip(run, run[1:])]
    flips = sum((a["hits"] > 0) != (b["hits"] > 0) for a, b in pairs)
    return dict(
        single_track=[
            dict(
                instance=instance,
                observations=len(rows),
                transitions=len(pairs),
                flips=flips,
                flip_percent=ratio(flips, len(pairs)),
                **counts_row(counts, k),
            )
        ],
        single_timeline=[
            dict(frame=r["n"], distance=r["distance"], **counts_row(r["hist"], k))
            for r in rows
        ],
        single_destinations=destinations(counts, k, include_correct=True),
    )


def region_detail(s, k, lo, hi, instance=None):
    from .evidence import boundary_mask

    if hi - lo >= 100:
        raise ValueError("Choose up to 100 scans for detailed boundary inspection.")
    near = np.zeros(K, dtype=np.int64)
    inner = near.copy()
    for n in range(lo, hi + 1):
        _, xyz, gt, ids, pred = s.aligned(n)
        keep = gt == k
        if instance is not None:
            keep &= ids == int(instance)
        if not keep.any():
            continue
        edge = boundary_mask(xyz, gt, k, RADIUS)
        near += np.bincount(pred[keep & edge], minlength=K)
        inner += np.bincount(pred[keep & ~edge], minlength=K)
    return [
        dict(region=label, **counts_row(v, k))
        for label, v in (("near", near), ("interior", inner))
    ]
