"""Sufficient statistics in native point order, with no sampled points or rounded decisions."""

import numpy as np

EDGES = (10, 20, 30, 40, 50, 70)
DENSITY = (5, 10, 20, 50, 100)


def bins(edges):
    edges = tuple(edges)
    if (
        not edges
        or any(not np.isfinite(n) or n <= 0 for n in edges)
        or tuple(sorted(set(edges))) != edges
    ):
        raise ValueError(
            "Distance edges must be positive, finite and strictly increasing."
        )
    return [f"{lo:g}–{hi:g}" for lo, hi in zip((0, *edges), edges)] + [
        f"≥{edges[-1]:g}"
    ]


def dominant(hist):
    """A tied maximum carries no dominant class. Class numbering is arbitrary."""
    if not len(hist):
        return None
    i = int(np.argmax(hist))
    return i if hist[i] > 0 and np.count_nonzero(hist == hist[i]) == 1 else None


def sparse_counts(xyz, gt, a, b, k, edges=EDGES):
    """Sparse (distance, GT, A, B) sufficient statistics. Intervals are [low, high)."""
    if xyz.shape != (len(gt), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid XYZ.")
    for labels, minimum in ((gt, -1), (a, 0), (b, 0)):
        if (
            labels.shape != (len(gt),)
            or labels.dtype.kind not in "iu"
            or not len(gt)
            or labels.min() < minimum
            or labels.max() >= k
        ):
            raise ValueError("Unaligned point labels or class outside taxonomy.")
    bins(edges)
    keep = gt >= 0
    distance = np.linalg.norm(xyz[keep].astype(np.float64), axis=1)
    idx = np.searchsorted(edges, distance, side="right")
    for labels in (gt, a, b):
        idx = idx * k + labels[keep]
    counts = np.bincount(idx)
    nz = counts.nonzero()[0]
    return np.column_stack((nz, counts[nz])).astype("<i4")


def ratio(num, den):
    return 100.0 * float(num) / int(den) if den else None


def diff(a, b):
    return b - a if a is not None and b is not None else None


def scores(tp, gt, predicted):
    return dict(
        tp=int(tp),
        fn=int(gt - tp),
        fp=int(predicted - tp),
        union=int(gt + predicted - tp),
        iou=ratio(tp, gt + predicted - tp),
        precision=ratio(tp, predicted),
        recall=ratio(tp, gt),
        f1=ratio(2 * tp, gt + predicted),
    )


def evaluate(cube, names):
    """Each macro score excludes zero unions. The common set is reported separately."""
    ca, cb = cube.sum(axis=2), cube.sum(axis=1)
    total = int(ca.sum())
    rows = []
    for i, name in enumerate(names):
        gt = ca[i].sum()
        a, b = [scores(m[i, i], gt, m[:, i].sum()) for m in (ca, cb)]
        stable = cube[i, i, i]
        rows.append(
            dict(
                category=name,
                gt=int(gt),
                a=a,
                b=b,
                delta={
                    m: diff(a[m], b[m]) for m in ("iou", "precision", "recall", "f1")
                },
                corrected=int(b["tp"] - stable),
                new=int(a["tp"] - stable),
                both_wrong=int(gt - a["tp"] - b["tp"] + stable),
            )
        )
    common = [r for r in rows if r["delta"]["iou"] is not None]

    def overview(key):
        valid = [r[key]["iou"] for r in rows if r[key]["iou"] is not None]
        return dict(
            miou=sum(valid) / len(valid) if valid else None,
            classes=len(valid),
            accuracy=ratio(sum(r[key]["tp"] for r in rows), total),
            common_miou=sum(r[key]["iou"] for r in common) / len(common)
            if common
            else None,
        )

    a, b = overview("a"), overview("b")
    return dict(
        a=a,
        b=b,
        points=total,
        rows=rows,
        common_classes=len(common),
        delta_miou=diff(a["miou"], b["miou"]),
        delta_accuracy=diff(a["accuracy"], b["accuracy"]),
        corrected=sum(r["corrected"] for r in rows),
        new=sum(r["new"] for r in rows),
    )


def transitions(cube, names, category=None):
    result = []
    for i, name in enumerate(names):
        if category is not None and name != category:
            continue
        for j, other in enumerate(names):
            if i == j:
                continue
            added, fixed = int(cube[i, i, j]), int(cube[i, j, i])
            if added or fixed:
                result.append(
                    dict(
                        truth=name,
                        wrong=other,
                        corrected=fixed,
                        new=added,
                        net_new=added - fixed,
                    )
                )
    return sorted(result, key=lambda r: -r["new"])
