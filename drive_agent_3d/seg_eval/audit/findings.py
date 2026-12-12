"""Explanations derived from pooled labels, with explicit denominators."""

import numpy as np
from ..metrics import ratio
from .catalog import GROUPS
from .report import summary


def class_evidence(r, classes=(), group=None, min_gt=100):
    matrix = r.matrix if not group else r.cube[GROUPS.index(group)]
    classes = set(classes)
    bands = [summary(m, r.names)["rows"] for m in r.cube[:7]]
    rows = []
    for i, v in enumerate(summary(matrix, r.names)["rows"]):
        if (classes and i not in classes) or v["iou"] is None:
            continue

        def other(values, i=i):
            dist = values.copy()
            dist[i] = 0
            idx = int(np.argmax(dist))
            if not dist[idx]:
                return None, 0, None
            return r.names[idx], int(dist[idx]), ratio(dist[idx], dist.sum())

        dst, dn, ds = other(matrix[i])
        src, sn, ss = other(matrix[:, i])
        eligible = (
            [(b[i]["recall"], j, b[i]["gt"]) for j, b in enumerate(bands) if b[i]["gt"] >= min_gt]
            if group is None
            else []
        )
        lowest = min(eligible) if eligible else None
        rows.append(
            dict(
                category=v["category"],
                iou=v["iou"],
                gt=v["gt"],
                fn=v["fn"],
                fp=v["fp"],
                missed_as=dst,
                missed_points=dn,
                fn_share_pct=ds,
                fp_from=src,
                fp_points=sn,
                fp_share_pct=ss,
                min_gt_per_range=min_gt,
                worst_recall_range=GROUPS[lowest[1]] if lowest else None,
                worst_range_gt=lowest[2] if lowest else None,
                worst_recall=lowest[0] if lowest else None,
            )
        )
    return sorted(rows, key=lambda v: (v["iou"], -v["gt"]))


def briefing(evidence, en=False):
    v = evidence[0]
    top = max(evidence, key=lambda x: x["fn"])
    t = lambda zh, eng: eng if en else zh
    parts = [t("最低 IoU", "Lowest IoU") + f" **{v['category']}** {v['iou']:.2f}%"]
    if top["fn"]:
        parts.append(t("漏分点最多", "Most missed points") + f" **{top['category']}** {top['fn']:,}")
        parts.append(t("其中", "Of those,") + f" {top['fn_share_pct']:.1f}% → {top['missed_as']}")
    return "　·　".join(parts)
