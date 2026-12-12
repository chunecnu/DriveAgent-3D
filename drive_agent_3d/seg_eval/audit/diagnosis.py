"""Evidence shared by the chat summary, charts and the printable single-run review."""

from __future__ import annotations

import numpy as np

from ..metrics import ratio
from .catalog import GROUPS
from .findings import class_evidence
from .report import case_sql, summary

ZH = {
    "car": "汽车",
    "bicycle": "自行车",
    "motorcycle": "摩托车",
    "truck": "卡车",
    "other-vehicle": "其他车辆",
    "person": "行人",
    "pedestrian": "行人",
    "bicyclist": "自行车骑手",
    "motorcyclist": "摩托车骑手",
    "road": "道路",
    "parking": "停车区",
    "sidewalk": "人行道",
    "other-ground": "其他地面",
    "building": "建筑物",
    "fence": "围栏",
    "vegetation": "植被",
    "trunk": "树干",
    "terrain": "地形",
    "pole": "杆状物",
    "traffic-sign": "交通标志",
    "barrier": "隔离栏",
    "bus": "公交车",
    "construction_vehicle": "工程车",
    "traffic_cone": "交通锥",
    "trailer": "挂车",
    "driveable_surface": "可行驶路面",
    "other_flat": "其他平面",
    "manmade": "人造物",
    "sign": "标志牌",
    "traffic-light": "交通灯",
    "construction-cone": "施工锥",
    "tree-trunk": "树干",
    "curb": "路缘",
    "walkable": "可步行区域",
    "lane-marker": "车道标线",
}


def label(name, en=False):
    return (name if en else ZH.get(name, name)) or "—"


def pct(v, digits=1):
    return "—" if v is None else f"{v:.{digits}f}%"


def point_facts(r, filters):
    """Class filters focus the narrative. Instance conditions never change a point denominator."""
    selected = filters.get("classes") or []
    if filters.get("cls") is not None:
        selected = [filters["cls"]]
    ev = class_evidence(r, selected)
    low = ev[0] if ev else None
    many = max(ev, key=lambda x: x["fn"], default=None)
    # Never report a zero-FN category as the main source of errors.
    if many and not many["fn"]:
        many = None
    errors = sum(v["fn"] for v in r.summary["rows"])
    pairs = []
    for i, name in enumerate(r.names):
        if selected and i not in selected:
            continue
        fn = r.summary["rows"][i]["fn"]
        for j, other in enumerate(r.names):
            n = int(r.matrix[i, j])
            if n and i != j:
                pairs.append(
                    dict(
                        truth=name,
                        dest=other,
                        n=n,
                        share=ratio(n, fn),
                        all_share=ratio(n, errors),
                        reverse=int(r.matrix[j, i]),
                    )
                )
    pairs.sort(key=lambda v: -v["n"])
    return dict(selected=selected, low=low, many=many, ev=ev, pairs=pairs, errors=errors)


def takeaways(facts, en=False):
    """Quantify two distinct objectives, preserving the zero-TP and zero-GT cases."""
    t = lambda a, b: b if en else a
    lab = lambda v: label(v, en)
    low, many = facts["low"], facts["many"]
    if not low:
        return [
            t(
                "所选类别既没有真值也没有预测，无法计算 IoU。",
                "No labels or predictions for the selected classes. IoU is undefined.",
            )
        ]
    name = lab(low["category"])
    if not low["gt"]:
        verdict = t(
            f"{name}没有真值，{low['fp']:,} 个预测点均为误报。无法计算召回率。",
            f"No {name} labels. All {low['fp']:,} predictions are false positives. Recall is undefined.",
        )
    elif not low["fn"] and not low["fp"]:
        verdict = t(
            f"{name}的 {low['gt']:,} 个真值点全部命中，没有误报。",
            f"All {low['gt']:,} {name} points were correct with no false positives.",
        )
    else:
        verdict = t(
            f"{name} IoU 为 {pct(low['iou'], 2)}。{low['gt']:,} 个真值点中命中 {low['gt'] - low['fn']:,} 个，另有 {low['fp']:,} 个误报点。",
            f"{name} IoU is {pct(low['iou'], 2)}. {low['gt'] - low['fn']:,} of {low['gt']:,} labels were recovered, with {low['fp']:,} false positives.",
        )
    parts = [verdict]
    if many:
        a, b = lab(many["category"]), lab(many["missed_as"])
        parts.append(
            t(
                f"{a}漏分 {many['fn']:,} 点，其中 {many['missed_points']:,} 点被判为{b}，占该类漏分的 {pct(many['fn_share_pct'])}。",
                f"Of {many['fn']:,} missed {a} points, {many['missed_points']:,} became {b} ({pct(many['fn_share_pct'])}).",
            )
        )
    else:
        high = max(facts["ev"], key=lambda v: v["fp"])
        if high["fp"]:
            parts.append(
                t(
                    f"{lab(high['category'])}的误报中，{pct(high['fp_share_pct'])} 来自{lab(high['fp_from'])}。",
                    f"{lab(high['fp_from'])} accounts for {pct(high['fp_share_pct'])} of false {lab(high['category'])} predictions.",
                )
            )
    return parts


def distance_profile(r, facts):
    """Use the requested category, otherwise highlight pedestrians, with a measured fallback."""
    if not facts["ev"]:
        return None
    names = [v["category"] for v in facts["ev"] if v["gt"]]
    if not names:
        return None
    target = next((x for x in ("person", "pedestrian") if x in names), names[0])
    c = r.names.index(target)
    bins = []
    for group, mat in zip(GROUPS[:7], r.cube[:7]):
        v = summary(mat, r.names)["rows"][c]
        dest = mat[c].copy()
        dest[c] = 0
        bins.append(
            dict(
                **v,
                group=group,
                dest=r.names[int(dest.argmax())] if v["fn"] else None,
                share=ratio(dest.max(), v["fn"]),
            )
        )
    eligible = [v for v in bins if v["gt"] >= 100]
    # Compare the best and worst supported intervals, explicitly not a monotonic trend.
    weak = min(eligible, key=lambda x: (x["recall"], -x["gt"])) if eligible else None
    best = max(eligible, key=lambda x: (x["recall"], x["gt"])) if len(eligible) >= 2 else None
    matrix = np.zeros((7, 6, 2), dtype=np.int64)
    for b, d, n, k in r.db.execute(
        "SELECT band,density,SUM(samples),SUM(missed) FROM grouped WHERE cls=? GROUP BY band,density",
        (c,),
    ):
        matrix[b, d] = n, k
    # Within-distance contrast. Use the largest supported sample in a single distance
    # interval. No instance is inserted twice in the same frame.
    contrasts = []
    for j, band in enumerate(matrix):
        supported = np.flatnonzero(band[:, 0] >= 20)
        if len(supported) >= 2:
            lo, hi = map(int, (supported[0], supported[-1]))
            contrasts.append((int(band[lo, 0] + band[hi, 0]), j, lo, hi))
    return dict(
        name=target,
        bins=bins,
        weak=weak,
        best=best,
        matrix=matrix,
        contrast=max(contrasts, default=None),
        total=r.summary["rows"][c],
    )


def select_examples(r, facts, filters, focus=None):
    """Choose only from the actual filtered population. Never fall through to another query."""
    out = []
    sql, params = case_sql(filters)
    if focus is not None:
        if r.db.execute("SELECT 1 FROM (" + sql + ") WHERE id=?", (*params, int(focus))).fetchone():
            out.append(r.get(int(focus)))

    def add(c):
        if c is None:
            return
        for other in out:
            if c["id"] == other["id"] or (
                c["scene"] == other["scene"]
                and c["cls"] == other["cls"]
                and (
                    (c["kind"] == other["kind"] == "object" and c["uid"] == other["uid"])
                    or c["focus"] == other["focus"]
                )
            ):
                return
        out.append(c)

    def pick(**opts):
        return next(r.cases(dict(order="errors", **opts), 1), None)

    neutral = {
        "codes": [],
        "classes": [],
        "order": "priority",
        "front": False,
        "unique": False,
        "frames": 1,
        "errors": 1,
    }
    constrained = any(v is not None and v != neutral.get(k) for k, v in filters.items())
    if not constrained:
        low = facts["low"]
        if low and not out:
            i = r.names.index(low["category"])
            add(pick(cls=i, codes=[11]) or pick(cls=i))
        if facts["pairs"]:
            p = facts["pairs"][0]
            add(pick(cls=r.names.index(p["truth"]), major=r.names.index(p["dest"]), kind="pair"))
    if len(out) < 2:
        for c in r.cases(filters, limit=30):
            add(c)
            if len(out) == 2:
                break
    return out
