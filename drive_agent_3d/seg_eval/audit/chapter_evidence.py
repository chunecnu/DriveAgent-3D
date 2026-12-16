"""On-page evidence for archived segmentation metrics.

Rank scans with the exact histograms behind each plot. Read only the selected
scans and verify their point masks before drawing or interpreting a detail.
"""

from __future__ import annotations

import sqlite3
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from ..metrics import DENSITY, EDGES, ratio
from . import catalog, topics
from .case_study import measure, read_patch
from .catalog import GROUPS
from .diagnosis import label, pct
from .events import Rules, track_runs
from .report import scope
from .review import point_slice

_UNAVAILABLE = (ValueError, OSError, IndexError, sqlite3.Error)


@dataclass(frozen=True)
class Probe:
    src: int | None
    dst: int | None
    region: int | None
    caption: str
    # A native address pins a scan selected by the whole-frame ranking.
    address: tuple | None = None


def probes(r, facts, charts, d, briefs, en):
    def t(a, b):
        return b if en else a

    def idx(name):
        return r.names.index(name)

    def band(j):
        return GROUPS[j].replace("-", "–") + " m"

    ids = facts["selected"] or list(range(len(r.names)))
    out = {}
    low = facts["low"]
    pairs = facts["pairs"]

    def pick(key, caption, region=None, src=None, dst=None, address=None):
        # Ignore the diagonal, including ties with a zero off-diagonal count.
        x = (r.cube[region] if region is not None else r.matrix).copy()
        np.fill_diagonal(x, 0)
        if src is None and dst is not None:
            src = int(x[:, dst].argmax())
        elif src is None:
            src = ids[int(x[ids].sum(1).argmax())]
        if dst is None:
            dst = int(x[src].argmax())
        if x[src, dst]:
            out[key] = Probe(src, dst, region, caption, address)

    gap = charts["gap"]
    if gap and abs(gap["precision"] - gap["recall"]) > 0.05:
        i = idx(gap["category"])
        if gap["precision"] > gap["recall"]:
            pick("classes", t("首要漏分去向", "Top miss destination"), src=i)
        else:
            pick("classes", t("首要误报来源", "Top false-positive source"), dst=i)
    if low:
        a = idx(low["category"])
        if "classes" not in out:
            pick("classes", t("最低 IoU 类别", "Lowest IoU"), src=a)
        if briefs.get("classes"):
            pick("tab-classes", t("最低 IoU 类别", "Lowest IoU"), src=a)
        if briefs.get("weaknesses"):
            joint = r.matrix[a] + r.matrix[:, a]
            joint[a] = 0
            b = int(joint.argmax())
            # Inspect incoming false positives separately from low-IoU misses.
            if r.matrix[b, a]:
                pick(
                    "tab-weaknesses",
                    t("配对类别中的误报来源", "Paired false positive"),
                    src=b,
                    dst=a,
                )
            else:
                pick(
                    "tab-weaknesses",
                    t("配对类别中的漏分去向", "Paired miss"),
                    src=a,
                    dst=b,
                )
    if pairs and "confusion" in charts:
        a, b = idx(pairs[0]["truth"]), idx(pairs[0]["dest"])
        pick("matrix", t("框选单元格", "Outlined cell"), src=a, dst=b)
        if "flow" in charts:
            j = GROUPS.index(charts["flow"]["most"]["name"])
            pick("flow", band(j) + t(" · 正向错点最多", " · Peak volume"), j, a, b)
        if briefs.get("confusion"):
            p = pairs[min(1, len(pairs) - 1)]
            pick(
                "tab-confusion",
                t("误分方向", "Direction") + f" #{min(2, len(pairs))}",
                src=idx(p["truth"]),
                dst=idx(p["dest"]),
            )
    if "grid" in charts:
        v = d["weak"] if d["weak"] and d["weak"]["fn"] else charts["lost"]
        j = GROUPS.index(v["group"])
        if v["fn"]:
            pick(
                "range",
                band(j) + t(" · 主要漏分去向", " · Main miss"),
                j,
                idx(d["name"]),
                idx(v["dest"]),
            )
    if "space" in charts:
        directions = charts["space"]["groups"][0]
        peak = directions["hot"] or directions["most"]
        j = 7 + t(
            ("前方", "左侧", "后方", "右侧"), ("Front", "Left", "Rear", "Right")
        ).index(peak["name"])
        pick("space", peak["name"] + t(" · 方位切片", " · Ego sector"), j)
    if briefs.get("slices"):
        x = r.cube[:7, ids, :].copy()
        x[:, range(len(ids)), ids] = 0
        j = int(x.sum((1, 2)).argmax())
        pick("tab-slices", band(j) + t(" · 漏分量峰值", " · Most misses"), j)
    if facts["many"] and briefs.get("range_pairs"):
        i = idx(facts["many"]["category"])
        x = r.cube[:7, i, :].copy()
        x[:, i] = 0
        # Prefer a change in the leading destination, as in Topics.range_pairs.
        changes = (x.argmax(1) != x.sum(0).argmax()) & (x.sum(1) >= 100)
        j = int((x.sum(1) * changes if changes.any() else x.sum(1)).argmax())
        pick("tab-range_pairs", band(j) + t(" · 区间首要去向", " · Band leader"), j, i)
    return out


def ranked_scans(db, spec, k, targets):
    """Single pass through compressed counts, bounded independently of scan count."""
    if not targets:
        return {}
    where, args = scope(spec)
    rows = db.execute(
        "SELECT f.scene,f.n,m.hist FROM frames f JOIN metrics m USING(scene,n) "
        "WHERE m.model=? AND m.status='ok'" + where + " ORDER BY f.scene,f.n",
        (spec["model"], *args),
    )
    ranked = {}
    coverage = {key: [0, 0] for key in targets}
    for scene, n, buf in rows:
        h = catalog.array(buf, len(GROUPS), k, k)
        total = h[:7].sum(0)
        for key, p in targets.items():
            m = total if p.region is None else h[p.region]
            hits = int(m[p.src, p.dst])
            coverage[key][0] += int(hits > 0)
            coverage[key][1] += int(bool(m[p.src].any()))
            if hits and (key not in ranked or hits > ranked[key][1]):
                ranked[key] = (
                    Probe(p.src, p.dst, p.region, p.caption, (scene, n)),
                    hits,
                )
    return {k: (p, n, coverage[k]) for k, (p, n) in ranked.items()}


def peak_scans(r, charts, en):
    if "frames" not in charts:
        return {}
    pinned = {}
    scene, n, _, bad, *_ = charts["frames"]["worst"][0]
    if bad:
        pinned["frames"] = (scene, n, bad, "Peak rate" if en else "错误率最高帧")
    if "concentration" in charts:
        g = charts["concentration"]["rows"][0]
        n, bad = r.db.execute(
            "SELECT n,errors FROM frame_stats WHERE scene=? AND n BETWEEN ? AND ? "
            "AND status='ok' AND valid>0 ORDER BY errors DESC,n LIMIT 1",
            (g["scene"], g["a"], g["b"]),
        ).fetchone()
        if bad:
            pinned["concentration"] = (
                g["scene"],
                n,
                bad,
                "Top group" if en else "首位分组内错点最多帧",
            )
    return pinned


def point_note(r, data, key, p, expected, coverage, en):
    def t(a, b):
        return b if en else a

    _, xyz, truth, pred, ego, _ = data
    scene, n = p.address
    area = truth >= 0
    if p.region is not None:
        area &= point_slice(xyz, ego, GROUPS[p.region])
    if p.src is not None:
        area &= truth == p.src
        mask = area & (pred == p.dst)
    else:
        mask = area & (truth != pred)
    if not expected or int(mask.sum()) != expected:
        raise ValueError("Chapter selection disagrees with archived counts")
    points = xyz @ ego[:3, :3].T + ego[:3, 3]
    patch = measure(points, truth, pred, mask, area, r.names, draw=True)
    reading = read_patch(patch, r.names, {"kind": "scan"}, en=en)
    a, b = reading["src"], reading["dst"]
    count = patch.local.errors
    support = patch.local.support
    where = reading["where"]
    if patch.local_hits == 0:
        observation = t(
            f"局部没有命中{a}，需核对整片轮廓。",
            f"No {a} point survives in the crop. Check the entire shape.",
        )
    elif (
        p.region is None
        and patch.outside.support >= 20
        and patch.local.rate > patch.outside.rate + 20
    ):
        observation = t(
            f"同帧窗外的{a}较少出现这种误分，可作为对照。",
            f"Other {a} in this scan are less affected and offer a control.",
        )
    else:
        observation = t(
            f"局部仍有正确的{a}点，先看两批点的分界。",
            f"Some {a} points survive locally. Inspect the transition.",
        )
    check = reading["check"]
    lead = t(
        f"图中 {support:,} 个{a}点，有 {count:,} 个被判为{b}。",
        f"In this patch, {count:,} of {support:,} true {a} points become {b}.",
    )
    reach = ""
    if coverage:
        found, visible = coverage
        matrix = r.cube[p.region] if p.region is not None else r.matrix
        volume = int(matrix[p.src, p.dst])
        share = pct(ratio(expected, volume))
        reach = t(
            f"在有{a}真值的 {visible:,} 帧中，{found:,} 帧出现此误分。图示帧贡献了该方向 {share} 的错点。",
            f"This error occurs in {found:,} of {visible:,} scans containing {a}. The illustrated scan contributes {share} of that flow.",
        )
        if key == "range":
            support_rest = int(matrix[p.src].sum()) - int(area.sum())
            hits_rest = int(matrix[p.src, p.src]) - int((area & (pred == p.src)).sum())
            if support_rest >= 100:
                score = pct(ratio(hits_rest, support_rest))
                reach = t(
                    f"剔除图示帧后，该段仍有 {support_rest:,} 个{a}点，召回率为 {score}。复测时按实例点数分层，再比较距离差异。",
                    f"Without this scan, {support_rest:,} labels remain in the bin. Recall is {score}. Match point counts before comparing ranges.",
                )
        if key == "matrix":
            rest = int(r.matrix[p.src].sum() - r.matrix[p.src, p.src]) - int(
                (area & (pred != p.src)).sum()
            )
            if rest:
                rate = pct(ratio(volume - expected, rest))
                reach = t(
                    f"在 {visible:,} 帧含{a}的扫描中，{found:,} 帧出现此误分。剔除图示帧后，{a}漏分中仍有 {rate} 流向{b}。",
                    f"This direction occurs in {found:,} of {visible:,} scans with {a}. Excluding this scan, {rate} of all missed {a} become {b}.",
                )
    if key == "frames":
        neighbors = r.db.execute(
            "SELECT n, valid, errors FROM frame_stats WHERE scene=? AND n IN (?,?) "
            "AND valid>0 AND status='ok' ORDER BY n",
            (scene, n - 1, n + 1),
        ).fetchall()
        if neighbors:
            current = ratio(expected, int(area.sum()))
            fraction = max(ratio(e, v) for _, v, e in neighbors)
            lead = t(
                f"本帧以{a}被判成{b}最常见，局部有 {count:,} 个这样的错点。",
                f"The crop shows {count:,} errors in this scan’s leading direction.",
            )
            if current > 0 and fraction >= 0.8 * current:
                observation = t(
                    f"相邻帧错误率最高也有 {pct(fraction)}，应连看这一段。",
                    f"A neighbor also reaches {pct(fraction)}. Inspect the sequence.",
                )
            elif len(neighbors) == 2:
                observation = t(
                    f"前后帧均不超过 {pct(fraction)}，应先查看该帧独有的变化。",
                    f"Both neighbors stay at or below {pct(fraction)}. Check changes specific to this scan.",
                )
    if key == "concentration":
        lead = t(
            f"这个分组中错点最多的帧里，{a}被判为{b}占本帧错误的 {pct(ratio(patch.extent, expected))}。先确认同一片区域是否在多帧中被重复计数。",
            f"In the busiest scan of the top group, {pct(ratio(patch.extent, expected))} of errors follow this direction. Check whether adjacent scans count the same area repeatedly.",
        )
    if key == "range":
        lead = t(
            f"这一帧在该距离段有 {patch.extent:,} 个{a}点被判为{b}，图中包含其中 {count:,} 个。",
            f"The crop shows {count:,} of this scan’s {patch.extent:,} errors in the highlighted direction and band.",
        )
    if key in ("matrix", "flow", "space"):
        observation = reading["caution"]
        if key == "space":
            check = (
                t(
                    "在相同距离与高度下对照其他方位。",
                    "Match range and height across sectors. ",
                )
                + check
            )
    if key.startswith("tab-"):
        # Short caption sits beside the aggregate plot and above its source table.
        lead = t(
            f"{a} → {b}　局部 {count:,} / {support:,} 点",
            f"{a} → {b} · {count:,} / {support:,} in crop",
        )
    return dict(
        reach=reach,
        caption=p.caption,
        src=a,
        dst=b,
        other=reading["other"],
        where=where,
        indices=(patch.src, patch.dst),
        region=p.region,
        scene=scene,
        n=n,
        count=patch.extent,
        support=support,
        local=count,
        plan=reading["plan"],
        images=patch.images[:2],
        lead=lead,
        observation=observation,
        why=reading["hypothesis"],
        check=check,
        title=reading["title"],
    )


def point_evidence(r, db, archive, targets, peaks, en):
    ranked = ranked_scans(db, r.spec, len(r.names), targets)
    for key, (scene, n, bad, caption) in peaks.items():
        ranked[key] = (Probe(None, None, None, caption, (scene, n)), bad, None)
    notes = {}

    # Several sections may choose the same scan. Keep only one raw cloud at a time.
    def addr(key):
        return ranked[key][0].address

    for address, keys in groupby(sorted(ranked, key=addr), key=addr):
        try:
            data = catalog.aligned(db, archive, r.spec["model"], *address)
        except _UNAVAILABLE:
            continue
        for key in keys:
            try:
                notes[key] = point_note(r, data, key, *ranked[key], en)
            except _UNAVAILABLE:
                continue
    return notes


def object_samples(r, db, archive, facts, d, charts, briefs):
    """Use the same track eligibility, identity and bin edges as report.materialize."""
    ids = facts["selected"] or range(len(r.names))
    cls = r.names.index(d["name"]) if "density" in charts else None
    groups = topics.object_totals(r, ids) if briefs.get("objects") else []
    obj = groups[0][0] if groups else None
    worst = topics.track_totals(r, ids)[1] if briefs.get("tracks") else None
    track = worst["category_index"] if worst and worst["longest_below_frames"] else None
    classes = sorted({cls, obj, track} - {None})
    if not classes:
        return {}, []
    if cls is not None:
        if d["contrast"]:
            _, band, lo, hi = d["contrast"]
            cells = [lo, hi]
        else:
            m = d["matrix"]
            band, bin_ = np.unravel_index(
                (m[:, :, 1] if m[:, :, 1].any() else m[:, :, 0]).argmax(), m.shape[:2]
            )
            cells = [int(bin_)]
    where, args = scope(r.spec)
    where += " AND o.cls IN (" + ",".join("?" for _ in classes) + ")"
    rules = Rules(**r.spec["rules"])
    picks = {}
    # Keep a single example per half-meter bucket, not every object in the archive.
    pools = [{}, {}]
    for run in track_runs(
        db, archive, r.spec["model"], where, [*args, *classes], rules
    ):
        a = run[0]
        if a["cls"] == track and (a["scene"], a["uid"], a["n"]) == (
            worst["scene"],
            worst["instance"],
            worst["first"],
        ):
            streak = max(
                (
                    list(g)
                    for low, g in groupby(run, lambda p: p["recall"] < rules.low)
                    if low
                ),
                key=len,
                default=[],
            )
            if len(streak) == worst["longest_below_frames"]:
                picks["tab-tracks"] = (
                    max(streak, key=lambda p: p["points"] - p["hits"]),
                    streak,
                )
        if a["cls"] == obj:
            row = min(run, key=lambda p: (p["recall"], -p["points"]))
            current = picks.get("tab-objects")
            if row["hits"] < row["points"] and (
                not current
                or (row["recall"], -row["points"])
                < (current[0]["recall"], -current[0]["points"])
            ):
                picks["tab-objects"] = (row, [])
        if a["cls"] != cls:
            continue
        for v in run:
            if bisect_right(EDGES, v["distance"]) != band:
                continue
            j = bisect_left(DENSITY, v["points"])
            if j not in cells:
                continue
            side = cells.index(j)
            bucket = int(v["distance"] * 2)
            rank = (v["recall"] if side == 0 else -v["recall"], -v["points"])
            pool = pools[side]
            if bucket not in pool or rank < pool[bucket][0]:
                pool[bucket] = (rank, v)
    if not pools[0]:
        return picks, []
    if len(cells) == 1:
        return picks, [min(pools[0].values(), key=lambda z: z[0])[1]]
    if not pools[1]:
        return picks, []

    # Prefer a missed and a recovered example close in range. They are illustrative
    # extremes, not independent trials or a change measured on the same track.
    def score(pair):
        u, v = pair
        return (
            u["recall"] > 0,
            v["hits"] == 0,
            abs(u["distance"] - v["distance"]) // 0.5,
            u["recall"] - v["recall"],
            -u["points"],
            abs(u["distance"] - v["distance"]),
        )

    return picks, list(
        min(
            ((a, b) for _, a in pools[0].values() for _, b in pools[1].values()),
            key=score,
        )
    )


def object_view(r, db, archive, v, en):
    from .plates import _bitmap

    c = v["cls"]
    addr = v["scene"], v["n"]
    _, xyz, truth, pred, ego, _ = catalog.aligned(db, archive, r.spec["model"], *addr)
    ix = catalog.indices(db, *addr, c, v["uid"])
    selected = np.zeros(len(xyz), bool)
    selected[ix] = True
    if (
        selected.sum() != v["points"]
        or np.any(truth[ix] != c)
        or not np.array_equal(
            np.bincount(pred[ix].astype(int), minlength=len(r.names)), v["hist"]
        )
    ):
        raise ValueError("Object no longer reproduces the archived prediction")
    pts = xyz @ ego[:3, :3].T + ego[:3, 3]
    image = _bitmap(
        pts,
        selected & (pred != c),
        selected & (pred == c),
        view="detail",
        thumbnail=True,
    )
    dest = v["hist"].copy()
    dest[c] = 0
    return dict(
        **v,
        image=image,
        height=float(np.ptp(pts[ix, 2])),
        name=label(r.names[c], en),
        errors=v["points"] - v["hits"],
        dest_id=int(dest.argmax()),
        dest=label(r.names[int(dest.argmax())], en) if dest.any() else None,
        wrong=int(dest.max()),
    )


def density_note(views, d, en):
    def t(a, b):
        return b if en else a

    lo = views[0]
    a = lo["name"]
    band = GROUPS[bisect_right(EDGES, lo["distance"])].replace("-", "–")
    main = lo["dest"]
    if main:
        observed = t(
            f"图中{a}有 {lo['wrong']} 点被判为{main}。",
            f"{lo['wrong']} true {a} points become {main} in the first view.",
        )
    else:
        observed = t(
            f"图中{a}的点均被正确识别。", f"All {a} points in this example are correct."
        )
    why = t(
        "这一组缺少同距离且点数差异足够的对照，无法分开距离与点数的影响。",
        "There is too little matched evidence to separate range from point count.",
    )
    check = t(
        f"补查 {band} m 内其他{a}，按点数分层后比较全漏率，并单独计数独立实例。",
        f"Sample more {a} at {band} m. Compare full misses by point count and count distinct objects.",
    )
    if len(views) == 2:
        hi = views[1]
        _, i, j, k = d["contrast"]
        (n0, e0), (n1, e1) = d["matrix"][i, [j, k]]
        diff = ratio(e0, n0) - ratio(e1, n1)
        if lo["recall"] < hi["recall"]:
            observed += t(
                f"右图点数更多，命中了 {hi['hits']:,} 点。",
                f" The denser example retains {hi['hits']:,} hits.",
            )
        else:
            observed += t(
                "右图点数更多，召回率却没有提高。",
                " More points on the right did not increase recall.",
            )
        if diff > 0 and lo["recall"] < hi["recall"]:
            h0, h1 = lo["height"], hi["height"]
            if h1 - h0 >= 0.30 and h0 < h1 * 0.65:
                why = t(
                    f"左图回波在竖直方向仅跨 {h0:.2f} m，右图跨 {h1:.2f} m。遮挡或扫描角度可能同时减少点数和可见轮廓。这里量到的是回波跨度，不能据此推算物体高度。",
                    f"Vertical returns span {h0:.2f} m vs {h1:.2f} m. Occlusion or viewing angle could reduce both point count and visible shape. These spans describe visible returns only.",
                )
            else:
                why = t(
                    f"两组全漏率不同。两例回波的竖直跨度分别为 {h0:.2f} m 和 {h1:.2f} m。即便高度接近，零散回波也可能缺少辨别类别所需的局部轮廓。",
                    f"The returns span {h0:.2f} m and {h1:.2f} m vertically. Sparse returns may omit distinctive local shapes even at similar heights.",
                )
            if e1:
                check = t(
                    f"同段点数较多的组仍有 {e1:,} 次全漏。先复查这些{a}，与右图对照可见轮廓。若轮廓完整仍被判为{main}，点数不足就无法解释这批错误。",
                    f"Review the {e1:,} dense misses at this range against the right view. If a complete {a} outline still becomes {main}, sparse returns alone cannot explain those misses.",
                )
            else:
                check = t(
                    f"固定距离和观察方向，复查遮挡相近的{a}。若点数增加后仍常被判为{main}，再核对两类的空间分界。",
                    f"Match range, viewing angle and occlusion. If denser {a} still become {main}, inspect the class interface.",
                )
        else:
            why = t(
                "单看这两幅图无法证明点数决定识别结果。还需检查目标是否只露出局部，或混入邻近实例。",
                "The pair does not establish a point-count effect. Partial visibility or grouping adjacent objects could also change the result.",
            )
            check = t(
                "核对实例关联，再按可见高度和方位配对。若组间差距消失，原来的差异可能来自可见范围。",
                "Check associations, then match visible height and direction. A vanishing gap suggests differences in visibility.",
            )
    cells = [
        (band, d["density_labels"][bisect_left(DENSITY, v["points"])].replace("-", "–"))
        for v in views
    ]
    return dict(
        views=views,
        cells=cells,
        caption=f"{band} m",
        lead=observed,
        why=why,
        check=check,
    )


def object_topic(v, streak, en):
    def t(a, b):
        return b if en else a

    a, b = v["name"], v["dest"]
    if streak:
        start, end = streak[0]["n"], streak[-1]["n"]
        title = t(f"{a} · 低召回段 {start}–{end}", f"{a} · Low run {start}–{end}")
        common = sum(x["hist"][v["dest_id"]] > x["hits"] for x in streak)
        why = t(
            f"有 {common}/{len(streak)} 帧判为{b}的点多于命中点。需区分持续的类别混淆和跨帧关联偏移。",
            f"{b} outnumbers hits in {common}/{len(streak)} scans. Inspect for recurring confusion or a drifting association.",
        )
        check = t(
            "复查首尾与图示帧的实例轮廓和位置。若关联连续，逐帧检查主要错类是否随视角切换。",
            "Compare identity and shape at the ends and the scan shown. If consistent, check whether confusion changes with view.",
        )
    else:
        title = t(f"{a} · 低召回样本", f"{a} · Low recall")
        why = t(
            "按真值点汇总时，每个实例对召回率的影响随点数变化。这一例在等权统计中和大目标权重相同。",
            "Pooling weights objects by point count. In the equal-weight score this example counts as much as a large object.",
        )
        check = t(
            f"复核{a}与{b}的标注边界，再在相同点数段重算两种召回率。差距若缩小，说明点数分布影响了汇总。",
            f"Inspect the {a} / {b} interface. Recompute both recalls within point-count bands. A smaller gap implicates weighting.",
        )
    return dict(
        views=[v],
        caption=title,
        lead=t(
            f"{v['errors']} 个漏分点中有 {v['wrong']} 个被判为{b}。",
            f"{v['wrong']} of {v['errors']} misses became {b}.",
        ),
        why=why,
        check=check,
    )


def build(r, meta, facts, charts, d, briefs, en):
    # Case filters narrow the case list. Plot masks follow their own denominators
    # within the requested run/clips. Respect the report's point-media opt-out.
    if "cases" not in meta["sections"] or not meta.get("raw_case_count", meta["matching"]):
        return {}
    s = r.spec
    targets = probes(r, facts, charts, d, briefs, en)
    peaks = peak_scans(r, charts, en)
    with catalog.opened(s["dataset"], s["model"], s["revision"]) as (db, archive):
        notes = point_evidence(r, db, archive, targets, peaks, en)
        objects, rows = object_samples(r, db, archive, facts, d, charts, briefs)
        if rows:
            try:
                views = [object_view(r, db, archive, v, en) for v in rows]
                notes["density"] = density_note(views, d, en)
            except _UNAVAILABLE:
                pass
        for key, (v, streak) in objects.items():
            try:
                notes[key] = object_topic(
                    object_view(r, db, archive, v, en), streak, en
                )
            except _UNAVAILABLE:
                continue
    return notes
